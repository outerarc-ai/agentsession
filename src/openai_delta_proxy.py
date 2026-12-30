#!/usr/bin/env python3
"""OpenAI-compatible delta shim for benchmark harnesses.

Wraps ordinary ``POST /v1/chat/completions`` clients (text messages + tools) and
converts growing append-only conversations into AgentSession message deltas.
Also supports a transparent ``--mode full`` pass-through that only logs metrics,
used as the vanilla full-resend baseline for the same benchmark.

This is the benchmark analogue of ``pi_delta_bridge.js``: no pre-tokenization is
required from the client; full requests remain ordinary chat completions.
"""
import argparse
import hashlib
import http.client
import json
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

LOCK = threading.Lock()
LOG_LOCK = threading.Lock()
STATE = {}
ARGS = None
SKIP = {"messages", "tools", "tool_choice", "stream", "stream_options", "prompt_cache_key", "store"}


def log_rec(rec):
    if not ARGS.log:
        return
    line = json.dumps(rec, ensure_ascii=False)
    with LOG_LOCK:
        with open(ARGS.log, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def canonical_arg(v):
    if isinstance(v, str):
        try:
            return json.dumps(json.loads(v), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        except Exception:
            return v
    return v


def norm_msg(m):
    """Stable representation for prefix comparison (not the wire payload)."""
    if not isinstance(m, dict):
        return m
    out = {}
    for k, v in m.items():
        if v is None:
            continue
        if k == "tool_calls" and isinstance(v, list):
            calls = []
            for tc in v:
                if not isinstance(tc, dict):
                    calls.append(tc)
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                calls.append({
                    "id": tc.get("id"),
                    "type": tc.get("type", "function"),
                    "function": {"name": fn.get("name"), "arguments": canonical_arg(fn.get("arguments"))},
                })
            out[k] = calls
        else:
            out[k] = v
    return out


def msg_norm_json(m):
    return json.dumps(norm_msg(m), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def prefix_match(full, prev):
    if not isinstance(prev, list) or len(prev) > len(full):
        return False
    return all(msg_norm_json(a) == msg_norm_json(b) for a, b in zip(full[:len(prev)], prev))


def extraction_usage(obj):
    u = (obj or {}).get("usage") or {}
    details = u.get("prompt_tokens_details") or {}
    a = obj.get("agent_session") if isinstance(obj, dict) else None
    cached = details.get("cached_tokens")
    if cached is None and isinstance(a, dict):
        cached = a.get("cached_tokens")
    if cached is None:
        cached = u.get("cached_tokens")
    return {
        "prompt_tokens": u.get("prompt_tokens") if u.get("prompt_tokens") is not None else (a or {}).get("prompt_tokens"),
        "cached_tokens": cached,
        "completion_tokens": u.get("completion_tokens") if u.get("completion_tokens") is not None else (a or {}).get("completion_tokens"),
    }


def upstream_post(url, raw, timeout=900):
    u = urllib.parse.urlparse(url)
    c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    try:
        t0 = time.perf_counter()
        c.request("POST", u.path + (("?" + u.query) if u.query else ""), body=raw,
                  headers={"Content-Type": "application/json", "Content-Length": str(len(raw))})
        r = c.getresponse()
        data = r.read()
        status = r.status
        ctype = r.getheader("Content-Type", "application/json")
        dt = (time.perf_counter() - t0) * 1000.0
        return status, data, ctype, dt
    finally:
        c.close()


def session_key(messages, model):
    seed = json.dumps([norm_msg(m) for m in messages[:1]], ensure_ascii=False, sort_keys=True)
    h = hashlib.sha256((str(model) + "|" + seed).encode()).hexdigest()[:20]
    return "bfcl-" + h


def build_full_body(body, messages, sid):
    out = {k: v for k, v in body.items() if k not in SKIP}
    out["model"] = body.get("model", "qwen3-8b")
    out["stream"] = False
    out["session_id"] = sid
    out["mode"] = "full"
    out["engine_input"] = "input_ids"
    out["engine_messages"] = "minimal"
    out["messages"] = messages
    if body.get("tools") is not None:
        out["tools"] = body.get("tools")
    out["tool_choice"] = body.get("tool_choice") or "auto"
    out["hints"] = {"ttl_ms": ARGS.ttl_ms}
    return out


def build_delta_body(body, delta, sid, parent_lease):
    out = {k: v for k, v in body.items() if k not in SKIP}
    out["model"] = body.get("model", "qwen3-8b")
    out["stream"] = False
    out["session_id"] = sid
    out["mode"] = "delta"
    out["parent_lease"] = parent_lease
    out["engine_input"] = "input_ids"
    out["engine_messages"] = "minimal"
    out["messages"] = delta
    if body.get("tool_choice") is not None:
        out["tool_choice"] = body.get("tool_choice")
    out["hints"] = {"ttl_ms": ARGS.ttl_ms}
    return out


def handle_delta(body):
    messages = body.get("messages") or []
    model = body.get("model", "qwen3-8b")
    sid = session_key(messages, model)
    tools_json = json.dumps(body.get("tools"), ensure_ascii=False, sort_keys=True)
    with LOCK:
        st = STATE.get(sid)
        if st and st.get("lease") and prefix_match(messages, st["committed"]) and tools_json == st["tools_json"] \
                and len(messages) > len(st["committed"]):
            mode = "delta"
            delta = messages[len(st["committed"]):]
            req_body = build_delta_body(body, delta, sid, st["lease"])
        else:
            mode = "full"
            delta = None
            req_body = build_full_body(body, messages, sid)
    raw_out = json.dumps(req_body, ensure_ascii=False, separators=(",", ":")).encode()
    t0 = time.perf_counter()
    status, data, ctype, up_ms = upstream_post(ARGS.upstream + "/v1/agent/chat/completions", raw_out)
    resync = False
    obj = None
    try:
        obj = json.loads(data)
    except Exception:
        obj = None
    if status in (409, 412) and mode == "delta":
        resync = True
        req_body = build_full_body(body, messages, sid)
        raw_out = json.dumps(req_body, ensure_ascii=False, separators=(",", ":")).encode()
        status, data, ctype, up_ms = upstream_post(ARGS.upstream + "/v1/agent/chat/completions", raw_out)
        try:
            obj = json.loads(data)
        except Exception:
            obj = None
    elapsed = (time.perf_counter() - t0) * 1000.0
    a = obj.get("agent_session") if isinstance(obj, dict) else None
    usage = extraction_usage(obj)
    ok = bool(status == 200 and isinstance(a, dict) and a.get("state") == "ok" and a.get("lease_id"))
    with LOCK:
        if ok:
            STATE[sid] = {"lease": a["lease_id"], "committed": [dict(m) for m in messages],
                          "tools_json": tools_json, "last_msg_n": len(messages)}
        elif resync or status in (409, 412) or not ok:
            STATE.pop(sid, None)
    log_rec({"event": "request", "mode": mode, "resync": resync, "key": sid, "status": status,
             "messages_total": len(messages), "delta_messages": len(delta) if delta else 0,
             "client_bytes": len(json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()),
             "gateway_bytes": len(raw_out), "upstream_ms": round(up_ms, 2), "elapsed_ms": round(elapsed, 2),
             "engine_body_bytes": (a or {}).get("gw_ms", {}).get("engine_body_bytes") if isinstance(a, dict) else None,
             "state": (a or {}).get("state") if isinstance(a, dict) else None,
             "appended_tokens": (a or {}).get("appended_tokens") if isinstance(a, dict) else None,
             **usage})
    if isinstance(obj, dict):
        obj.pop("agent_session", None)
        data = json.dumps(obj, ensure_ascii=False).encode()
    return status, data, ctype


def handle_full(body):
    messages = body.get("messages") or []
    sid = session_key(messages, body.get("model", "qwen3-8b"))
    raw_out = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()
    t0 = time.perf_counter()
    status, data, ctype, up_ms = upstream_post(ARGS.upstream + "/v1/chat/completions", raw_out)
    elapsed = (time.perf_counter() - t0) * 1000.0
    obj = None
    try:
        obj = json.loads(data)
    except Exception:
        pass
    usage = extraction_usage(obj)
    log_rec({"event": "request", "mode": "full", "resync": False, "key": sid, "status": status,
             "messages_total": len(messages), "delta_messages": 0, "client_bytes": len(raw_out),
             "gateway_bytes": len(raw_out), "upstream_ms": round(up_ms, 2), "elapsed_ms": round(elapsed, 2),
             "engine_body_bytes": len(raw_out), "state": "ok" if status == 200 else "error", **usage})
    return status, data, ctype


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *a):
        pass

    def send(self, code, data, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype or "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            self.send(200, b'{"ok": true}', "application/json")
            return
        self.send(404, b'{"error":{"message":"not found"}}', "application/json")

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(n)
        if self.path.rstrip("/").endswith("/chat/completions"):
            try:
                body = json.loads(raw)
            except Exception as e:
                self.send(400, json.dumps({"error": {"message": f"bad json: {e}"}}).encode(), "application/json")
                return
            try:
                if ARGS.mode == "delta":
                    code, data, ctype = handle_delta(body)
                else:
                    code, data, ctype = handle_full(body)
            except Exception as e:
                log_rec({"event": "proxy_error", "error": repr(e)})
                self.send(502, json.dumps({"error": {"message": f"proxy error: {e}"}}).encode(), "application/json")
                return
            self.send(code, data, ctype)
            return
        self.send(404, b'{"error":{"message":"not found"}}', "application/json")


def main():
    global ARGS, STATE
    ap = argparse.ArgumentParser()
    ap.add_argument("--listen", default="127.0.0.1:31300")
    ap.add_argument("--mode", choices=["full", "delta"], required=True)
    ap.add_argument("--upstream", required=True, help="engine origin for full; gateway origin for delta")
    ap.add_argument("--log", required=True)
    ap.add_argument("--ttl-ms", type=int, default=600000)
    ARGS = ap.parse_args()
    Path(ARGS.log).parent.mkdir(parents=True, exist_ok=True)
    host, port = ARGS.listen.rsplit(":", 1)
    srv = ThreadingHTTPServer((host, int(port)), Handler)
    print(f"proxy {ARGS.mode} on {ARGS.listen} -> {ARGS.upstream} log={ARGS.log}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
