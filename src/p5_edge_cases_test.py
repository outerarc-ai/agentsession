#!/usr/bin/env python3
"""P5 edge-case tests for the simplified gateway (mock upstream, no GPU)."""
import argparse, http.client, json, os, socket, subprocess, sys, tempfile, threading, time, urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GATEWAY = os.path.join(ROOT, "src", "ags_gateway.py")
TOKENIZER = os.path.join(ROOT, "scratch", "tokenizer-qwen3-8b")


class Mock:
    def __init__(self):
        self.lock = threading.Lock()
        self.events, self.active, self.calls = [], set(), []
        self.chat_delay = 0.0
        self.stream = False
        self.prompt_delta = 0
        self.omit_echo = False
        self.fail_chat_once = False
        self.fail_close_once = False
        outer = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def send_json(self, code, obj):
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                path = urllib.parse.urlparse(self.path).path
                obj = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
                if path == "/open_session":
                    with outer.lock:
                        outer.events.append(("open", obj.get("session_id")))
                        outer.active.add(obj.get("session_id"))
                    self.send_json(200, obj.get("session_id")); return
                if path == "/close_session":
                    sid = obj.get("session_id")
                    with outer.lock:
                        fail = outer.fail_close_once
                        outer.fail_close_once = False
                        outer.events.append(("close_fail" if fail else "close", sid))
                        if not fail:
                            outer.active.discard(sid)
                    self.send_json(500 if fail else 200, "" if not fail else {"error": "injected close failure"}); return
                if path != "/v1/chat/completions":
                    self.send_json(404, {"error": "mock unknown path"}); return
                if outer.chat_delay:
                    time.sleep(outer.chat_delay)
                ids = obj.get("input_ids") if isinstance(obj.get("input_ids"), list) else list(range(20))
                with outer.lock:
                    outer.calls.append({"ids": len(ids), "session_id": obj.get("session_id"), "session_params": obj.get("session_params"), "body": obj})
                    fail = outer.fail_chat_once
                    outer.fail_chat_once = False
                if fail:
                    self.send_json(500, {"error": {"message": "injected chat failure"}}); return
                sp = obj.get("session_params") or {}
                full_len = len(ids) + (sp.get("offset") or 0)
                usage = {"prompt_tokens": full_len + outer.prompt_delta, "completion_tokens": 2, "total_tokens": full_len + 2,
                         "prompt_tokens_details": {"cached_tokens": 0}}
                if obj.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()

                    def chunk(b):
                        self.wfile.write(f"{len(b):x}\r\n".encode() + b + b"\r\n")
                        self.wfile.flush()
                    c1 = {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "ok"}, "finish_reason": None}]}
                    c2 = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
                    c3 = {"choices": [], "usage": usage}
                    for o in (c1, c2, c3, "[DONE]"):
                        chunk(b"data: " + (o.encode() if isinstance(o, str) else json.dumps(o).encode()) + b"\n\n")
                    self.wfile.write(b"0\r\n\r\n"); self.wfile.flush()
                    return
                resp = {"id": "mock", "object": "chat.completion",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                        "usage": usage}
                if not outer.omit_echo and (obj.get("return_input_ids_in_sglext") or obj.get("return_output_ids_in_sglext")):
                    resp["sglext"] = {"input_ids": ids, "output_ids": [[7]]}
                self.send_json(200, resp)

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def snapshot(self):
        with self.lock:
            return list(self.events), set(self.active), list(self.calls)

    def close(self):
        self.srv.shutdown(); self.srv.server_close()


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def req(port, method, path, obj=None, timeout=15):
    raw = None if obj is None else json.dumps(obj).encode()
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        c.request(method, path, body=raw, headers={"Content-Type": "application/json"} if raw is not None else {})
        r = c.getresponse()
        data = r.read()
        try:
            return r.status, json.loads(data) if data else None
        except Exception:
            return r.status, data.decode("utf-8", "replace")
    finally:
        c.close()


class Env:
    def __init__(self, extra=None):
        self.tmp = tempfile.mkdtemp(prefix="p5-gw-")
        self.mock = Mock()
        self.port = free_port()
        self.out = os.path.join(self.tmp, "gw.out")
        cmd = [sys.executable, GATEWAY, "--listen", f"127.0.0.1:{self.port}", "--upstream", f"http://127.0.0.1:{self.mock.port}",
               "--tokenizer", TOKENIZER, "--model", "qwen3-8b", "--log", os.path.join(self.tmp, "gateway.jsonl"),
               "--reaper-interval-ms", "50"] + list(extra or [])
        self.proc = subprocess.Popen(cmd, stdout=open(self.out, "wb"), stderr=subprocess.STDOUT)
        deadline = time.time() + 20
        while time.time() < deadline:
            try:
                st, h = req(self.port, "GET", "/health", timeout=1)
                if st == 200 and h.get("ok"):
                    return
            except Exception:
                pass
            if self.proc.poll() is not None:
                raise RuntimeError(f"gateway exited rc={self.proc.returncode}: {open(self.out).read()[-800:]}")
            time.sleep(0.1)
        raise RuntimeError("gateway not healthy")

    def post(self, path, obj):
        return req(self.port, "POST", path, obj)

    def get(self, path):
        return req(self.port, "GET", path)

    def delete(self, path):
        return req(self.port, "DELETE", path)

    def stream_chat(self, body):
        raw = json.dumps(body).encode()
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        c.request("POST", "/v1/agent/chat/completions", body=raw, headers={"Content-Type": "application/json"})
        r = c.getresponse()
        meta, content, done = None, "", False
        while True:
            line = r.readline()
            if not line:
                break
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            p = line[5:].strip()
            if p == b"[DONE]":
                done = True
                continue
            o = json.loads(p)
            if o.get("agent_session"):
                meta = o["agent_session"]
            for ch in o.get("choices") or []:
                content += (ch.get("delta") or {}).get("content") or ""
        c.close()
        return r.status, meta, content, done

    def stop(self):
        try:
            self.proc.send_signal(__import__("signal").SIGTERM)
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()
        self.mock.close()


def full_body(sid, text="hello", **kw):
    b = {"session_id": sid, "mode": "full", "messages": [{"role": "user", "content": text}], "temperature": 0.0, "max_tokens": 4}
    b.update(kw)
    return b


def delta_body(sid, lease, msgs=None, **kw):
    b = {"session_id": sid, "mode": "delta", "parent_lease": lease, "messages": msgs or [{"role": "user", "content": "next"}],
         "temperature": 0.0, "max_tokens": 4}
    b.update(kw)
    return b


def test_priority_zero_and_bad_types():
    env = Env()
    try:
        st, s = env.post("/v1/agent/sessions", {"session_id": "p0", "priority": 0})
        assert st == 200 and s["state"] == "ok", (st, s)
        st, sp = env.get("/v1/agent/sessions/p0")
        assert st == 200 and sp["priority"] == "background", sp
        st, s2 = env.post("/v1/agent/sessions", {"session_id": "p0", "priority": 0, "ttl_ms": 5000})
        assert st == 200 and s2["state"] == "existing", s2
        assert env.get("/v1/agent/sessions/p0")[1]["priority"] == "background"
        bad_cases = [
            ("/v1/agent/sessions", {"session_id": "x1", "ttl_ms": "abc"}, 400),
            ("/v1/agent/chat/completions", {"session_id": "x2", "mode": "full", "messages": [1, 2]}, 400),
            ("/v1/agent/chat/completions", {"session_id": "p0", "mode": "delta", "parent_lease": "l_missing", "messages": [{"role": 3}]}, 400),
            ("/v1/agent/chat/completions", {"session_id": {"bad": 1}, "mode": "full", "messages": [{"role": "user", "content": "x"}]}, 400),
        ]
        for path, body, code in bad_cases:
            st, r = env.post(path, body)
            assert st == code and isinstance(r, dict), (path, body, st, r)
        st, r = env.post("/v1/agent/chat/completions", full_body("p0", "x", messages=[{"role": "assistant", "content": "a", "tool_calls": [{"function": {"name": "f", "arguments": "{bad"}}]}, {"role": "user", "content": "u"}]))
        assert st == 400 and r["agent_session"]["state"] == "invalid_request", (st, r)
        st, r = env.post("/v1/agent/chat/completions", full_body("p0", "hi"))
        assert st == 200 and env.mock.snapshot()[2][-1]["body"].get("priority") == 0, (st, r, env.mock.snapshot()[2][-1]["body"].get("priority"))
    finally:
        env.stop()


def test_delta_tool_choice_null_and_lease_expiry_get():
    env = Env()
    try:
        st, r = env.post("/v1/agent/chat/completions", full_body("tc", "hi", tools=[{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}], tool_choice="auto", hints={"ttl_ms": 500}))
        assert st == 200, (st, r)
        lease = r["agent_session"]["lease_id"]
        st, d = env.post("/v1/agent/chat/completions", delta_body("tc", lease, tool_choice=None))
        assert st == 200, (st, d)
        st, d2 = env.post("/v1/agent/chat/completions", delta_body("tc", d["agent_session"]["lease_id"], hints={"ttl_ms": 80}))
        assert st == 200, (st, d2)
        lease2 = d2["agent_session"]["lease_id"]
        time.sleep(0.15)
        st, lp = env.get(f"/v1/agent/leases/{lease2}")
        assert st == 200 and lp["status"] == "expired", (st, lp)
    finally:
        env.stop()


def test_streaming_commit_and_prompt_mismatch():
    env = Env()
    try:
        env.mock.stream = True
        st, meta, content, done = env.stream_chat(full_body("s1", "hi", stream=True))
        assert st == 200 and done and content == "ok", (st, meta, content, done)
        assert meta["state"] == "ok" and meta["lease_id"], meta
        lease = meta["lease_id"]
        st, d = env.post("/v1/agent/chat/completions", delta_body("s1", lease))
        assert st == 200, (st, d)
        dlease = d["agent_session"]["lease_id"]
        env.mock.prompt_delta = 1
        st, meta2, content2, done2 = env.stream_chat(delta_body("s1", dlease, stream=True))
        assert st == 200 and done2, (st, meta2)
        assert meta2["state"] == "upstream_error" and meta2["reason"] == "prompt_tokens_mismatch" and meta2["action"] == "full_resend", meta2
        assert meta2.get("lease_id") is None, meta2
        st, sp = env.get("/v1/agent/sessions/s1")
        lids = [l["lease_id"] for l in sp["active_leases"]]
        assert dlease in lids and len(lids) == 2, sp["active_leases"]
        env.mock.prompt_delta = 0
        st, ok = env.post("/v1/agent/chat/completions", delta_body("s1", dlease))
        assert st == 200, (st, ok)
    finally:
        env.stop()


def test_echo_missing_is_lossless_error():
    env = Env()
    try:
        st, r = env.post("/v1/agent/chat/completions", full_body("e1", "hi"))
        assert st == 200, (st, r)
        env.mock.omit_echo = True
        st, r2 = env.post("/v1/agent/chat/completions", delta_body("e1", r["agent_session"]["lease_id"], verify_token_echo=True))
        assert st == 502 and r2["agent_session"]["state"] == "engine_prompt_mismatch" and r2["agent_session"]["reason"] == "echo_mismatch", (st, r2)
        assert r2["agent_session"]["action"] == "full_resend"
    finally:
        env.stop()


def test_delete_inflight_rejected():
    env = Env()
    try:
        st, r = env.post("/v1/agent/chat/completions", full_body("di", "hi"))
        assert st == 200
        env.mock.chat_delay = 1.0
        box = {}
        t = threading.Thread(target=lambda: box.setdefault("r", env.post("/v1/agent/chat/completions", full_body("di", "slow"))))
        t.start()
        time.sleep(0.3)
        st, d = env.delete("/v1/agent/sessions/di")
        assert st == 409 and d["agent_session"]["state"] == "session_busy" and d["agent_session"]["action"] == "retry", (st, d)
        t.join()
        assert box["r"][0] == 200, box
        env.mock.chat_delay = 0.0
        st, d = env.delete("/v1/agent/sessions/di")
        assert st == 200 and d["closed"] is True, (st, d)
    finally:
        env.stop()


def test_budget_failure_does_not_evict_partial():
    small = "tiny request"
    big = "word " * 20
    # measure token counts via a dry gateway? use rough budget window with dynamic check below
    env = Env(["--protected-token-budget", "56"])
    try:
        st, r_a = env.post("/v1/agent/chat/completions", full_body("A", small))
        st_b, r_b = env.post("/v1/agent/chat/completions", full_body("B", small))
        st_c, r_c = env.post("/v1/agent/chat/completions", full_body("C", small))
        assert (st, st_b, st_c) == (200, 200, 200), (st, st_b, st_c, r_a, r_b, r_c)
        env.mock.chat_delay = 1.2
        tb = threading.Thread(target=lambda: env.post("/v1/agent/chat/completions", delta_body("B", r_b["agent_session"]["lease_id"])))
        tc = threading.Thread(target=lambda: env.post("/v1/agent/chat/completions", delta_body("C", r_c["agent_session"]["lease_id"])))
        tb.start(); tc.start()
        time.sleep(0.25)
        st, rd = env.post("/v1/agent/chat/completions", full_body("D", big))
        assert st == 429, (st, rd)
        assert rd["agent_session"]["state"] == "budget_busy" and rd["agent_session"]["reason"] == "budget_sessions_inflight", rd
        st_a, sa = env.get("/v1/agent/sessions/A")
        assert st_a == 200 and sa["state"] == "active" and sa["inflight"] == 0, (st_a, sa)
        tb.join(); tc.join()
    finally:
        env.stop()


def test_native_rollback_on_engine_error():
    env = Env(["--engine-native-session", "--session-journal", os.path.join(tempfile.mkdtemp(prefix="p5-j-"), "j.txt")])
    try:
        env.mock.fail_chat_once = True
        st, r = env.post("/v1/agent/chat/completions", full_body("nr", "hi"))
        assert st == 500, (st, r)
        st, sp = env.get("/v1/agent/sessions/nr")
        assert sp["engine_open"] is False and sp["engine_session_id"] == "ags-nr", sp
        _, active, _ = env.mock.snapshot()
        assert not active, active
        st, ok = env.post("/v1/agent/chat/completions", full_body("nr", "hi"))
        assert st == 200, (st, ok)
        lease = ok["agent_session"]["lease_id"]
        st, d = env.post("/v1/agent/chat/completions", delta_body("nr", lease))
        assert st == 200, (st, d)
        _, _, calls = env.mock.snapshot()
        sp_last = calls[-1]["session_params"]
        assert sp_last and sp_last.get("offset") is not None and sp_last["offset"] > 0, sp_last
    finally:
        env.stop()


def test_expected_next_bad_and_fork_bad_types():
    env = Env()
    try:
        st, r = env.post("/v1/agent/chat/completions", full_body("hx", "hi"))
        lease = r["agent_session"]["lease_id"]
        for body, reason in (({"ttl_ms": "nope"}, "bad_type"), ({"expected_next_ms": True}, "bad_expected_next_ms"),
                             ({"expected_next_ms": [5, 1]}, "bad_expected_next_ms"), ({"expected_next_ms": "x"}, "bad_expected_next_ms")):
            st, h = env.post(f"/v1/agent/leases/{lease}/hints", body)
            assert st == 400 and h["agent_session"]["reason"] == reason, (body, st, h)
        st, f = env.post(f"/v1/agent/leases/{lease}/fork", {"message_idx": "x"})
        assert st == 400, (st, f)
        st, f2 = env.post(f"/v1/agent/leases/{lease}/fork", {"message_idx": 0})
        assert st == 400, (st, f2)
    finally:
        env.stop()



def test_payload_priority_no_raw_override():
    env = Env()
    try:
        st, _ = env.post("/v1/agent/sessions", {"session_id": "pr", "priority": "background"})
        assert st == 200
        st, r = env.post("/v1/agent/chat/completions", full_body("pr", "hi", priority="interactive"))
        assert st == 200, (st, r)
        body = env.mock.snapshot()[2][-1]["body"]
        assert type(body.get("priority")) is int and body["priority"] == 0, body.get("priority")
    finally:
        env.stop()


def test_tombstone_survives_invalid_resync_and_new_engine_id():
    env = Env()
    try:
        st, r = env.post("/v1/agent/chat/completions", full_body("tm", "hi", tools=[{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}], tool_choice="auto"))
        assert st == 200, (st, r)
        old_eng = env.get("/v1/agent/sessions/tm")[1]["engine_session_id"]
        st, d = env.delete("/v1/agent/sessions/tm")
        assert st == 200 and d["closed"] is True, (st, d)
        st, missing = env.get("/v1/agent/sessions/tm")
        assert st == 404 and missing["tombstone"]["reason"] == "session_closed", missing
        st, bad = env.post("/v1/agent/chat/completions", full_body("tm", "x", messages=[{"role": "bogus"}]))
        assert st == 400, (st, bad)
        st, missing2 = env.get("/v1/agent/sessions/tm")
        assert st == 404 and missing2["tombstone"]["reason"] == "session_closed", missing2
        st, re = env.post("/v1/agent/chat/completions", full_body("tm", "resync"))
        assert st == 200, (st, re)
        new_eng = env.get("/v1/agent/sessions/tm")[1]["engine_session_id"]
        assert new_eng != old_eng and new_eng.startswith("ags-tm-"), (old_eng, new_eng)
        st, gone = env.post("/v1/agent/chat/completions", delta_body("tm", "l_missing"))
        assert st == 409 and gone["agent_session"]["state"] == "parent_expired", (st, gone)
    finally:
        env.stop()


def test_native_epoch_rollover_failure_keeps_old_session():
    env = Env(["--engine-native-session"])
    try:
        st, r1 = env.post("/v1/agent/chat/completions", full_body("ep", "hi"))
        assert st == 200, (st, r1)
        _, active, _ = env.mock.snapshot()
        assert active == {"ags-ep"}, active
        env.mock.fail_chat_once = True
        st, r2 = env.post("/v1/agent/chat/completions", full_body("ep", "force epoch rotate"))
        assert st == 500, (st, r2)
        _, active2, _ = env.mock.snapshot()
        assert active2 == {"ags-ep"}, active2
        sp = env.get("/v1/agent/sessions/ep")[1]
        assert sp["engine_open"] is True and sp["engine_session_id"] == "ags-ep", sp
        st, d = env.post("/v1/agent/chat/completions", delta_body("ep", r1["agent_session"]["lease_id"]))
        assert st == 200, (st, d)
        _, _, calls = env.mock.snapshot()
        sp_last = calls[-1]["session_params"]
        assert sp_last and sp_last.get("id") == "ags-ep" and sp_last.get("offset", 0) > 0, sp_last
    finally:
        env.stop()


def test_close_failure_paths_enqueue_and_retry():
    env = Env(["--reaper-interval-ms", "0"])
    try:
        st, r = env.post("/v1/agent/chat/completions", full_body("cf", "hi"))
        assert st == 200
        env.mock.fail_close_once = True
        st, h = env.post(f"/v1/agent/leases/{r['agent_session']['lease_id']}/hints", {"release": True})
        assert st == 200, (st, h)
        hstats = env.get("/v1/agent/stats")[1]
        assert hstats["pending_closes"] == 1 and "ags-cf" in env.mock.snapshot()[1], (hstats, env.mock.snapshot())
        st, sw = env.post("/__control/sweep", {})
        assert st == 200, (st, sw)
        hstats2 = env.get("/v1/agent/stats")[1]
        assert hstats2["pending_closes"] == 0 and "ags-cf" not in env.mock.snapshot()[1], (hstats2, env.mock.snapshot())
        st, r2 = env.post("/v1/agent/chat/completions", full_body("cf", "again"))
        assert st == 200
        env.mock.fail_close_once = True
        st, d = env.delete("/v1/agent/sessions/cf")
        assert st == 200 and d["closed"] is True and d["engine_close"][0] == 500, (st, d)
        stats = env.get("/v1/agent/stats")[1]
        assert stats["pending_closes"] == 1, stats
        st, sw2 = env.post("/__control/sweep", {})
        assert st == 200
        stats2 = env.get("/v1/agent/stats")[1]
        assert stats2["pending_closes"] == 0 and not env.mock.snapshot()[1], (stats2, env.mock.snapshot())
    finally:
        env.stop()


def test_body_size_and_negative_max_tokens_and_schema():
    env = Env()
    try:
        raw = socket.create_connection(("127.0.0.1", env.port), timeout=3)
        raw.sendall(b"POST /v1/agent/sessions HTTP/1.1\r\nHost: x\r\nContent-Length: 999999999\r\n\r\n")
        line = raw.recv(200)
        raw.close()
        assert b"413" in line, line
        raw = socket.create_connection(("127.0.0.1", env.port), timeout=3)
        raw.sendall(b"POST /v1/agent/sessions HTTP/1.1\r\nHost: x\r\nContent-Length: abc\r\n\r\n")
        line = raw.recv(200)
        raw.close()
        assert b"400" in line, line
        st, r = env.post("/v1/agent/chat/completions", full_body("neg", "hi", max_tokens=-1))
        assert st == 400 and r["agent_session"]["reason"] == "bad_max_tokens", (st, r)
        st, sch = env.get("/v1/agent/schema")
        assert st == 200 and sch["protocol_version"] == "1.0" and "contract" in sch and "limits" in sch, sch
    finally:
        env.stop()


def test_tool_args_canonicalized_before_engine():
    env = Env()
    try:
        compact = '{"command":"echo hi"}'
        msgs = [{"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": compact}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "hi"}, {"role": "user", "content": "next"}]
        tools = [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}]
        st, r = env.post("/v1/agent/chat/completions", full_body("canon", "x", messages=msgs, tools=tools, engine_messages="full"))
        assert st == 200, (st, r)
        sent = env.mock.snapshot()[2][-1]["body"]["messages"]
        assert sent[0]["tool_calls"][0]["function"]["arguments"] == json.dumps(json.loads(compact), ensure_ascii=False), sent[0]
        st, d = env.post("/v1/agent/chat/completions", delta_body("canon", r["agent_session"]["lease_id"], msgs=[
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "bash", "arguments": compact}}]},
            {"role": "user", "content": "go"}], engine_messages="full"))
        assert st == 200, (st, d)
        sent2 = env.mock.snapshot()[2][-1]["body"]["messages"]
        assert sent2[-2]["tool_calls"][0]["function"]["arguments"] == json.dumps(json.loads(compact), ensure_ascii=False), sent2[-2]
    finally:
        env.stop()


def test_prefix_template_api():
    env = Env()
    try:
        tools = [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}]
        st, t = env.post("/v1/agent/templates", {"messages": [{"role": "system", "content": "You are a shared repo assistant."}],
                                                 "tools": tools, "hints": {"ttl_ms": 60000}})
        assert st == 200 and t["template_id"] and t["lease_id"] and t["prefix_token_len"] > 0 and t["state"] == "active", (st, t)
        tid = t["template_id"]
        st, g = env.get(f"/v1/agent/templates/{tid}")
        assert st == 200 and g["template_id"] == tid and g["state"] == "active", (st, g)
        st, r = env.post("/v1/agent/chat/completions", full_body("tpl-user", "q", messages=[
            {"role": "system", "content": "You are a shared repo assistant."}, {"role": "user", "content": "q"}], tools=tools))
        assert st == 200, (st, r)
        st, d = env.delete(f"/v1/agent/templates/{tid}")
        assert st == 200 and d["deleted"] is True and d["session_close"] and d["session_close"]["closed"] is True, (st, d)
        st, g2 = env.get(f"/v1/agent/templates/{tid}")
        assert st == 404, (st, g2)
        st, bad = env.post("/v1/agent/templates", {"messages": [{"role": "user", "content": "no"}]})
        assert st == 400, (st, bad)
    finally:
        env.stop()

def main():
    global TOKENIZER
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default=TOKENIZER)
    args = ap.parse_args()
    TOKENIZER = args.tokenizer
    tests = [test_priority_zero_and_bad_types, test_delta_tool_choice_null_and_lease_expiry_get,
             test_streaming_commit_and_prompt_mismatch, test_echo_missing_is_lossless_error,
             test_delete_inflight_rejected, test_budget_failure_does_not_evict_partial,
             test_native_rollback_on_engine_error, test_expected_next_bad_and_fork_bad_types,
             test_payload_priority_no_raw_override, test_tombstone_survives_invalid_resync_and_new_engine_id,
             test_native_epoch_rollover_failure_keeps_old_session, test_close_failure_paths_enqueue_and_retry,
             test_body_size_and_negative_max_tokens_and_schema, test_tool_args_canonicalized_before_engine,
             test_prefix_template_api]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"PASS {fn.__name__}", flush=True)
        except Exception as e:
            failed += 1
            import traceback
            print(f"FAIL {fn.__name__}: {e!r}", flush=True)
            traceback.print_exc()
    print(f"{len(tests)} edge tests done, failed={failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
