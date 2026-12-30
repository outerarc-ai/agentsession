#!/usr/bin/env python3
"""Probe streaming rewrite + share_history through the gateway (A full/delta -> B full).

Runs against two gateway processes (share_history off / on) started by the caller.
For each flag and repeat: flush engine cache, open streaming session A, run a full
turn and a delta turn (positive-offset rewrite), then open a fresh session B whose
full prompt extends A's history. B's cached_tokens show whether A published the
post-rewrite history for cross-session reuse.
"""
import argparse, json, os, sys, time, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ags_workload as wl  # noqa: E402


def post(port, path, body, timeout=600):
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data,
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        obj = json.loads(resp.read())
    return obj, round((time.perf_counter() - t0) * 1000.0, 2)


def cached_tokens(resp):
    usage = resp.get("usage") or {}
    det = usage.get("prompt_tokens_details") or {}
    val = det.get("cached_tokens", usage.get("cached_tokens"))
    if val is None:
        meta = resp.get("agent_session") or {}
        val = meta.get("cached_tokens")
    return val


def run_once(port, sid_a, sid_b, tok, initial, delta, tail, max_tokens=16):
    out = {"port": port, "requests": []}
    # Flush engine prefix cache so B's hit can only come from A's session history
    # (published first prompt by default, or full post-rewrite history with share_history).
    urllib.request.urlopen(urllib.request.Request(
        "http://127.0.0.1:31000/flush_cache", data=b"{}",
        headers={"Content-Type": "application/json"}, method="POST"), timeout=30).read()
    r0, ms0 = post(port, "/v1/agent/chat/completions", {
        "session_id": sid_a, "mode": "full", "messages": initial, "tools": wl.TOOLS,
        "tool_choice": "auto", "temperature": 0.0, "max_tokens": max_tokens})
    m0 = r0.get("agent_session") or {}
    out["requests"].append({"turn": "a0", "ms": ms0, "status_ok": m0.get("state") == "ok",
                            "prompt_tokens": m0.get("prompt_tokens"),
                            "cached_tokens": cached_tokens(r0)})
    r1, ms1 = post(port, "/v1/agent/chat/completions", {
        "session_id": sid_a, "mode": "delta", "parent_lease": m0.get("lease_id"),
        "messages": delta, "temperature": 0.0, "max_tokens": max_tokens})
    m1 = r1.get("agent_session") or {}
    out["requests"].append({"turn": "a1_delta_rewrite", "ms": ms1, "status_ok": m1.get("state") == "ok",
                            "prompt_tokens": m1.get("prompt_tokens"),
                            "cached_tokens": cached_tokens(r1),
                            "native_session": m1.get("native_session")})
    b_msgs = list(initial) + list(delta) + list(tail)
    rb, msb = post(port, "/v1/agent/chat/completions", {
        "session_id": sid_b, "mode": "full", "messages": b_msgs, "tools": wl.TOOLS,
        "tool_choice": "auto", "temperature": 0.0, "max_tokens": max_tokens})
    mb = rb.get("agent_session") or {}
    out["requests"].append({"turn": "b_full", "ms": msb, "status_ok": mb.get("state") == "ok",
                            "prompt_tokens": mb.get("prompt_tokens"),
                            "cached_tokens": cached_tokens(rb)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--port-off", type=int, default=31221)
    ap.add_argument("--port-on", type=int, default=31222)
    ap.add_argument("--tokenizer", default="/model")
    ap.add_argument("--reps", type=int, default=2)
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    kw = {"enable_thinking": False}
    initial, deltas, meta = wl.build_initial_and_deltas(tok, 6000, kw, wl.TOOLS, n_deltas=1,
                                                        delta_result_tokens=200)
    delta = deltas[0]
    tail = [{"role": "user", "content": "Now give a one-paragraph summary of the latest check."}]
    runs = []
    for rep in range(args.reps):
        for label, port in (("share_off", args.port_off), ("share_on", args.port_on)):
            sid_a = f"sh-{label}-{rep}-a-{time.time_ns()}"
            sid_b = f"sh-{label}-{rep}-b-{time.time_ns()}"
            post(port, "/v1/agent/sessions", {"session_id": sid_a, "tools": wl.TOOLS, "ttl_ms": 600000})
            post(port, "/v1/agent/sessions", {"session_id": sid_b, "tools": wl.TOOLS, "ttl_ms": 600000})
            r = run_once(port, sid_a, sid_b, tok, initial, delta, tail)
            r.update(rep=rep, share_history=(label == "share_on"), meta=meta)
            runs.append(r)
            print(json.dumps(r, ensure_ascii=False), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump({"probe": "share_history_gateway_rewrite", "runs": runs}, f,
                  ensure_ascii=False, indent=2)
    print("wrote", args.out_json)


if __name__ == "__main__":
    main()
