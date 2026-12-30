#!/usr/bin/env python3
"""Fleet shared-context experiment: concurrent sessions sharing a long system prefix,
cold vs protocol-seeded prefix (template session pinned in radix cache)."""
import argparse, http.client, json, os, signal, statistics, subprocess, sys, threading, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ags_workload as wl  # noqa: E402


def req(port, method, path, obj=None, timeout=300):
    raw = None if obj is None else json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode()
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        c.request(method, path, body=raw, headers={"Content-Type": "application/json"} if raw is not None else {})
        r = c.getresponse(); data = r.read()
        try:
            return r.status, json.loads(data) if data else None
        except Exception:
            return r.status, data.decode("utf-8", "replace")
    finally:
        c.close()


def stream_agent(port, body, timeout=300):
    raw = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()
    t0 = time.perf_counter()
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    c.request("POST", "/v1/agent/chat/completions", body=raw, headers={"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200:
        data = r.read(); c.close()
        return {"status": r.status, "error": data[:300].decode("utf-8", "replace")}
    ttft, usage, meta = None, None, None
    while True:
        line = r.readline()
        if not line:
            break
        s = line.decode("utf-8", "replace").strip()
        if not s.startswith("data:"):
            continue
        p = s[5:].strip()
        if p == "[DONE]":
            break
        try:
            o = json.loads(p)
        except Exception:
            continue
        if o.get("usage"):
            usage = o["usage"]
        if o.get("agent_session"):
            meta = o["agent_session"]
        for ch in o.get("choices") or []:
            d = ch.get("delta") or {}
            if ttft is None and (d.get("content") or d.get("tool_calls")):
                ttft = time.perf_counter()
    t_end = time.perf_counter(); c.close()
    if meta:
        usage = {"prompt_tokens": meta.get("prompt_tokens") if meta.get("prompt_tokens") is not None else (usage or {}).get("prompt_tokens"),
                 "cached_tokens": meta.get("cached_tokens") if meta.get("cached_tokens") is not None else (usage or {}).get("cached_tokens"),
                 "completion_tokens": meta.get("completion_tokens") if meta.get("completion_tokens") is not None else (usage or {}).get("completion_tokens")}
    return {"status": 200, "ttft_ms": round(((ttft or t_end) - t0) * 1000.0, 2), "total_ms": round((t_end - t0) * 1000.0, 2),
            "usage": usage, "lease": (meta or {}).get("lease_id"), "state": (meta or {}).get("state")}


def start_gw(args, port, log):
    gw = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ags_gateway.py")
    cmd = [sys.executable, gw, "--listen", f"127.0.0.1:{port}", "--upstream", f"http://127.0.0.1:{args.upstream_port}",
           "--tokenizer", args.tokenizer, "--model", args.model, "--log", log, "--max-context", "40960",
           "--reaper-interval-ms", "200", "--template-kwargs", '{"enable_thinking": false}', "--engine-native-session"]
    if args.no_token_prefix_cache:
        cmd.append("--no-token-prefix-cache")
    if os.path.exists(log):
        os.remove(log)
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(1200):
        try:
            st, h = req(port, "GET", "/health", timeout=2)
            if st == 200 and h.get("ok"):
                return proc
        except Exception:
            pass
        time.sleep(0.25)
    proc.kill(); raise RuntimeError("gateway not ready")


def stop(p):
    try:
        p.send_signal(signal.SIGTERM); p.wait(timeout=5)
    except Exception:
        p.kill()


def p50(vals):
    return round(statistics.median(vals), 2) if vals else None


def run_round(args, tok, gw_port, warmed, repeat):
    kw = {"enable_thinking": False}
    salt = (int(time.time() * 1000) % 1000000) * 10 + repeat * 2 + (1 if warmed else 0)
    shared_sys = wl.filler_text(salt, args.shared_system_tokens, tok)
    root = os.path.dirname(os.path.abspath(args.out_json))
    prime = None
    if warmed:
        if args.template_api:
            st, pr = req(gw_port, "POST", "/v1/agent/templates", {"messages": [{"role": "system", "content": shared_sys}],
                                                                  "tools": wl.TOOLS, "hints": {"ttl_ms": 600000}})
            prime = {"template_id": (pr or {}).get("template_id") if isinstance(pr, dict) else None, "status": st, "res": pr}
        else:
            psid = f"p9-prime-{repeat}-{int(time.time())}"
            pr = stream_agent(gw_port, {"session_id": psid, "mode": "full",
                                        "messages": [{"role": "system", "content": shared_sys}, {"role": "user", "content": "Shared repository context."}],
                                        "tools": wl.TOOLS, "tool_choice": "auto", "temperature": 0.0, "max_tokens": 1,
                                        "stream": True, "engine_input": "input_ids", "engine_messages": "minimal"})
            prime = {"sid": psid, "res": pr}
    salt_tag = f"p9-{args.tag}-{'w' if warmed else 'c'}-r{repeat}-{int(time.time())}"
    sessions = []
    for k in range(args.C):
        sessions.append({"k": k, "sid": f"{salt_tag}-s{k}",
                         "init": [{"role": "system", "content": shared_sys},
                                  {"role": "user", "content": f"Session {k}: investigate the failing dispatch test and fix it."}],
                         "lease": None})
    barrier = threading.Barrier(args.C + 1)
    results, lock = [None] * args.C, threading.Lock()
    t0 = time.perf_counter()

    def worker(i):
        s = sessions[i]
        barrier.wait()
        r = stream_agent(gw_port, {"session_id": s["sid"], "mode": "full", "messages": s["init"], "tools": wl.TOOLS,
                                   "tool_choice": "auto", "temperature": 0.0, "max_tokens": 4, "stream": True,
                                   "engine_input": "input_ids", "engine_messages": "minimal"})
        with lock:
            results[i] = r
            s["lease"] = r.get("lease")

    ts = [threading.Thread(target=worker, args=(i,)) for i in range(args.C)]
    for t in ts:
        t.start()
    barrier.wait()
    for t in ts:
        t.join()
    full_wall = time.perf_counter() - t0
    deltas = []
    for d in range(args.deltas):
        barrier = threading.Barrier(args.C + 1)
        dres, lock = [None] * args.C, threading.Lock()

        def dworker(i, d=d):
            s = sessions[i]
            pair = wl.make_pair(i * 13 + d + 3, args.delta_result_tokens, tok)
            barrier.wait()
            r = stream_agent(gw_port, {"session_id": s["sid"], "mode": "delta", "parent_lease": s["lease"], "messages": pair,
                                       "temperature": 0.0, "max_tokens": 4, "stream": True, "engine_input": "input_ids", "engine_messages": "minimal"})
            with lock:
                dres[i] = r
                if r.get("lease"):
                    s["lease"] = r["lease"]

        ts = [threading.Thread(target=dworker, args=(i,)) for i in range(args.C)]
        for t in ts:
            t.start()
        barrier.wait()
        for t in ts:
            t.join()
        deltas.append(dres)
    batch_wall = time.perf_counter() - t0
    for s in sessions:
        req(gw_port, "DELETE", f"/v1/agent/sessions/{s['sid']}")
    if prime:
        if prime.get("template_id"):
            req(gw_port, "DELETE", f"/v1/agent/templates/{prime['template_id']}")
        elif prime.get("sid"):
            req(gw_port, "DELETE", f"/v1/agent/sessions/{prime['sid']}")
    full_ok = [r for r in results if r.get("status") == 200 and r.get("lease")]
    delta_flat = [r for d in deltas for r in d if r.get("status") == 200 and r.get("state") == "ok"]
    return {"warmed": warmed, "repeat": repeat, "prime": prime, "full_wall_s": round(full_wall, 3), "batch_wall_s": round(batch_wall, 3),
            "full_ok": len(full_ok), "full_ttft_ms": [r.get("ttft_ms") for r in full_ok], "full_total_ms": [r.get("total_ms") for r in full_ok],
            "full_cached": [(r.get("usage") or {}).get("cached_tokens") for r in full_ok],
            "full_prompt": [(r.get("usage") or {}).get("prompt_tokens") for r in full_ok],
            "delta_ok": len(delta_flat), "delta_total": args.C * args.deltas,
            "delta_ttft_ms": [r.get("ttft_ms") for r in delta_flat],
            "delta_cached": [(r.get("usage") or {}).get("cached_tokens") for r in delta_flat[:args.C]],
            "delta_p50_ms": p50([r.get("ttft_ms") for r in delta_flat])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--upstream-port", type=int, default=31000)
    ap.add_argument("--gw-port", type=int, default=31500)
    ap.add_argument("--tokenizer", default="/model")
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--tag", default="fleet")
    ap.add_argument("--C", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--shared-system-tokens", type=int, default=12000)
    ap.add_argument("--deltas", type=int, default=2)
    ap.add_argument("--delta-result-tokens", type=int, default=350)
    ap.add_argument("--template-api", action="store_true")
    ap.add_argument("--no-token-prefix-cache", action="store_true",
                    help="ablation: disable gateway system-prefix tokenization cache")
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    gw = start_gw(args, args.gw_port, os.path.join(os.path.dirname(os.path.abspath(args.out_json)), f"gw-{args.tag}.jsonl"))
    out = {"tag": args.tag, "C": args.C, "shared_system_tokens": args.shared_system_tokens, "rounds": []}
    try:
        for warmed in (False, True):
            for r in range(args.repeats):
                res = run_round(args, tok, args.gw_port, warmed, r)
                out["rounds"].append(res)
                print(f"[{args.tag}] warmed={warmed} r{r}: full_wall={res['full_wall_s']} batch={res['batch_wall_s']} "
                      f"full_ttft={res['full_ttft_ms']} cached={res['full_cached']} delta_p50={res['delta_p50_ms']} "
                      f"ok={res['full_ok']}/{args.C},{res['delta_ok']}/{res['delta_total']}", flush=True)
    finally:
        stop(gw)
    for warmed in (False, True):
        rs = [r for r in out["rounds"] if r["warmed"] == warmed]
        out[f"mean_batch_wall_s_warmed_{warmed}"] = round(statistics.mean(r["batch_wall_s"] for r in rs), 3)
        out[f"mean_full_wall_s_warmed_{warmed}"] = round(statistics.mean(r["full_wall_s"] for r in rs), 3)
        out[f"mean_full_ttft_ms_warmed_{warmed}"] = p50([x for r in rs for x in r["full_ttft_ms"] if x is not None])
    out["speedup_batch"] = round(out["mean_batch_wall_s_warmed_False"] / out["mean_batch_wall_s_warmed_True"], 3)
    with open(args.out_json, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != "rounds"}, ensure_ascii=False, indent=2))
    print("wrote", args.out_json)


if __name__ == "__main__":
    main()
