#!/usr/bin/env python3
"""Decode-focused profile capture on a running sglang engine (run in container).

Builds distinct ~target-token prompts (no shared prefix), warms CUDA graphs, then:
  1) clean streaming /generate max_new_tokens=N  -> per-token decode latency (no profiler)
  2) profiled streaming /generate max_new_tokens=N -> torch trace for kernel attribution
"""
import argparse, http.client, json, os, statistics, time


def post_json(port, path, body=None, timeout=300):
    raw = json.dumps(body if body is not None else {}).encode()
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    c.request("POST", path, body=raw, headers={"Content-Type": "application/json"})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data.decode("utf-8", "replace")


def build_ids(tok, target, salt):
    text = f"Decode probe sample {salt}. " + ("The quick brown fox jumps over the lazy dog while the system counts tokens. " * ((target // 12) + 20))
    ids = tok.encode(text, add_special_tokens=False)[:target]
    return ids


def gen_stream(port, ids, max_new, timeout=300):
    raw = json.dumps({"input_ids": ids, "sampling_params": {"max_new_tokens": max_new, "temperature": 0.0, "ignore_eos": True}, "stream": True}).encode()
    times, texts, meta = [], 0, None
    t0 = time.perf_counter()
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    c.request("POST", "/generate", body=raw, headers={"Content-Type": "application/json"})
    r = c.getresponse()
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
        times.append(time.perf_counter() - t0)
        if isinstance(o.get("text"), str):
            texts += len(o["text"])
        if o.get("meta_info"):
            meta = o["meta_info"]
    t_end = time.perf_counter() - t0
    c.close()
    return {"status": r.status, "t_end": t_end, "chunk_times": times, "text_chars": texts, "meta_info": meta}


def summarize(res, max_new):
    ts = res["chunk_times"]
    steps = [round((b - a) * 1000.0, 3) for a, b in zip(ts, ts[1:])]
    body = [s for s in steps[2:]]
    med = statistics.median(body) if body else None
    ttft = (ts[0] if ts else res["t_end"]) * 1000.0
    mean = statistics.mean(body) if body else None
    meta = res.get("meta_info") or {}
    n_out = int(meta.get("completion_tokens") or max_new)
    total_ms = res["t_end"] * 1000.0
    eff = (total_ms - ttft) / max(1, n_out - 1) if n_out > 1 else None
    return {"ttft_ms": round(ttft, 2), "total_ms": round(total_ms, 2), "n_chunks": len(ts),
            "n_out_tokens": n_out, "effective_decode_ms_per_token": round(eff, 3) if eff else None,
            "n_steps": len(steps), "step_ms_first": steps[:4], "step_ms_median": med, "step_ms_mean": round(mean, 3) if mean else None,
            "step_ms_p10": round(statistics.quantiles(body, n=10)[0], 3) if len(body) >= 10 else None,
            "step_ms_p90": round(statistics.quantiles(body, n=10)[8], 3) if len(body) >= 10 else None,
            "steps_ms": steps, "meta_info": meta}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--upstream-port", type=int, default=31000)
    ap.add_argument("--tokenizer", default="/model")
    ap.add_argument("--target", type=int, default=32000)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--trace-dir", default="/logs/profiler")
    ap.add_argument("--profile-id", default="")
    ap.add_argument("--admin-key", default="")
    ap.add_argument("--skip-profile", action="store_true")
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    ids_warm, ids_clean, ids_prof = build_ids(tok, args.target, "warm"), build_ids(tok, args.target, "clean"), build_ids(tok, args.target, "prof")
    ids_warm[0], ids_clean[0], ids_prof[0] = ids_warm[0], ids_clean[0], ids_prof[0]
    out = {"tag": "p5-decode-trace", "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "upstream_port": args.upstream_port,
           "target": args.target, "max_new_tokens": args.max_new_tokens, "trace_dir": args.trace_dir}
    w = gen_stream(args.upstream_port, ids_warm, 8)
    out["warmup"] = {"total_ms": round(w["t_end"] * 1000.0, 2), "n_chunks": len(w["chunk_times"]), "status": w["status"]}
    print("[warmup]", out["warmup"], flush=True)
    c1 = gen_stream(args.upstream_port, ids_clean, args.max_new_tokens)
    out["clean"] = summarize(c1, args.max_new_tokens)
    print("[clean]", {k: v for k, v in out["clean"].items() if k not in ("steps_ms", "meta_info")}, flush=True)
    if not args.skip_profile:
        os.makedirs(args.trace_dir, exist_ok=True)
        pid = args.profile_id or f"decode-{int(time.time())}"
        headers = {"Authorization": f"Bearer {args.admin_key}"} if args.admin_key else {}
        def post_hdr(path, body=None):
            raw = json.dumps(body if body is not None else {}).encode()
            h = {"Content-Type": "application/json", **headers}
            c = http.client.HTTPConnection("127.0.0.1", args.upstream_port, timeout=120)
            c.request("POST", path, body=raw, headers=h)
            r = c.getresponse(); d = r.read().decode("utf-8", "replace"); c.close(); return r.status, d
        st, msg = post_hdr("/start_profile", {"output_dir": args.trace_dir, "profile_id": pid, "activities": ["CPU", "GPU"],
                                             "with_stack": False, "record_shapes": False})
        p1 = gen_stream(args.upstream_port, ids_prof, args.max_new_tokens)
        st2, msg2 = post_hdr("/stop_profile")
        out["profile"] = {"profile_id": pid, "start": [st, msg[:120]], "stop": [st2, msg2[:200]],
                          "timing": summarize(p1, args.max_new_tokens)}
        print("[profile]", {k: v for k, v in out["profile"]["timing"].items() if k not in ("steps_ms", "meta_info")}, flush=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("wrote", args.out_json, flush=True)


if __name__ == "__main__":
    main()
