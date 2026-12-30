#!/usr/bin/env python3
"""Local CPU microbenchmark: fused (prompt, closed) encoding via verified gen-suffix stripping."""
import json, os, statistics, sys, time
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ags_gateway as gw
from transformers import AutoTokenizer


def old_pair(messages, tools, tc, tk):
    return (gw.encode_messages(messages, tools, tc, True, tk),
            gw.encode_messages(messages, tools, tc, False, tk))


def bench(fn, reps):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return ts


def main():
    tok_dir = sys.argv[1] if len(sys.argv) > 1 else "scratch/tokenizer-qwen3-8b"
    out = sys.argv[2] if len(sys.argv) > 2 else "results/20261229-p13-gateway-encode-fusion/bench.json"
    tok = AutoTokenizer.from_pretrained(tok_dir, trust_remote_code=True)
    gw.STATE["tokenizer"] = tok
    gw.STATE["template_kwargs"] = {"enable_thinking": False}
    gw.ARGS = SimpleNamespace(strict_verify=False)
    tk = gw.STATE["template_kwargs"]
    probe = [{"role": "user", "content": "x"}]
    p = gw.encode_messages(probe, None, "auto", True, tk)
    c = gw.encode_messages(probe, None, "auto", False, tk)
    gw.STATE["gen_suffix_ids"] = p[len(c):] if len(p) > len(c) and p[:len(c)] == c else None
    assert gw.STATE["gen_suffix_ids"] is not None, "gen suffix derivation failed"

    tools = [{"type": "function", "function": {
        "name": "read_file", "description": "read a repository file",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
    filler = ("The quick brown fox jumps over the lazy dog while the gateway stitches canonical tokens. " * 80)
    delta = [
        {"role": "assistant", "content": "I will inspect the repository and run the test."},
        {"role": "user", "content": filler},
    ]
    sys_msg = {"role": "system", "content": "You are a coding agent operating in a pinned repository workspace. " + filler * 4}
    turns = [sys_msg]
    for i in range(8):
        turns.append({"role": "assistant", "content": f"Step {i}: " + filler[:600]})
        turns.append({"role": "user", "content": f"Result {i}: " + filler[:600]})

    d_old = old_pair(delta, None, "auto", tk)
    d_new = gw.encode_messages_pair(delta, None, "auto", tk)
    f_old = old_pair(turns, tools, "auto", tk)
    f_new = gw.encode_messages_pair(turns, tools, "auto", tk)
    assert d_old == d_new and f_old == f_new, "fused pair differs from reference render"
    saved_suffix = gw.STATE["gen_suffix_ids"]
    gw.STATE["gen_suffix_ids"] = None
    assert old_pair(delta, None, "auto", tk) == gw.encode_messages_pair(delta, None, "auto", tk)
    assert old_pair(turns, tools, "auto", tk) == gw.encode_messages_pair(turns, tools, "auto", tk)
    gw.STATE["gen_suffix_ids"] = saved_suffix

    delta_reps, full_reps = 40, 12
    d_ms = bench(lambda: gw.encode_messages_pair(delta, None, "auto", tk), delta_reps)
    d_ref = bench(lambda: old_pair(delta, None, "auto", tk), delta_reps)
    f_ms = bench(lambda: gw.encode_messages_pair(turns, tools, "auto", tk), full_reps)
    f_ref = bench(lambda: old_pair(turns, tools, "auto", tk), full_reps)
    res = {
        "device": "local Apple Silicon CPU", "tokenizer": tok_dir,
        "gen_suffix_ids": gw.STATE["gen_suffix_ids"],
        "delta_tokens": len(d_new[0]), "full_tokens": len(f_new[0]),
        "delta": {"old_median_ms": round(statistics.median(d_ref), 3), "fused_median_ms": round(statistics.median(d_ms), 3),
                  "speedup": round(statistics.median(d_ref) / statistics.median(d_ms), 3), "reps": delta_reps},
        "full_strict_verify": {"old_median_ms": round(statistics.median(f_ref), 3), "fused_median_ms": round(statistics.median(f_ms), 3),
                               "speedup": round(statistics.median(f_ref) / statistics.median(f_ms), 3), "reps": full_reps},
        "token_equality": True,
    }
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=2, sort_keys=True)
    print(json.dumps(res, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
