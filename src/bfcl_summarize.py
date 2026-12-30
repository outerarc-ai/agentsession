#!/usr/bin/env python3
"""Aggregate BFCL multi-turn A/B results: task success, wire/body bytes, prefill and latency."""
import argparse
import json
import os
import math
import statistics
from pathlib import Path


def med(vals):
    vals = [v for v in vals if v is not None]
    return round(statistics.median(vals), 2) if vals else None


def mean(vals):
    vals = [v for v in vals if v is not None]
    return round(sum(vals) / len(vals), 2) if vals else None


def pctl(vals, q):
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return None
    i = min(len(vals) - 1, max(0, int(math.ceil(q * len(vals))) - 1))
    return round(vals[i], 2)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)


def exact_mcnemar(b, c):
    # two-sided exact binomial test on discordant pairs (b, c)
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return round(min(1.0, 2 * tail), 4)


def load_jsonl(p):
    out = []
    if not p or not Path(p).exists():
        return out
    for line in open(p, encoding="utf-8", errors="replace"):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except Exception:
            pass
    return out


def summarize_arm(eval_path, res_path, proxy_path):
    ev = json.load(open(eval_path, encoding="utf-8")) if Path(eval_path).exists() else {"n": 0, "valid": 0, "details": []}
    res = {o["id"]: o for o in load_jsonl(res_path)}
    logs = [o for o in load_jsonl(proxy_path) if o.get("event") == "request"]
    n = ev.get("n", 0)
    k = ev.get("valid", 0)
    lo, hi = wilson(k, n)
    wire_key = "gateway_bytes"
    wire = [o.get(wire_key) for o in logs if o.get("status") == 200]
    body = [o.get("engine_body_bytes") for o in logs if o.get("status") == 200]
    req_ms = [o.get("elapsed_ms") for o in logs if o.get("status") == 200]
    fresh = [max(0, (o.get("prompt_tokens") or 0) - (o.get("cached_tokens") or 0)) for o in logs
             if o.get("status") == 200 and o.get("prompt_tokens") is not None]
    prompt = [o.get("prompt_tokens") for o in logs if o.get("status") == 200 and o.get("prompt_tokens") is not None]
    cached = [o.get("cached_tokens") for o in logs if o.get("status") == 200 and o.get("cached_tokens") is not None]
    walls = [o.get("wall_s") for o in res.values() if o.get("wall_s") is not None]
    steps = []
    for o in res.values():
        r = o.get("result")
        if isinstance(r, list):
            steps.append(sum(len(t) for t in r if isinstance(t, list)))
    modes = {}
    for o in logs:
        modes[o.get("mode")] = modes.get(o.get("mode"), 0) + 1
    return {
        "n": n, "valid": k, "accuracy": round(k / n, 4) if n else 0.0, "ci95": [lo, hi],
        "requests": len(logs), "modes": modes,
        "resync": sum(1 for o in logs if o.get("resync")),
        "errors": sum(1 for o in logs if o.get("status") != 200),
        "state_ok": sum(1 for o in logs if o.get("state") == "ok"),
        "wire_bytes": {"median": med(wire), "mean": mean(wire), "p95": pctl(wire, 0.95), "sum": sum(x for x in wire if x is not None)},
        "engine_body_bytes": {"median": med(body), "mean": mean(body), "p95": pctl(body, 0.95), "sum": sum(x for x in body if x is not None)},
        "req_ms": {"median": med(req_ms), "mean": mean(req_ms), "p95": pctl(req_ms, 0.95)},
        "wall_s": {"median": med(walls), "mean": mean(walls), "sum": round(sum(walls), 2)},
        "turns": {"median": med([o.get("n_turns") for o in res.values()])},
        "steps": {"median": med(steps), "total": sum(steps)},
        "fresh_tokens": {"median": med(fresh), "mean": mean(fresh), "sum": sum(fresh)},
        "prompt_tokens": {"median": med(prompt), "mean": mean(prompt)},
        "cached_tokens": {"median": med(cached), "mean": mean(cached)},
        "eval_details": ev.get("details", []),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True, help="e.g. logs/bfcl/20261229-bfcl")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    d = os.path.dirname(a.prefix) or "."
    run = os.path.basename(a.prefix)
    def _pick(*names):
        for n in names:
            if os.path.exists(n):
                return n
        return names[0]
    full_proxy = _pick(a.prefix + "-full-proxy.jsonl", os.path.join(d, f"proxy-{run}-full.jsonl"))
    delta_proxy = _pick(a.prefix + "-delta-proxy.jsonl", os.path.join(d, f"proxy-{run}-delta.jsonl"))
    full = summarize_arm(a.prefix + "-full.jsonl.eval.json", a.prefix + "-full.jsonl", full_proxy)
    delta = summarize_arm(a.prefix + "-delta.jsonl.eval.json", a.prefix + "-delta.jsonl", delta_proxy)
    fd = {d["id"]: d["valid"] for d in full["eval_details"]}
    dd = {d["id"]: d["valid"] for d in delta["eval_details"]}
    ids = sorted(set(fd) | set(dd))
    both = sum(1 for i in ids if fd.get(i) and dd.get(i))
    only_full = sum(1 for i in ids if fd.get(i) and not dd.get(i))
    only_delta = sum(1 for i in ids if dd.get(i) and not fd.get(i))
    neither = sum(1 for i in ids if not fd.get(i) and not dd.get(i))
    out = {
        "full": {k: v for k, v in full.items() if k != "eval_details"},
        "delta": {k: v for k, v in delta.items() if k != "eval_details"},
        "paired": {"both": both, "only_full": only_full, "only_delta": only_delta, "neither": neither,
                   "mcnemar_exact_p": exact_mcnemar(only_full, only_delta),
                   "acc_diff_delta_minus_full": round(delta["accuracy"] - full["accuracy"], 4)},
        "ratios": {
            "wire_full_over_delta_median": round((full["wire_bytes"]["median"] or 0) / (delta["wire_bytes"]["median"] or 1), 2),
            "wire_full_over_delta_mean": round((full["wire_bytes"]["mean"] or 0) / (delta["wire_bytes"]["mean"] or 1), 2),
            "body_full_over_delta_median": round((full["engine_body_bytes"]["median"] or 0) / (delta["engine_body_bytes"]["median"] or 1), 2),
            "fresh_full_over_delta_mean": round((full["fresh_tokens"]["mean"] or 0) / (delta["fresh_tokens"]["mean"] or 1), 2),
            "req_ms_full_over_delta_median": round((full["req_ms"]["median"] or 0) / (delta["req_ms"]["median"] or 1), 2),
        },
    }
    text = json.dumps(out, ensure_ascii=False, indent=1)
    if a.out:
        Path(a.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
