#!/usr/bin/env python3
"""Attribute Qwen4-35B-A3B decode-step GPU kernel time from a torch-profiler Chrome trace.

Uses gpu_user_annotation `step[DECODE bs=1]` (tid=152) timestamps as step
boundaries (one annotation per decode step), sums kernel events per step, and
groups kernels into coarse families. Also reports prefill kernel totals and the
geometry of the FlashAttentionForwardSm80 SM80 decode kernel (grid/block/smem).
Stdlib only.
"""
import argparse
import collections
import gzip
import json
import os
import statistics


def load_trace(path):
    if path.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def kernel_family(name):
    n = name.lower()
    if "flashattention" in n or "flash_attn" in n or ("cutlass" in n and "attention" in n):
        return "attention"
    if "fused_moe" in n or "moe" in n:
        return "moe"
    if "gemm" in n or "nvjet" in n or "cublas" in n:
        return "gemm"
    if any(k in n for k in ("gated_delta", "conv1d", "causal_conv", "hc_mix", "hc_combine")):
        return "gdn_hybrid"
    if any(k in n for k in ("norm", "rope", "rotary", "silu", "gelu", "act_and_mul", "elementwise", "vectorized",
                            "copy", "cat", "fill", "mask", "cast", "topk", "softmax", "sampling", "sort", "index",
                            "store_kvcache")):
        return "vector"
    if "memset" in n or "memcpy" in n:
        return "mem"
    return "other"


def short_name(name):
    return (name or "").split("<")[0].split("(")[0].strip()[:160]


def analyze(path):
    data = load_trace(path)
    events = data if isinstance(data, list) else data.get("traceEvents", [])
    kernels = [e for e in events if e.get("cat") == "kernel" and e.get("dur", 0) > 0]
    kernels.sort(key=lambda e: e["ts"])
    t0 = kernels[0]["ts"]
    decode_marks = sorted(
        [e for e in events
         if e.get("cat") == "gpu_user_annotation"
         and e.get("name") == "step[DECODE bs=1]" and e.get("tid") == 152],
        key=lambda e: e["ts"])
    starts = [e["ts"] for e in decode_marks]
    span_end = max(k["ts"] + k["dur"] for k in kernels)

    prefill_kernels = [k for k in kernels if k["ts"] < starts[0]]
    prefill_names = collections.defaultdict(float)
    for k in prefill_kernels:
        prefill_names[short_name(k.get("name"))] += k["dur"]

    step_rows = []
    fam_us = collections.defaultdict(float)
    name_us = collections.defaultdict(float)
    name_cnt = collections.Counter()
    fam_cnt = collections.Counter()
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else span_end
        win = [k for k in kernels if start <= k["ts"] < end]
        if len(win) < 100:
            continue
        ksum = sum(k["dur"] for k in win)
        sfam = collections.defaultdict(float)
        for k in win:
            f = kernel_family(k.get("name") or "")
            sfam[f] += k["dur"]
            fam_us[f] += k["dur"]
            fam_cnt[f] += 1
            base = short_name(k.get("name"))
            name_us[base] += k["dur"]
            name_cnt[base] += 1
        step_rows.append({
            "index": i,
            "start_ms": round((start - t0) / 1000.0, 3),
            "window_ms": round((end - start) / 1000.0, 3),
            "kernel_ms": round(ksum / 1000.0, 3),
            "kernels": len(win),
            "families_ms": {k: round(v / 1000.0, 3) for k, v in sorted(sfam.items(), key=lambda x: -x[1])},
        })
    n_steps = len(step_rows)
    total_us = sum(fam_us.values())
    decode_span_ms = (span_end - starts[0]) / 1000.0
    windows = [r["window_ms"] for r in step_rows[:-1]]
    kernel_ms = [r["kernel_ms"] for r in step_rows]
    # Union of kernel intervals inside the decode span (handles multi-stream overlap).
    ivs = []
    for k in kernels:
        if k["ts"] + k["dur"] <= starts[0] or k["ts"] >= span_end:
            continue
        ivs.append((max(k["ts"], starts[0]), min(k["ts"] + k["dur"], span_end)))
    ivs.sort()
    busy_us, cur_s, cur_e = 0.0, None, None
    for s, e in ivs:
        if cur_s is None:
            cur_s, cur_e = s, e
        elif s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            busy_us += cur_e - cur_s
            cur_s, cur_e = s, e
    if cur_s is not None:
        busy_us += cur_e - cur_s

    attn = [k for k in kernels if "FlashAttentionForwardSm80" in (k.get("name") or "")]
    attn_durs = [k["dur"] / 1000.0 for k in attn]
    attn_grids = collections.Counter(tuple(k.get("args", {}).get("grid", [])) for k in attn)
    attn_blocks = collections.Counter(tuple(k.get("args", {}).get("block", [])) for k in attn)
    attn_smem = collections.Counter(k.get("args", {}).get("shared memory") for k in attn)

    return {
        "trace": path,
        "bytes": os.path.getsize(path),
        "n_events": len(events),
        "n_kernels_total": len(kernels),
        "decode_steps": n_steps,
        "decode_step_interval_ms": {
            "mean": round(statistics.mean(windows), 3) if windows else None,
            "median": round(statistics.median(windows), 3) if windows else None,
            "min": round(min(windows), 3) if windows else None,
            "max": round(max(windows), 3) if windows else None,
        },
        "decode_kernel_ms_per_step": {
            "mean": round(statistics.mean(kernel_ms), 3),
            "median": round(statistics.median(kernel_ms), 3),
        },
        "decode_kernels_per_step": round(statistics.mean(r["kernels"] for r in step_rows), 1),
        "decode_span_ms": round(decode_span_ms, 1),
        "decode_gpu_busy_pct": round(100.0 * busy_us / 1000.0 / decode_span_ms, 1),
        "decode_families_ms_per_step": {k: round(v / 1000.0 / n_steps, 3) for k, v in sorted(fam_us.items(), key=lambda x: -x[1])},
        "decode_family_pct": {k: round(100.0 * v / total_us, 1) for k, v in sorted(fam_us.items(), key=lambda x: -x[1])},
        "decode_family_calls_per_step": {k: round(v / n_steps, 1) for k, v in sorted(fam_cnt.items(), key=lambda x: -x[1])},
        "decode_top_kernels": [
            {"kernel": n, "ms_per_step": round(u / 1000.0 / n_steps, 3),
             "calls_per_step": round(name_cnt[n] / n_steps, 1), "us_per_call": round(u / max(1, name_cnt[n]), 1)}
            for n, u in sorted(name_us.items(), key=lambda x: -x[1])[:15]],
        "flash_attn_sm80_kernel": {
            "calls": len(attn), "calls_per_step": round(len(attn) / n_steps, 1) if n_steps else None,
            "us_per_call_median": round(statistics.median(attn_durs) * 1000.0, 1) if attn_durs else None,
            "ms_per_step": round(sum(attn_durs) / n_steps, 3) if n_steps else None,
            "grid_top": [[list(g), c] for g, c in attn_grids.most_common(4)],
            "block_top": [[list(b), c] for b, c in attn_blocks.most_common(4)],
            "shared_memory_bytes_top": [[s, c] for s, c in attn_smem.most_common(4)],
        },
        "prefill": {
            "kernels": len(prefill_kernels),
            "kernel_ms": round(sum(k["dur"] for k in prefill_kernels) / 1000.0, 1),
            "span_ms": round((starts[0] - t0) / 1000.0, 1),
            "top_kernels": [{"kernel": n, "ms": round(v / 1000.0, 2)}
                            for n, v in sorted(prefill_names.items(), key=lambda x: -x[1])[:8]],
        },
        "steps": step_rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()
    res = analyze(args.trace)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    slim = {k: v for k, v in res.items() if k != "steps"}
    print(json.dumps(slim, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
