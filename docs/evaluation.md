# Evaluation notes

This document records the configurations and headline results behind the paper's
tables/figures. Full per-run artifacts (torch-profiler traces, raw JSON/JSONL,
profile `run.json`/`env.txt`) are retained in the private research archive and are
not committed here; the numbers below match `paper/main.tex` and the repository
README.

## Environment

- Model: `Qwen/Qwen4-35B-A3B` BF16 (35B total / 3B active; hybrid Gated DeltaNet +
  QSA sparse attention; 20B n-gram PLE table, 2B MTP head; 33 shards, 113.6 GB).
- Hardware: one NVIDIA A100 80GB PCIe (SM80), TP=1, loopback.
- Runtime: official `lmsysorg/sglang:v1.0.1-cu130` image with read-only SGLang
  source mounted at upstream `64ec631bae` + `src/patches/0001` + out-of-tree plugin
  `ags-session-ext` (`PYTHONPATH=/ags-src/engine_ext`, `SGLANG_PLUGINS=ags-session-ext`).
- Flags: `--mem-fraction-static 0.90 --context-length 40960 --enable-session-radix-cache
  --enable-streaming-session --enable-cache-report --tool-call-parser qwen4
  --default-chat-template-kwargs '{"enable_thinking": false}'
  --disable-prefill-cuda-graph --chunked-prefill-size 4096`.
- Host PLE offload: 38 GiB n-gram table in pinned host memory; 66.7 GB GPU weights;
  111,040 KV tokens; 31 mamba state slots → `max_running_requests=6`.

## 38k wire/native splice (p1_bench_ab, Qwen4, 2 rounds × 2 turns, medians)

| Arm | TTFT (ms) | Total (ms) | Client body (B) | Engine body (B) | Fresh tok |
| --- | ---: | ---: | ---: | ---: | ---: |
| A direct full messages | 390.0 | 391.1 | 121,716 | — | 489.5 |
| B gateway full messages | 442.9 | 445.8 | 120,375 | 121,754 | 483.0 |
| C gateway delta input_ids minimal | 253.2 | 325.0 | 1,686.5 | 3,565 | 496.0 |
| D gateway delta input_ids full | 324.6 | 324.6 | 1,686.5 | 123,744 | 489.5 |
| E gateway delta engine messages | 383.1 | 383.1 | 1,681 | 121,766 | 483.0 |

Ratios: client wire 72.2×, native engine body 34.1×, TTFT −35.1%, total −16.9%;
cold state-0 (38,410 tokens) TTFT 2,812 ms. Strict verify (`--strict-verify`, 1 round
× 2 turns, C/E arms): `prompt_equal=True`, `closed_equal=True`; lengths 38,880 →
39,348 (C) / 39,334 (E); 45–48 ms/turn; echo disabled.

## BFCL v4 `multi_turn_base` first 20 tasks (fixed id order, temperature 0.001)

Full arm = B2 direct engine through logging proxy; delta arm = B3 through gateway.
Used as a realistic multi-turn tool-call workload; no task-accuracy metric is reported.

| Arm | Req | Wire median | Wire mean | Wire p95 | Body median | Fresh median | Req ms median | Wall s median | ok/err/resync |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full B2 | 257 | 25,379 B | 24,805 B | 34,009 B | 25,379 B | 100 | 2925.9 | 38.17 | 256/1/0 |
| AgentSession B3 | 252 (20 full + 232 delta) | 714 B | 2,426 B | 22,043 B | 22,779 B | 96.5 | 2646.9 | 39.09 | 252/0/0 |

Wire median 35.5×; aggregate 6.35 → 0.61 MB (10.4×); mean ratio 10.2×.
Trajectories diverge at temperature 0.001; wall is a workload observation, not a
claimed speedup.

## pi 1.12.0 (3 fixtures × 3 repeats × 2 arms)

18 runs complete (rc=0 / unittest rc=0); 40 delta-arm requests (9 initial full +
31 delta turns) all HTTP 200 with valid leases; 0 gateway errors.

| Fixture | Delta-turn wire | Cumulative wire | Vanilla wall median | Delta wall median |
| --- | ---: | ---: | ---: | ---: |
| 1.4k | 3.1–12.1× | 3.1× | 14,340 ms | 11,478 ms |
| 14k | 28.8–78.7× | 4.8× | 14,596 ms | 14,552 ms |
| 23k | 38.8–101.6× | 4.8× | 40,101 ms | 17,146 ms |

Wall is not a controlled comparison (decode/tool-bound, trajectory-dependent; one
33 s first-run outlier and two 23k vanilla runs with 6 turns/7 tool calls); only
wire reduction is claimed.

## C=1–4 / 12k shared-prefix fleets (`--template-api`, 2 repeats per C)

Cold = no prefix seed (B1), warm = template warm-up + gateway system-prefix token
cache; all requests state `ok` (4/8/12/16 full and 8/16/24/32 deltas across cold+warm).

| C | Cold batch wall | Cold full TTFT | Warm batch wall | Warm full TTFT | Wall × | TTFT × |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.719 s | 961.4 ms | 1.014 s | 274.2 ms | 1.70× | 3.51× |
| 2 | 3.017 s | 1857.5 ms | 1.534 s | 513.7 ms | 1.97× | 3.62× |
| 3 | 3.955 s | 2896.8 ms | 1.568 s | 522.0 ms | 2.52× | 5.55× |
| 4 | 4.054 s | 2410.6 ms | 1.627 s | 544.8 ms | 2.49× | 4.42× |

C=4 single-factor ablation (`--no-token-prefix-cache`, 3 repeats per arm, Qwen4):
cold no-cache 3.981 s batch / 2,902.8 ms full TTFT → template warm no-cache
1.642 s / 502.6 ms (template warm-up alone 2.42× batch, 5.78× TTFT) → warm plus
gateway token cache 1.545 s / 479.5 ms (token cache alone 1.06× batch, 4.6% TTFT);
cold with cache 3.839 s / 2,826.1 ms. Fleet gains are therefore template-prewarm
dominated with the gateway tokenization cache secondary.

Other caveats: cold rounds reuse 448 leading cached tokens; each C=4 cold round
has one session reuse 12,416 tokens after a peer prefills; template-prime time
excluded; C≤4 ≤ `max_running_requests=6`.

## Decode kernel attribution (torch-profiler, warmed 32-token generation)

Clean decode step medians: 5k 46.50 ms/token, 23k 46.41 ms/token (31 decode steps
each; 99.5% GPU busy; 1,521 kernels/step). Per-step kernel time sums to 47.5 ms
across streams (mean 47.548 ms at 5k, 47.570 ms at 23k; step interval 46.7 ms):

| Family | ms/step | share | calls/step |
| --- | ---: | ---: | ---: |
| QSA SM80 attention fallback (`FlashAttentionForwardSm80`) | 37.4 | 78.7% | 10 |
| GEMM | 3.8 | 7.9% | 297 |
| GDN linear attention / hybrid mix | 2.2 | 4.6% | 221 |
| MoE | 2.1 | 4.5% | 160 |
| Vector / elementwise / norm / sampling | 1.6 | 3.4% | 712 |
| Other | 0.4 | 0.8% | 122 |

All 310 `FlashAttentionForwardSm80` calls use grid [2,1,1], block [128,1,1],
128 KiB shared memory (2 of 108 SMs); median 3.76 ms/call; identical at 5k/23k,
consistent with fixed `indexer_budget=2048`. Model config: 40 layers (30
linear-attention GDN + 10 full-attention QSA, interval 4), 16 Q / 2 KV heads,
head_dim 256, 256 experts top-8, PLE n-gram 3.

## Correctness gates

- Strict lossless gate: 14 scenarios / 284 checks; default and native 284/284;
  opt-in streaming 282/284 (deterministic 4/4 runs). The two failing completion
  checks (`10_mutation_resync.delta_after_resync.output_ids`, `.semantics`) are
  an exact BF16 tie: at the first divergence (token index 25) the direct-path
  top-1/top-2 logprobs are both -0.6956 for tokens 537 and 387 (margin 0.0 nat);
  strict reconstruction and token echo pass. Streaming + `share_history` passes
  284/284 (3/3 runs) and a gateway probe shows a fresh session caching
  6,419/6,442 tokens vs 6,161/6,442 without `share_history` (+258 post-rewrite
  tokens). Gates use a local Qwen-family tokenizer fixture (not Qwen4).
- Qwen4 strict local re-render at 38k: four delta turns (C/E, input_ids/minimal
  and messages/full) pass `prompt_equal`/`closed_equal` (echo disabled).
- Unit suites: 15/15 edge cases, 11/11 lifecycle, harness-contract, bridge tests
  (409 retry, tool-change fallback, error-meta lease reset), 23 plugin guard checks.
- BFCL and pi run the non-strict default path.

## Known boundaries (after 2026-12-30 polish)

- Opt-in streaming 282/284 is explained by an exact 0.0-nat top-1/top-2 tie
  (not a protocol error); streaming stays opt-in.
- `share_history` + streaming rewrite is validated by the combined strict gate
  (284/284 ×3) and a reuse probe (2 repeats); it stays opt-in and is not scaled
  beyond that probe.
- Plugin snapshot compatibility fails fast at `register()` via `snapshot_report()`;
  internal SGLang session fields still require a pinned snapshot (tested
  `64ec631bae`, `4ada5af3c1`) and gate re-runs on upgrades.
- Fleet C=4 single-factor ablation shows template prewarm dominates; gateway
  tokenization cache is secondary (~6% batch, ~4.6% TTFT).
- Remaining variance bounds: BFCL first-20 single run (wire/state claims only),
  pi 3 repeats (wall trajectory/decode dominated, not claimed), gate fixture is
  not Qwen4 (Qwen4 evidence is 38k strict re-render with echo disabled), decode
  attribution is one capture per 5k/23k context.

## Reproduction entry points

- `src/p12_harness_contract_test.py`, `src/p2b_lifecycle_test.py`,
  `src/p5_edge_cases_test.py`, `src/p3_delta_bridge_unit.mjs`,
  `src/p13_gateway_encode_fusion_bench.py`, `src/plugin_unit_test.py`: local CPU.
- `src/p1_lossless_gate.py`: against a running engine (requires tokenizer).
- `src/p1_bench_ab.py`: 38k A–E arms (spawns gateway; `--arms`, `--strict-verify`).
- `src/p9_prefix_fleet.py`: C-way shared-prefix fleets (`--template-api`;
  `--no-token-prefix-cache` for the single-factor ablation).
- `src/p11_share_history_gateway_probe.py`: gateway probe for `share_history`
  post-rewrite cross-session reuse.
- `src/bfcl_bench.py` + `src/bfcl_summarize.py`: BFCL v4 multi-turn runner/aggregator.
- `src/p5_decode_trace.py` + `src/analyze_qwen4_trace.py`: decode trace capture and
  attribution (profiling requires engine `--admin-api-key`).
