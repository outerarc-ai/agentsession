# AgentSession

**A Session Protocol for Low-Overhead LLM Agent Serving**

[Paper (PDF)](paper/main.pdf) · [Paper source (LaTeX)](paper/main.tex) · [OuterArc AI](https://github.com/outerarc-ai)

AgentSession makes an LLM agent session a first-class serving object on top of existing prefix-cache primitives. It defines canonical message deltas (including canonical tool-call JSON), ContextLease identity and lifecycle, engine-native suffix splicing, strict token-echo verification, and harness adapters over a canonical system definition.

This repository contains the reference gateway, the pi delta bridge, the out-of-tree **SGLang plugin** (`src/engine_ext/`) and core patches (`src/patches/`), correctness/benchmark suites, and the paper source.

## Repository layout

- `src/ags_gateway.py` — HTTP gateway: AgentSession/ContextLease lifecycle, delta stitching, native splice, streaming, passthrough, harness profiles.
- `src/ags_protocol.py` — protocol contract v1.0 (`GET /v1/agent/schema`): language-neutral schema/limits/error table, canonical message/tool-call rules.
- `src/ags_harness.py` — harness profiles (`openai_chat`, `pi`), system-definition points D1–D7, input/rendered fingerprints.
- `src/pi_delta_bridge.js` — pi harness hook: delta wire, lease chain, 409/full retry, error-meta resync.
- `src/openai_delta_proxy.py` — language-neutral OpenAI-compatible delta shim (benchmark bridge) and pass-through logging baseline.
- `src/engine_ext/` — **out-of-tree SGLang plugin** `ags-session-ext` (positive-offset streaming rewrite via `sglang.srt.plugins` hooks).
- `src/patches/` — `0001-chat-forward-session-params.patch` (one-line SGLang chat entrypoint patch) and `0002-pi-openai-completions-delta-hook.patch` (pi provider hook).
- `src/p1_lossless_gate.py`, `src/p2b_lifecycle_test.py`, `src/p5_edge_cases_test.py`, `src/p12_harness_contract_test.py`, `src/p13_gateway_encode_fusion_bench.py`, `src/p3_delta_bridge_unit.mjs` — token-level correctness gates, lifecycle/edge-case tests, and local encode-fusion microbenchmark.
- `src/p1_bench_ab.py`, `src/p9_prefix_fleet.py`, `src/bfcl_bench.py`, `src/bfcl_summarize.py` — 38k A/B, shared-prefix fleet, and BFCL v4 multi-turn workload harnesses.
- `src/p5_decode_trace.py`, `src/analyze_qwen4_trace.py` — decode torch-profiler capture and per-step kernel attribution.
- `docs/sglang-plugin.md` — SGLang plugin and patch usage, hooks, and validation notes.
- `paper/` — paper source, compiled PDF, figures, and `make_figures.py`.

## Quick checks (local, no GPU)

Requires Python 3.11+, `pip install -r requirements.txt` (`transformers`, `matplotlib`), Node.js 24 for the bridge/unit tests, and a local Qwen tokenizer directory at `scratch/tokenizer-qwen3-8b` (default path used by the local suites; fetch tokenizer files with e.g. `huggingface-cli download Qwen/Qwen3-8B --include "*.json" "tokenizer*" "vocab*" "merges*" --local-dir scratch/tokenizer-qwen3-8b`). `scratch/` is git-ignored.

```bash
python3 src/p12_harness_contract_test.py
python3 src/p2b_lifecycle_test.py --tokenizer scratch/tokenizer-qwen3-8b
python3 src/p5_edge_cases_test.py --tokenizer scratch/tokenizer-qwen3-8b
python3 src/p13_gateway_encode_fusion_bench.py scratch/tokenizer-qwen3-8b /tmp/bench.json
node src/p3_delta_bridge_unit.mjs
```

The GPU gate (`python3 src/p1_lossless_gate.py --out-json ... --upstream-host 127.0.0.1 --upstream-port 31000 --tokenizer ... --model ...`) requires a running SGLang engine with the session features below.

## SGLang plugin and patches

Tested with SGLang `v1.0.1-cu130`. The engine is started with session features and the out-of-tree plugin enabled:

```bash
# apply the one-line chat session_params forward patch to the SGLang source snapshot
git -C /path/to/sglang apply /path/to/repo/src/patches/0001-chat-forward-session-params.patch

# launch SGLang; the plugin directory contains the ags_session_ext package and its
# sglang.srt.plugins entry-point metadata (PYTHONPATH makes discovery work without a wheel)
docker run ... \
  -v /path/to/repo/src/engine_ext:/ags-src/engine_ext:ro \
  -v /path/to/sglang/python/sglang:/sgl-workspace/sglang/python/sglang:ro \
  -e PYTHONPATH=/ags-src/engine_ext \
  -e SGLANG_PLUGINS=ags-session-ext \
  <sglang-image> python3 -m sglang.launch_server \
    --model-path /model --served-model-name <name> --tp 1 --trust-remote-code \
    --enable-session-radix-cache --enable-streaming-session --enable-cache-report ...
```

The plugin registers three SGLang `HookRegistry` hooks without modifying SGLang's streaming core:

1. `Session.create_req` **AROUND** — temporarily exposes the truncated prefix and `offset=0` to the core append path, restores the original turn, and tags the new request with the rewrite cap.
2. `StreamingSession.try_match_prefix` **AROUND** — caps the match key length at the rewrite cap so the parked slot KV is truncated to the splice point.
3. `Session.finish_req` **AFTER** — drops stale fork output offsets after a rewrite turn commits.

See [`docs/sglang-plugin.md`](docs/sglang-plugin.md) for hook semantics, guards, and quality-gate results. The plugin is opt-in (default path stays on non-streaming native splicing) and relies on internal SGLang session fields (`Session.turns`, `_turn_outputs`, `_share_token_arrays`); invalid configurations fall back to the core abort behavior.

## Protocol in brief

- **I1 append-only delta** — a delta contains only assistant/user/tool messages appended to the parent lease; system/developer messages are rejected; tool/template/tokenizer/base changes require full resync.
- **I2 token equivalence** — strict mode checks that locally stitched delta tokens equal a full render; pre-tokenized requests optionally require an engine token-echo hash/length match.
- **I3 epoch isolation and commit-then-close** — native continuation uses one epoch; old engine sessions close only after the new request commits.
- **I4 lease binding** — ContextLease records canonical token length/SHA-256, parent lease, message count, template/tokenizer/tool fingerprints, and expiry; stale/expired/foreign leases return actionable 409/412.
- **I5 bounded monotone lifetime** — a rewound offset is never continued natively; TTL, protected token budgets, deterministic eviction, tombstones, and a pending-close journal bound resource lifetime.

`AgentSession` is an extension of chat completions, not a replacement: full requests can send ordinary text messages unchanged; delta requests send only appended message text/tool-call records (pre-tokenized `input_ids` is optional and used only on the gateway→engine leg). A one-line SGLang chat entrypoint patch forwards `session_params`; the positive-offset streaming rewrite is the out-of-tree plugin above.

On Qwen4, the gateway also aligns tokenizer/chat-encoder parity: `Qwen4Tokenizer` is called with `apply_chat_template(..., tokenize=True)` (avoiding a `tokenize=False` round-trip token loss), and the template-injected 13-token leading system turn is stripped from delta-only renders before stitching.

Note: this is a single-process research gateway with no built-in authentication/TLS and an experimental lifecycle journal; deploy behind a trusted loopback/auth proxy and treat measurements as lab results, not SLAs.

## Paper and citation

**AgentSession: A Session Protocol for Low-Overhead LLM Agent Serving**  
Di Hu, Yige Xue, Shan Yang, Xinwei Zheng — OuterArc AI

Paper: [`paper/main.pdf`](paper/main.pdf) (source: [`paper/main.tex`](paper/main.tex)). Build:

```bash
python3 paper/make_figures.py
(cd paper && tectonic -X compile main.tex)
```

Citation metadata is in [`CITATION.cff`](CITATION.cff):

```bibtex
@article{hu2026agentsession,
  title   = {AgentSession: A Session Protocol for Low-Overhead LLM Agent Serving},
  author  = {Hu, Di and Xue, Yige and Yang, Shan and Zheng, Xinwei},
  year    = {2026},
  url     = {https://github.com/outerarc-ai/agentsession}
}
```

## Evaluation snapshot (Qwen4-35B-A3B, one A100 80GB)

- 38k context (p1 A–E): client wire **72.2×** (121.7 KB → 1.69 KB), native engine body **34.1×** (121.8 KB → 3.56 KB), median TTFT **−35.1%** (390.0 → 253.2 ms); strict re-render checks pass (`prompt_equal`/`closed_equal`).
- BFCL v4 `multi_turn_base` first 20 fixed-order tasks (traffic workload, no task-accuracy metric): median protocol wire **35.5×** (25.4 KB → 0.71 KB; aggregate 10.4×); delta arm 252/252 state `ok`, zero errors/resyncs.
- pi 1.12.0 (3 fixtures × 3 repeats × 2 arms, 18 runs): delta-turn wire **3.1–101.6×**; wall is decode/tool- and trajectory-bound (not a claimed speedup).
- C=1–4/12k shared-prefix fleets: batch wall **1.70–2.52×** and full-turn TTFT **3.51–5.55×** lower with template warm-up + gateway prefix cache.
- Decode trace (5k/23k): per-step GPU kernel time 47.5 ms, of which **37.4 ms (78.7%)** is the 10× SM80 QSA packed-K/V attention fallback (`grid=[2,1,1]`, two blocks across 108 SMs), flat from 5k to 23k context; GEMM 7.9%, GDN 4.6%, MoE 4.5%.

## License

Licensed under the **MIT + No Capture License (MITNC-1.1)**, SPDX `LicenseRef-MITNC-1.1`; see [`LICENSE`](LICENSE). This is a source-available license (not OSI open source): MIT-style rights for everyone except labs that meet the asymmetric-research-restriction or VIP-gating criteria defined in the license.
