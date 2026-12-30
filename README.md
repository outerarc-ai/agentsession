# AgentSession

**A Session Protocol for Low-Overhead LLM Agent Serving**

[Paper (PDF)](paper/main.pdf) · [Paper source (LaTeX)](paper/main.tex) · [OuterArc AI](https://github.com/outerarc-ai)

AgentSession makes an LLM agent session a first-class serving object on top of existing prefix-cache primitives. It defines canonical message deltas (including canonical tool-call JSON), ContextLease identity and lifecycle, engine-native suffix splicing, strict token-echo verification, and harness adapters over a canonical system definition.

This repository contains the reference gateway, the pi delta bridge, the out-of-tree **SGLang plugin** (`src/engine_ext/`) and patches (`src/patches/`), correctness/benchmark suites, evaluation notes, and the paper source.

## Repository layout

- `src/ags_gateway.py` — HTTP gateway: AgentSession/ContextLease lifecycle, delta stitching, native splice, streaming, passthrough, harness profiles.
- `src/ags_protocol.py` — protocol contract v1.0 (`GET /v1/agent/schema`): language-neutral schema/limits/error table, canonical message/tool-call rules.
- `src/ags_harness.py` — harness profiles (`openai_chat`, `pi`), system-definition points D1–D7, input/rendered fingerprints.
- `src/ags_workload.py` — deterministic synthetic 38k transcript/delta workload builder used by the A/B and fleet benchmarks.
- `src/pi_delta_bridge.js` — pi harness hook: delta wire, lease chain, 409/full retry, error-meta resync.
- `src/openai_delta_proxy.py` — language-neutral OpenAI-compatible delta shim (benchmark bridge) and pass-through logging baseline.
- `src/engine_ext/` — **out-of-tree SGLang plugin** `ags-session-ext` (single module + `sglang.srt.plugins` entry point; includes `.dist-info` fallback and `pyproject.toml`).
- `src/patches/` — `0001-chat-forward-session-params.patch` (one-line SGLang chat entrypoint patch) and `0002-pi-openai-completions-delta-hook.patch` (pi provider hook).
- `src/plugin_unit_test.py` — pure-Python guard/rollback unit tests for the SGLang plugin (no GPU/SGLang needed).
- `src/p1_lossless_gate.py`, `src/p2b_lifecycle_test.py`, `src/p5_edge_cases_test.py`, `src/p12_harness_contract_test.py`, `src/p13_gateway_encode_fusion_bench.py`, `src/p3_delta_bridge_unit.mjs` — token-level correctness gates, lifecycle/edge-case tests, and encode-fusion microbenchmark.
- `src/p1_bench_ab.py`, `src/p9_prefix_fleet.py`, `src/bfcl_bench.py`, `src/bfcl_summarize.py` — 38k A/B, shared-prefix fleet, and BFCL v4 multi-turn workload harnesses.
- `src/p5_decode_trace.py`, `src/analyze_qwen4_trace.py` — decode torch-profiler capture and per-step kernel attribution.
- `docs/sglang-plugin.md` — SGLang plugin and patch usage, hooks, guards, and validation notes.
- `docs/evaluation.md` — evaluation configurations, result tables, and reproduction entry points.
- `scripts/quick_checks.sh` — one-command local regression wrapper.
- `paper/` — paper source, compiled PDF, figures, and `make_figures.py`.
- `THIRD_PARTY_NOTICES.md`, `third_party/` — upstream SGLang/pi-mono license notices for patches/context.

## Quick checks (local, no GPU)

Requires Python 3.11+, `pip install -r requirements.txt` (`transformers`, `matplotlib`), Node.js 22+ (tested with 24) for the bridge/unit tests, and a local Qwen tokenizer directory at `scratch/tokenizer-qwen3-8b` (default path used by the local suites; fetch tokenizer files with e.g. `huggingface-cli download Qwen/Qwen3-8B --include "*.json" "tokenizer*" "vocab*" "merges*" --local-dir scratch/tokenizer-qwen3-8b`). `scratch/` is git-ignored.

```bash
# all local checks (p2b/p5/p13 are skipped if the tokenizer dir is absent)
bash scripts/quick_checks.sh

# or individually
python3 src/plugin_unit_test.py
python3 src/p12_harness_contract_test.py
python3 src/p2b_lifecycle_test.py --tokenizer scratch/tokenizer-qwen3-8b
python3 src/p5_edge_cases_test.py --tokenizer scratch/tokenizer-qwen3-8b
python3 src/p13_gateway_encode_fusion_bench.py scratch/tokenizer-qwen3-8b /tmp/bench.json
node src/p3_delta_bridge_unit.mjs
```

The GPU gate (`python3 src/p1_lossless_gate.py --out-json /tmp/gate.json --upstream-host 127.0.0.1 --upstream-port 31000 --tokenizer <tok> --model <name>`) requires a running SGLang engine with the session features below.

## Run the gateway

```bash
python3 src/ags_gateway.py \
  --listen 127.0.0.1:31200 \
  --upstream http://127.0.0.1:31000 \
  --tokenizer /path/to/model \
  --model qwen4-35b-a3b \
  --max-context 40960 \
  --engine-native-session \
  --strict-verify
```

Flags of note (all opt-in): `--engine-native-session` enables suffix `session_params{id,rid,offset}` splicing (requires the one-line SGLang chat patch below); `--engine-streaming-session` uses the SGLang `StreamingSession` direct-slot path (requires the plugin); `--engine-streaming-share-history` additionally publishes streaming turns to the radix tree (off by default); `--strict-verify` checks local delta reconstruction against a full render; `--echo` requests engine token-id echo for pre-tokenized requests.

A minimal full turn through the AgentSession endpoint:

```bash
curl -sS -N http://127.0.0.1:31200/v1/agent/chat/completions \
  -H 'content-type: application/json' \
  -d '{"session_id":"demo","mode":"full","messages":[{"role":"system","content":"Be concise."},{"role":"user","content":"Say hi."}],"stream":true,"max_tokens":16}'
```

The final SSE chunk carries an `agent_session` object with `lease_id`. A delta turn sends only appended messages plus that lease (`"mode":"delta","parent_lease":"<lease_id>"`, with `messages` containing the new assistant/tool/user records). Ordinary OpenAI clients can keep calling `/v1/chat/completions` unchanged (pass-through); delta clients use the pi bridge (`src/pi_delta_bridge.js`) or the Python shim (`src/openai_delta_proxy.py`). `GET /v1/agent/schema` returns the full machine-readable contract/error table.

## SGLang plugin and patches

Tested with SGLang base image `lmsysorg/sglang:v1.0.1-cu130` plus a read-only mounted source snapshot at `upstream/main` commit `64ec631bae`. The **streaming session core** (`session_controller.py`, `streaming_session.py`, `req.py`) is untouched; the **chat entrypoint** needs a one-line `session_params` forwarding patch shared by both the default native-splice path and the plugin path:

```bash
# apply the one-line chat session_params forward patch to the SGLang source snapshot
git -C /path/to/sglang apply src/patches/0001-chat-forward-session-params.patch
# (if the snapshot already includes commit 4ada5af3c1 "Forward chat session_params
#  into GenerateReqInput", this hunk is already present and can be skipped)

# launch SGLang with the plugin discoverable
docker run ... \
  -v /path/to/repo/src/engine_ext:/ags-src/engine_ext:ro \
  -v /path/to/sglang/python/sglang:/sgl-workspace/sglang/python/sglang:ro \
  -e PYTHONPATH=/ags-src/engine_ext \
  -e SGLANG_PLUGINS=ags-session-ext \
  <sglang-image> python3 -m sglang.launch_server \
    --model-path /model --served-model-name <name> --tp 1 --trust-remote-code \
    --enable-session-radix-cache --enable-streaming-session --enable-cache-report ...
```

The plugin is a single Python module (`ags_session_ext.py`); `PYTHONPATH` discovery uses the bundled `.dist-info` metadata, or you can install it with `pip install -e src/engine_ext` (a `pyproject.toml` entry point is included). It registers three SGLang `HookRegistry` hooks:

1. `Session.create_req` **AROUND** — temporarily exposes the truncated prefix and `offset=0` to the core append path, restores the original turn in `finally`, and tags the new request with the rewrite cap.
2. `StreamingSession.try_match_prefix` **AROUND** — caps the match key with `RadixKey.limit` so the parked slot KV is truncated to the splice point.
3. `Session.finish_req` **AFTER** — drops stale fork output offsets after a rewrite turn commits.

Invalid unsupported configurations (eviction, document reuse, replace/drop flags, multimodal inputs, in-flight/multi-turn/fork states, padded turns, invalid rid/offset) fall back to the core abort behavior. `share_history` + positive-offset rewrite is supported and passes the full strict gate (284/284, 3 runs). At startup `register()` runs `snapshot_report()` and fails fast with the missing symbols if the SGLang session snapshot is incompatible (tested commits `64ec631bae`, `4ada5af3c1`). See [`docs/sglang-plugin.md`](docs/sglang-plugin.md) for hook semantics, guard table, patch 0002 usage, and quality-gate results. The plugin is opt-in; the default lossless path stays on non-streaming native splicing and relies on internal SGLang session fields.

## Protocol in brief

- **I1 append-only delta** — a delta contains only assistant/user/tool messages appended to the parent lease; system/developer messages are rejected; tool/template/tokenizer/base changes require full resync.
- **I2 token equivalence** — strict mode checks that locally stitched delta tokens equal a full render; pre-tokenized requests optionally require an engine token-echo hash/length match.
- **I3 epoch isolation and commit-then-close** — native continuation uses one epoch; old engine sessions close only after the new request commits.
- **I4 lease binding** — ContextLease records canonical token length/SHA-256, parent lease, message count, template/tokenizer/tool fingerprints, and expiry; stale/expired/foreign leases return actionable 409/412.
- **I5 bounded monotone lifetime** — a rewound offset is never continued natively; TTL, protected token budgets, deterministic eviction, tombstones, and a pending-close journal bound resource lifetime.

`AgentSession` is an extension of chat completions, not a replacement: full requests can send ordinary text messages unchanged; delta requests send only appended message text/tool-call records (pre-tokenized `input_ids` is optional and used only on the gateway→engine leg).

On Qwen4, the gateway also aligns tokenizer/chat-encoder parity: `Qwen4Tokenizer` is called with `apply_chat_template(..., tokenize=True)` (avoiding a `tokenize=False` round-trip token loss), and the template-injected 13-token leading system turn is stripped from delta-only renders before stitching.

Security note: this is a single-process research gateway with no built-in authentication/TLS and an experimental lifecycle journal; deploy behind a trusted loopback/auth proxy and treat measurements as lab results, not SLAs. See [`SECURITY.md`](SECURITY.md).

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

See [`docs/evaluation.md`](docs/evaluation.md) for configurations and tables. Summary:

- 38k context (p1 A–E): client wire **72.2×** (121.7 KB → 1.69 KB), native engine body **34.1×** (121.8 KB → 3.56 KB), median TTFT **−35.1%** (390.0 → 253.2 ms); strict local re-render checks pass on Qwen4 (echo disabled).
- BFCL v4 `multi_turn_base` first 20 fixed-order tasks (traffic workload, no task-accuracy metric): median protocol wire **35.5×** (25.4 KB → 0.71 KB; aggregate 10.4×); delta arm 252/252 state `ok`, zero errors/resyncs. The full arm bypasses the gateway, so delta overhead is conservative.
- pi 1.12.0 (3 fixtures × 3 repeats × 2 arms, 18 runs, 40 delta-arm requests = 9 first full + 31 delta turns): delta-turn wire **3.1–101.6×**; wall is decode/tool- and trajectory-bound (not a claimed speedup).
- C=1–4/12k shared-prefix fleets: batch wall **1.70–2.52×** and full-turn TTFT **3.51–5.55×** lower with template warm-up + gateway prefix cache (template-prime time excluded). A C=4 single-factor ablation (`--no-token-prefix-cache`, 3 repeats) attributes **2.42× batch / 5.78× TTFT** to template warm-up and only **1.06× / 4.6%** to the gateway tokenization cache (3.981 → 1.642 → 1.545 s).
- Decode trace (5k/23k): per-step GPU kernel time 47.5 ms, of which **37.4 ms (78.7% of summed kernel time, ~80% of the 46.7 ms step)** is the 10× SM80 QSA packed-K/V attention fallback (`grid=[2,1,1]`, two blocks across 108 SMs), flat from 5k to 23k context; GEMM 7.9%, GDN 4.6%, MoE 4.5%.
- Correctness: default/native lossless gates **284/284** on a local Qwen-family tokenizer fixture; opt-in streaming **282/284** (deterministic 4/4 runs; the two failing completion checks come from an exact **0.0-nat top-1/top-2 tie**, tokens 537/387 both logprob −0.6956 at token index 25; strict reconstruction and token echo pass); streaming + `share_history` passes **284/284** (3/3 runs) and publishes post-rewrite history for later sessions (+258 cached tokens in a 2-repeat gateway probe). Qwen4 strict local re-render passes on four delta turns (C/E, 38,880 → 39,348/39,334 tokens; echo disabled).

## License and third-party notices

Licensed under the **MIT + No Capture License (MITNC-1.1)**, SPDX `LicenseRef-MITNC-1.1`; see [`LICENSE`](LICENSE). This is a source-available license (not OSI open source): MIT-style rights for everyone except labs that meet the asymmetric-research-restriction or VIP-gating criteria defined in the license.

Third-party materials referenced or patched by this repository remain under their upstream licenses — see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and `third_party/` (SGLang Apache-2.0, pi-mono MIT).
