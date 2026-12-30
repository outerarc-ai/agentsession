# SGLang plugin (`ags-session-ext`) and patches

AgentSession's default lossless path uses **non-streaming native splicing** via `session_params{id,rid,offset}`. The optional positive-offset streaming rewrite is implemented as an **out-of-tree SGLang plugin** so SGLang's **streaming session core** stays unchanged. The chat entrypoint still needs a **one-line `session_params` forwarding patch** shared by the default native path and the plugin path.

## Files

- `src/engine_ext/ags_session_ext.py` — plugin implementation (`register()`).
- `src/engine_ext/ags_session_ext-0.1.0.dist-info/entry_points.txt` — entry point under `[sglang.srt.plugins]`: `ags-session-ext = ags_session_ext:register`.
- `src/engine_ext/ags_session_ext-0.1.0.dist-info/METADATA` — distribution metadata `ags-session-ext 0.1.0`.
- `src/engine_ext/pyproject.toml` — optional editable install (`pip install -e src/engine_ext`) with the same entry point. The `.dist-info` directory is the no-install fallback used by the tested `PYTHONPATH` mount.
- `src/patches/0001-chat-forward-session-params.patch` — one-line SGLang chat entrypoint patch forwarding `session_params` to the engine request. Applies to SGLang `upstream/main` snapshot `64ec631bae` (line offset expected); if the snapshot already includes commit `4ada5af3c1` ("Forward chat session_params into GenerateReqInput"), this hunk is already present and can be skipped.
- `src/patches/0002-pi-openai-completions-delta-hook.patch` — 2-line hook in the pi 1.12.0 OpenAI-completions provider (`python/pi-ai-openai-completions.js` in the packaged runtime; path may differ in another pi distribution) that imports `applyDeltaPayload`/`makeDeltaFetch` from `pi-delta-bridge.js` and wraps the provider `fetch` when `PI_DELTA_GATEWAY` is set. Apply with `patch -p1` from the pi runtime root or `git apply` against a matching tree; release/tag baseline: pi 1.12.0 (not a git snapshot).

The plugin relies on SGLang's public plugin discovery and `HookRegistry` (`sglang.srt.plugins`). Keeping the `.dist-info` directory next to `ags_session_ext.py` on `PYTHONPATH` is enough for discovery; no wheel install is required.

## Enabling it

1. Apply the one-line chat patch to the SGLang source snapshot:

   ```bash
   git -C /path/to/sglang apply src/patches/0001-chat-forward-session-params.patch
   ```

2. Mount the plugin directory and set `PYTHONPATH` and `SGLANG_PLUGINS` when launching the server (if your image already relies on `PYTHONPATH`, append this directory rather than replacing it):

   ```bash
   -v /path/to/repo/src/engine_ext:/ags-src/engine_ext:ro \
   -e PYTHONPATH=/ags-src/engine_ext \
   -e SGLANG_PLUGINS=ags-session-ext
   ```

3. Start the engine with streaming session support (tested with base image `lmsysorg/sglang:v1.0.1-cu130` + mounted source at `64ec631bae`):

   ```bash
   python3 -m sglang.launch_server --model-path /model --served-model-name <name> --tp 1 \
     --enable-session-radix-cache --enable-streaming-session --enable-cache-report ...
   ```

4. Enable the gateway streaming path (`--engine-streaming-session`) only for sessions where intra-session direct-slot reuse is desired. The default path remains non-streaming native splicing.

## Hooks

| Hook | Type | Behavior |
| --- | --- | --- |
| `sglang.srt.session.session_controller.Session.create_req` | AROUND | For a valid streaming request with `session_params.offset > 0`, temporarily truncates the previous turn's token arrays to the offset, sets `offset=0` to reuse the core append path, restores the previous turn in `finally`, and tags the new request with `_ags_rewrite_cap`. Unsupported configurations fall through to the core abort logic (list below). |
| `sglang.srt.session.streaming_session.StreamingSession.try_match_prefix` | AROUND | When the request carries a rewrite cap, caps the matching key with `RadixKey.limit` (O(1), no token copy) so the parked slot KV resumes/truncates at the splice point. Refuses the match (returns `None`) for document-reuse or bigram keys rather than using an uncapped key. |
| `sglang.srt.session.session_controller.Session.finish_req` | AFTER | After a rewrite turn commits, clears stale fork output offsets and keeps only the new turn's entry. |

## Guards and known limitations

`Session.create_req` falls back to core handling (which aborts positive offsets on streaming sessions) when any of the following holds: attention-eviction session, **Unlimited-OCR document reuse (`_tree_cache.uocr_doc_reuse`)**, `replace` or `drop_previous_output`, prompt readouts, multimodal `mm_inputs`, in-flight request, not exactly one finished turn, non-`None` rid not in `turns`, unset/overrun `committed_origin_len`, previous turn has multimodal inputs, mismatched padded/unpadded token arrays, or `offset > len(prev_ids)`.

Additional limits:

- Only `offset <= committed_origin_len` (the committed prompt prefix) is supported; rewriting inside a previous turn's generated output is not implemented.
- `rid=None` is accepted when the streaming session has a single finished turn (matches core latest-turn behavior); a non-`None` rid must name that turn.
- `share_history` + positive-offset rewrite is supported (guard removed): the temporarily truncated turn is published through the core path and later sessions reuse the post-rewrite history. Combined strict gate: **284/284** in 3 runs; gateway probe adds +258 cached tokens for a fresh session (6,419/6,442 vs 6,161/6,442). It remains opt-in with streaming.
- The plugin depends on internal SGLang fields (`Session.turns`, `_turn_outputs`, `_share_token_arrays`, `_visible_output_ids`, `committed_*_len`, `_inflight`, `eviction_state`, `uocr_doc_reuse`, `MatchPrefixParams` dataclass, `RadixKey.limit`). `register()` calls `snapshot_report()` before registering hooks and fails fast with a `RuntimeError` naming missing `Session.*`/`StreamingSession.*` symbols (tested commits `64ec631bae`, `4ada5af3c1`); hook registration also uses `required=True`. Pin the tested SGLang snapshot or adapt hooks intentionally.
- Pure-Python guard/rollback tests live in `src/plugin_unit_test.py` (no GPU/SGLang needed, **23 checks**). They cover happy-path truncation/restore, exception rollback, guard fallbacks, `share_history` acceptance, key capping, and snapshot-report behavior.

## Validation and caveats

- Plugin smoke test: streaming positive-offset splice verified (`prompt_ok=true`); with the plugin loaded, the default non-streaming path passed the lossless gate **284/284** (the rewrite hook is not triggered).
- Opt-in streaming rewrite gate: **282/284**, deterministic across 4 runs. The two failing checks (`10_mutation_resync.delta_after_resync.output_ids` and `.semantics`) come from an exact BF16 tie: at the first divergence (token index 25) the direct-path top-1/top-2 logprobs are both `-0.6956` for tokens 537 and 387 (margin **0.0 nat**). Strict reconstruction and token echo pass; the two paths pick opposite members of a tie. This is a numerical boundary, not a protocol failure.
- Streaming + `share_history` gate: **284/284** in 3 runs; `src/p11_share_history_gateway_probe.py` confirms the post-rewrite delta history is published and reused by a fresh session (B cached 6,419/6,442 vs 6,161/6,442 without; full-turn wall 241–246 vs 261–262 ms over 2 repeats).
- The plugin is opt-in because it follows a different KV/prefill numerical path and relies on internal SGLang session fields; upstream adoption would ideally expose a first-class session-extension hook or an optional flag.
