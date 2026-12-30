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

`Session.create_req` falls back to core handling (which aborts positive offsets on streaming sessions) when any of the following holds: attention-eviction session, **Unlimited-OCR document reuse (`_tree_cache.uocr_doc_reuse`)**, **`share_history`**, `replace` or `drop_previous_output`, prompt readouts, multimodal `mm_inputs`, in-flight request, not exactly one finished turn, non-`None` rid not in `turns`, unset/overrun `committed_origin_len`, previous turn has multimodal inputs, mismatched padded/unpadded token arrays, or `offset > len(prev_ids)`.

Additional limits:

- Only `offset <= committed_origin_len` (the committed prompt prefix) is supported; rewriting inside a previous turn's generated output is not implemented.
- `rid=None` is accepted when the streaming session has a single finished turn (matches core latest-turn behavior); a non-`None` rid must name that turn.
- `share_history` + positive-offset rewrite is **not** supported yet (explicitly rejected); the gateway's `--engine-streaming-share-history` flag should be combined only after adding a combined gate.
- The plugin depends on internal SGLang fields (`Session.turns`, `_turn_outputs`, `_share_token_arrays`, `_visible_output_ids`, `committed_*_len`, `_inflight`, `eviction_state`, `uocr_doc_reuse`, `MatchPrefixParams` dataclass, `RadixKey.limit`). Hook registration uses `required=True` (default): on an incompatible SGLang version plugin loading fails fast at startup rather than silently disabling the rewrite path. Pin the tested SGLang snapshot or adapt hooks intentionally.
- Pure-Python guard/rollback tests live in `src/plugin_unit_test.py` (no GPU/SGLang needed). They cover happy-path truncation/restore, exception rollback, guard fallbacks, and key capping.

## Validation and caveats

- Plugin smoke test: streaming positive-offset splice verified (`prompt_ok=true`); with the plugin loaded, the default non-streaming path passed the lossless gate **284/284** (the rewrite hook is not triggered).
- Opt-in streaming rewrite gate: **282/284** — two token-echo checks fail in one BF16 near-tie scenario (`10_mutation_resync`, token 24), marked as an unclosed/waiver-pending near-tie rather than a full pass. This matches the earlier core-patch behavior.
- The plugin is opt-in because it follows a different KV/prefill numerical path and relies on internal SGLang session fields; upstream adoption would ideally expose a first-class session-extension hook or an optional flag.
