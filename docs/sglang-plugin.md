# SGLang plugin (`ags-session-ext`)

AgentSession's default lossless path uses **non-streaming native splicing** via `session_params{id,rid,offset}`. The optional positive-offset streaming rewrite is implemented as an **out-of-tree SGLang plugin** so the SGLang core stays unchanged.

## Files

- `src/engine_ext/ags_session_ext.py` — plugin implementation (`register()`).
- `src/engine_ext/ags_session_ext-0.1.0.dist-info/entry_points.txt` — entry point under `[sglang.srt.plugins]`: `ags-session-ext = ags_session_ext:register`.
- `src/engine_ext/ags_session_ext-0.1.0.dist-info/METADATA` — package metadata `ags-session-ext 0.1.0`.
- `src/patches/0001-chat-forward-session-params.patch` — one-line SGLang chat entrypoint patch forwarding `session_params` to the engine request (needed for chat-level native session splicing).

The plugin relies on SGLang's public plugin discovery and `HookRegistry` (`sglang.srt.plugins`). Keeping the `.dist-info` directory next to `ags_session_ext.py` on `PYTHONPATH` is enough for discovery; no wheel install is required.

## Enabling it

1. Apply the one-line chat patch to the SGLang source snapshot:

   ```bash
   git -C /path/to/sglang apply src/patches/0001-chat-forward-session-params.patch
   ```

2. Mount the plugin directory and set `PYTHONPATH` and `SGLANG_PLUGINS` when launching the server:

   ```bash
   -v /path/to/repo/src/engine_ext:/ags-src/engine_ext:ro \
   -e PYTHONPATH=/ags-src/engine_ext \
   -e SGLANG_PLUGINS=ags-session-ext
   ```

3. Start the engine with streaming session support (tested with SGLang `v1.0.1-cu130`):

   ```bash
   python3 -m sglang.launch_server --model-path /model --served-model-name <name> --tp 1 \
     --enable-session-radix-cache --enable-streaming-session --enable-cache-report ...
   ```

4. Enable the gateway streaming path (`--engine-streaming-session`) only for sessions where intra-session direct-slot reuse is desired. The default path remains non-streaming native splicing.

## Hooks

| Hook | Type | Behavior |
| --- | --- | --- |
| `sglang.srt.session.session_controller.Session.create_req` | AROUND | For a valid streaming request with `session_params.offset > 0`, temporarily truncates the previous turn's token arrays to the offset, sets `offset=0` to reuse the core append path, restores the previous turn in `finally`, and tags the new request with `_ags_rewrite_cap`. Invalid configurations (eviction, replace/drop flags, multimodal inputs, in-flight/multi-turn/fork states, missing rid, offset beyond committed history) fall through to the core abort logic. |
| `sglang.srt.session.streaming_session.StreamingSession.try_match_prefix` | AROUND | When the request carries a rewrite cap and no `uocr_doc_reuse`, wraps the radix key in a length-capped view so the parked slot KV resumes/truncates at the splice point. |
| `sglang.srt.session.session_controller.Session.finish_req` | AFTER | After a rewrite turn commits, clears stale fork output offsets and keeps only the new turn's entry. |

## Validation and caveats

- Plugin smoke test: streaming positive-offset splice verified (`prompt_ok=true`), and the default path under the plugin passed the full lossless gate **284/284**.
- Opt-in streaming rewrite gate passed **282/284**; the two checks differ only in one near-tie BF16 scenario (same behavior as the earlier core-patch implementation). Default non-streaming path is unaffected.
- The plugin is opt-in because it follows a different KV/prefill numerical path and depends on internal SGLang session fields (`turns`, `_turn_outputs`, `_share_token_arrays`). Upstream adoption would ideally expose a first-class session-extension hook or an optional flag.
- `--engine-streaming-share-history` (gateway) is a separate opt-in flag for publishing each turn to the radix tree; it remains off by default pending combined-gate validation.
