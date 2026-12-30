# Third-party notices

AgentSession's original code, documentation, and paper are licensed under
**MIT + No Capture License (MITNC-1.1)** (see `LICENSE`). The following
third-party materials are referenced or patched and remain under their
upstream licenses; the MITNC-1.1 license does not replace or restrict the
rights granted by those licenses for those materials.

## SGLang (Apache License 2.0)

- `src/patches/0001-chat-forward-session-params.patch` applies to the SGLang
  OpenAI chat entrypoint (`python/sglang/srt/entrypoints/openai/serving_chat.py`)
  and contains context lines from SGLang.
- The optional plugin `src/engine_ext/ags_session_ext.py` hooks SGLang's
  `sglang.srt.plugins` registry and session APIs.
- Upstream: <https://github.com/sgl-project/sglang>
- License: Apache License, Version 2.0; full text in
  [`third_party/SGLANG-LICENSE`](third_party/SGLANG-LICENSE).

## pi-mono / pi coding agent (MIT)

- `src/patches/0002-pi-openai-completions-delta-hook.patch` modifies the pi
  OpenAI-completions provider to invoke the delta bridge
  (`src/pi_delta_bridge.js`).
- Upstream: <https://github.com/badlogic/pi-mono> (pi 1.12.0 runtime)
- License: MIT, Copyright (c) 2026 Earendil Inc.; full text in
  [`third_party/PI-MONO-LICENSE`](third_party/PI-MONO-LICENSE).

## Notes

- The patches are provided for interoperability with pinned upstream
  snapshots; apply them to the matching upstream versions and preserve
  upstream license notices when redistributing patched sources.
- Other dependencies listed in `requirements.txt` (e.g., `transformers`,
  `matplotlib`) retain their own upstream licenses.
