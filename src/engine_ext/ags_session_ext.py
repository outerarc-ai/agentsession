"""Agent-session SGLang extension (out-of-tree plugin).

Adds positive-offset prefix-rewrite support to streaming sessions without
editing SGLang's StreamingSession/SessionController core.  The plugin uses
SGLang's public ``sglang.srt.plugins`` hook registry:

* ``Session.create_req`` AROUND: for a valid streaming positive-offset rewrite,
  temporarily expose the truncated prefix and offset=0 to the upstream
  ``_share_token_arrays`` path, then restore the previous turn and tag the new
  Req with the rewrite cap.
* ``StreamingSession.try_match_prefix`` AROUND: cap the match key length at the
  tagged rewrite cap so the parked slot KV is truncated to the splice point.
* ``Session.finish_req`` AFTER: rewrite invalidates old fork output offsets;
  keep only the new turn's entry.
"""

from __future__ import annotations

import dataclasses
from array import array


def _cap_radix_key(key, cap: int):
    """Return a RadixKey capped at ``cap`` via its native O(1) limit field."""
    if getattr(key, "is_bigram", False):
        return None
    cur_limit = getattr(key, "limit", None)
    new_limit = cap if cur_limit is None else min(cur_limit, cap)
    if len(key) <= new_limit:
        return key
    try:
        from sglang.srt.mem_cache.radix_cache import RadixKey
    except Exception:
        return None
    return RadixKey(
        token_ids=key.token_ids,
        extra_key=getattr(key, "extra_key", None),
        is_bigram=False,
        limit=new_limit,
        cache_salt=getattr(key, "cache_salt", None),
        request_cache_salt=getattr(key, "request_cache_salt", None),
        media_identity=getattr(key, "media_identity", None),
    )


def _angs_create_req(original_fn, session_self, req, *args, **kwargs):
    """Allow positive offset rewrites on a valid streaming session."""
    session_params = getattr(req, "session_params", None)
    if not (
        session_self.streaming
        and session_params is not None
        and session_params.offset
        and session_params.offset > 0
    ):
        return original_fn(session_self, req, *args, **kwargs)

    offset = int(session_params.offset)
    tree_cache = getattr(session_self, "_tree_cache", None)
    # Unsupported configurations keep the core's normal abort messages.
    if (
        session_self.eviction_state is not None
        or getattr(tree_cache, "uocr_doc_reuse", None) is not None
        or getattr(session_params, "replace", False)
        or getattr(session_params, "drop_previous_output", False)
        or getattr(req, "token_indices_to_pool", None) is not None
        or getattr(req, "multi_item_delimiter_indices", None) is not None
        or getattr(req, "mm_inputs", None) is not None
        or session_self._inflight
        or not session_self.turns
        or len(session_self.turns) != 1
        or (
            getattr(session_params, "rid", None) is not None
            and session_params.rid not in session_self.turns
        )
        or session_self.committed_origin_len is None
        or offset > session_self.committed_origin_len
    ):
        return original_fn(session_self, req, *args, **kwargs)

    [last_req] = session_self.turns.values()
    if getattr(last_req, "multimodal_inputs", None) is not None:
        return original_fn(session_self, req, *args, **kwargs)
    if (
        last_req.origin_input_ids_unpadded is not last_req.origin_input_ids
        and len(last_req.origin_input_ids_unpadded) != len(last_req.origin_input_ids)
    ):
        return original_fn(session_self, req, *args, **kwargs)
    out_tail = session_self._visible_output_ids(last_req)
    prev_ids = last_req.origin_input_ids + out_tail
    prev_unpadded = last_req.origin_input_ids_unpadded + out_tail
    if offset > len(prev_ids):
        return original_fn(session_self, req, *args, **kwargs)

    saved = {
        "ids": last_req.origin_input_ids,
        "unpadded": last_req.origin_input_ids_unpadded,
        "out": last_req.output_ids,
        "fill": last_req.full_untruncated_fill_ids,
        "committed_origin": session_self.committed_origin_len,
        "committed_unpadded": session_self.committed_unpadded_len,
        "committed_fill": session_self.committed_fill_len,
        "offset": session_params.offset,
    }
    same_unpadded = saved["unpadded"] is saved["ids"]
    truncated_ids = prev_ids[:offset]
    truncated_unpadded = (
        truncated_ids if same_unpadded else prev_unpadded[:offset]
    )
    try:
        last_req.origin_input_ids = truncated_ids
        last_req.origin_input_ids_unpadded = truncated_unpadded
        last_req.output_ids = array("q")
        last_req.full_untruncated_fill_ids = None
        session_self.committed_origin_len = len(truncated_ids)
        session_self.committed_unpadded_len = len(truncated_unpadded)
        session_self.committed_fill_len = 0
        # Enter the core's plain-append path on the temporarily truncated turn.
        session_params.offset = 0
        new_req = original_fn(session_self, req, *args, **kwargs)
    finally:
        last_req.origin_input_ids = saved["ids"]
        last_req.origin_input_ids_unpadded = saved["unpadded"]
        last_req.output_ids = saved["out"]
        last_req.full_untruncated_fill_ids = saved["fill"]
        session_self.committed_origin_len = saved["committed_origin"]
        session_self.committed_unpadded_len = saved["committed_unpadded"]
        session_self.committed_fill_len = saved["committed_fill"]
        session_params.offset = saved["offset"]

    # Successful streaming turns carry session_self; aborts clear it.
    if getattr(new_req, "session", None) is session_self:
        new_req._ags_rewrite_cap = offset
    return new_req


def _angs_finish_req(result, session_self, req):
    """Drop stale fork offsets after a successful rewrite turn commits."""
    if (
        getattr(req, "_ags_rewrite_cap", 0)
        and session_self.turns.get(req.rid) is req
    ):
        keep = session_self._turn_outputs.get(req.rid)
        session_self._turn_outputs.clear()
        if keep is not None:
            session_self._turn_outputs[req.rid] = keep
        req._ags_rewrite_cap = 0
    return result


def _angs_try_match_prefix(original_fn, session_self, params):
    """Cap StreamingSession prefix matching at the rewrite offset."""
    req = getattr(params, "req", None)
    cap = getattr(req, "_ags_rewrite_cap", 0) if req is not None else 0
    if cap and len(params.key) > cap:
        if getattr(session_self, "uocr_doc_reuse", None) is not None:
            return None
        key = _cap_radix_key(params.key, cap)
        if key is None:
            return None
        params = dataclasses.replace(params, key=key)
    return original_fn(session_self, params)


_REGISTERED = False


def snapshot_report() -> dict:
    """Report whether the pinned SGLang snapshot exposes the internals we hook.

    The plugin deliberately patches no core code; it depends on a small, pinned
    surface of SGLang's session implementation. This check turns an opaque
    mid-request AttributeError (or a silent hook miss) into an actionable
    startup error naming the missing symbols.
    """
    report = {"ok": True, "missing": [], "checks": {}}
    try:
        from sglang.srt.session.session_controller import Session
        from sglang.srt.session.streaming_session import StreamingSession
    except Exception as exc:  # pragma: no cover - depends on SGLang snapshot
        report.update(ok=False, error=f"session modules unavailable: {exc!r}")
        return report
    required = {
        Session: ("create_req", "finish_req", "_visible_output_ids"),
        StreamingSession: ("try_match_prefix", "resume_point"),
    }
    for cls, names in required.items():
        for name in names:
            present = hasattr(cls, name)
            report["checks"][f"{cls.__name__}.{name}"] = present
            if not present:
                report["missing"].append(f"{cls.__name__}.{name}")
    report["ok"] = not report["missing"]
    return report


def register() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    report = snapshot_report()
    if not report["ok"]:
        raise RuntimeError(
            "ags-session-ext: SGLang session snapshot is incompatible "
            f"(missing={report.get('missing') or report.get('error')}); "
            "tested commits: 64ec631bae, 4ada5af3c1"
        )

    HookRegistry.register(
        "sglang.srt.session.session_controller.Session.create_req",
        _angs_create_req,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.session.session_controller.Session.finish_req",
        _angs_finish_req,
        HookType.AFTER,
    )
    HookRegistry.register(
        "sglang.srt.session.streaming_session.StreamingSession.try_match_prefix",
        _angs_try_match_prefix,
        HookType.AROUND,
    )
    _REGISTERED = True
