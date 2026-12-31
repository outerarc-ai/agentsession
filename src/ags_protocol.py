#!/usr/bin/env python3
"""Language-neutral AgentSession protocol contract and pure helpers."""
import array
import hashlib
import json
import sys
import time

try:
    import msgspec as _msgspec
    _MSJSON = _msgspec.json.encode
except Exception:
    _MSJSON = None

PROTOCOL_VERSION = "1.0"
MIN_TTL, MAX_LEASES, TOMB_LIMIT, MAX_BODY, DEFAULT_OUT = 50, 64, 4096, 64 << 20, 2048
MINIMAL_MSGS = [{"role": "user", "content": "."}]
PRIO_RANK = {"background": 0, "normal": 1, "interactive": 2}
PRIO_NAME = {0: "background", 1: "normal", 2: "interactive"}
ENGINE_PARAMS = (
    "temperature", "top_p", "top_k", "min_p", "max_tokens", "max_completion_tokens", "stop", "stop_token_ids", "seed",
    "presence_penalty", "frequency_penalty", "repetition_penalty", "ignore_eos", "no_stop_trim", "skip_special_tokens",
    "logprobs", "top_logprobs", "n", "response_format", "regex", "ebnf", "json_schema", "min_tokens", "custom_params",
    "separate_reasoning", "stream_reasoning", "return_meta_info", "parallel_tool_calls",
)
CONTRACT = {
    "version": PROTOCOL_VERSION,
    "endpoints": {
        "GET /health": ["ok", "sessions", "active_sessions", "engine_open_sessions", "tombstones", "pending_closes"],
        "GET /v1/agent/stats": ["stats", "reaper", "active_sessions", "engine_open_sessions"],
        "GET /v1/agent/schema": ["contract", "capabilities", "limits", "harnesses", "system_definition_points"],
        "GET /v1/agent/harnesses": ["default", "profiles", "system_definition_points"],
        "GET /v1/agent/sessions/{sid}": ["session_id", "state", "priority", "inflight", "active_leases", "stats"],
        "GET /v1/agent/leases/{lid}": ["lease_id", "status", "expires_at", "token_len", "token_sha256", "tools_fp", "hints"],
        "POST /v1/agent/sessions": ["session_id", "state", "template_fp", "tokenizer_fp", "limits", "capabilities"],
        "POST /v1/agent/templates": ["template_id", "session_id", "lease_id", "prefix_token_len", "prefix_sha256", "harness", "harness_version", "definition_sha256", "rendered_sha256", "expires_at"],
        "GET /v1/agent/templates/{tid}": ["template_id", "session_id", "lease_id", "prefix_token_len", "state", "harness", "definition_sha256", "rendered_sha256", "expires_at"],
        "DELETE /v1/agent/templates/{tid}": ["template_id", "deleted", "session_close"],
        "DELETE /v1/agent/sessions/{sid}": ["closed", "closed_reason", "leases_released", "engine_close", "summary"],
        "POST /v1/agent/leases/{lid}/hints": ["lease_id", "state", "hints", "expires_at", "applied"],
        "POST /v1/agent/leases/{lid}/fork": ["state", "lease", "lease_id"],
        "POST /v1/agent/chat/completions": ["agent_session", "stream", "usage"],
    },
    "request_modes": ["full", "delta"],
    "session_states": ["active", "reclaiming", "closed"],
    "lease_states": ["active", "released", "expired"],
    "priorities": PRIO_RANK,
    "errors": {
        "invalid_request": {"http": 400, "action": "fix_request"},
        "invalid_delta": {"http": 400, "action": "fix_request"},
        "invalid_hint": {"http": 400, "action": "fix_request"},
        "not_found": {"http": 404, "action": "none"},
        "parent_expired": {"http": 409, "action": "full_resend"},
        "base_mismatch": {"http": 412, "action": "full_resend"},
        "template_changed": {"http": 409, "action": "full_resend"},
        "context_overflow": {"http": 413, "action": "reduce_context_or_increase_budget"},
        "budget_exceeded": {"http": 413, "action": "reduce_context_or_increase_budget"},
        "budget_busy": {"http": 429, "action": "retry"},
        "session_busy": {"http": 409, "action": "retry"},
        "payload_too_large": {"http": 413, "action": "fix_request"},
        "strict_verify_failed": {"http": 500, "action": "full_resend"},
        "reconstruction_mismatch": {"http": 409, "action": "full_resend"},
        "internal_error": {"http": 500, "action": "retry"},
        "fork_mismatch": {"http": 500, "action": "full_resend"},
        "engine_prompt_mismatch": {"http": 502, "action": "full_resend"},
        "upstream_error": {"http": 502, "action": "retry"},
        "gateway_error": {"http": 500, "action": "retry"},
    },
    "delta_rules": {
        "first_role": ["assistant", "user"], "last_role": ["user", "tool"], "forbidden_roles": ["system", "developer"],
        "changes_requiring_full": ["system", "developer", "tools", "tool_choice", "template", "tokenizer"],
    },
    "native_session": {"suffix_input_ids": True, "epoch_rotation_on": ["full", "fork", "max_turns", "epoch_mismatch"],
                       "max_turns_default": 16, "streaming_max_turns_default": 1024},
    "engine_modes": {
        "native": {"transport": "suffix input_ids + session_params{id,rid,offset}", "requires": "session_params chat patch", "default": False},
        "messages/full": {"transport": "canonical messages", "engine_input": "messages", "engine_messages": "full"},
        "legacy": {"transport": "full token ids", "engine_input": "input_ids"},
        "passthrough": {"transport": "raw OpenAI chat completions"},
    },
}


class ProtocolError(Exception):
    def __init__(self, status, state, message, reason=None, action=None, extra=None):
        super().__init__(message)
        self.status, self.state, self.message, self.reason = status, state, message, reason
        self.action = action or ("full_resend" if status in (409, 412) else "fix_request")
        self.extra, self.victims = extra or {}, []

    def to_body(self, session_id=None, parent_lease=None):
        return error_envelope(self, session_id, parent_lease)


def error_envelope(err, session_id=None, parent_lease=None):
    return {"error": {"message": err.message, "type": err.state, "code": err.status},
            "agent_session": {"state": err.state, "reason": err.reason, "session_id": session_id,
                              "parent_lease": parent_lease, "action": err.action, **err.extra}}


def fail(status, state, msg, reason=None, action=None, **extra):
    raise ProtocolError(status, state, msg, reason, action, extra or None)


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def as_int(v, name):
    if isinstance(v, bool):
        fail(400, "invalid_request", f"{name} must be an integer", "bad_type")
    if isinstance(v, int):
        return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, str):
        try:
            return int(v)
        except ValueError:
            pass
    fail(400, "invalid_request", f"{name} must be an integer", "bad_type")


def norm_prio(v):
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return clamp(int(v), 0, 2)
    return PRIO_RANK.get(v.lower(), 1) if isinstance(v, str) else 1


def payload_prio(payload):
    for v in (payload.get("priority"), (payload.get("hints") or {}).get("priority")):
        if v is not None:
            return norm_prio(v)
    return None



def canonicalize_messages(messages):
    """Canonicalize assistant tool_call argument JSON so Python/Rust templates render identical tokens."""
    out = []
    for msg in messages:
        if not isinstance(msg, dict):
            out.append(msg)
            continue
        m = dict(msg)
        if m.get("role") == "assistant" and isinstance(m.get("tool_calls"), list):
            tcs = []
            for tc in m["tool_calls"]:
                if not isinstance(tc, dict):
                    raise ValueError("tool_calls entries must be objects")
                tc2 = dict(tc)
                fn = tc2.get("function")
                if isinstance(fn, dict) and fn.get("arguments") is not None:
                    fn2 = dict(fn)
                    raw = fn2["arguments"]
                    if isinstance(raw, str):
                        try:
                            obj = json.loads(raw)
                        except json.JSONDecodeError as e:
                            raise ValueError(f"invalid assistant tool_call arguments JSON: {e}")
                    elif isinstance(raw, (dict, list)):
                        obj = raw
                    else:
                        raise ValueError("tool_call arguments must be a JSON string or object")
                    fn2["arguments"] = json.dumps(obj, ensure_ascii=False)
                    tc2["function"] = fn2
                tcs.append(tc2)
            m["tool_calls"] = tcs
        out.append(m)
    return out


def encode_json(obj):
    if _MSJSON is not None:
        try:
            return _MSJSON(obj)
        except Exception:
            pass
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode()


def sha256_ids(ids):
    a = array.array("I", ids)
    if sys.byteorder != "little":
        a.byteswap()
    return hashlib.sha256(a.tobytes()).hexdigest()


def sha256_json(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def now_s():
    return time.time()


def contract(capabilities, limits):
    return {"protocol_version": PROTOCOL_VERSION, "contract": CONTRACT, "capabilities": capabilities, "limits": limits}
