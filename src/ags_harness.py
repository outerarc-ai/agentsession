#!/usr/bin/env python3
"""Harness profiles and canonical system-definition contract for AgentSession.

A harness adapter maps its native request shape onto the OpenAI-chat-compatible
message/tool contract and declares its prefix role policy.  Reuse safety is
defined relative to the canonical system definition (input side) and its
server-rendered prefix (template/tokenizer/suffix side); any fingerprint
mismatch forces a full resync instead of unsafe KV reuse.
"""
import copy
import hashlib
import json

from ags_protocol import sha256_ids

SCHEMA_VERSION = "sdp-1"
RENDER_SCHEMA_VERSION = "sdp-render-1"
DEFAULT_HARNESS = "openai_chat"

SYSTEM_DEFINITION_POINTS = [
    {"id": "D1", "name": "canonical_prefix_messages", "owner": "adapter+gateway",
     "contract": "leading system messages (canonical role/content; inline multiple system blocks or map developer/instructions into system)"},
    {"id": "D2", "name": "tools_schema", "owner": "adapter+gateway",
     "contract": "stable tool order + OpenAI function schema/tool_choice; assistant tool_call arguments canonicalized to default-separator JSON"},
    {"id": "D3", "name": "chat_template_tokenizer", "owner": "gateway+engine",
     "contract": "chat-template kwargs/tokenizer fingerprint + generation suffix/closed_ids derivation"},
    {"id": "D4", "name": "delta_lease_mapping", "owner": "adapter+gateway",
     "contract": "only appended assistant/user/tool messages in delta; system/developer/tools/tool_choice/template/tokenizer changes require full resync"},
    {"id": "D5", "name": "engine_session_mapping", "owner": "gateway+engine",
     "contract": "session_params{id,rid,offset} splice or messages fallback; strict token echo/usage verification"},
    {"id": "D6", "name": "ignored_client_fields", "owner": "adapter",
     "contract": "strip client cache_control/prompt_cache_key and other non-rendered hints before canonical prefix hashing"},
    {"id": "D7", "name": "quality_gate", "owner": "task+adapter",
     "contract": "task-defined token-echo/task-success gate per adapter; default lossless vs opt-in streaming profiles"},
]

# "validated" means measured in this workspace; other harnesses require their
# own wire->canonical adapter and quality gate before reuse claims.
HARNESS_PROFILES = {
    "openai_chat": {
        "version": "1",
        "status": "validated_synthetic_openai_workloads",
        "display_name": "Generic OpenAI-compatible chat harness",
        "prefix_roles": ["system"],
        "message_protocol": "openai_chat_completions",
        "adapter": "external harness adapter maps native payload to OpenAI chat",
        "adapter_requirements": [
            "map native system/developer/instructions blocks into leading OpenAI system messages",
            "map tools to ordered OpenAI function tools",
            "send only appended assistant/user/tool messages in delta mode",
            "strip cache_control/prompt_cache_key and volatile fields before prefix hashing",
            "trigger full resync on 409/412 or non-ok SSE meta",
        ],
    },
    "pi": {
        "version": "1",
        "status": "validated_real_harness",
        "display_name": "pi coding agent",
        "prefix_roles": ["system"],
        "message_protocol": "openai_chat_completions",
        "adapter": "src/pi_delta_bridge.js",
        "adapter_requirements": [
            "stable system prompt/tools across sessions for template prefix reuse",
            "lease chain + 409/full resync handled by pi_delta_bridge.js",
            "assistant tool_calls arguments canonicalized by gateway",
        ],
    },
}


def _canonical_json(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def canonical_sha256(obj):
    return hashlib.sha256(_canonical_json(obj).encode()).hexdigest()


def resolve_harness(name=None):
    if name is None or name == "":
        name = DEFAULT_HARNESS
    if not isinstance(name, str) or name not in HARNESS_PROFILES:
        raise ValueError(f"unsupported harness profile {name!r}")
    return name, HARNESS_PROFILES[name]


def harness_catalog():
    return {
        "default": DEFAULT_HARNESS,
        "profiles": copy.deepcopy(HARNESS_PROFILES),
        "system_definition_points": copy.deepcopy(SYSTEM_DEFINITION_POINTS),
    }


def validate_prefix_messages(messages, harness=None):
    name, prof = resolve_harness(harness)
    if not isinstance(messages, list) or not messages:
        raise ValueError("template requires non-empty prefix messages")
    allowed = set(prof["prefix_roles"])
    for m in messages:
        if not isinstance(m, dict):
            raise ValueError("each message must be an object with a string role")
        role = m.get("role")
        if not isinstance(role, str) or role not in allowed:
            raise ValueError(
                f"template role {role!r} is not allowed by harness {name!r}; "
                f"allowed prefix roles: {sorted(allowed)}"
            )
    return name, prof


def definition_sha256(profile_name, prefix_messages, tools, tool_choice):
    """Input-side canonical system definition (independent of server render)."""
    name, prof = resolve_harness(profile_name)
    return canonical_sha256({
        "schema": SCHEMA_VERSION,
        "profile": name,
        "profile_version": prof["version"],
        "prefix_messages": prefix_messages,
        "tools": tools if tools else [],
        "tool_choice": tool_choice,
    })


def rendered_sha256(profile_name, template_fp, tokenizer_fp, prefix_token_len,
                    prefix_sha256, gen_suffix_ids=None):
    """Server-side rendered prefix fingerprint bound to template/tokenizer."""
    name, prof = resolve_harness(profile_name)
    return canonical_sha256({
        "schema": RENDER_SCHEMA_VERSION,
        "profile": name,
        "profile_version": prof["version"],
        "template_fp": template_fp,
        "tokenizer_fp": tokenizer_fp,
        "prefix_token_len": int(prefix_token_len),
        "prefix_sha256": prefix_sha256,
        "gen_suffix_sha256": sha256_ids(gen_suffix_ids or []),
    })
