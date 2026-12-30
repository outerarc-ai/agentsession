#!/usr/bin/env python3
"""P12 tests: harness profile registry + system-definition fingerprints + gateway API."""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ags_harness import (
    DEFAULT_HARNESS, HARNESS_PROFILES, SYSTEM_DEFINITION_POINTS, definition_sha256, harness_catalog,
    rendered_sha256, resolve_harness, validate_prefix_messages,
)
from ags_protocol import CONTRACT


def pure_checks():
    assert DEFAULT_HARNESS == "openai_chat"
    assert "pi" in HARNESS_PROFILES
    name, prof = resolve_harness()
    assert name == "openai_chat" and prof["prefix_roles"] == ["system"]
    name, prof = resolve_harness("pi")
    assert prof["prefix_roles"] == ["system"] and prof["status"] == "validated_real_harness"
    for bad in ("unknown", 3, ["pi"]):
        try:
            resolve_harness(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"bad harness accepted: {bad}")
    assert validate_prefix_messages([{"role": "system", "content": "s"}], "pi")[0] == "pi"
    assert validate_prefix_messages([{"role": "system", "content": "s"}], "openai_chat")[0] == "openai_chat"
    for msgs, h in [([{"role": "developer", "content": "d"}], "pi"),
                    ([{"role": "developer", "content": "d"}], "openai_chat"),
                    ([{"role": "user", "content": "u"}], "openai_chat"),
                    ([], "pi"), ("notalist", "pi")]:
        try:
            validate_prefix_messages(msgs, h)
        except ValueError:
            pass
        else:
            raise AssertionError(f"bad prefix accepted: {msgs} {h}")
    msgs = [{"role": "system", "content": "same"}]
    tools = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}]
    d1 = definition_sha256("pi", msgs, tools, "auto")
    assert d1 == definition_sha256("pi", msgs, tools, "auto")
    # input definition ignores dict key order in tools
    tools_reordered = [{"function": {"parameters": {"type": "object"}, "name": "read"}, "type": "function"}]
    assert d1 == definition_sha256("pi", msgs, tools_reordered, "auto")
    assert len({d1, definition_sha256("openai_chat", msgs, tools, "auto"),
                definition_sha256("pi", msgs, tools, "none"),
                definition_sha256("pi", msgs, None, "auto")}) == 4
    r1 = rendered_sha256("pi", "tf", "tk", 10, "ps", [1, 2])
    assert r1 == rendered_sha256("pi", "tf", "tk", 10, "ps", [1, 2])
    assert len({r1, rendered_sha256("pi", "tf2", "tk", 10, "ps", [1, 2]),
                rendered_sha256("pi", "tf", "tk2", 10, "ps", [1, 2]),
                rendered_sha256("pi", "tf", "tk", 11, "ps", [1, 2]),
                rendered_sha256("pi", "tf", "tk", 10, "ps2", [1, 2]),
                rendered_sha256("pi", "tf", "tk", 10, "ps", [1, 2, 3])}) == 6
    catalog = harness_catalog()
    assert catalog["default"] == DEFAULT_HARNESS
    assert {p["id"] for p in SYSTEM_DEFINITION_POINTS} == {"D1", "D2", "D3", "D4", "D5", "D6", "D7"}
    assert "GET /v1/agent/harnesses" in CONTRACT["endpoints"]
    assert "definition_sha256" in CONTRACT["endpoints"]["POST /v1/agent/templates"]
    print("pure harness checks: PASS")


def gateway_checks():
    from p5_edge_cases_test import Env, req
    env = Env()
    try:
        st, obj = req(env.port, "GET", "/v1/agent/harnesses")
        assert st == 200 and obj["default"] == DEFAULT_HARNESS and "pi" in obj["profiles"], (st, obj)
        assert len(obj["system_definition_points"]) == 7
        st, obj = req(env.port, "GET", "/v1/agent/schema")
        assert st == 200 and "harnesses" in obj and "system_definition_points" in obj
        assert "harness_profiles" in obj["capabilities"]
        msgs = [{"role": "system", "content": "You are a precise coding assistant."}]
        st, obj = req(env.port, "POST", "/v1/agent/templates",
                      {"messages": msgs, "harness": "pi", "hints": {"ttl_ms": 5000}})
        assert st == 200, (st, obj)
        tpl = obj
        assert tpl["harness"] == "pi" and tpl["harness_version"] == "1"
        assert len(tpl["definition_sha256"]) == 64 and len(tpl["rendered_sha256"]) == 64
        st, obj2 = req(env.port, "GET", f"/v1/agent/templates/{tpl['template_id']}")
        assert st == 200 and obj2["rendered_sha256"] == tpl["rendered_sha256"]
        st, obj = req(env.port, "POST", "/v1/agent/templates",
                      {"messages": msgs, "harness": "unknown_h"})
        assert st == 400 and obj["agent_session"]["reason"] == "unsupported_harness", (st, obj)
        st, obj = req(env.port, "POST", "/v1/agent/chat/completions",
                      {"session_id": "bad-harness", "mode": "full", "messages": msgs + [{"role": "user", "content": "q"}],
                       "harness": "unknown_h"})
        assert st == 400 and obj["agent_session"]["reason"] == "unsupported_harness", (st, obj)
        st, obj = req(env.port, "POST", "/v1/agent/templates",
                      {"messages": msgs, "harness": "pi", "tools": [{"type": "function", "function": {"name": "x"}}]})
        assert st == 200, (st, obj)
        assert obj["definition_sha256"] != tpl["definition_sha256"]
        st, obj_other = req(env.port, "POST", "/v1/agent/templates",
                            {"messages": msgs, "harness": "openai_chat"})
        assert st == 200 and obj_other["prefix_token_len"] == tpl["prefix_token_len"], (st, obj_other)
        assert obj_other["definition_sha256"] != tpl["definition_sha256"]
        req(env.port, "DELETE", f"/v1/agent/templates/{tpl['template_id']}")
        req(env.port, "DELETE", f"/v1/agent/templates/{obj_other['template_id']}")
    finally:
        env.stop()
    print("gateway harness checks: PASS")


def native_rewind_checks():
    import types
    import ags_gateway as gw

    old_args = gw.ARGS
    old_suffix = gw.STATE.get("gen_suffix_ids")
    try:
        gw.ARGS = types.SimpleNamespace(native_streaming_max_turns=1024, native_session_max_turns=0)
        gw.STATE["gen_suffix_ids"] = [9]
        session = {"session_id": "rewind", "engine_epoch": 0, "engine_open": True,
                   "engine_session_id": "ags-rewind", "engine_turn_count": 1}
        parent = {"closed_ids": [1, 2, 3, 4, 5], "engine_rid": "r0", "engine_epoch": 0}
        # compaction/truncation rewinds below the parent stream: must force a new epoch/full resync
        prep_rewind = {"parent": parent, "prompt_ids": [1, 2, 3]}
        plan = gw.native_plan(session, prep_rewind, "delta")
        assert plan["continue"] is False and plan["offset"] is None and plan["epoch"] == 1, plan
        assert prep_rewind.get("native_rewind_resync") is True, prep_rewind
        # normal append at or beyond parent closed length may continue natively
        session2 = {"session_id": "append", "engine_epoch": 0, "engine_open": True,
                    "engine_session_id": "ags-append", "engine_turn_count": 1}
        prep_append = {"parent": parent, "prompt_ids": [1, 2, 3, 4, 5, 9, 10]}
        plan2 = gw.native_plan(session2, prep_append, "delta")
        assert plan2["continue"] is True and plan2["offset"] >= 5, plan2
    finally:
        gw.ARGS = old_args
        gw.STATE["gen_suffix_ids"] = old_suffix


if __name__ == "__main__":
    pure_checks()
    native_rewind_checks()
    gateway_checks()
