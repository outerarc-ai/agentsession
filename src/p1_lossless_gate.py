#!/usr/bin/env python3
"""P1 lossless gate: prove delta protocol == full path at token and greedy-output level.

Cases (all deterministic: temperature=0, fixed max_tokens, engine token-id echo):
  1. full_arms          A direct full messages vs gateway full (messages / input_ids minimal / input_ids full)
  2. delta_chain        gateway delta (input_ids minimal/full, messages) vs direct full at each state
  3. ttl_expired        lease TTL expiry -> 409 parent_expired -> full resend succeeds
  4. base_mismatch      412 base_mismatch on wrong base_token_len, then correct base succeeds
  5. template_change    template kwargs drift -> 409 template_changed -> full resync
  6. tools_change       tools fingerprint drift -> 409 -> full resync with new tools
  7. invalid_deltas     400 on tool-lead / assistant-last / system-in-delta / empty
  8. context_overflow   413 when prompt_len + max_tokens > max_context
  9. fork_branches      fork at message_idx; both branches reconstruct identical tokens
 10. mutation_resync    mutation (compaction-like rewrite) via full mode + subsequent delta
 11. hints_release      advisory hints clamp/record; release -> 409; full resync
 12. delete_session     DELETE releases leases; engine session closed
 13. streaming_delta    SSE streaming assembly matches non-stream (content/tool_calls/finish)
 14. long_context_4k    strict stitching + echo at ~4k tokens
"""

import argparse
import hashlib
import http.client
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import array

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ags_workload as wl  # noqa: E402

MAX_TOKENS = 32


def sha256_ids(ids):
    a = array.array("I", ids)
    if sys.byteorder != "little":
        a.byteswap()
    return hashlib.sha256(a.tobytes()).hexdigest()


def http_req(host, port, method, path, body=None, timeout=900):
    raw = None
    if body is not None:
        raw = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    t0 = time.perf_counter()
    conn.request(method, path, body=raw, headers={"Content-Type": "application/json"} if raw is not None else {})
    resp = conn.getresponse()
    data = resp.read()
    conn.close()
    ms = (time.perf_counter() - t0) * 1000.0
    try:
        obj = json.loads(data)
    except Exception:  # noqa: BLE001
        obj = {"_raw": data[:1000].decode("utf-8", "replace")}
    return resp.status, obj, ms, len(raw or b"")


def msg_summary(resp):
    """Extract comparable semantics from an OpenAI chat response."""
    if not isinstance(resp, dict) or not resp.get("choices"):
        return None
    ch = resp["choices"][0]
    m = ch.get("message") or {}
    tcs = []
    for tc in m.get("tool_calls") or []:
        fn = tc.get("function") or {}
        tcs.append({"name": fn.get("name"), "arguments": fn.get("arguments")})
    return {
        "content": m.get("content"),
        "tool_calls": tcs,
        "finish_reason": ch.get("finish_reason"),
    }


def probe_margin(args, prompt_ids, div_idx):
    """Read top-1/top-2 logprob margin at the divergence position via /generate.

    Only used to characterize a failing greedy comparison as a BF16 near-tie;
    it never changes any gate check or pass/fail accounting.
    """
    if not prompt_ids:
        return {"error": "no_prompt_ids"}
    max_new = max(1, min(MAX_TOKENS, div_idx + 1))
    body = {"input_ids": prompt_ids,
            "sampling_params": {"temperature": 0.0, "max_new_tokens": max_new},
            "return_logprob": True, "top_logprobs_num": 8}
    st, obj, ms, _ = http_req(args.upstream_host, args.upstream_port, "POST", "/generate", body)
    if st != 200:
        return {"error": f"status {st}", "resp": str(obj)[:300]}
    mi = (obj or {}).get("meta_info") or {}
    tops = mi.get("output_top_logprobs") or []
    if div_idx >= len(tops) or not tops[div_idx]:
        return {"error": "no_top_logprobs", "len": len(tops), "keys": sorted(mi.keys())}
    vals = []
    for ent in tops[div_idx]:
        if isinstance(ent, dict):
            lp, tok = ent.get("logprob"), ent.get("token_id", ent.get("token"))
        elif isinstance(ent, (list, tuple)) and len(ent) >= 2:
            lp, tok = ent[0], ent[1]
        elif isinstance(ent, (list, tuple)) and len(ent) == 1:
            lp, tok = ent[0], None
        else:
            lp, tok = ent, None
        if isinstance(lp, (int, float)):
            vals.append((float(lp), tok))
    vals.sort(key=lambda t: t[0], reverse=True)
    margin = vals[0][0] - vals[1][0] if len(vals) >= 2 else None
    return {"divergence_token_idx": div_idx,
            "top": [{"logprob": round(lp, 5), "token_id": tok} for lp, tok in vals[:4]],
            "top1_minus_top2": round(margin, 5) if margin is not None else None}


def direct_full(args, messages, tools=None, max_tokens=MAX_TOKENS, template_kwargs=None):
    body = {
        "model": args.model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": False,
        "chat_template_kwargs": template_kwargs or {"enable_thinking": False},
        "return_input_ids_in_sglext": True,
        "return_output_ids_in_sglext": True,
    }
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"
    # Warm the prompt once (max_tokens=1) so the reference and the gateway request
    # both run through the same prefix-cache (warm) numerical path. SGLang's cold
    # prefill vs warm-cache greedy outputs can differ on rare borderline tokens
    # (see p2_determinism_probe); protocol equivalence is checksum/echo-exact and
    # should be compared at equal cache state.
    warm = dict(body)
    warm["max_tokens"] = 1
    warm.pop("return_input_ids_in_sglext", None)
    warm.pop("return_output_ids_in_sglext", None)
    http_req(args.upstream_host, args.upstream_port, "POST", "/v1/chat/completions", warm)
    st, obj, ms, _ = http_req(args.upstream_host, args.upstream_port, "POST", "/v1/chat/completions", body)
    if st != 200:
        raise RuntimeError(f"direct full failed {st}: {str(obj)[:300]}")
    sg = obj.get("sglext") or {}
    s = msg_summary(obj)
    usage = obj.get("usage") or {}
    return {
        "status": st,
        "ms": round(ms, 2),
        "input_ids": sg.get("input_ids"),
        "input_sha256": sha256_ids(sg["input_ids"]) if sg.get("input_ids") is not None else None,
        "output_ids": sg.get("output_ids"),
        "content": s["content"],
        "tool_calls": s["tool_calls"],
        "finish_reason": s["finish_reason"],
        "usage": {
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        },
    }


class GateRunner:
    def __init__(self, args):
        self.args = args
        self.failures = []
        self.results = []
        self.runid = "p1g-" + time.strftime("%H%M%S") + "-" + hashlib.sha1(str(os.getpid()).encode()).hexdigest()[:4]
        self.sid_n = 0

    def new_sid(self, tag):
        self.sid_n += 1
        return f"{self.runid}-{tag}-{self.sid_n}"

    def gw(self, method, path, body=None):
        return http_req("127.0.0.1", self.args.port, method, path, body)

    def record(self, case, name, ok, detail=None):
        rec = {"case": case, "check": name, "pass": bool(ok), "detail": detail}
        self.results.append(rec)
        if not ok:
            self.failures.append(rec)
            print(f"  FAIL [{case}] {name}: {json.dumps(detail, ensure_ascii=False)[:600]}", flush=True)

    def session(self, tag, tools=None, ttl_ms=600000):
        sid = self.new_sid(tag)
        body = {"session_id": sid, "ttl_ms": ttl_ms, "tool_choice": "auto"}
        if tools is not None:
            body["tools"] = tools
        st, obj, ms, _ = self.gw("POST", "/v1/agent/sessions", body)
        assert st == 200, f"handshake failed {st} {obj}"
        return sid, obj

    def chat(self, body, expect=200):
        b = dict(body)
        b.setdefault("temperature", 0.0)
        b.setdefault("max_tokens", MAX_TOKENS)
        b["verify_token_echo"] = True
        b["return_output_ids"] = True
        st, obj, ms, nbytes = self.gw("POST", "/v1/agent/chat/completions", b)
        return st, obj, ms, nbytes

    def compare_agent(self, case, label, direct, a, resp_obj, gateway=False):
        """Compare gateway arm vs direct ground truth."""
        self.record(case, f"{label}.status_ok", True)
        self.record(case, f"{label}.input_sha", a.get("input_ids_sha256") == direct["input_sha256"],
                    {"gateway": a.get("input_ids_sha256"), "direct": direct["input_sha256"]})
        self.record(case, f"{label}.echo_match", a.get("engine_echo_match") is True,
                    {"echo": a.get("engine_echo_match"), "echo_sha": a.get("engine_echo_sha256")})
        self.record(case, f"{label}.strict", a.get("strict_verified") is True, a.get("strict_checks"))
        out_detail = {"gateway": a.get("output_ids"), "direct": direct["output_ids"]}
        if a.get("output_ids") != direct["output_ids"] and getattr(self.args, "margin_probe", False):
            g, d = a.get("output_ids") or [], direct["output_ids"] or []
            if g and isinstance(g[0], (list, tuple)):
                g = g[0]
            if d and isinstance(d[0], (list, tuple)):
                d = d[0]
            di = next((i for i in range(min(len(g), len(d))) if g[i] != d[i]), min(len(g), len(d)))
            out_detail["margin_probe"] = probe_margin(self.args, direct.get("input_ids"), di)
        self.record(case, f"{label}.output_ids", a.get("output_ids") == direct["output_ids"], out_detail)
        ss = msg_summary(resp_obj)
        self.record(case, f"{label}.semantics", ss["finish_reason"] == direct["finish_reason"] and ss["content"] == direct["content"] and ss["tool_calls"] == direct["tool_calls"],
                    {"gateway": ss, "direct": {"content": direct["content"], "tool_calls": direct["tool_calls"], "finish_reason": direct["finish_reason"]}})
        self.record(case, f"{label}.prompt_tokens", a.get("prompt_tokens") == direct["usage"]["prompt_tokens"],
                    {"gateway": a.get("prompt_tokens"), "direct": direct["usage"]["prompt_tokens"]})

    def run(self):
        args = self.args
        import transformers  # noqa: F401
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
        kw = {"enable_thinking": False}
        initial, deltas, meta = wl.build_initial_and_deltas(tok, 1200, kw, wl.TOOLS, n_deltas=3, delta_result_tokens=160)
        self.workload_meta = meta
        states = [wl.clone_messages(initial)]
        for d in deltas:
            states.append(states[-1] + wl.clone_messages(d))
        direct_states = [direct_full(args, st, wl.TOOLS, MAX_TOKENS) for st in states]

        # 1. full_arms
        case = "1_full_arms"
        print(f"[{case}]", flush=True)
        d0 = direct_states[0]
        for label, engine_input, engine_messages in [
            ("B_gw_full_messages", "messages", "full"),
            ("C_gw_full_input_ids_minimal", "input_ids", "minimal"),
            ("D_gw_full_input_ids_full", "input_ids", "full"),
        ]:
            sid, _ = self.session(label, wl.TOOLS)
            st, r, ms, nb = self.chat({"session_id": sid, "mode": "full", "messages": states[0], "engine_input": engine_input, "engine_messages": engine_messages})
            self.record(case, f"{label}.status200", st == 200, {"status": st, "resp": str(r)[:300]})
            if st == 200:
                self.compare_agent(case, label, d0, r["agent_session"], r)
                self.record(case, f"{label}.client_bytes_small", nb < 20000, {"client_bytes": nb, "engine_bytes": r["agent_session"]["gw_ms"]["engine_body_bytes"]})

        # 2. delta_chain
        case = "2_delta_chain"
        print(f"[{case}]", flush=True)
        for label, engine_input, engine_messages in [
            ("C_delta_input_ids_minimal", "input_ids", "minimal"),
            ("D_delta_input_ids_full", "input_ids", "full"),
            ("E_delta_engine_messages", "messages", "full"),
        ]:
            sid, _ = self.session(label, wl.TOOLS)
            st, r0, ms, nb = self.chat({"session_id": sid, "mode": "full", "messages": states[0], "engine_input": engine_input, "engine_messages": engine_messages})
            self.record(case, f"{label}.turn0_status", st == 200, {"status": st})
            if st != 200:
                continue
            self.compare_agent(case, f"{label}.turn0", direct_states[0], r0["agent_session"], r0)
            lease = r0["agent_session"]["lease_id"]
            for i, d in enumerate(deltas, start=1):
                st, r, ms, nb = self.chat({"session_id": sid, "mode": "delta", "parent_lease": lease, "messages": d, "engine_input": engine_input, "engine_messages": engine_messages})
                self.record(case, f"{label}.turn{i}.status", st == 200, {"status": st, "resp": str(r)[:300]})
                if st != 200:
                    break
                a = r["agent_session"]
                self.compare_agent(case, f"{label}.turn{i}", direct_states[i], a, r)
                self.record(case, f"{label}.turn{i}.wire", nb <= 2048, {"delta_bytes": nb, "engine_bytes": a["gw_ms"]["engine_body_bytes"], "prompt_len": a["token_len"]})
                lease = a["lease_id"]

        # 3. ttl_expired
        case = "3_ttl_expired"
        print(f"[{case}]", flush=True)
        sid, _ = self.session("ttl", wl.TOOLS, ttl_ms=400)
        st, r0, _, _ = self.chat({"session_id": sid, "mode": "full", "messages": states[0]})
        lease = r0["agent_session"]["lease_id"]
        time.sleep(0.65)
        st, r, _, _ = self.chat({"session_id": sid, "mode": "delta", "parent_lease": lease, "messages": deltas[0]})
        self.record(case, "expired_status409", st == 409, {"status": st})
        self.record(case, "expired_state", (r.get("agent_session") or {}).get("state") == "parent_expired" and (r.get("agent_session") or {}).get("reason") == "ttl_expired", r.get("agent_session"))
        self.record(case, "expired_action", (r.get("agent_session") or {}).get("action") == "full_resend", r.get("agent_session"))
        st, r1, _, _ = self.chat({"session_id": sid, "mode": "full", "messages": states[1]})
        self.record(case, "full_resend_200", st == 200, {"status": st})
        if st == 200:
            self.compare_agent(case, "full_resend", direct_states[1], r1["agent_session"], r1)
            lease2 = r1["agent_session"]["lease_id"]
            st, r2, _, _ = self.chat({"session_id": sid, "mode": "delta", "parent_lease": lease2, "messages": deltas[1]})
            self.record(case, "after_resend_delta_200", st == 200, {"status": st})
            if st == 200:
                self.compare_agent(case, "after_resend_delta", direct_states[2], r2["agent_session"], r2)

        # 4. base_mismatch
        case = "4_base_mismatch"
        print(f"[{case}]", flush=True)
        sid, _ = self.session("base", wl.TOOLS)
        st, r0, _, _ = self.chat({"session_id": sid, "mode": "full", "messages": states[0]})
        a0 = r0["agent_session"]
        lease = a0["lease_id"]
        st, r, _, _ = self.chat({"session_id": sid, "mode": "delta", "parent_lease": lease, "messages": deltas[0], "base_token_len": a0["token_len"] + 1})
        self.record(case, "wrong_len_412", st == 412, {"status": st})
        self.record(case, "wrong_len_state", (r.get("agent_session") or {}).get("state") == "base_mismatch", r.get("agent_session"))
        st, r, _, _ = self.chat({"session_id": sid, "mode": "delta", "parent_lease": lease, "messages": deltas[0], "base_sha256": "0" * 64})
        self.record(case, "wrong_sha_412", st == 412, {"status": st})
        st, lp, _, _ = self.gw("GET", f"/v1/agent/leases/{lease}")
        lease_sha = lp.get("token_sha256")
        st2, r2, _, _ = self.chat({"session_id": sid, "mode": "delta", "parent_lease": lease, "messages": deltas[0], "base_token_len": a0["token_len"], "base_sha256": lease_sha})
        self.record(case, "correct_base_200", st2 == 200, {"status": st2, "lease_sha": lease_sha})
        if st2 == 200:
            self.compare_agent(case, "correct_base", direct_states[1], r2["agent_session"], r2)

        # 5. template_change
        case = "5_template_change"
        print(f"[{case}]", flush=True)
        sid, _ = self.session("tmpl", wl.TOOLS)
        st, r0, _, _ = self.chat({"session_id": sid, "mode": "full", "messages": states[0]})
        lease = r0["agent_session"]["lease_id"]
        st, c, _, _ = self.gw("POST", "/__control/template_kwargs", {"template_kwargs": {"enable_thinking": True}})
        self.record(case, "control_set", st == 200, {"status": st})
        st, r, _, _ = self.chat({"session_id": sid, "mode": "delta", "parent_lease": lease, "messages": deltas[0]})
        self.record(case, "old_lease_409", st == 409, {"status": st, "resp": str(r)[:200]})
        self.record(case, "old_lease_state", (r.get("agent_session") or {}).get("state") == "template_changed", r.get("agent_session"))
        d_true = direct_full(args, states[1], wl.TOOLS, MAX_TOKENS, template_kwargs={"enable_thinking": True})
        st, r1, _, _ = self.chat({"session_id": sid, "mode": "full", "messages": states[1]})
        self.record(case, "resync_true_200", st == 200, {"status": st, "resp": str(r1)[:200]})
        if st == 200:
            self.compare_agent(case, "resync_true", d_true, r1["agent_session"], r1)
            lease_true = r1["agent_session"]["lease_id"]
            st, r, _, _ = self.gw("POST", "/__control/template_kwargs", {"template_kwargs": {"enable_thinking": False}})
            st, r, _, _ = self.chat({"session_id": sid, "mode": "delta", "parent_lease": lease_true, "messages": deltas[1]})
            self.record(case, "true_lease_after_restore_409", st == 409, {"status": st})
            st, r2, _, _ = self.chat({"session_id": sid, "mode": "full", "messages": states[2]})
            self.record(case, "resync_false_200", st == 200, {"status": st})
            if st == 200:
                self.compare_agent(case, "resync_false", direct_states[2], r2["agent_session"], r2)
        else:
            self.gw("POST", "/__control/template_kwargs", {"template_kwargs": {"enable_thinking": False}})

        # 6. tools_change
        case = "6_tools_change"
        print(f"[{case}]", flush=True)
        sid, _ = self.session("tools", wl.TOOLS)
        st, r0, _, _ = self.chat({"session_id": sid, "mode": "full", "messages": states[0]})
        lease = r0["agent_session"]["lease_id"]
        st, r, _, _ = self.chat({"session_id": sid, "mode": "delta", "parent_lease": lease, "messages": deltas[0]})
        self.record(case, "delta_without_tools_uses_session", st == 200, {"status": st})
        if st == 200:
            self.compare_agent(case, "delta_session_tools", direct_states[1], r["agent_session"], r)
            lease = r["agent_session"]["lease_id"]
        new_tools = list(wl.TOOLS) + [{
            "type": "function",
            "function": {
                "name": "grep",
                "description": "Search for a pattern in the repository.",
                "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"]},
            },
        }]
        st, r, _, _ = self.chat({"session_id": sid, "mode": "delta", "parent_lease": lease, "messages": deltas[1], "tools": new_tools, "tool_choice": "auto"})
        self.record(case, "changed_tools_409", st == 409, {"status": st})
        self.record(case, "changed_tools_state", (r.get("agent_session") or {}).get("state") == "template_changed", r.get("agent_session"))
        st, r, _, _ = self.chat({"session_id": sid, "mode": "full", "messages": states[2], "tools": new_tools, "tool_choice": "auto"})
        self.record(case, "resync_new_tools_200", st == 200, {"status": st, "resp": str(r)[:200]})
        if st == 200:
            d_new = direct_full(args, states[2], new_tools, MAX_TOKENS)
            self.compare_agent(case, "resync_new_tools", d_new, r["agent_session"], r)

        # 7. invalid_deltas
        case = "7_invalid_deltas"
        print(f"[{case}]", flush=True)
        sid, _ = self.session("invalid", wl.TOOLS)
        st, r0, _, _ = self.chat({"session_id": sid, "mode": "full", "messages": states[0]})
        lease = r0["agent_session"]["lease_id"]
        bad_cases = [
            ("starts_tool", [deltas[0][1]]),
            ("ends_assistant", [deltas[0][0]]),
            ("has_system", [{"role": "system", "content": "x"}]),
            ("empty", []),
        ]
        for nm, msgs in bad_cases:
            st, r, _, _ = self.chat({"session_id": sid, "mode": "delta", "parent_lease": lease, "messages": msgs})
            self.record(case, f"{nm}_400", st == 400, {"status": st, "resp": str(r)[:200]})
        st, r, _, _ = self.chat({"session_id": sid, "mode": "delta", "parent_lease": lease, "messages": deltas[0]})
        self.record(case, "lease_still_valid", st == 200, {"status": st})
        if st == 200:
            self.compare_agent(case, "valid_after_invalid", direct_states[1], r["agent_session"], r)

        # 8. context_overflow
        case = "8_context_overflow"
        print(f"[{case}]", flush=True)
        sid, _ = self.session("ctx", wl.TOOLS)
        st, r0, _, _ = self.chat({"session_id": sid, "mode": "full", "messages": states[0]})
        lease = r0["agent_session"]["lease_id"]
        st, r, _, _ = self.chat({"session_id": sid, "mode": "delta", "parent_lease": lease, "messages": deltas[0], "max_tokens": 40960})
        self.record(case, "overflow_413", st == 413, {"status": st})
        self.record(case, "overflow_state", (r.get("agent_session") or {}).get("state") == "context_overflow", r.get("agent_session"))
        st, r, _, _ = self.chat({"session_id": sid, "mode": "delta", "parent_lease": lease, "messages": deltas[0], "max_tokens": MAX_TOKENS})
        self.record(case, "lease_still_valid_after_413", st == 200, {"status": st})

        # 9. fork_branches
        case = "9_fork_branches"
        print(f"[{case}]", flush=True)
        sid, _ = self.session("fork", wl.TOOLS)
        st, r0, _, _ = self.chat({"session_id": sid, "mode": "full", "messages": states[0]})
        lease0 = r0["agent_session"]["lease_id"]
        st, r1, _, _ = self.chat({"session_id": sid, "mode": "delta", "parent_lease": lease0, "messages": deltas[0]})
        lease1 = r1["agent_session"]["lease_id"]
        st, r2, _, _ = self.chat({"session_id": sid, "mode": "delta", "parent_lease": lease1, "messages": deltas[1]})
        lease2 = r2["agent_session"]["lease_id"]
        n1 = len(states[1])
        st, fk, _, _ = self.gw("POST", f"/v1/agent/leases/{lease2}/fork", {"message_idx": n1})
        self.record(case, "fork_status", st == 200, {"status": st, "resp": str(fk)[:200]})
        if st == 200:
            lf = fk["lease_id"]
            st, rf, _, _ = self.chat({"session_id": sid, "mode": "delta", "parent_lease": lf, "messages": deltas[1]})
            self.record(case, "fork_branch_delta_200", st == 200, {"status": st})
            if st == 200:
                self.compare_agent(case, "fork_branch", direct_states[2], rf["agent_session"], rf)
            # main branch still valid: append delta3
            st, rm, _, _ = self.chat({"session_id": sid, "mode": "delta", "parent_lease": lease2, "messages": deltas[2]})
            self.record(case, "main_branch_delta_200", st == 200, {"status": st})
            if st == 200:
                self.compare_agent(case, "main_branch", direct_states[3], rm["agent_session"], rm)
        st, fk, _, _ = self.gw("POST", f"/v1/agent/leases/{lease2}/fork", {"message_idx": 0})
        self.record(case, "fork_bad_idx_400", st == 400, {"status": st})

        # 10. mutation_resync
        case = "10_mutation_resync"
        print(f"[{case}]", flush=True)
        sid, _ = self.session("mut", wl.TOOLS)
        st, r0, _, _ = self.chat({"session_id": sid, "mode": "full", "messages": states[0]})
        lease0 = r0["agent_session"]["lease_id"]
        st, r1, _, _ = self.chat({"session_id": sid, "mode": "delta", "parent_lease": lease0, "messages": deltas[0]})
        compacted = [states[0][0], {"role": "user", "content": "Compacted summary: earlier tool output indicated the dispatch table version mismatch; continue from the latest check."}] + wl.clone_messages(deltas[1])
        d_comp = direct_full(args, compacted, wl.TOOLS, MAX_TOKENS)
        st, rc, _, _ = self.chat({"session_id": sid, "mode": "full", "messages": compacted})
        self.record(case, "resync_200", st == 200, {"status": st})
        if st == 200:
            self.compare_agent(case, "resync", d_comp, rc["agent_session"], rc)
            lc = rc["agent_session"]["lease_id"]
            d_comp2 = direct_full(args, compacted + deltas[2], wl.TOOLS, MAX_TOKENS)
            st, rd, _, _ = self.chat({"session_id": sid, "mode": "delta", "parent_lease": lc, "messages": deltas[2]})
            self.record(case, "delta_after_resync_200", st == 200, {"status": st})
            if st == 200:
                self.compare_agent(case, "delta_after_resync", d_comp2, rd["agent_session"], rd)

        # 11. hints_release
        case = "11_hints_release"
        print(f"[{case}]", flush=True)
        sid, _ = self.session("hints", wl.TOOLS)
        st, r0, _, _ = self.chat({"session_id": sid, "mode": "full", "messages": states[0]})
        lease = r0["agent_session"]["lease_id"]
        st, h, _, _ = self.gw("POST", f"/v1/agent/leases/{lease}/hints", {"ttl_ms": 2000, "expected_next_ms": [800, 3000], "priority": "interactive", "tool": {"name": "bash", "expected_ms": 1200}})
        self.record(case, "hints_200", st == 200, {"status": st})
        self.record(case, "hints_stored", (h.get("hints") or {}).get("ttl_ms") == 2000 and (h.get("hints") or {}).get("expected_next_ms") == [800, 3000], h)
        st, h2, _, _ = self.gw("POST", f"/v1/agent/leases/{lease}/hints", {"ttl_ms": 999999999})
        self.record(case, "hints_clamped", st == 200 and (h2.get("hints") or {}).get("ttl_ms") == args.max_hint_ttl_ms, {"status": st, "hints": h2.get("hints")})
        st, h3, _, _ = self.gw("POST", f"/v1/agent/leases/{lease}/hints", {"release": True})
        self.record(case, "release_200", st == 200 and h3.get("state") == "released", {"status": st, "resp": h3})
        st, r, _, _ = self.chat({"session_id": sid, "mode": "delta", "parent_lease": lease, "messages": deltas[0]})
        self.record(case, "released_lease_409", st == 409 and (r.get("agent_session") or {}).get("reason") == "released", {"status": st, "agent_session": r.get("agent_session")})
        st, r2, _, _ = self.chat({"session_id": sid, "mode": "full", "messages": states[1]})
        self.record(case, "full_resync_after_release_200", st == 200, {"status": st})

        # 12. delete_session
        case = "12_delete_session"
        print(f"[{case}]", flush=True)
        sid, _ = self.session("del", wl.TOOLS)
        st, r0, _, _ = self.chat({"session_id": sid, "mode": "full", "messages": states[0]})
        lease = r0["agent_session"]["lease_id"]
        st, d, _, _ = self.gw("DELETE", f"/v1/agent/sessions/{sid}")
        self.record(case, "delete_200", st == 200 and d.get("closed") is True, {"status": st, "resp": str(d)[:200]})
        self.record(case, "engine_close_200", (d.get("engine_close") or [None])[0] == 200, {"engine_close": d.get("engine_close")})
        st, r, _, _ = self.chat({"session_id": sid, "mode": "delta", "parent_lease": lease, "messages": deltas[0]})
        self.record(case, "delta_after_delete_409", st == 409, {"status": st})
        st, _, _, _ = self.gw("GET", f"/v1/agent/sessions/{sid}")
        self.record(case, "get_after_delete_404", st == 404, {"status": st})

        # 13. streaming_delta
        case = "13_streaming_delta"
        print(f"[{case}]", flush=True)
        sid, _ = self.session("stream", wl.TOOLS)
        st, r0, _, _ = self.chat({"session_id": sid, "mode": "full", "messages": states[0]})
        lease = r0["agent_session"]["lease_id"]
        d1 = direct_states[1]
        st, stream_obj, ms, nb = self.stream_chat({"session_id": sid, "mode": "delta", "parent_lease": lease, "messages": deltas[0], "temperature": 0.0, "max_tokens": MAX_TOKENS, "stream": True})
        self.record(case, "stream_status", st == 200, {"status": st, "resp": str(stream_obj)[:300] if st != 200 else ""})
        if st == 200:
            self.record(case, "stream_content", stream_obj["content"] == d1["content"], {"stream": stream_obj["content"], "direct": d1["content"]})
            self.record(case, "stream_tool_calls", stream_obj["tool_calls"] == d1["tool_calls"], {"stream": stream_obj["tool_calls"], "direct": d1["tool_calls"]})
            self.record(case, "stream_finish", stream_obj["finish_reason"] == d1["finish_reason"], {"stream": stream_obj["finish_reason"], "direct": d1["finish_reason"]})
            a = stream_obj.get("agent_session") or {}
            self.record(case, "stream_meta_ok", a.get("state") == "ok" and a.get("lease_id"), a)
            self.record(case, "stream_prompt_tokens", a.get("prompt_tokens") == d1["usage"]["prompt_tokens"], {"stream": a.get("prompt_tokens"), "direct": d1["usage"]["prompt_tokens"]})
            self.record(case, "stream_saw_done", stream_obj.get("saw_done") is True, {"saw_done": stream_obj.get("saw_done")})

        # 14. long_context_4k
        case = "14_long_context_4k"
        print(f"[{case}]", flush=True)
        l_init, l_deltas, l_meta = wl.build_initial_and_deltas(tok, 4096, kw, wl.TOOLS, n_deltas=2, delta_result_tokens=200)
        l_states = [l_init, l_init + l_deltas[0], l_init + l_deltas[0] + l_deltas[1]]
        d_l0 = direct_full(args, l_states[0], wl.TOOLS, MAX_TOKENS)
        d_l1 = direct_full(args, l_states[1], wl.TOOLS, MAX_TOKENS)
        self.record(case, "workload_len", 4000 <= d_l0["usage"]["prompt_tokens"] <= 4600, {"initial_prompt_tokens": d_l0["usage"]["prompt_tokens"], "meta": l_meta})
        sid, _ = self.session("long4k", wl.TOOLS)
        st, r0, ms0, nb0 = self.chat({"session_id": sid, "mode": "full", "messages": l_states[0]})
        self.record(case, "full_status", st == 200, {"status": st})
        if st == 200:
            self.compare_agent(case, "full", d_l0, r0["agent_session"], r0)
            lease = r0["agent_session"]["lease_id"]
            st, r1, ms1, nb1 = self.chat({"session_id": sid, "mode": "delta", "parent_lease": lease, "messages": l_deltas[0]})
            self.record(case, "delta_status", st == 200, {"status": st})
            if st == 200:
                a = r1["agent_session"]
                self.compare_agent(case, "delta", d_l1, a, r1)
                gm = a["gw_ms"]
                self.record(case, "delta_strict_timing", a.get("strict_verified") is True and gm.get("stitch_ms") is not None and gm.get("strict_verify_ms") is not None,
                            {"stitch_ms": gm.get("stitch_ms"), "strict_verify_ms": gm.get("strict_verify_ms"), "delta_bytes": nb1, "engine_bytes": gm.get("engine_body_bytes")})

    def stream_chat(self, body):
        """Stream through gateway; assemble content/tool_calls + meta chunk."""
        b = dict(body)
        raw = json.dumps(b, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        conn = http.client.HTTPConnection("127.0.0.1", self.args.port, timeout=900)
        conn.request("POST", "/v1/agent/chat/completions", body=raw, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            data = resp.read()
            conn.close()
            try:
                return resp.status, json.loads(data), 0, len(raw)
            except Exception:  # noqa: BLE001
                return resp.status, {"_raw": data[:500].decode("utf-8", "replace")}, 0, len(raw)
        content_parts = []
        tool_calls = []
        finish = None
        meta = None
        saw_done = False
        usage = None
        try:
            while True:
                line = resp.readline()
                if not line:
                    break
                s = line.decode("utf-8", "replace").strip()
                if not s.startswith("data:"):
                    continue
                p = s[5:].strip()
                if p == "[DONE]":
                    saw_done = True
                    break
                try:
                    obj = json.loads(p)
                except Exception:  # noqa: BLE001
                    continue
                if obj.get("agent_session"):
                    meta = obj["agent_session"]
                if obj.get("usage"):
                    usage = obj["usage"]
                for ch in obj.get("choices") or []:
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]
                    delta = ch.get("delta") or {}
                    if delta.get("content"):
                        content_parts.append(delta["content"])
                    if delta.get("tool_calls"):
                        for tc in delta["tool_calls"]:
                            idx = tc.get("index", 0)
                            while len(tool_calls) <= idx:
                                tool_calls.append({"name": None, "arguments": ""})
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                tool_calls[idx]["name"] = fn["name"]
                            if fn.get("arguments"):
                                tool_calls[idx]["arguments"] += fn["arguments"]
        finally:
            conn.close()
        return 200, {
            "content": "".join(content_parts),
            "tool_calls": tool_calls,
            "finish_reason": finish,
            "agent_session": meta,
            "usage": usage,
            "saw_done": saw_done,
        }, 0, len(raw)


def start_gateway(args, log_path):
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ags_gateway.py")
    cmd = [
        sys.executable, script,
        "--listen", f"127.0.0.1:{args.port}",
        "--upstream", f"http://{args.upstream_host}:{args.upstream_port}",
        "--tokenizer", args.tokenizer,
        "--model", args.model,
        "--log", log_path,
        "--strict-verify",
        "--echo",
        "--max-context", str(args.max_context),
        "--max-hint-ttl-ms", str(args.max_hint_ttl_ms),
    ]
    if args.engine_native_session:
        cmd.append("--engine-native-session")
    if args.engine_streaming_session:
        cmd.append("--engine-streaming-session")
    if args.engine_streaming_share_history:
        cmd.append("--engine-streaming-share-history")
    out = open(log_path + ".stdout", "ab")
    proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT)
    deadline = time.time() + 60
    while time.time() < deadline:
        try:
            st, obj, _, _ = http_req("127.0.0.1", args.port, "GET", "/health", timeout=2)
            if st == 200 and obj.get("ok"):
                return proc
        except Exception:  # noqa: BLE001
            pass
        if proc.poll() is not None:
            raise RuntimeError(f"gateway exited early rc={proc.returncode}")
        time.sleep(0.5)
    raise RuntimeError("gateway failed to become healthy")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--upstream-host", default="192.168.3.143")
    ap.add_argument("--upstream-port", type=int, default=31000)
    ap.add_argument("--tokenizer", default="scratch/tokenizer-qwen3-8b")
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--port", type=int, default=31210)
    ap.add_argument("--max-context", type=int, default=40960)
    ap.add_argument("--max-hint-ttl-ms", type=int, default=3600000)
    ap.add_argument("--engine-native-session", action="store_true")
    ap.add_argument("--engine-streaming-session", action="store_true")
    ap.add_argument("--engine-streaming-share-history", action="store_true")
    ap.add_argument("--margin-probe", action="store_true",
                    help="on output divergence, record /generate top-1/top-2 logprob margin")
    ap.add_argument("--gateway-log", default="")
    ap.add_argument("--no-spawn", action="store_true")
    args = ap.parse_args()

    out_dir = os.path.dirname(os.path.abspath(args.out_json))
    os.makedirs(out_dir, exist_ok=True)
    glog = args.gateway_log or os.path.join(out_dir, "gateway.jsonl")
    if os.path.exists(glog):
        os.remove(glog)
    proc = None
    try:
        if not args.no_spawn:
            proc = start_gateway(args, glog)
        r = GateRunner(args)
        t0 = time.time()
        r.run()
        summary = {
            "tag": "p1-lossless-gate",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "upstream": f"{args.upstream_host}:{args.upstream_port}",
            "max_tokens": MAX_TOKENS,
            "temperature": 0.0,
            "workload": getattr(r, "workload_meta", None),
            "n_checks": len(r.results),
            "n_failed": len(r.failures),
            "pass": len(r.failures) == 0,
            "elapsed_s": round(time.time() - t0, 2),
            "failures": r.failures,
            "results": r.results,
        }
        with open(args.out_json, "w") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"\n==== P1 lossless gate: {summary['n_checks']} checks, {summary['n_failed']} failed, pass={summary['pass']} ====")
        if r.failures:
            for f in r.failures:
                print(" FAIL:", json.dumps(f, ensure_ascii=False)[:800])
            sys.exit(1)
    finally:
        if proc is not None:
            try:
                proc.send_signal(signal.SIGTERM)
                proc.wait(timeout=5)
            except Exception:  # noqa: BLE001
                try:
                    proc.kill()
                except Exception:  # noqa: BLE001
                    pass


if __name__ == "__main__":
    main()
