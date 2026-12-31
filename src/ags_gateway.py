#!/usr/bin/env python3
"""AgentSession gateway: message-delta protocol, ContextLease lifecycle, engine-native session splice."""
import argparse, hashlib, http.client, json, os, secrets, signal, sys, threading, time, urllib.parse
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ags_protocol import (
    CONTRACT, DEFAULT_OUT, ENGINE_PARAMS, MAX_BODY, MAX_LEASES, MINIMAL_MSGS, MIN_TTL, PRIO_NAME, PRIO_RANK,
    PROTOCOL_VERSION, TOMB_LIMIT, ProtocolError, as_int, canonicalize_messages, clamp, contract, encode_json, fail,
    norm_prio, now_s, payload_prio, sha256_ids, sha256_json,
)
from ags_harness import (
    DEFAULT_HARNESS, SYSTEM_DEFINITION_POINTS, definition_sha256, harness_catalog, rendered_sha256,
    resolve_harness, validate_prefix_messages,
)

ARGS, LOCK, TOK_LOCK, LOG_LOCK = None, threading.RLock(), threading.Lock(), threading.Lock()
INSTANCE = secrets.token_hex(4)
STATE = {
    "sessions": {}, "leases": {}, "tombstones": OrderedDict(), "pending_closes": [], "tokenizer": None,
    "template_kwargs": {}, "template_fp": "", "tokenizer_fp": "", "gen_suffix_ids": None, "tok_prefix_cache": OrderedDict(), "templates": {},
    "direct_template_tokenize": False, "direct_template_leading_ids": [],
    "reaper": {"stop": None, "thread": None, "runs": 0, "reclaimed": 0, "closed_idle": 0},
    "stats": {"sessions_created": 0, "leases_created": 0, "leases_expired": 0,
              "reclaims": {"ttl_expired": 0, "budget_evicted": 0, "session_closed": 0}, "engine_opens": 0,
              "engine_closes": 0, "engine_close_failures": 0, "budget_evictions": 0, "budget_rejections": 0, "orphans_closed": 0},
    "config": {"max_context": 40960, "session_ttl_ms": 300000, "max_hint_ttl_ms": 3600000},
}
def log_rec(rec):
    if not ARGS.log:
        return
    t = rec.get("_t", now_s())
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t)) + f".{int((t % 1) * 1000):03d}", **rec}
    with LOG_LOCK:
        os.makedirs(os.path.dirname(ARGS.log) or ".", exist_ok=True)
        with open(ARGS.log, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def upstream_post(path, obj, timeout=900):
    u = urllib.parse.urlparse(ARGS.upstream)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    try:
        conn.request("POST", path, body=encode_json(obj), headers={"Content-Type": "application/json"})
        r = conn.getresponse()
        return r.status, r.read()
    finally:
        conn.close()


def tokenizer_fp(tok_dir):
    h = hashlib.sha256()
    for fn in ("tokenizer.json", "tokenizer_config.json", "config.json", "vocab.json", "merges.txt"):
        p = os.path.join(tok_dir, fn)
        if os.path.exists(p):
            h.update(fn.encode())
            with open(p, "rb") as f:
                h.update(f.read())
    return h.hexdigest()


def template_fp(tok_dir, kw):
    return hashlib.sha256((tokenizer_fp(tok_dir) + json.dumps({"template_kwargs": kw}, sort_keys=True)).encode()).hexdigest()


def tools_fp(tools, tc):
    return sha256_json({"tools": tools if tools else None, "tool_choice": tc})


def template_tools_for(tools, tc):
    if not tools or tc == "none":
        return None
    if isinstance(tc, dict):
        name = (tc.get("function") or {}).get("name")
        if name:
            return [t for t in tools if ((t.get("function") or {}).get("name") == name)] or None
    return tools


def normalize_messages(messages):
    out = []
    for msg in messages:
        if not isinstance(msg, dict) or not isinstance(msg.get("role"), str):
            raise ValueError("each message must be an object with a string role")
        m = dict(msg)
        if m.get("content") is None:
            m["content"] = ""
        if isinstance(m.get("content"), list):
            raise ValueError("list content is not supported (text-only)")
        if not isinstance(m.get("content"), str):
            raise ValueError("message content must be a string")
        if m["role"] == "assistant" and isinstance(m.get("tool_calls"), list):
            tcs = []
            for tc in m["tool_calls"]:
                if not isinstance(tc, dict):
                    raise ValueError("tool_calls entries must be objects")
                tc2 = dict(tc)
                fn = tc2.get("function")
                if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                    fn2 = dict(fn)
                    try:
                        fn2["arguments"] = json.loads(fn["arguments"])
                    except json.JSONDecodeError as e:
                        raise ValueError(f"invalid assistant tool_call arguments JSON: {e}")
                    tc2["function"] = fn2
                tcs.append(tc2)
            m["tool_calls"] = tcs
        out.append(m)
    return out


def encode_messages(messages, tools, tc, add_gen, kw, strip_injected_lead=False):
    tok = STATE["tokenizer"]
    try:
        if STATE.get("direct_template_tokenize"):
            ids = tok.apply_chat_template(
                normalize_messages(messages), tools=template_tools_for(tools, tc), tokenize=True,
                add_generation_prompt=add_gen, return_dict=False, **kw)
            if isinstance(ids, dict):
                ids = ids.get("input_ids")
            ids = list(ids)
            if strip_injected_lead:
                lead = STATE.get("direct_template_leading_ids") or []
                if lead and len(ids) >= len(lead) and ids[:len(lead)] == lead:
                    ids = ids[len(lead):]
            return ids
        text = tok.apply_chat_template(
            normalize_messages(messages), tools=template_tools_for(tools, tc), tokenize=False,
            add_generation_prompt=add_gen, return_dict=False, **kw)
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"chat template render failed: {e}")
    return tok.encode(text, add_special_tokens=False)


def encode_messages_pair(messages, tools, tc, tk, strip_injected_lead=False):
    sfx = STATE.get("gen_suffix_ids")
    prompt_ids = encode_messages(messages, tools, tc, True, tk, strip_injected_lead=strip_injected_lead)
    if sfx and len(prompt_ids) > len(sfx) and prompt_ids[-len(sfx):] == sfx:
        return prompt_ids, prompt_ids[:-len(sfx)]
    return prompt_ids, encode_messages(messages, tools, tc, False, tk, strip_injected_lead=strip_injected_lead)


def encode_full_prompt(messages, tools, tc, tk):
    strict = bool(ARGS.strict_verify)
    sfx = STATE.get("gen_suffix_ids")
    n_sys = 0
    while n_sys < len(messages) and messages[n_sys].get("role") == "system":
        n_sys += 1
    if strict or len(messages) <= n_sys or n_sys == 0 or getattr(ARGS, "no_token_prefix_cache", False):
        return encode_messages_pair(messages, tools, tc, tk)
    sys_msgs, rest = messages[:n_sys], messages[n_sys:]
    key = sha256_json({"fp": STATE["template_fp"], "tok": STATE["tokenizer_fp"], "tools": tools_fp(tools, tc), "kw": tk,
                       "sys": normalize_messages(sys_msgs)})
    cache = STATE["tok_prefix_cache"]
    entry = cache.get(key)
    if entry is not None:
        cache.move_to_end(key)
        rem_prompt = encode_messages(rest, None, "auto", True, tk, strip_injected_lead=True)
        rem_closed = rem_prompt[:-len(sfx)] if (sfx and len(rem_prompt) > len(sfx) and rem_prompt[-len(sfx):] == sfx) else encode_messages(rest, None, "auto", False, tk, strip_injected_lead=True)
        return list(entry) + rem_prompt, list(entry) + rem_closed
    prompt_ids, closed_ids = encode_messages_pair(messages, tools, tc, tk)
    sys_closed = encode_messages(sys_msgs, tools, tc, False, tk)
    rem_prompt = encode_messages(rest, None, "auto", True, tk, strip_injected_lead=True)
    if list(sys_closed) + rem_prompt == prompt_ids:
        cache[key] = list(sys_closed)
        while len(cache) > 32:
            cache.popitem(last=False)
    return prompt_ids, closed_ids


def refresh_suffix():
    def suffix_for(messages, tools=None, tc="auto"):
        p = encode_messages(messages, tools, tc, True, STATE["template_kwargs"])
        c = encode_messages(messages, tools, tc, False, STATE["template_kwargs"])
        if len(p) > len(c) and p[: len(c)] == c:
            return p[len(c):]
        return None

    probe_tools = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}]
    probes = [
        ([{"role": "user", "content": "x"}], None, "auto"),
        ([{"role": "system", "content": "s"}, {"role": "user", "content": "x"}], probe_tools, "auto"),
        ([{"role": "user", "content": "x"},
          {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function",
                                                               "function": {"name": "read", "arguments": {}}}]},
          {"role": "tool", "tool_call_id": "c1", "content": "ok"}], probe_tools, "auto"),
    ]
    try:
        suffixes = []
        with TOK_LOCK:
            for messages, tools, tc in probes:
                suffixes.append(suffix_for(messages, tools, tc))
        STATE["gen_suffix_ids"] = suffixes[0] if suffixes[0] and all(s == suffixes[0] for s in suffixes) else None
    except Exception:
        STATE["gen_suffix_ids"] = None


def new_session(sid, ttl_ms, payload, reuse=False):
    now, prio = now_s(), payload_prio(payload)
    eng_sid = f"ags-{sid}-r{secrets.token_hex(3)}" if reuse else f"ags-{sid}"
    return {
        "session_id": sid, "created_at": now, "last_activity_at": now, "default_ttl_ms": ttl_ms,
        "keepalive_deadline": now + ttl_ms / 1000.0, "priority": prio if prio is not None else 1, "inflight": 0,
        "protected_token_len": 0, "close_when_idle": False, "tools": payload.get("tools"),
        "tool_choice": payload.get("tool_choice") if payload.get("tool_choice") is not None else "auto",
        "template_fp": STATE["template_fp"], "tokenizer_fp": STATE["tokenizer_fp"], "engine_session_id": eng_sid,
        "engine_open": False, "engine_epoch": 0, "engine_turn_count": 0, "engine_lock": threading.Lock(),
        "lease_ids": [], "latest_lease_id": None, "state": "active", "client_info": payload.get("client_info"),
        "stats": {"requests": 0, "delta_requests": 0, "full_requests": 0, "errors": 0, "total_prompt_tokens": 0,
                  "total_cached_tokens": 0, "total_fresh_tokens": 0, "bytes_in": 0, "bytes_engine": 0}}


def active_leases(session, now):
    return [l for l in (STATE["leases"].get(i) for i in session["lease_ids"])
            if l and l["status"] == "active" and now < l["expires_at"]]


def keepalive_deadline(session, now):
    d = session["last_activity_at"] + session["default_ttl_ms"] / 1000.0
    for lid in session["lease_ids"]:
        l = STATE["leases"].get(lid)
        if l and l["status"] == "active":
            d = max(d, l["expires_at"])
    return d


def touch(session, now=None):
    now = now_s() if now is None else now
    session["last_activity_at"] = now
    session["keepalive_deadline"] = keepalive_deadline(session, now)


def protected_tokens(session):
    return int(session.get("protected_token_len") or 0) if session.get("engine_open") else 0


def tombstone_copy(session, sid, reason, now, expired):
    prio = norm_prio(session.get("priority"))
    return {"session_id": sid, "reason": reason, "at": round(now, 3), "reclaimed_at": round(now, 3),
            "leases_expired": expired, "priority": PRIO_NAME.get(prio, "normal"), "protected_tokens": protected_tokens(session),
            "tools": session.get("tools"), "tool_choice": session.get("tool_choice", "auto"),
            "default_ttl_ms": session.get("default_ttl_ms"), "session_priority": prio}


def add_tombstone(sid, session, reason, now, expired):
    STATE["tombstones"][sid] = tombstone_copy(session, sid, reason, now, expired)
    STATE["tombstones"].move_to_end(sid)
    while len(STATE["tombstones"]) > TOMB_LIMIT:
        STATE["tombstones"].popitem(last=False)


def journal_write():
    path = getattr(ARGS, "session_journal", "") if ARGS is not None else ""
    if not path:
        return
    ids = [s.get("engine_session_id") for s in STATE["sessions"].values() if s.get("engine_open")]
    ids += [p["session"].get("engine_session_id") for p in STATE["pending_closes"]]
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            f.write("".join(x + "\n" for x in sorted(set(i for i in ids if i))))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception as e:
        log_rec({"event": "journal_error", "error": repr(e)})


def synth_session(eng_sid):
    return {"engine_session_id": eng_sid, "engine_open": False, "engine_lock": threading.Lock(), "session_id": None}


def recover_orphans():
    path = getattr(ARGS, "session_journal", "") if ARGS is not None else ""
    if not path or not os.path.exists(path):
        return 0
    try:
        with open(path) as f:
            sids = sorted(set(line.strip() for line in f if line.strip()))
    except Exception as e:
        log_rec({"event": "journal_read_error", "error": repr(e)})
        return 0
    closed, failed = 0, []
    for eng_sid in sids:
        try:
            st, _ = upstream_post("/close_session", {"session_id": eng_sid}, timeout=30)
            if st == 200:
                closed += 1
            else:
                failed.append(eng_sid)
        except Exception as e:
            failed.append(eng_sid)
            log_rec({"event": "orphan_close_error", "engine_session_id": eng_sid, "error": repr(e)})
    with LOCK:
        STATE["stats"]["orphans_closed"] += closed
        for eng_sid in failed:
            STATE["pending_closes"].append({"session": synth_session(eng_sid), "sid": None, "reason": "orphan_recovery", "attempts": 0})
        journal_write()
    log_rec({"event": "orphan_recovery", "found": len(sids), "closed": closed, "failed": len(failed)})
    return closed


def expected_stale(session, now):
    for lid in reversed(session["lease_ids"]):
        lease = STATE["leases"].get(lid)
        if lease and lease["status"] == "active":
            en = (lease.get("hints") or {}).get("expected_next_ms")
            hi = float(en[1]) if isinstance(en, list) and len(en) == 2 else (float(en) if isinstance(en, (int, float)) else None)
            return hi is not None and now > session["last_activity_at"] + hi / 1000.0 + max(0.5, hi / 1000.0)
    return False


def victim_score(session, now):
    return (0 if not active_leases(session, now) else 1, session.get("priority", 1),
            0 if expected_stale(session, now) else 1, session.get("last_activity_at", 0),
            session.get("created_at", 0), session.get("session_id", ""))


def reclaim_session(session, reason, now):
    sid = session["session_id"]
    if session.get("state") != "active" or session.get("inflight", 0) > 0:
        return None
    expired = 0
    for lid in session["lease_ids"]:
        lease = STATE["leases"].pop(lid, None)
        if lease and lease["status"] == "active":
            lease["status"], lease["expires_at"] = "expired", now
            expired += 1
    session["lease_ids"], session["state"] = [], "reclaiming"
    STATE["sessions"].pop(sid, None)
    drop_templates_for_session_locked(sid)
    add_tombstone(sid, session, reason, now, expired)
    return {"session": session, "sid": sid, "reason": reason, "leases_expired": expired}


def drop_templates_for_session_locked(sid):
    for tid in [k for k, v in STATE["templates"].items() if v.get("session_id") == sid]:
        STATE["templates"].pop(tid, None)


def close_items(items):
    for item in items:
        if not item:
            continue
        session, sid, reason = item["session"], item["sid"], item["reason"]
        protected_before = session.get("protected_token_len", 0)
        with session["engine_lock"]:
            status, _ = engine_close(session)
        with LOCK:
            session["protected_token_len"], session["state"] = 0, "closed"
            STATE["stats"]["reclaims"][reason] = STATE["stats"]["reclaims"].get(reason, 0) + 1
            if reason == "budget_evicted":
                STATE["stats"]["budget_evictions"] += 1
            if status != 200:
                STATE["stats"]["engine_close_failures"] += 1
                enqueue_pending_close_locked(session.get("engine_session_id"), sid, reason)
            journal_write()
        log_rec({"event": "session_reclaim", "session_id": sid, "reason": reason, "engine_session_id": session.get("engine_session_id"),
                 "engine_close_status": status, "leases_expired": item.get("leases_expired", 0),
                 "priority": session.get("priority"), "protected_tokens_before": protected_before})


def enforce_budget(now, current_sid, needed_tokens):
    budget, max_sess = int(ARGS.protected_token_budget or 0), int(ARGS.max_active_sessions or 0)
    if budget <= 0 and max_sess <= 0:
        return []
    current = STATE["sessions"].get(current_sid)
    if current is None:
        return []
    cur = max(protected_tokens(current), int(needed_tokens or 0))
    if budget > 0 and cur > budget:
        STATE["stats"]["budget_rejections"] += 1
        fail(413, "budget_exceeded", f"request needs ~{cur} protected tokens > protected budget {budget}",
             "protected_budget_exceeded", "reduce_context_or_increase_budget", needed_tokens=cur, budget_tokens=budget)
    others = [s for s in STATE["sessions"].values() if s["session_id"] != current_sid and s.get("state") == "active" and s.get("engine_open")]
    tokens, count = cur + sum(protected_tokens(s) for s in others), 1 + len(others)
    chosen = []
    for s in sorted([x for x in others if x.get("inflight", 0) == 0], key=lambda x: victim_score(x, now)):
        if not ((budget > 0 and tokens > budget) or (max_sess > 0 and count > max_sess)):
            break
        chosen.append(s)
        tokens -= protected_tokens(s)
        count -= 1
    if (budget > 0 and tokens > budget) or (max_sess > 0 and count > max_sess):
        STATE["stats"]["budget_rejections"] += 1
        fail(429, "budget_busy", "protected budget exhausted: all other engine sessions are in flight",
             "budget_sessions_inflight", "retry", needed_tokens=cur, budget_tokens=budget, max_active_sessions=max_sess)
    return [reclaim_session(v, "budget_evicted", now) for v in chosen]


def sweep_expired(now):
    n = 0
    for lease in STATE["leases"].values():
        if lease["status"] == "active" and now >= lease["expires_at"]:
            lease["status"], n = "expired", n + 1
    STATE["stats"]["leases_expired"] += n
    return n


def reap_once(now=None):
    now = now_s() if now is None else now
    with LOCK:
        STATE["reaper"]["runs"] += 1
        expired, grace = sweep_expired(now), float(ARGS.reclaim_grace_ms or 0) / 1000.0
        reclaim_items, close_idle = [], []
        for sid, session in list(STATE["sessions"].items()):
            if session.get("state") != "active" or session.get("inflight", 0) > 0:
                continue
            if now >= keepalive_deadline(session, now) + grace:
                item = reclaim_session(session, "ttl_expired", now)
                if item:
                    reclaim_items.append(item)
                    continue
            if session.get("close_when_idle") and not active_leases(session, now):
                session["close_when_idle"] = False
                close_idle.append(session)
        pending, STATE["pending_closes"] = list(STATE["pending_closes"]), []
    closed_idle = 0
    for session in close_idle:
        with session["engine_lock"]:
            with LOCK:
                if session.get("inflight", 0) > 0 or active_leases(session, now_s()) or not session.get("engine_open"):
                    continue
            st, _ = engine_close(session)
            with LOCK:
                session["protected_token_len"], closed_idle = 0, closed_idle + 1
                if st != 200:
                    STATE["stats"]["engine_close_failures"] += 1
                    enqueue_pending_close_locked(session.get("engine_session_id"), session["session_id"], "idle_close")
                journal_write()
            log_rec({"event": "session_engine_close", "session_id": session["session_id"], "reason": "hints_release", "status": st})
    if reclaim_items:
        close_items(reclaim_items)
    retry_again = []
    for p in pending:
        p["attempts"] = p.get("attempts", 0) + 1
        st, _ = engine_close(p["session"])
        if st != 200:
            if p["attempts"] < 10:
                retry_again.append(p)
            else:
                with LOCK:
                    STATE["stats"]["engine_close_failures"] += 1
    with LOCK:
        if pending:
            STATE["pending_closes"].extend(retry_again)
            journal_write()
        STATE["reaper"]["reclaimed"] += len(reclaim_items)
        STATE["reaper"]["closed_idle"] += closed_idle
        return {"expired": expired, "reclaimed": len(reclaim_items), "closed_idle": closed_idle, "pending_retried": len(pending)}


def reaper_loop(stop):
    interval = max(0.02, float(ARGS.reaper_interval_ms or 1000) / 1000.0)
    while not stop.wait(interval):
        try:
            reap_once()
        except Exception as e:
            log_rec({"event": "reaper_error", "error": repr(e)})


def shutdown_cleanup():
    with LOCK:
        sessions = [s for s in STATE["sessions"].values() if s.get("engine_open")]
        pending = [p["session"] for p in STATE["pending_closes"]]
        STATE["pending_closes"] = []
    closed, failed = 0, []
    for session in sessions + pending:
        try:
            st, _ = engine_close(session)
            if st == 200:
                closed += 1
            else:
                failed.append(session.get("engine_session_id"))
        except Exception:
            failed.append(session.get("engine_session_id"))
    with LOCK:
        STATE["sessions"].clear()
        if failed and getattr(ARGS, "session_journal", ""):
            STATE["pending_closes"] = [{"session": synth_session(x), "sid": None, "reason": "shutdown", "attempts": 0} for x in failed if x]
        journal_write()
    log_rec({"event": "gateway_shutdown", "engine_sessions_closed": closed, "failed": len(failed)})
    return closed


def lease_public(lease):
    return {"lease_id": lease["lease_id"], "session_id": lease["session_id"], "parent_lease_id": lease.get("parent_lease_id"),
            "status": lease["status"], "created_at": round(lease["created_at"], 3), "expires_at": round(lease["expires_at"], 3),
            "message_count": lease["message_count"], "token_len": lease["token_len"], "token_sha256": lease["token_sha256"],
            "tools_fp": lease["tools_fp"], "hints": dict(lease["hints"]), "origin": lease.get("origin")}


def session_public(session):
    with LOCK:
        active = [lease_public(STATE["leases"][lid]) for lid in session["lease_ids"]
                  if lid in STATE["leases"] and STATE["leases"][lid]["status"] == "active"]
        return {"session_id": session["session_id"], "state": session.get("state", "active"),
                "created_at": round(session["created_at"], 3), "default_ttl_ms": session["default_ttl_ms"],
                "last_activity_at": round(session["last_activity_at"], 3),
                "keepalive_deadline": round(keepalive_deadline(session, now_s()), 3),
                "priority": PRIO_NAME.get(norm_prio(session.get("priority")), "normal"),
                "inflight": session.get("inflight", 0), "protected_token_len": protected_tokens(session),
                "close_when_idle": bool(session.get("close_when_idle", False)), "template_fp": session["template_fp"],
                "tokenizer_fp": session["tokenizer_fp"], "engine_session_id": session["engine_session_id"],
                "engine_open": session.get("engine_open", False), "n_leases_total": len(session["lease_ids"]),
                "active_leases": active, "stats": dict(session["stats"])}


def make_lease(session, parent, messages, closed_ids, tools, tc, kw, hints, origin, extra=None):
    now = now_s()
    ttl = clamp(int(hints.get("ttl_ms") if hints and hints.get("ttl_ms") is not None else session["default_ttl_ms"]), MIN_TTL, int(ARGS.max_hint_ttl_ms))
    lease = {"lease_id": "l_" + secrets.token_hex(12), "session_id": session["session_id"], "parent_lease_id": parent["lease_id"] if parent else None,
             "created_at": now, "expires_at": now + ttl / 1000.0, "messages": messages, "closed_ids": closed_ids,
             "message_count": len(messages), "token_len": len(closed_ids), "token_sha256": sha256_ids(closed_ids),
             "template_fp": STATE["template_fp"], "tokenizer_fp": STATE["tokenizer_fp"], "template_kwargs": dict(kw),
             "tools": tools, "tool_choice": tc, "tools_fp": tools_fp(tools, tc), "hints": dict(hints or {}),
             "status": "active", "origin": origin, "children": []}
    if extra:
        lease.update(extra)
    STATE["leases"][lease["lease_id"]] = lease
    STATE["stats"]["leases_created"] += 1
    session["lease_ids"].append(lease["lease_id"])
    if parent is not None:
        parent.setdefault("children", []).append(lease["lease_id"])
    while len(session["lease_ids"]) > MAX_LEASES:
        old = STATE["leases"].pop(session["lease_ids"].pop(0), None)
        if old is not None and old.get("status") == "active":
            old["status"] = "expired"
    return lease


def engine_open(session):
    with session["engine_lock"]:
        if session.get("engine_open"):
            return
        try:
            body = {"session_id": session["engine_session_id"], "capacity_of_str_len": 300000}
            if getattr(ARGS, "engine_streaming_session", False):
                body["streaming"] = True
            status, data = upstream_post("/open_session", body, timeout=30)
            if status != 200 and "streaming" in body:
                status, data = upstream_post("/open_session", {"session_id": session["engine_session_id"], "capacity_of_str_len": 300000}, timeout=30)
                session["engine_streaming"] = False
            else:
                session["engine_streaming"] = "streaming" in body and status == 200
            session["engine_open"], session["engine_open_status"] = status == 200, status
            if status != 200:
                session["engine_open_note"] = data[:200].decode("utf-8", "replace")
        except Exception as e:
            session["engine_open"], session["engine_open_note"] = False, repr(e)
        with LOCK:
            if session.get("engine_open"):
                STATE["stats"]["engine_opens"] += 1
            journal_write()


def engine_close(session):
    try:
        status, data = upstream_post("/close_session", {"session_id": session["engine_session_id"]}, timeout=30)
        with LOCK:
            session["engine_open"] = False
            if status == 200:
                STATE["stats"]["engine_closes"] += 1
            journal_write()
        return status, data[:200].decode("utf-8", "replace")
    except Exception as e:
        with LOCK:
            session["engine_open"] = False
            journal_write()
        return None, repr(e)


def enqueue_pending_close_locked(eng_sid, sid, reason):
    if not eng_sid or any(p["session"].get("engine_session_id") == eng_sid for p in STATE["pending_closes"]):
        return
    STATE["pending_closes"].append({"session": synth_session(eng_sid), "sid": sid, "reason": reason, "attempts": 0})
    journal_write()


def close_engine_tracked(session, sid, reason):
    with session["engine_lock"]:
        status, body = engine_close(session)
    if status != 200:
        with LOCK:
            enqueue_pending_close_locked(session.get("engine_session_id"), sid, reason)
    return status, body


def session_limits():
    return {"max_context": STATE["config"]["max_context"], "max_leases_per_session": MAX_LEASES,
            "ttl_ms_range": [MIN_TTL, int(ARGS.max_hint_ttl_ms)], "protected_token_budget": int(ARGS.protected_token_budget or 0),
            "max_active_sessions": int(ARGS.max_active_sessions or 0), "reclaim_grace_ms": int(ARGS.reclaim_grace_ms or 0)}


def capabilities():
    return ["message_delta", "pre_tokenized_input_ids", "fork", "hints_advisory", "engine_token_echo", "prefix_templates",
            "harness_profiles"] + (["strict_verify_local"] if ARGS.strict_verify else [])


def lifecycle_stats():
    ss = list(STATE["sessions"].values())
    return {"active_sessions": len(ss), "engine_open_sessions": sum(1 for s in ss if s.get("engine_open")),
            "protected_tokens_est": sum(protected_tokens(s) for s in ss), "protected_token_budget": int(ARGS.protected_token_budget or 0),
            "max_active_sessions": int(ARGS.max_active_sessions or 0), "tombstones": len(STATE["tombstones"]),
            "pending_closes": len(STATE["pending_closes"]), "inflight_sessions": sum(1 for s in ss if s.get("inflight", 0) > 0)}


def validate_msgs(messages, turn_last=False):
    if not isinstance(messages, list) or not messages:
        fail(400, "invalid_request", "messages must be a non-empty list", "empty_messages")
    for m in messages:
        if not isinstance(m, dict) or not isinstance(m.get("role"), str):
            fail(400, "invalid_request", "each message must be an object with a string role", "bad_message")
    if turn_last and messages[-1].get("role") not in ("user", "tool"):
        fail(400, "invalid_request", "last message role must be user or tool", "bad_last_role_full")


def prepare_delta(session, payload):
    sid, parent_id = session["session_id"], payload.get("parent_lease")
    if not parent_id:
        fail(400, "invalid_request", "delta mode requires parent_lease", "missing_parent_lease")
    if not isinstance(parent_id, str):
        fail(400, "invalid_request", "parent_lease must be a string", "bad_parent_lease")
    delta = payload.get("messages")
    if not isinstance(delta, list) or not delta:
        fail(400, "invalid_delta", "delta mode requires a non-empty messages list", "empty_delta")
    validate_msgs(delta)
    try:
        delta = canonicalize_messages(delta)
    except ValueError as e:
        fail(400, "invalid_request", str(e), "render_failed")
    first, last = delta[0].get("role"), delta[-1].get("role")
    if first == "tool":
        fail(400, "invalid_delta", "delta must not start with a tool message", "tool_lead")
    if first not in ("assistant", "user"):
        fail(400, "invalid_delta", f"delta first role must be assistant or user, got {first!r}", "bad_first_role")
    if last not in ("user", "tool"):
        fail(400, "invalid_delta", f"delta last role must be user or tool, got {last!r}", "bad_last_role")
    bad_roles = sorted({m.get("role") for m in delta} - {"assistant", "user", "tool"})
    if bad_roles:
        fail(400, "invalid_delta", f"delta contains non-appendable roles {bad_roles}; use full resync", "bad_delta_role")
    parent = STATE["leases"].get(parent_id)
    if parent is None or parent["session_id"] != sid:
        fail(409, "parent_expired", f"unknown parent lease {parent_id}", "unknown_lease")
    if parent["status"] == "released":
        fail(409, "parent_expired", f"parent lease {parent_id} was released", "released")
    if parent["status"] == "expired" or now_s() >= parent["expires_at"]:
        parent["status"] = "expired"
        fail(409, "parent_expired", f"parent lease {parent_id} expired (ttl)", "ttl_expired")
    if parent["template_fp"] != STATE["template_fp"] or parent["tokenizer_fp"] != STATE["tokenizer_fp"]:
        fail(409, "template_changed", "template/tokenizer fingerprint changed since lease creation", "template_fp_changed")
    if parent["template_kwargs"] != STATE["template_kwargs"]:
        fail(409, "template_changed", "template kwargs changed since lease creation", "template_kwargs_changed")
    if payload.get("base_token_len") is not None and as_int(payload["base_token_len"], "base_token_len") != parent["token_len"]:
        fail(412, "base_mismatch", "base_token_len does not match parent lease", "base_token_len", expected_token_len=parent["token_len"])
    if payload.get("base_sha256") is not None and payload["base_sha256"] != parent["token_sha256"]:
        fail(412, "base_mismatch", "base_sha256 does not match parent lease", "base_sha256", expected_sha256=parent["token_sha256"])
    req_tools, req_tc = parent["tools"], payload.get("tool_choice")
    req_tc = parent["tool_choice"] if req_tc is None else req_tc
    if "tools" in payload and payload["tools"] is not None:
        if tools_fp(payload["tools"], req_tc) != parent["tools_fp"]:
            fail(409, "template_changed", "tools/tool_choice changed; delta cannot represent it (use full resync)", "tools_changed")
    elif tools_fp(req_tools, req_tc) != parent["tools_fp"]:
        fail(409, "template_changed", "tool_choice changed; delta cannot represent it", "tool_choice_changed")
    tk, t0 = STATE["template_kwargs"], time.perf_counter()
    try:
        with TOK_LOCK:
            d_prompt, d_closed = encode_messages_pair(delta, None, "auto", tk, strip_injected_lead=True)
    except ValueError as e:
        fail(400, "invalid_request", str(e), "render_failed")
    t_stitch = (time.perf_counter() - t0) * 1000.0
    prompt_ids, closed_ids, all_msgs = parent["closed_ids"] + d_prompt, parent["closed_ids"] + d_closed, parent["messages"] + list(delta)
    strict, checks = bool(ARGS.strict_verify or payload.get("verify") == "strict"), None
    if strict:
        tv0 = time.perf_counter()
        try:
            with TOK_LOCK:
                fp, fc = encode_messages_pair(all_msgs, req_tools, req_tc, tk)
        except ValueError as e:
            fail(400, "invalid_request", str(e), "render_failed")
        checks = {"prompt_equal": fp == prompt_ids, "closed_equal": fc == closed_ids,
                  "full_prompt_len": len(fp), "stitched_prompt_len": len(prompt_ids)}
        if not checks["prompt_equal"] or not checks["closed_equal"]:
            def first_diff(a, b):
                for i in range(min(len(a), len(b))):
                    if a[i] != b[i]:
                        return i
                return min(len(a), len(b)) if len(a) != len(b) else -1
            checks.update(first_prompt_diff=first_diff(fp, prompt_ids), first_closed_diff=first_diff(fc, closed_ids))
            fail(409, "reconstruction_mismatch", "stitched tokens differ from full render", "strict_verify_failed", "full_resend", strict_checks=checks)
        checks["verify_ms"] = round((time.perf_counter() - tv0) * 1000.0, 3)
    return {"parent": parent, "all_messages": all_msgs, "delta_messages": delta, "prompt_ids": prompt_ids,
            "new_closed_ids": closed_ids, "tools": req_tools, "tool_choice": req_tc, "template_kwargs": tk,
            "strict": strict, "strict_checks": checks, "t_stitch_ms": round(t_stitch, 3), "origin": "delta"}


def prepare_full(session, payload):
    messages = payload.get("messages")
    validate_msgs(messages, turn_last=True)
    try:
        messages = canonicalize_messages(messages)
    except ValueError as e:
        fail(400, "invalid_request", str(e), "render_failed")
    tools = payload.get("tools") if payload.get("tools") is not None else session.get("tools")
    if tools is not None and not isinstance(tools, list):
        fail(400, "invalid_request", "tools must be a list", "bad_tools")
    tc = payload.get("tool_choice")
    tc = session.get("tool_choice", "auto") if tc is None else tc
    tk, t0 = STATE["template_kwargs"], time.perf_counter()
    try:
        with TOK_LOCK:
            prompt_ids, closed_ids = encode_full_prompt(messages, tools, tc, tk)
    except ValueError as e:
        fail(400, "invalid_request", str(e), "render_failed")
    return {"parent": None, "all_messages": list(messages), "delta_messages": None, "prompt_ids": prompt_ids,
            "new_closed_ids": closed_ids, "tools": tools, "tool_choice": tc, "template_kwargs": tk,
            "strict": bool(ARGS.strict_verify or payload.get("verify") == "strict"), "strict_checks": {"full_render": True},
            "t_stitch_ms": round((time.perf_counter() - t0) * 1000.0, 3), "origin": "full"}


def check_context(prep, payload):
    max_ctx = STATE["config"]["max_context"]
    raw = payload.get("max_tokens") if payload.get("max_tokens") is not None else payload.get("max_completion_tokens")
    max_out = DEFAULT_OUT if raw is None else as_int(raw, "max_tokens")
    if max_out < 0:
        fail(400, "invalid_request", "max_tokens must be >= 0", "bad_max_tokens")
    plen = len(prep["prompt_ids"])
    if plen >= max_ctx or plen + max_out > max_ctx:
        fail(413, "context_overflow", f"prompt_len={plen} + max_tokens={max_out} exceeds max_context={max_ctx}",
             "context_overflow", prompt_len=plen, max_context=max_ctx)


def common_prefix_len(a, b):
    for i in range(min(len(a), len(b))):
        if a[i] != b[i]:
            return i
    return min(len(a), len(b))


def native_plan(session, prep, mode):
    with LOCK:
        # Streaming engine sessions hold only their latest turn; they do not
        # need the short non-streaming epoch rotation limit.
        streaming = bool(session.get("engine_streaming"))
        max_turns = int(ARGS.native_streaming_max_turns or 0) if streaming else int(ARGS.native_session_max_turns or 0)
        suffix, parent = STATE.get("gen_suffix_ids") or [], prep.get("parent")
        can_cont = bool(mode == "delta" and parent is not None and suffix and parent.get("engine_rid")
                        and parent.get("engine_epoch") == session.get("engine_epoch") and session.get("engine_open")
                        and (max_turns <= 0 or int(session.get("engine_turn_count", 0)) < max_turns))
        if can_cont:
            parent_closed_len = len(parent["closed_ids"])
            offset = common_prefix_len(parent["closed_ids"] + suffix, prep["prompt_ids"])
            # A negative relative offset (new prompt rewinds/truncates below the parent
            # stream, e.g. agent compaction) must never continue the old native session.
            if parent_closed_len <= offset < len(prep["prompt_ids"]) and offset > 0:
                rid = "r_" + secrets.token_hex(8)
                prep.update(engine_epoch=session["engine_epoch"], engine_rid=rid, engine_input_ids=prep["prompt_ids"][offset:],
                            engine_turn_count_next=int(session.get("engine_turn_count", 0)) + 1,
                            native_rewind_resync=False)
                return {"continue": True, "rid": rid, "offset": offset, "input_ids": prep["engine_input_ids"],
                        "parent_rid": parent["engine_rid"], "engine_session_id": session["engine_session_id"],
                        "epoch": session["engine_epoch"], "old_close": False, "old_sid": None, "rollback": None}
            if offset < parent_closed_len:
                prep["native_rewind_resync"] = True
        snap = {"engine_epoch": session.get("engine_epoch", 0), "engine_session_id": session.get("engine_session_id"),
                "engine_open": bool(session.get("engine_open")), "engine_turn_count": int(session.get("engine_turn_count", 0))}
        if snap["engine_epoch"] == 0 and not snap["engine_open"] and snap["engine_turn_count"] == 0:
            new_sid, new_epoch = snap["engine_session_id"], 0
        else:
            new_epoch, new_sid = snap["engine_epoch"] + 1, f"ags-{session['session_id']}-e{snap['engine_epoch'] + 1}"
        rid = "r_" + secrets.token_hex(8)
        session.update(engine_epoch=new_epoch, engine_session_id=new_sid, engine_open=False, engine_turn_count=1)
        prep.update(engine_epoch=new_epoch, engine_rid=rid, engine_input_ids=prep["prompt_ids"], engine_turn_count_next=1)
        return {"continue": False, "rid": rid, "offset": None, "input_ids": prep["prompt_ids"], "parent_rid": None,
                "engine_session_id": new_sid, "epoch": new_epoch,
                "old_close": bool(snap["engine_open"] and snap["engine_session_id"] != new_sid),
                "old_sid": snap["engine_session_id"] if snap["engine_session_id"] != new_sid else None, "rollback": snap}


def finish_old_epoch(plan, sid):
    old_sid = plan.get("old_sid") if plan else None
    if not plan or not plan.get("old_close") or not old_sid:
        return
    dummy = {"engine_session_id": old_sid, "engine_open": True, "engine_lock": threading.Lock(), "session_id": sid}
    st, _ = engine_close(dummy)
    if st != 200:
        with LOCK:
            enqueue_pending_close_locked(old_sid, sid, "native_epoch_rotate")
    log_rec({"event": "native_engine_epoch_close", "session_id": sid, "old_engine_session_id": old_sid, "status": st})


def native_rollback(session, plan):
    if not plan or plan.get("rollback") is None:
        return
    with session["engine_lock"]:
        with LOCK:
            opened = bool(session.get("engine_open"))
        if opened:
            st, _ = engine_close(session)
            if st != 200:
                with LOCK:
                    enqueue_pending_close_locked(plan.get("engine_session_id"), session["session_id"], "native_epoch_rollback")
        with LOCK:
            session.update(plan["rollback"])
            journal_write()


def build_engine_body(prep, payload, session, engine_input, msgs_mode, echo, native=None):
    body = {"model": payload.get("model") or ARGS.model, "priority": int(session.get("priority", 1))}
    for k in ENGINE_PARAMS:
        if k in payload and payload[k] is not None:
            body[k] = payload[k]
    if "max_tokens" not in body and "max_completion_tokens" not in body:
        body["max_tokens"] = DEFAULT_OUT
    body["chat_template_kwargs"], body["stream"] = dict(prep["template_kwargs"]), bool(payload.get("stream", False))
    if prep["tools"]:
        body["tools"], body["tool_choice"] = prep["tools"], prep["tool_choice"]
    if body["stream"]:
        body["stream_options"] = {"include_usage": True}
    if native is not None:
        body["rid"] = native["rid"]
        body["session_params"] = {"id": native["engine_session_id"], **({"rid": native["parent_rid"], "offset": native["offset"]} if native.get("continue") else {})}
        if session.get("engine_streaming") and getattr(ARGS, "engine_streaming_share_history", False):
            body["session_params"]["share_history"] = True
        body["input_ids"] = native["input_ids"]
        body["messages"] = MINIMAL_MSGS if msgs_mode == "minimal" else prep["all_messages"]
    else:
        body["session_id"] = session["engine_session_id"]
        if engine_input == "input_ids":
            body["input_ids"] = prep["prompt_ids"]
            body["messages"] = MINIMAL_MSGS if msgs_mode == "minimal" else prep["all_messages"]
        else:
            body["messages"] = prep["all_messages"]
    if echo:
        body.update(return_input_ids_in_sglext=True, return_output_ids_in_sglext=True)
    return body


def extract_usage(obj):
    obj = obj or {}
    u = obj["usage"] if isinstance(obj.get("usage"), dict) else obj
    p, c = u.get("prompt_tokens"), u.get("completion_tokens")
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
    cached = u.get("cached_tokens") if cached is None else cached
    return {"prompt_tokens": p, "completion_tokens": c, "cached_tokens": cached,
            "fresh_tokens": p - cached if p is not None and cached is not None else None}


def verify_echo(resp_json, prep, echo):
    sg = resp_json.get("sglext") or {}
    out = {"engine_echo_sha256": None, "engine_echo_match": None, "output_ids_sha256": None, "output_ids": None}
    if sg.get("input_ids") is not None:
        expected = prep.get("engine_input_ids") if prep.get("engine_input_ids") is not None else prep["prompt_ids"]
        out["engine_echo_sha256"] = sha256_ids(sg["input_ids"])
        out["engine_echo_match"] = out["engine_echo_sha256"] == sha256_ids(expected)
        out["engine_echo_len"], out["engine_echo_expected_len"] = len(sg["input_ids"]), len(expected)
    elif echo:
        out.update(engine_echo_match=False, engine_echo_error="engine_response_missing_input_ids_echo")
    if sg.get("output_ids") is not None:
        out["output_ids"], out["output_ids_sha256"] = sg["output_ids"], sha256_json(sg["output_ids"])
    return out


def commit_lease(session, prep, payload, usage):
    with LOCK:
        parent, hints = prep["parent"], dict(payload.get("hints") or {})
        lease = make_lease(
            session, parent, prep["all_messages"], prep["new_closed_ids"], prep["tools"], prep["tool_choice"],
            prep["template_kwargs"], hints, prep["origin"],
            extra={"created_by": {
                "prompt_tokens": usage.get("prompt_tokens"), "cached_tokens": usage.get("cached_tokens"),
                "fresh_tokens": usage.get("fresh_tokens"),
                "appended_messages": len(prep["delta_messages"]) if prep["delta_messages"] is not None else len(prep["all_messages"]),
                "appended_tokens": len(prep["new_closed_ids"]) - (parent["token_len"] if parent else 0)}})
        if prep.get("engine_rid") is not None:
            lease["engine_epoch"], lease["engine_rid"] = prep.get("engine_epoch"), prep.get("engine_rid")
        if prep.get("engine_turn_count_next") is not None:
            session["engine_turn_count"] = prep["engine_turn_count_next"]
        STATE["tombstones"].pop(session["session_id"], None)
        session["latest_lease_id"], session["close_when_idle"] = lease["lease_id"], False
        if hints.get("priority") is not None:
            session["priority"] = norm_prio(hints["priority"])
        session["protected_token_len"] = max(len(prep["prompt_ids"]), lease["token_len"])
        session["tools"], session["tool_choice"] = prep["tools"], prep["tool_choice"]
        touch(session)
        if parent is not None and (payload.get("hints") or {}).get("release_after"):
            parent["status"], parent["expires_at"] = "released", now_s()
        return lease


def agent_session_obj(state, session, prep, lease, usage, echo, payload, meta, extra=None, engine_input=None, msgs_mode=None):
    parent = prep.get("parent")
    resolved_engine_input = engine_input or (payload or {}).get("engine_input") or getattr(ARGS, "default_engine_input", "input_ids")
    resolved_msgs_mode = msgs_mode or (payload or {}).get("engine_messages") or getattr(ARGS, "default_engine_messages", "minimal")
    obj = {"state": state, "session_id": session["session_id"] if session else None, "lease_id": lease["lease_id"] if lease else None,
           "parent_lease": parent["lease_id"] if parent else None, "message_count": lease["message_count"] if lease else None,
           "token_len": lease["token_len"] if lease else None,
           "appended_tokens": lease["token_len"] - parent["token_len"] if (lease and parent) else (lease["token_len"] if lease else None),
           "input_ids_sha256": sha256_ids(prep["prompt_ids"]) if prep else None, "prompt_tokens_expected": len(prep["prompt_ids"]) if prep else None,
           "prompt_tokens": usage.get("prompt_tokens"), "cached_tokens": usage.get("cached_tokens"), "fresh_tokens": usage.get("fresh_tokens"),
           "strict_verified": prep["strict"] if prep else None, "strict_checks": prep["strict_checks"] if prep else None,
           "engine_input": resolved_engine_input,
           "engine_messages": resolved_msgs_mode, "gw_ms": meta}
    if echo:
        for k in ("engine_echo_sha256", "engine_echo_match", "output_ids_sha256"):
            obj[k] = echo.get(k)
        if payload and payload.get("return_output_ids") and echo.get("output_ids") is not None:
            obj["output_ids"] = echo["output_ids"]
    return {**obj, **extra} if extra else obj


def record_stats(session, prep, payload, usage, engine_bytes):
    st = session["stats"]
    st["requests"] += 1
    st["delta_requests" if prep["origin"] == "delta" else "full_requests"] += 1
    st["total_prompt_tokens"] += usage["prompt_tokens"] or 0
    st["total_cached_tokens"] += usage["cached_tokens"] or 0
    st["total_fresh_tokens"] += usage["fresh_tokens"] or 0
    st["bytes_in"] += payload.get("_raw_bytes") or 0
    st["bytes_engine"] += engine_bytes


def restore_tomb(payload, sid):
    tomb = STATE["tombstones"].get(sid)
    if tomb is None:
        return payload
    eff = dict(payload)
    for k, tk in (("tools", "tools"), ("tool_choice", "tool_choice"), ("priority", "session_priority")):
        if eff.get(k) is None and tomb.get(tk) is not None:
            eff[k] = tomb[tk]
    return eff


def handle_create_session(payload):
    with LOCK:
        sweep_expired(now_s())
        if payload.get("session_id") is not None and not isinstance(payload["session_id"], str):
            fail(400, "invalid_request", "session_id must be a string", "bad_session_id")
        sid = payload.get("session_id") or ("s_" + secrets.token_hex(12))
        ttl_ms = clamp(as_int(payload.get("ttl_ms", ARGS.session_ttl_ms), "ttl_ms"), MIN_TTL, int(ARGS.max_hint_ttl_ms))
        existing = STATE["sessions"].get(sid)
        if existing is not None:
            existing.update(default_ttl_ms=ttl_ms, template_fp=STATE["template_fp"], tokenizer_fp=STATE["tokenizer_fp"])
            prio = payload_prio(payload)
            if prio is not None:
                existing["priority"] = prio
            touch(existing)
            latest = STATE["leases"].get(existing.get("latest_lease_id"))
            return {"session_id": sid, "state": "existing", "template_fp": STATE["template_fp"], "tokenizer_fp": STATE["tokenizer_fp"],
                    "latest_lease": lease_public(latest) if latest else None, "limits": session_limits(), "capabilities": capabilities()}
        effective = dict(payload)
        tomb = STATE["tombstones"].get(sid)
        if tomb is not None:
            for k, tk in (("tools", "tools"), ("tool_choice", "tool_choice"), ("priority", "session_priority")):
                if effective.get(k) is None and tomb.get(tk) is not None:
                    effective[k] = tomb[tk]
        STATE["tombstones"].pop(sid, None)
        STATE["sessions"][sid] = new_session(sid, ttl_ms, effective, reuse=tomb is not None)
        STATE["stats"]["sessions_created"] += 1
        return {"session_id": sid, "state": "ok", "template_fp": STATE["template_fp"], "tokenizer_fp": STATE["tokenizer_fp"],
                "latest_lease": None, "limits": session_limits(), "capabilities": capabilities()}


def handle_hints(lease_id, payload):
    close_session, result = None, None
    with LOCK:
        lease = STATE["leases"].get(lease_id)
        if lease is None:
            fail(409, "parent_expired", f"unknown lease {lease_id}", "unknown_lease")
        if lease["status"] != "active" or now_s() >= lease["expires_at"]:
            if lease["status"] == "active":
                lease["status"] = "expired"
            fail(409, "parent_expired", f"lease {lease_id} is {lease['status']}", lease["status"])
        now, session = now_s(), STATE["sessions"].get(lease["session_id"])
        if payload.get("release"):
            lease["status"], lease["expires_at"] = "released", now
            result = {"lease_id": lease_id, "state": "released", "engine_close": None}
            if session is None:
                return result
            touch(session, now)
            if not active_leases(session, now) and session.get("inflight", 0) == 0 and session.get("engine_open"):
                session["close_when_idle"], close_session = False, session
            elif session.get("inflight", 0) > 0:
                session["close_when_idle"] = True
        else:
            applied, hints = {}, lease["hints"]
            if "ttl_ms" in payload:
                raw = as_int(payload["ttl_ms"], "ttl_ms")
                ttl = clamp(raw, MIN_TTL, int(ARGS.max_hint_ttl_ms))
                hints["ttl_ms"], lease["expires_at"] = ttl, now + ttl / 1000.0
                applied["ttl_ms"] = {"raw": raw, "applied": ttl}
            if "expected_next_ms" in payload:
                v = payload["expected_next_ms"]
                ok_range = isinstance(v, list) and len(v) == 2 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)
                if isinstance(v, bool) or not (isinstance(v, (int, float)) or ok_range):
                    fail(400, "invalid_hint", "expected_next_ms must be int or [lo, hi]", "bad_expected_next_ms")
                v = [max(0, int(v)), max(0, int(v))] if isinstance(v, (int, float)) else [max(0, int(v[0])), max(0, int(v[1]))]
                if v[1] < v[0]:
                    fail(400, "invalid_hint", "expected_next_ms range must be [lo, hi] with lo<=hi", "bad_expected_next_ms")
                clamped = [min(v[0], int(ARGS.max_hint_ttl_ms)), min(v[1], int(ARGS.max_hint_ttl_ms))]
                hints["expected_next_ms"] = clamped
                applied["expected_next_ms"] = {"raw": payload["expected_next_ms"], "applied": clamped}
            for k in ("priority", "release_after", "tool"):
                if k in payload:
                    hints[k] = applied[k] = payload[k]
                    if k == "priority" and session is not None:
                        session["priority"] = norm_prio(payload[k])
            lease["hints"] = hints
            if session is not None:
                touch(session, now)
            return {"lease_id": lease_id, "state": "ok", "hints": hints, "expires_at": round(lease["expires_at"], 3), "applied": applied}
    if close_session is not None:
        with close_session["engine_lock"]:
            with LOCK:
                still = (close_session.get("state") == "active" and close_session.get("engine_open")
                         and close_session.get("inflight", 0) == 0 and not active_leases(close_session, now_s()))
            if still:
                status, body = engine_close(close_session)
                with LOCK:
                    close_session["protected_token_len"] = 0
                    if status != 200:
                        STATE["stats"]["engine_close_failures"] += 1
                        enqueue_pending_close_locked(close_session.get("engine_session_id"), close_session["session_id"], "hints_release")
                    journal_write()
                result["engine_close"] = [status, body]
                log_rec({"event": "session_engine_close", "session_id": close_session["session_id"], "reason": "hints_release", "status": status})
    return result


def handle_fork(lease_id, payload):
    with LOCK:
        parent = STATE["leases"].get(lease_id)
        if parent is None or parent["session_id"] not in STATE["sessions"]:
            fail(409, "parent_expired", f"unknown lease {lease_id}", "unknown_lease")
        if parent["status"] != "active" or now_s() >= parent["expires_at"]:
            fail(409, "parent_expired", f"parent lease {lease_id} is not active", parent["status"])
        if parent["template_fp"] != STATE["template_fp"] or parent["tokenizer_fp"] != STATE["tokenizer_fp"]:
            fail(409, "template_changed", "template fingerprint changed", "template_fp_changed")
        session = STATE["sessions"][parent["session_id"]]
        if payload.get("message_idx") is None:
            fail(400, "invalid_request", "fork requires message_idx", "missing_message_idx")
        idx = as_int(payload["message_idx"], "message_idx")
        if idx < 1 or idx > parent["message_count"]:
            fail(400, "invalid_request", f"message_idx must be in [1, {parent['message_count']}]", "bad_message_idx")
        prefix = parent["messages"][:idx]
        try:
            with TOK_LOCK:
                prefix_ids = encode_messages(prefix, parent["tools"], parent["tool_choice"], False, parent["template_kwargs"])
        except ValueError as e:
            fail(400, "invalid_request", str(e), "render_failed")
        if parent["closed_ids"][: len(prefix_ids)] != prefix_ids:
            fail(500, "fork_mismatch", "fork prefix tokens do not match parent closed_ids prefix", "fork_prefix_mismatch")
        lease = make_lease(session, parent, list(prefix), prefix_ids, parent["tools"], parent["tool_choice"],
                           parent["template_kwargs"], dict(parent["hints"]), "fork", extra={"fork_message_idx": idx})
        session["latest_lease_id"] = lease["lease_id"]
        touch(session)
        return {"state": "ok", "lease": lease_public(lease), "lease_id": lease["lease_id"]}


def handle_delete_session(sid):
    with LOCK:
        session = STATE["sessions"].get(sid)
        if session is None:
            fail(404, "not_found", f"unknown session {sid}", "unknown_session", "none")
        if session.get("inflight", 0) > 0:
            fail(409, "session_busy", "session has in-flight requests", "session_inflight", "retry")
        now, released = now_s(), 0
        for lid in session["lease_ids"]:
            lease = STATE["leases"].pop(lid, None)
            if lease and lease["status"] == "active":
                lease["status"], lease["expires_at"] = "released", now
                released += 1
        session["lease_ids"], session["state"] = [], "reclaiming"
        STATE["sessions"].pop(sid, None)
        drop_templates_for_session_locked(sid)
        add_tombstone(sid, session, "session_closed", now, released)
    with session["engine_lock"]:
        close_res = list(engine_close(session))
    with LOCK:
        session["state"], session["protected_token_len"] = "closed", 0
        STATE["stats"]["reclaims"]["session_closed"] = STATE["stats"]["reclaims"].get("session_closed", 0) + 1
        if close_res[0] != 200:
            STATE["stats"]["engine_close_failures"] += 1
            enqueue_pending_close_locked(session.get("engine_session_id"), sid, "session_closed")
        journal_write()
        summary = session_public(session)
    return {"closed": True, "session_id": sid, "leases_released": released, "engine_close": close_res, "summary": summary}


def template_public(tpl, with_session=True):
    out = {k: tpl.get(k) for k in ("template_id", "session_id", "lease_id", "prefix_message_count", "prefix_token_len",
                                    "prefix_sha256", "harness", "harness_version", "definition_sha256",
                                    "rendered_sha256", "created_at", "ttl_ms", "state")}
    if with_session:
        with LOCK:
            sess = STATE["sessions"].get(tpl.get("session_id"))
            lease = STATE["leases"].get(tpl.get("lease_id"))
            out["state"] = "active" if (sess and sess.get("state") == "active" and lease and lease.get("status") == "active") else "expired"
            out["expires_at"] = lease.get("expires_at") if lease else None
            out["engine_session_id"] = sess.get("engine_session_id") if sess else None
    return out


def handle_create_template(payload):
    t0 = time.perf_counter()
    msgs = payload.get("messages")
    if not isinstance(msgs, list) or not msgs:
        fail(400, "invalid_request", "template requires non-empty prefix messages", "bad_template_messages")
    validate_msgs(msgs)
    harness = payload.get("harness") or DEFAULT_HARNESS
    try:
        harness, harness_prof = resolve_harness(harness)
    except ValueError as e:
        fail(400, "invalid_request", str(e), "unsupported_harness")
    try:
        validate_prefix_messages(msgs, harness)
    except ValueError as e:
        fail(400, "invalid_request", str(e), "bad_template_role")
    try:
        msgs = canonicalize_messages(msgs)
    except ValueError as e:
        fail(400, "invalid_request", str(e), "render_failed")
    tools = payload.get("tools")
    if tools is not None and not isinstance(tools, list):
        fail(400, "invalid_request", "tools must be a list", "bad_tools")
    tc = payload.get("tool_choice") or "auto"
    ttl = clamp(as_int((payload.get("hints") or {}).get("ttl_ms", ARGS.session_ttl_ms), "ttl_ms"), MIN_TTL, int(ARGS.max_hint_ttl_ms))
    tk = STATE["template_kwargs"]
    try:
        with TOK_LOCK:
            prefix_ids = encode_messages(msgs, tools, tc, False, tk)
    except ValueError as e:
        fail(400, "invalid_request", str(e), "render_failed")
    tid, sid = "tpl_" + secrets.token_hex(8), "tp_" + secrets.token_hex(10)
    with LOCK:
        if tid in STATE["templates"]:
            fail(409, "session_busy", "template id collision", "template_exists", "retry")
    warm_payload = {"session_id": sid, "mode": "full", "messages": msgs + [{"role": "user", "content": "."}], "tools": tools,
                    "tool_choice": tc, "temperature": 0.0, "max_tokens": 1, "stream": False,
                    "engine_input": "input_ids", "engine_messages": "minimal", "hints": {"ttl_ms": ttl},
                    "priority": payload.get("priority"), "_raw_bytes": int(payload.get("_raw_bytes") or 0)}
    status, resp = handle_agent_chat(warm_payload, t0)
    if status != 200:
        try:
            handle_delete_session(sid)
        except Exception:
            pass
        return status, resp
    a = resp.get("agent_session") or {}
    with LOCK:
        lease = STATE["leases"].get(a.get("lease_id"))
        lease_prefix = list(lease.get("closed_ids")[:len(prefix_ids)]) if lease else None
    if lease_prefix != prefix_ids:
        try:
            handle_delete_session(sid)
        except Exception:
            pass
        fail(500, "internal_error", "template prefix is not a prefix of the warmed lease", "template_prefix_mismatch")
    prefix_sha = sha256_ids(prefix_ids)
    def_sha = definition_sha256(harness, msgs, tools, tc)
    render_sha = rendered_sha256(
        harness, STATE["template_fp"], STATE["tokenizer_fp"], len(prefix_ids), prefix_sha, STATE.get("gen_suffix_ids"))
    tpl = {"template_id": tid, "session_id": sid, "lease_id": a.get("lease_id"), "prefix_message_count": len(msgs),
           "prefix_token_len": len(prefix_ids), "prefix_sha256": prefix_sha,
           "harness": harness, "harness_version": harness_prof["version"],
           "definition_sha256": def_sha, "rendered_sha256": render_sha,
           "created_at": now_s(), "ttl_ms": ttl,
           "state": "active", "usage": a.get("prompt_tokens") and {"prompt_tokens": a.get("prompt_tokens"), "cached_tokens": a.get("cached_tokens")},
           "warm_gw_ms": a.get("gw_ms"), "warm_ttft_ms": round((time.perf_counter() - t0) * 1000.0, 2)}
    with LOCK:
        STATE["templates"][tid] = tpl
    out = template_public(tpl)
    out["usage"] = tpl.get("usage")
    out["warm_ttft_ms"] = tpl.get("warm_ttft_ms")
    return 200, out


def handle_get_template(tid):
    with LOCK:
        tpl = STATE["templates"].get(tid)
        if tpl is None:
            fail(404, "not_found", f"unknown template {tid}", "unknown_template", "none")
        sess = STATE["sessions"].get(tpl["session_id"])
        lease = STATE["leases"].get(tpl["lease_id"])
        if sess is None or sess.get("state") != "active" or lease is None or lease.get("status") != "active":
            STATE["templates"].pop(tid, None)
            fail(404, "not_found", f"template {tid} expired", "template_expired", "none")
    return template_public(tpl)


def handle_delete_template(tid):
    with LOCK:
        tpl = STATE["templates"].get(tid)
        if tpl is None:
            fail(404, "not_found", f"unknown template {tid}", "unknown_template", "none")
        sid = tpl["session_id"]
    closed = None
    try:
        closed = handle_delete_session(sid)
    except ProtocolError as e:
        if e.status != 404:
            raise
    with LOCK:
        STATE["templates"].pop(tid, None)
    return {"template_id": tid, "deleted": True, "session_close": closed}


def handle_control_template(payload):
    tk = payload.get("template_kwargs")
    if not isinstance(tk, dict):
        fail(400, "invalid_request", "template_kwargs object required")
    with LOCK:
        STATE["template_kwargs"], STATE["template_fp"] = tk, template_fp(ARGS.tokenizer, tk)
        refresh_suffix()
        return {"template_kwargs": tk, "template_fp": STATE["template_fp"]}


def end_inflight(session):
    with LOCK:
        session["inflight"] = max(0, int(session.get("inflight", 1)) - 1)
        touch(session)


def handle_agent_chat(payload, t_start):
    sid = payload.get("session_id")
    if sid is not None and not isinstance(sid, str):
        fail(400, "invalid_request", "session_id must be a string", "bad_session_id")
    if "harness" in payload and payload.get("harness") is not None:
        try:
            resolve_harness(payload.get("harness"))
        except ValueError as e:
            fail(400, "invalid_request", str(e), "unsupported_harness")
    mode = payload.get("mode") or ("delta" if payload.get("parent_lease") else "full")
    if mode not in ("delta", "full"):
        fail(400, "invalid_request", f"mode must be delta or full, got {mode!r}")
    engine_input = payload.get("engine_input") or getattr(ARGS, "default_engine_input", "input_ids")
    if engine_input not in ("input_ids", "messages"):
        fail(400, "invalid_request", "engine_input must be input_ids or messages")
    msgs_mode = payload.get("engine_messages") or getattr(ARGS, "default_engine_messages", "minimal")
    if msgs_mode not in ("minimal", "full"):
        fail(400, "invalid_request", "engine_messages must be minimal or full")
    if payload.get("verify_token_echo") and payload.get("stream"):
        fail(400, "invalid_request", "verify_token_echo is only supported for non-streaming requests")
    echo = bool(payload.get("verify_token_echo") or (ARGS.echo and not payload.get("stream")))
    native_enabled = bool(ARGS.engine_native_session) and engine_input == "input_ids"
    victims, err, created_new = [], None, False
    with LOCK:
        sweep_expired(now_s())
        if sid is None:
            if mode == "delta":
                fail(400, "invalid_request", "delta requires session_id")
            sid = "s_" + secrets.token_hex(12)
        session = STATE["sessions"].get(sid)
        if session is None:
            if mode == "delta":
                tomb = STATE["tombstones"].get(sid)
                fail(409, "parent_expired", f"unknown session {sid}" if tomb is None else f"session {sid} was reclaimed ({tomb.get('reason')})",
                     "unknown_session" if tomb is None else (tomb.get("reason") or "ttl_expired"), **({"tombstone": dict(tomb)} if tomb else {}))
            tomb = STATE["tombstones"].get(sid)
            raw_ttl = (payload.get("hints") or {}).get("ttl_ms")
            raw_ttl = tomb.get("default_ttl_ms") if raw_ttl is None and tomb is not None else raw_ttl
            ttl_ms = clamp(as_int(ARGS.session_ttl_ms if raw_ttl is None else raw_ttl, "ttl_ms"), MIN_TTL, int(ARGS.max_hint_ttl_ms))
            STATE["sessions"][sid] = session = new_session(sid, ttl_ms, restore_tomb(payload, sid), reuse=tomb is not None)
            STATE["stats"]["sessions_created"] += 1
            created_new = True
        if session.get("state") == "closed":
            fail(409, "parent_expired", "session is closed", "session_closed")
        if session["template_fp"] != STATE["template_fp"] or session["tokenizer_fp"] != STATE["tokenizer_fp"]:
            if mode == "delta":
                fail(409, "template_changed", "template/tokenizer fingerprint changed since session handshake", "template_fp_changed")
            session["template_fp"], session["tokenizer_fp"] = STATE["template_fp"], STATE["tokenizer_fp"]
        if native_enabled and session.get("inflight", 0) > 0:
            fail(409, "session_busy", "engine-native session serializes same-session requests", "session_inflight", "retry")
        session["inflight"] = int(session.get("inflight", 0)) + 1
        touch(session)
        try:
            prep = prepare_delta(session, payload) if mode == "delta" else prepare_full(session, payload)
            check_context(prep, payload)
            victims = enforce_budget(now_s(), sid, len(prep["prompt_ids"]))
        except Exception as e:
            session["stats"]["errors"] += 1
            session["inflight"] = max(0, int(session.get("inflight", 1)) - 1)
            if created_new and not session.get("engine_open") and not session.get("lease_ids"):
                if STATE["sessions"].get(sid) is session:
                    STATE["sessions"].pop(sid, None)
            victims, err = getattr(e, "victims", None) or victims, e
    if victims:
        close_items(victims)
    if err is not None:
        raise err
    try:
        result = chat_upstream(session, prep, payload, sid, mode, engine_input, msgs_mode, echo, t_start)
    except Exception:
        end_inflight(session)
        raise
    if not (isinstance(result, tuple) and result[0] == "stream"):
        end_inflight(session)
    return result


def chat_upstream(session, prep, payload, sid, mode, engine_input, msgs_mode, echo, t_start):
    t0 = time.perf_counter()
    native = native_plan(session, prep, mode) if bool(ARGS.engine_native_session) and engine_input == "input_ids" else None
    body = build_engine_body(prep, payload, session, engine_input, msgs_mode, echo, native)
    t_build = (time.perf_counter() - t0) * 1000.0
    tj = time.perf_counter()
    engine_raw = encode_json(body)
    t_json = (time.perf_counter() - tj) * 1000.0
    to = time.perf_counter()
    engine_open(session)
    meta = {"t_read_ms": None, "resolve_ms": round((t0 - t_start) * 1000.0, 3), "build_body_ms": round(t_build, 3),
            "json_encode_ms": round(t_json, 3), "open_session_ms": round((time.perf_counter() - to) * 1000.0, 3),
            "stitch_ms": prep["t_stitch_ms"], "strict_verify_ms": (prep["strict_checks"] or {}).get("verify_ms") if prep["strict_checks"] else None,
            "engine_body_bytes": len(engine_raw), "client_body_bytes": payload.get("_raw_bytes")}
    if native is not None:
        meta["native_session"] = {**{k: native.get(k) for k in ("epoch", "continue", "offset", "engine_session_id", "parent_rid", "rid")},
                                  "input_tokens_sent": len(native["input_ids"])}
    base = {"event": "agent_chat", "session_id": sid, "mode": mode, "parent_lease": payload.get("parent_lease"),
            "engine_input": engine_input, "engine_messages": msgs_mode, "stream": bool(payload.get("stream")), "echo": echo,
            "prompt_len": len(prep["prompt_ids"]), "delta_messages": len(prep["delta_messages"]) if prep["delta_messages"] is not None else None,
            "delta_tokens": len(prep["new_closed_ids"]) - (prep["parent"]["token_len"] if prep["parent"] else 0),
            "prompt_sha256": sha256_ids(prep["prompt_ids"]), "client_body_bytes": payload.get("_raw_bytes"),
            "engine_body_bytes": len(engine_raw), "strict": prep["strict"], "strict_checks": prep["strict_checks"]}
    u, t_up0 = urllib.parse.urlparse(ARGS.upstream), time.perf_counter()
    try:
        conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=900)
        conn.request("POST", "/v1/chat/completions", body=engine_raw, headers={"Content-Type": "application/json"})
        t_sent = time.perf_counter()
        resp = conn.getresponse()
        t_headers = time.perf_counter()
    except Exception as e:
        native_rollback(session, native)
        log_rec({**base, "status": 502, "error": f"upstream_connect: {e!r}", "gw_ms": meta})
        fail(502, "upstream_error", f"failed to reach engine: {e!r}", "upstream_connect", "retry")
    if "text/event-stream" not in resp.getheader("Content-Type", "application/json"):
        data, t_done = resp.read(), time.perf_counter()
        conn.close()
        if resp.status != 200:
            with LOCK:
                session["stats"]["errors"] += 1
            native_rollback(session, native)
            try:
                body_obj = json.loads(data)
                if not isinstance(body_obj, dict):
                    raise ValueError("non-object")
            except Exception:
                body_obj = {"error": {"message": data[:500].decode("utf-8", "replace"), "type": "upstream_error", "code": resp.status}}
            body_obj["agent_session"] = {"state": "upstream_error", "session_id": sid, "parent_lease": payload.get("parent_lease"),
                                         "action": "fix_request", "status": resp.status}
            log_rec({**base, "status": resp.status, "error": body_obj.get("error"), "gw_ms": meta})
            return resp.status, body_obj
        try:
            resp_json = json.loads(data)
            if not isinstance(resp_json, dict):
                raise ValueError("engine response is not an object")
        except Exception as e:
            native_rollback(session, native)
            fail(502, "upstream_error", f"invalid engine JSON: {e!r}", "bad_engine_json", "retry")
        echo_info, usage = verify_echo(resp_json, prep, echo), extract_usage(resp_json)
        mismatch = None
        if echo and echo_info.get("engine_echo_match") is not True:
            mismatch = ("echo_mismatch", f"engine prompt token echo mismatch: {echo_info}")
        elif usage["prompt_tokens"] is not None and usage["prompt_tokens"] != len(prep["prompt_ids"]):
            mismatch = ("prompt_tokens_mismatch", f"engine prompt_tokens {usage['prompt_tokens']} != reconstructed {len(prep['prompt_ids'])}")
        if mismatch:
            with LOCK:
                session["stats"]["errors"] += 1
            native_rollback(session, native)
            log_rec({**base, "status": 502, "error": mismatch[0], "echo": echo_info, "usage": usage, "gw_ms": meta})
            raise ProtocolError(502, "engine_prompt_mismatch", mismatch[1], mismatch[0], "full_resend",
                                {"echo": echo_info} if mismatch[0] == "echo_mismatch" else None)
        lease = commit_lease(session, prep, payload, usage)
        finish_old_epoch(native, sid)
        t_end = time.perf_counter()
        meta.update(upstream_connect_send_ms=round((t_sent - t_up0) * 1000.0, 3), upstream_headers_ms=round((t_headers - t_sent) * 1000.0, 3),
                    upstream_body_ms=round((t_done - t_headers) * 1000.0, 3), upstream_total_ms=round((t_done - t_up0) * 1000.0, 3),
                    gw_total_ms=round((t_end - t_start) * 1000.0, 3))
        a = agent_session_obj("ok", session, prep, lease, usage, echo_info, payload, meta,
                              extra={"finish_reason": (resp_json.get("choices") or [{}])[0].get("finish_reason")},
                              engine_input=engine_input, msgs_mode=msgs_mode)
        resp_json["agent_session"] = a
        with LOCK:
            record_stats(session, prep, payload, usage, len(engine_raw))
        log_rec({**base, "status": 200, "lease_id": lease["lease_id"], "token_len": lease["token_len"], "usage": usage,
                 "echo": echo_info, "gw_ms": meta, "agent_session": a})
        return 200, resp_json
    return ("stream", {"conn": conn, "resp": resp, "prep": prep, "session": session, "payload": payload, "sid": sid,
                       "meta": meta, "base": base, "t_start": t_start, "t_up0": t_up0, "engine_body_bytes": len(engine_raw), "native": native,
                       "engine_input": engine_input, "engine_messages": msgs_mode})


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *a):
        pass

    def send_json(self, code, obj):
        data = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def write_chunk(self, data):
        self.wfile.write(f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n")
        self.wfile.flush()

    def start_sse(self, status=200):
        self.send_response(status)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

    def read_body(self):
        if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
            fail(400, "invalid_request", "chunked request bodies are not supported", "chunked_encoding")
        raw = self.headers.get("Content-Length", "0") or "0"
        try:
            length = int(raw)
        except ValueError:
            fail(400, "invalid_request", "invalid Content-Length", "bad_content_length")
        if length < 0:
            fail(400, "invalid_request", "negative Content-Length", "bad_content_length")
        if length > MAX_BODY:
            fail(413, "payload_too_large", f"body exceeds {MAX_BODY} bytes", "body_too_large")
        return self.rfile.read(length) if length else b""

    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        if path in ("/health", "/v1/agent/stats"):
            with LOCK:
                if path == "/health":
                    obj = {"ok": True, "gateway": "ags_gateway", "instance": INSTANCE, "model": ARGS.model, "upstream": ARGS.upstream,
                           "strict_verify": ARGS.strict_verify, "echo": ARGS.echo, "template_fp": STATE["template_fp"],
                           "tokenizer_fp": STATE["tokenizer_fp"], "sessions": len(STATE["sessions"]), "leases": len(STATE["leases"]), **lifecycle_stats()}
                else:
                    r = STATE["reaper"]
                    obj = {"ok": True, **lifecycle_stats(), "stats": dict(STATE["stats"]),
                           "reaper": {"runs": r.get("runs", 0), "reclaimed": r.get("reclaimed", 0), "closed_idle": r.get("closed_idle", 0),
                                      "thread_alive": bool(r.get("thread") and r["thread"].is_alive())}}
            self.send_json(200, obj); return
        if path.startswith("/v1/agent/templates/"):
            tid = path.split("/v1/agent/templates/", 1)[1].strip("/")
            try:
                self.send_json(200, handle_get_template(tid))
            except ProtocolError as e:
                self.send_json(e.status, e.to_body())
            return
        if path == "/v1/agent/schema":
            with LOCK:
                obj = contract(capabilities(), session_limits())
            obj["harnesses"] = harness_catalog()
            obj["system_definition_points"] = SYSTEM_DEFINITION_POINTS
            self.send_json(200, obj); return
        if path == "/v1/agent/harnesses":
            self.send_json(200, {"protocol_version": PROTOCOL_VERSION, **harness_catalog()}); return
        for prefix, kind in (("/v1/agent/sessions/", "s"), ("/v1/agent/leases/", "l")):
            if path.startswith(prefix):
                key = path[len(prefix):].strip("/")
                with LOCK:
                    sweep_expired(now_s())
                    rec = (STATE["sessions"] if kind == "s" else STATE["leases"]).get(key)
                    obj = (session_public(rec) if kind == "s" else lease_public(rec)) if rec else None
                    tomb = STATE["tombstones"].get(key) if (rec is None and kind == "s") else None
                if obj is None:
                    self.send_json(404, {"error": {"message": f"unknown {'session' if kind == 's' else 'lease'} {key}", "type": "not_found", "code": 404},
                                         **({"tombstone": dict(tomb)} if tomb else {})})
                else:
                    self.send_json(200, obj)
                return
        self.send_json(404, {"error": {"message": f"unknown path {path}", "type": "not_found", "code": 404}})

    def do_DELETE(self):
        path = urllib.parse.urlparse(self.path).path
        if path.startswith("/v1/agent/templates/"):
            tid = path.split("/v1/agent/templates/", 1)[1].strip("/")
            try:
                self.send_json(200, handle_delete_template(tid))
            except ProtocolError as e:
                self.send_json(e.status, e.to_body())
            return
        if path.startswith("/v1/agent/sessions/"):
            sid = path.split("/v1/agent/sessions/", 1)[1].strip("/")
            try:
                self.send_json(200, handle_delete_session(sid))
            except ProtocolError as e:
                self.send_json(e.status, e.to_body(session_id=sid))
            return
        self.send_json(404, {"error": {"message": f"unknown path {path}", "type": "not_found", "code": 404}})

    def do_POST(self):
        t_start, path = time.perf_counter(), urllib.parse.urlparse(self.path).path
        if path.rstrip("/") in ("/v1/chat/completions", "/v1/completions", "/generate"):
            self.passthrough(path, t_start); return
        payload, t_parse0 = None, time.perf_counter()
        try:
            raw = self.read_body()
            if len(raw) > MAX_BODY:
                fail(413, "payload_too_large", f"body exceeds {MAX_BODY} bytes", "body_too_large")
            try:
                payload = json.loads(raw or b"{}")
            except json.JSONDecodeError as e:
                fail(400, "invalid_request", f"invalid JSON: {e}", "invalid_json")
            if not isinstance(payload, dict):
                fail(400, "invalid_request", "JSON object required", "not_object")
            payload["_raw_bytes"] = len(raw)
            if path == "/v1/agent/sessions":
                self.send_json(200, handle_create_session(payload)); return
            if path == "/v1/agent/templates":
                self.send_json(*handle_create_template(payload)); return
            if path.startswith("/v1/agent/leases/") and path.endswith("/hints"):
                self.send_json(200, handle_hints(path[len("/v1/agent/leases/"):-len("/hints")].strip("/"), payload)); return
            if path.startswith("/v1/agent/leases/") and path.endswith("/fork"):
                self.send_json(200, handle_fork(path[len("/v1/agent/leases/"):-len("/fork")].strip("/"), payload)); return
            if path.startswith("/__control/template_kwargs"):
                self.send_json(200, handle_control_template(payload)); return
            if path.startswith("/__control/sweep"):
                self.send_json(200, reap_once()); return
            if path == "/v1/agent/chat/completions":
                result = handle_agent_chat(payload, t_start)
                if isinstance(result, tuple) and result[0] == "stream":
                    self.stream_agent(result[1])
                else:
                    self.send_json(*result)
                return
            self.send_json(404, {"error": {"message": f"unknown path {path}", "type": "not_found", "code": 404}})
        except ProtocolError as e:
            pl = payload if isinstance(payload, dict) else {}
            log_rec({"event": "agent_chat_error", "session_id": pl.get("session_id"), "mode": pl.get("mode"), "state": e.state,
                     "reason": e.reason, "status": e.status, "message": e.message, "parse_ms": round((time.perf_counter() - t_parse0) * 1000, 3)})
            try:
                self.send_json(e.status, e.to_body(session_id=pl.get("session_id"), parent_lease=pl.get("parent_lease")))
            except Exception:
                pass
        except Exception as e:
            import traceback
            log_rec({"event": "gateway_exception", "path": path, "error": repr(e), "trace": traceback.format_exc()[-2000:]})
            try:
                self.send_json(500, {"error": {"message": f"gateway internal error: {e!r}", "type": "gateway_error", "code": 500}})
            except Exception:
                pass

    def stream_agent(self, ctx):
        conn, resp, prep, session, payload, native = ctx["conn"], ctx["resp"], ctx["prep"], ctx["session"], ctx["payload"], ctx["native"]
        sid, meta, base, t_start, t_up0 = ctx["sid"], ctx["meta"], ctx["base"], ctx["t_start"], ctx["t_up0"]
        committed = False
        try:
            if resp.status != 200:
                data = resp.read()
                native_rollback(session, native)
                try:
                    body = json.loads(data)
                    if not isinstance(body, dict):
                        raise ValueError("non-object")
                except Exception:
                    body = {"error": {"message": data[:500].decode("utf-8", "replace"), "type": "upstream_error", "code": resp.status}}
                body["agent_session"] = {"state": "upstream_error", "status": resp.status, "action": "fix_request", "session_id": sid,
                                         "parent_lease": payload.get("parent_lease")}
                log_rec({**base, "status": resp.status, "error": body.get("error"), "gw_ms": meta})
                self.send_json(resp.status, body); return
            self.start_sse()
            usage_obj, finish_reason, t_first_content, t_first_line = None, None, None, None
            aborted = stream_error = False
            try:
                while True:
                    line = resp.readline()
                    if not line:
                        break
                    t_first_line = t_first_line or time.perf_counter()
                    if line.startswith(b"data:"):
                        p = line[5:].strip()
                        if p == b"[DONE]":
                            usage = extract_usage(usage_obj or {})
                            mismatch = usage["prompt_tokens"] is not None and prep is not None and usage["prompt_tokens"] != len(prep["prompt_ids"])
                            lease, extra = None, {}
                            if mismatch:
                                with LOCK:
                                    session["stats"]["errors"] += 1
                                native_rollback(session, native)
                                extra = {"reason": "prompt_tokens_mismatch", "action": "full_resend",
                                         "error": f"engine prompt_tokens {usage['prompt_tokens']} != reconstructed {len(prep['prompt_ids'])}"}
                            elif finish_reason is not None:
                                with LOCK:
                                    lease = commit_lease(session, prep, payload, usage)
                                    record_stats(session, prep, payload, usage, ctx["engine_body_bytes"])
                                committed = True
                                finish_old_epoch(native, sid)
                            else:
                                native_rollback(session, native)
                                extra = {"reason": "stream_ended_without_finish", "action": "full_resend", **extra}
                            t_end = time.perf_counter()
                            meta.update(upstream_first_data_ms=round(((t_first_line or t_end) - t_up0) * 1000.0, 3),
                                        upstream_first_content_ms=round(((t_first_content or t_end) - t_up0) * 1000.0, 3),
                                        gw_first_content_ms=round(((t_first_content or t_end) - t_start) * 1000.0, 3),
                                        gw_total_ms=round((t_end - t_start) * 1000.0, 3))
                            a = agent_session_obj("ok" if lease else ("upstream_error" if mismatch else "aborted"),
                                                  session, prep, lease, usage, None, payload, meta,
                                                  extra={"finish_reason": finish_reason, **extra},
                                                  engine_input=ctx.get("engine_input"), msgs_mode=ctx.get("engine_messages"))
                            meta_chunk = {"id": "chatcmpl-ags-meta", "object": "chat.completion.chunk", "created": int(time.time()),
                                          "model": payload.get("model") or ARGS.model, "choices": [], "usage": usage_obj or {}, "agent_session": a}
                            self.write_chunk(b"data: " + json.dumps(meta_chunk, ensure_ascii=False).encode() + b"\n\n")
                            log_rec({**base, "status": 200, "lease_id": lease["lease_id"] if lease else None,
                                     "token_len": lease["token_len"] if lease else None, "usage": usage, "gw_ms": meta,
                                     "agent_session": a, "finish_reason": finish_reason})
                            self.write_chunk(b"data: [DONE]\n\n")
                            break
                        try:
                            obj = json.loads(p)
                        except Exception:
                            obj = None
                        if isinstance(obj, dict):
                            if obj.get("usage"):
                                usage_obj = obj["usage"]
                            for ch in obj.get("choices") or []:
                                finish_reason = ch.get("finish_reason") or finish_reason
                                delta = ch.get("delta") or {}
                                if t_first_content is None and (delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls")):
                                    t_first_content = time.perf_counter()
                    self.write_chunk(line)
            except (BrokenPipeError, ConnectionResetError) as e:
                aborted, stream_error = True, repr(e)
            except Exception as e:
                stream_error = repr(e)
            if (aborted or stream_error) and not committed:
                native_rollback(session, native)
            if not aborted and not stream_error:
                try:
                    self.wfile.write(b"0\r\n\r\n"); self.wfile.flush()
                except Exception:
                    pass
            if aborted or stream_error:
                meta["gw_total_ms"] = round((time.perf_counter() - t_start) * 1000.0, 3)
                log_rec({**base, "status": 200, "error": stream_error, "aborted": aborted, "finish_reason": finish_reason, "gw_ms": meta})
        finally:
            try:
                conn.close()
            except Exception:
                pass
            end_inflight(session)

    def passthrough(self, path, t_start):
        try:
            raw = self.read_body()
        except ProtocolError as e:
            self.send_json(e.status, e.to_body()); return
        headers = {k: v for k in ("Content-Type", "Authorization", "Accept") for v in [self.headers.get(k)] if v}
        headers.setdefault("Content-Type", "application/json")
        u = urllib.parse.urlparse(ARGS.upstream)
        try:
            conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=900)
            conn.request("POST", path, body=raw, headers=headers)
            resp = conn.getresponse()
        except Exception as e:
            self.send_json(502, {"error": {"message": repr(e), "type": "upstream_error", "code": 502}}); return
        ctype, usage = resp.getheader("Content-Type", "application/json"), []
        if "text/event-stream" not in ctype:
            data = resp.read()
            conn.close()
            self.send_response(resp.status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            log_rec({"event": "passthrough", "path": path, "status": resp.status, "req_bytes_in": len(raw),
                     "total_ms": round((time.perf_counter() - t_start) * 1000, 2)})
            return
        self.start_sse(resp.status)
        t_first, nbytes = None, 0
        try:
            while line := resp.readline():
                t_first = t_first or time.perf_counter()
                nbytes += len(line)
                if line.startswith(b"data:"):
                    p = line[5:].strip()
                    if p and p != b"[DONE]":
                        try:
                            obj = json.loads(p)
                            if isinstance(obj, dict) and obj.get("usage"):
                                usage[:] = [obj["usage"]]
                        except Exception:
                            pass
                self.write_chunk(line)
            self.wfile.write(b"0\r\n\r\n"); self.wfile.flush()
        except Exception as e:
            log_rec({"event": "passthrough_stream_error", "error": repr(e)})
        finally:
            conn.close()
        t_end = time.perf_counter()
        log_rec({"event": "passthrough", "path": path, "status": resp.status, "req_bytes_in": len(raw), "resp_bytes": nbytes,
                 "first_line_ms": round(((t_first or t_end) - t_start) * 1000, 2),
                 "total_ms": round((t_end - t_start) * 1000, 2), "usage": usage[0] if usage else None})


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    flags = {"--strict-verify": ("store_true", False), "--echo": ("store_true", False), "--engine-native-session": ("store_true", False),
             "--engine-streaming-session": ("store_true", False), "--engine-streaming-share-history": ("store_true", False),
             "--no-token-prefix-cache": ("store_true", False)}
    ints = {"--max-context": 40960, "--session-ttl-ms": 300000, "--max-hint-ttl-ms": 3600000, "--reaper-interval-ms": 1000,
            "--reclaim-grace-ms": 0, "--protected-token-budget": 0, "--max-active-sessions": 0, "--native-session-max-turns": 16,
            "--native-streaming-max-turns": 1024}
    strs = {"--listen": "127.0.0.1:31200", "--upstream": "http://127.0.0.1:31000", "--tokenizer": "scratch/tokenizer-qwen3-8b",
            "--model": "qwen3-8b", "--log": "", "--template-kwargs": '{"enable_thinking": false}', "--session-journal": "",
            "--default-engine-input": "input_ids", "--default-engine-messages": "minimal"}
    for k, v in strs.items():
        ap.add_argument(k, default=v)
    for k, v in ints.items():
        ap.add_argument(k, default=v, type=int)
    for k, (act, v) in flags.items():
        ap.add_argument(k, default=v, action=act)
    ARGS = ap.parse_args()
    if os.environ.get("AGS_ENGINE_STREAMING", "") == "1":
        ARGS.engine_streaming_session = True
    if ARGS.default_engine_input not in ("input_ids", "messages") or ARGS.default_engine_messages not in ("minimal", "full"):
        ap.error("default-engine-input/messages invalid")
    from transformers import AutoTokenizer
    STATE["tokenizer"] = AutoTokenizer.from_pretrained(ARGS.tokenizer, trust_remote_code=True)
    # Qwen4Tokenizer renders control tokens faithfully only through tokenize=True;
    # re-encoding tokenize=False text loses tokens (measured 38400 vs 38410 at 38k).
    STATE["direct_template_tokenize"] = type(STATE["tokenizer"]).__name__.startswith("Qwen4")
    STATE["template_kwargs"] = json.loads(ARGS.template_kwargs)
    if STATE["direct_template_tokenize"]:
        # Qwen4's encoder injects a leading reasoning-effort system turn into every
        # standalone render (13 tokens with enable_thinking=false). Delta chunks start
        # mid-conversation, so strip that injected prefix before stitching.
        try:
            lead = STATE["tokenizer"].apply_chat_template(
                [], tokenize=True, add_generation_prompt=False, return_dict=False, **STATE["template_kwargs"])
            if isinstance(lead, dict):
                lead = lead.get("input_ids")
            STATE["direct_template_leading_ids"] = list(lead) if lead else []
        except Exception:
            STATE["direct_template_leading_ids"] = []
    STATE["tokenizer_fp"], STATE["template_fp"] = tokenizer_fp(ARGS.tokenizer), template_fp(ARGS.tokenizer, STATE["template_kwargs"])
    encode_messages([{"role": "system", "content": "warmup"}, {"role": "user", "content": "hi"}], None, "auto", True, STATE["template_kwargs"])
    refresh_suffix()
    STATE["config"].update(max_context=ARGS.max_context, session_ttl_ms=ARGS.session_ttl_ms, max_hint_ttl_ms=ARGS.max_hint_ttl_ms)
    try:
        recover_orphans()
    except Exception as e:
        log_rec({"event": "orphan_recovery_error", "error": repr(e)})
    host, port = ARGS.listen.rsplit(":", 1)
    srv = ThreadingHTTPServer((host, int(port)), Handler)
    stop = threading.Event()
    STATE["reaper"]["stop"] = stop
    if ARGS.reaper_interval_ms > 0:
        t = threading.Thread(target=reaper_loop, args=(stop,), name="ags-reaper", daemon=True)
        t.start()
        STATE["reaper"]["thread"] = t

    def on_signal(signum, frame):
        stop.set()
        threading.Thread(target=srv.shutdown, daemon=True).start()
    try:
        signal.signal(signal.SIGTERM, on_signal)
        signal.signal(signal.SIGINT, on_signal)
    except Exception:
        pass
    print(f"ags_gateway listening on {ARGS.listen} -> {ARGS.upstream} model={ARGS.model} strict={ARGS.strict_verify} echo={ARGS.echo} "
          f"template_fp={STATE['template_fp'][:16]} reaper_ms={ARGS.reaper_interval_ms} budget_tokens={ARGS.protected_token_budget} "
          f"max_sessions={ARGS.max_active_sessions}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        try:
            shutdown_cleanup()
        except Exception as e:
            log_rec({"event": "shutdown_cleanup_error", "error": repr(e)})
        try:
            srv.server_close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
