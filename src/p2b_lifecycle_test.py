#!/usr/bin/env python3
"""P2b lifecycle tests: TTL layers, budget/priority/release reclamation, in-flight
protection, graceful shutdown and crash-orphan journal recovery.

Uses a local mock sglang upstream (no GPU needed) and spawns real ags_gateway
subprocesses with the local Qwen3 tokenizer. Run:
  python3 src/p2b_lifecycle_test.py --tokenizer scratch/tokenizer-qwen3-8b
"""
import argparse
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GATEWAY = os.path.join(ROOT, "src", "ags_gateway.py")
TOKENIZER = os.path.join(ROOT, "scratch", "tokenizer-qwen3-8b")
_TOK = None


class MockUpstream:
    def __init__(self):
        self.lock = threading.Lock()
        self.events = []
        self.active = set()
        self.chat_delay = 0.0
        self.fail_close_once = False
        self.calls = []
        outer = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _read(self):
                n = int(self.headers.get("Content-Length", "0"))
                return json.loads(self.rfile.read(n) or b"{}")

            def _send(self, code, obj):
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                path = urllib.parse.urlparse(self.path).path
                obj = self._read()
                if path == "/open_session":
                    sid = obj.get("session_id")
                    with outer.lock:
                        outer.events.append(("open", sid))
                        outer.active.add(sid)
                    self._send(200, sid)
                    return
                if path == "/close_session":
                    sid = obj.get("session_id")
                    with outer.lock:
                        fail = outer.fail_close_once
                        outer.fail_close_once = False
                        if fail:
                            outer.events.append(("close_fail", sid))
                        else:
                            outer.events.append(("close", sid))
                            outer.active.discard(sid)
                    if fail:
                        self._send(500, {"error": "injected close failure"})
                    else:
                        self._send(200, "")
                    return
                if path == "/v1/chat/completions":
                    delay = outer.chat_delay
                    if delay:
                        time.sleep(delay)
                    ids = obj.get("input_ids")
                    if not isinstance(ids, list):
                        ids = list(range(20))
                    with outer.lock:
                        outer.calls.append((time.time(), len(ids), obj.get("session_id")))
                    resp = {
                        "id": "mock", "object": "chat.completion",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": len(ids), "completion_tokens": 1,
                                  "prompt_tokens_details": {"cached_tokens": 0}},
                    }
                    if obj.get("return_input_ids_in_sglext") or obj.get("return_output_ids_in_sglext"):
                        resp["sglext"] = {"input_ids": ids, "output_ids": [[1]]}
                    self._send(200, resp)
                    return
                self._send(404, {"error": "mock unknown path"})

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.srv.server_address[1]
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()

    def snapshot(self):
        with self.lock:
            return list(self.events), set(self.active), list(self.calls)

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def http_req(port, method, path, obj=None, timeout=10):
    raw = None if obj is None else json.dumps(obj).encode()
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        c.request(method, path, body=raw, headers={"Content-Type": "application/json"} if raw is not None else {})
        r = c.getresponse()
        data = r.read()
        try:
            return r.status, json.loads(data) if data else None
        except Exception:  # noqa: BLE001
            return r.status, data.decode("utf-8", "replace")
    finally:
        c.close()


class Env:
    def __init__(self, extra_args=None, tokenizer=TOKENIZER, log_dir=None):
        self.tmp = tempfile.mkdtemp(prefix="p2b-gw-") if log_dir is None else log_dir
        self.mock = MockUpstream()
        self.port = free_port()
        self.log_path = os.path.join(self.tmp, "gateway.jsonl")
        self.out_path = os.path.join(self.tmp, "gateway.out")
        cmd = [
            sys.executable, GATEWAY,
            "--listen", f"127.0.0.1:{self.port}",
            "--upstream", f"http://127.0.0.1:{self.mock.port}",
            "--tokenizer", tokenizer,
            "--model", "qwen3-8b",
            "--log", self.log_path,
            "--reaper-interval-ms", "50",
        ] + list(extra_args or [])
        self.proc = subprocess.Popen(cmd, stdout=open(self.out_path, "wb"), stderr=subprocess.STDOUT)
        deadline = time.time() + 15
        while time.time() < deadline:
            try:
                st, obj = http_req(self.port, "GET", "/health", timeout=1)
                if st == 200 and obj and obj.get("ok"):
                    return
            except Exception:  # noqa: BLE001
                pass
            if self.proc.poll() is not None:
                raise RuntimeError(f"gateway exited early rc={self.proc.returncode}: {open(self.out_path).read()[-1000:]}")
            time.sleep(0.1)
        raise RuntimeError("gateway did not become healthy")

    def post(self, path, obj):
        return http_req(self.port, "POST", path, obj)

    def get(self, path):
        return http_req(self.port, "GET", path)

    def delete(self, path):
        return http_req(self.port, "DELETE", path)

    def handshake(self, sid, ttl_ms=60000, priority=None, tools=None):
        body = {"session_id": sid, "ttl_ms": ttl_ms, "tools": tools, "tool_choice": "auto"}
        if priority is not None:
            body["priority"] = priority
        st, obj = self.post("/v1/agent/sessions", body)
        assert st == 200 and obj.get("state") in ("ok", "existing"), (st, obj)
        return obj

    def chat_full(self, sid, text, max_tokens=4):
        msgs = [{"role": "user", "content": text}]
        st, obj = self.post("/v1/agent/chat/completions", {
            "session_id": sid, "mode": "full", "messages": msgs,
            "temperature": 0.0, "max_tokens": max_tokens,
        })
        return st, obj, msgs

    def chat_delta(self, sid, lease, msgs, max_tokens=4):
        return self.post("/v1/agent/chat/completions", {
            "session_id": sid, "mode": "delta", "parent_lease": lease, "messages": msgs,
            "temperature": 0.0, "max_tokens": max_tokens,
        })

    def hints(self, lease_id, body):
        return self.post(f"/v1/agent/leases/{lease_id}/hints", body)

    def stop(self, sig=signal.SIGTERM, wait=5):
        if self.proc.poll() is None:
            self.proc.send_signal(sig)
            try:
                self.proc.wait(timeout=wait)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=3)
        self.mock.close()


def prompt_len(text, tools=None):
    global _TOK
    if _TOK is None:
        from transformers import AutoTokenizer
        _TOK = AutoTokenizer.from_pretrained(TOKENIZER, trust_remote_code=True)
    s = _TOK.apply_chat_template([{"role": "user", "content": text}], tools=tools, tokenize=False,
                                 add_generation_prompt=True, enable_thinking=False)
    return len(_TOK.encode(s, add_special_tokens=False))


def wait_until(fn, timeout=3.0, interval=0.05):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if fn():
            return True
        time.sleep(interval)
    return False


def test_tombstone_retains_tools_on_resync():
    tool = [{"type": "function", "function": {
        "name": "bash", "description": "run a command",
        "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}}}]
    text = "use bash tool"
    expected = prompt_len(text, tools=tool)
    assert expected > prompt_len(text), (expected, prompt_len(text))
    env = Env()
    try:
        env.handshake("tools_ttl", ttl_ms=220, tools=tool)
        st, r0, _ = env.chat_full("tools_ttl", text)
        assert st == 200 and r0["agent_session"]["prompt_tokens_expected"] == expected, (r0["agent_session"], expected)
        assert wait_until(lambda: env.get("/v1/agent/sessions/tools_ttl")[0] == 404, timeout=3.0)
        # full resync body omits tools; tombstone must restore session tools
        st, r1, _ = env.chat_full("tools_ttl", text)
        assert st == 200, (st, r1)
        assert r1["agent_session"]["prompt_tokens_expected"] == expected, (r1["agent_session"]["prompt_tokens_expected"], expected)
    finally:
        env.stop()


def test_ttl_idle_reclaim_and_resync():
    env = Env()
    try:
        sid = "ttl1"
        env.handshake(sid, ttl_ms=250)
        st, obj, msgs = env.chat_full(sid, "ttl test one")
        assert st == 200, (st, obj)
        lease = obj["agent_session"]["lease_id"]
        eng = "ags-" + sid
        assert wait_until(lambda: env.get(f"/v1/agent/sessions/{sid}")[0] == 404, timeout=3.0), "session not reclaimed"
        events, active, _ = env.mock.snapshot()
        assert ("close", eng) in events, events
        assert eng not in active, active
        st2, r2 = env.chat_delta(sid, lease, [{"role": "user", "content": "next"}])
        assert st2 == 409, (st2, r2)
        a = r2.get("agent_session") or {}
        assert a.get("state") == "parent_expired" and a.get("reason") == "ttl_expired" and a.get("action") == "full_resend", a
        # full resync recreates session with same sid and reopens engine session
        st3, r3, _ = env.chat_full(sid, "ttl test one")
        assert st3 == 200, (st3, r3)
        st4, h = env.get("/health")
        assert st4 == 200 and h["active_sessions"] == 1 and h["engine_open_sessions"] == 1, h
        st5, sp2 = env.get(f"/v1/agent/sessions/{sid}")
        new_eng = sp2["engine_session_id"]
        events2, active2, _ = env.mock.snapshot()
        assert new_eng != eng and ("open", new_eng) in events2 and new_eng in active2 and eng not in active2, (events2, active2)
    finally:
        env.stop()


def test_sliding_ttl_hint_extends_session():
    env = Env()
    try:
        sid = "slide"
        env.handshake(sid, ttl_ms=350)
        st, obj, _ = env.chat_full(sid, "sliding ttl")
        assert st == 200
        lease = obj["agent_session"]["lease_id"]
        time.sleep(0.18)
        st, h = env.hints(lease, {"ttl_ms": 350})
        assert st == 200 and h["state"] == "ok", (st, h)
        time.sleep(0.22)  # now t ~0.40 > original 0.35, but extended
        st, s = env.get(f"/v1/agent/sessions/{sid}")
        assert st == 200 and s["state"] == "active", (st, s)
        st, r = env.chat_delta(sid, lease, [
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "ping"},
        ])
        assert st == 200, (st, r)
        # let it idle out
        assert wait_until(lambda: env.get(f"/v1/agent/sessions/{sid}")[0] == 404, timeout=3.0), "extended session not reclaimed"
        events, active, _ = env.mock.snapshot()
        assert ("close", "ags-" + sid) in events and "ags-" + sid not in active
    finally:
        env.stop()


def test_budget_priority_eviction_and_tombstone():
    texts = {k: f"Budget prompt {k} " + ("alpha beta gamma " * 6) for k in ("A", "B", "C", "D")}
    lens = {k: prompt_len(v) for k, v in texts.items()}
    # budget fits any two sessions, but not three
    budget = max(lens["A"] + lens["B"], lens["A"] + lens["C"], lens["B"] + lens["C"],
                 lens["A"] + lens["D"], lens["B"] + lens["D"], lens["C"] + lens["D"])
    assert sum(sorted(lens.values())[:3]) > budget, (lens, budget)
    env = Env(["--protected-token-budget", str(budget)])
    try:
        env.handshake("A", priority="interactive")
        st, ra, _ = env.chat_full("A", texts["A"])
        assert st == 200 and ra["agent_session"]["prompt_tokens_expected"] == lens["A"], (ra["agent_session"], lens["A"])
        lease_a = ra["agent_session"]["lease_id"]
        env.handshake("B", priority="normal")
        st, rb, _ = env.chat_full("B", texts["B"])
        assert st == 200
        lease_b = rb["agent_session"]["lease_id"]
        # C admission must evict B (normal) and keep A (interactive)
        env.handshake("C", priority="normal")
        st, rc, _ = env.chat_full("C", texts["C"])
        assert st == 200, (st, rc)
        st_b, r_b = env.chat_delta("B", lease_b, [{"role": "user", "content": "x"}])
        assert st_b == 409 and (r_b.get("agent_session") or {}).get("reason") == "budget_evicted", (st_b, r_b)
        assert env.get("/v1/agent/sessions/A")[0] == 200
        events, active, _ = env.mock.snapshot()
        assert ("close", "ags-B") in events and "ags-B" not in active, events
        # D admission must evict C (normal) and still keep A (interactive)
        env.handshake("D", priority="normal")
        st, rd, _ = env.chat_full("D", texts["D"])
        assert st == 200, (st, rd)
        st_c, r_c = env.chat_delta("C", rc["agent_session"]["lease_id"], [{"role": "user", "content": "x"}])
        assert st_c == 409 and (r_c.get("agent_session") or {}).get("reason") == "budget_evicted", (st_c, r_c)
        assert env.get("/v1/agent/sessions/A")[0] == 200
        st_d, stats = env.get("/v1/agent/stats")
        assert st_d == 200 and stats["protected_tokens_est"] <= budget, stats
        assert stats["stats"]["budget_evictions"] >= 2 and stats["tombstones"] >= 2, stats
    finally:
        env.stop()


def test_max_active_sessions_lru():
    texts = {k: f"Count test {k} " + ("one two three " * 5) for k in ("A", "B", "C")}
    env = Env(["--max-active-sessions", "2"])
    try:
        for k in ("A", "B"):
            env.handshake(k)
            st, r, _ = env.chat_full(k, texts[k])
            assert st == 200
        st, ra, _ = env.chat_full("A", texts["A"])  # refresh A activity? new session; keep A older
        # Actually A was refreshed by second full; create C should evict B? Let's use new control:
        # Fresh scenario: A, B created in order; C admission evicts least-recently-active (B if A refreshed).
        st_c, rc, _ = env.chat_full("C", texts["C"])
        assert st_c == 200, (st_c, rc)
        # A was refreshed last -> B (older last_activity) should be evicted
        assert env.get("/v1/agent/sessions/B")[0] == 404
        assert env.get("/v1/agent/sessions/A")[0] == 200
        assert env.get("/v1/agent/sessions/C")[0] == 200
        events, active, _ = env.mock.snapshot()
        assert ("close", "ags-B") in events and len(active) == 2, (events, active)
    finally:
        env.stop()


def test_expected_next_stale_evicted_before_lru():
    texts = {k: f"Stale hint {k} " + ("tool output token " * 5) for k in ("old", "stale_new", "new")}
    lens = {k: prompt_len(v) for k, v in texts.items()}
    budget = max(lens[k] + lens[j] for k in lens for j in lens if k < j)
    env = Env(["--protected-token-budget", str(budget)])
    try:
        env.handshake("old")
        st, ro, _ = env.chat_full("old", texts["old"])
        assert st == 200
        env.handshake("stale_new")
        st, rs, _ = env.chat_full("stale_new", texts["stale_new"])
        assert st == 200
        lease_s = rs["agent_session"]["lease_id"]
        st, h = env.hints(lease_s, {"expected_next_ms": [50, 50], "priority": "normal"})
        assert st == 200
        time.sleep(0.75)  # > 50ms + max(0.5s, 50ms) => stale_new is stale
        env.handshake("new")
        st, rn, _ = env.chat_full("new", texts["new"])
        assert st == 200, (st, rn)
        # stale_new was newer than old but had expired expected_next hint -> evicted first
        assert env.get("/v1/agent/sessions/stale_new")[0] == 404, "stale expected_next session should be evicted"
        assert env.get("/v1/agent/sessions/old")[0] == 200
        assert env.get("/v1/agent/sessions/new")[0] == 200
    finally:
        env.stop()


def test_release_closes_engine_and_frees_budget():
    texts = {k: f"Release hint {k} " + ("payload words here " * 5) for k in ("A", "B", "C")}
    lens = {k: prompt_len(v) for k, v in texts.items()}
    budget = max(lens["A"] + lens["B"], lens["A"] + lens["C"], lens["B"] + lens["C"])
    env = Env(["--protected-token-budget", str(budget)])
    try:
        for k in ("A", "B"):
            env.handshake(k)
            st, r, _ = env.chat_full(k, texts[k])
            assert st == 200
            if k == "A":
                lease_a = r["agent_session"]["lease_id"]
        st, h = env.hints(lease_a, {"release": True})
        assert st == 200 and h["state"] == "released" and h["engine_close"] and h["engine_close"][0] == 200, h
        events, active, _ = env.mock.snapshot()
        assert "ags-A" not in active and ("close", "ags-A") in events
        st, sess = env.get("/v1/agent/sessions/A")
        assert st == 200 and sess["engine_open"] is False and sess["protected_token_len"] == 0, sess
        # C now fits because A no longer holds engine KV; B must not be evicted
        env.handshake("C")
        st, rc, _ = env.chat_full("C", texts["C"])
        assert st == 200, (st, rc)
        assert env.get("/v1/agent/sessions/B")[0] == 200
        # Full resync on released-delta session A reopens engine (evicting one to fit)
        st_a, ra, _ = env.chat_full("A", texts["A"])
        assert st_a == 200, (st_a, ra)
        assert env.get("/v1/agent/sessions/A")[0] == 200
    finally:
        env.stop()


def test_inflight_protects_from_ttl_and_budget_busy():
    # Part 1: in-flight request longer than session TTL must not be reclaimed.
    env = Env()
    try:
        env.mock.chat_delay = 0.35
        env.handshake("flight", ttl_ms=200)
        res = {}

        def run():
            res["st"], res["obj"], _ = env.chat_full("flight", "slow request")

        t = threading.Thread(target=run)
        t.start()
        time.sleep(0.30)  # past session TTL, request still in flight
        st, s = env.get("/v1/agent/sessions/flight")
        assert st == 200 and s["inflight"] == 1 and s["state"] == "active", (st, s)
        t.join(timeout=3)
        assert res["st"] == 200, (res.get("st"), res.get("obj"))
        # after end_request_inflight touched activity, it should expire after idle TTL
        assert wait_until(lambda: env.get("/v1/agent/sessions/flight")[0] == 404, timeout=3.0)
    finally:
        env.stop()

    # Part 2: budget busy when the only victim is in flight.
    text = "Inflight budget " + ("delta tokens payload " * 16)
    L = prompt_len(text)
    assert L > 60, L
    env = Env(["--protected-token-budget", str(L + 50)])  # fits A + its delta, not A + B
    try:
        env.handshake("A")
        st, ra, _ = env.chat_full("A", text)
        assert st == 200, (st, ra)
        lease_a = ra["agent_session"]["lease_id"]
        env.mock.chat_delay = 0.35
        res = {}

        def slow_delta():
            res["a"] = env.chat_delta("A", lease_a, [
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "slow delta"},
            ])

        t = threading.Thread(target=slow_delta)
        t.start()
        time.sleep(0.08)
        env.handshake("B")
        st_b, rb, _ = env.chat_full("B", text)
        assert st_b == 429, (st_b, rb)
        a = rb.get("agent_session") or {}
        assert a.get("state") == "budget_busy" and a.get("reason") == "budget_sessions_inflight" and a.get("action") == "retry", a
        t.join(timeout=3)
        assert res["a"][0] == 200, res["a"]
        # after A is idle, B can evict A and succeed
        env.mock.chat_delay = 0.0
        st_b2, rb2, _ = env.chat_full("B", text)
        assert st_b2 == 200, (st_b2, rb2)
        assert env.get("/v1/agent/sessions/A")[0] == 404
        assert env.get("/v1/agent/sessions/B")[0] == 200
    finally:
        env.stop()


def test_budget_exceeded_single_request():
    text = "Oversize request " + ("a lot of tokens " * 10)
    L = prompt_len(text)
    env = Env(["--protected-token-budget", str(max(1, L - 5))])
    try:
        env.handshake("big")
        st, r, _ = env.chat_full("big", text)
        assert st == 413, (st, r)
        a = r.get("agent_session") or {}
        assert r["error"]["type"] == "budget_exceeded" and a.get("reason") == "protected_budget_exceeded", r
        _, _, calls = env.mock.snapshot()
        assert len(calls) == 0, "engine must not be called when single request exceeds budget"
    finally:
        env.stop()


def test_graceful_shutdown_and_orphan_journal():
    tmp = tempfile.mkdtemp(prefix="p2b-journal-")
    journal = os.path.join(tmp, "sessions.journal")
    env = Env(["--session-journal", journal])
    try:
        env.handshake("J1")
        st, r, _ = env.chat_full("J1", "journal test")
        assert st == 200
        with open(journal) as f:
            lines = [x.strip() for x in f if x.strip()]
        assert lines == ["ags-J1"], lines
        # hard kill: journal keeps orphan id; new gateway must close it on startup
        env.proc.kill()
        env.proc.wait(timeout=3)
        env2 = Env(["--session-journal", journal])
        try:
            ok = wait_until(lambda: ("close", "ags-J1") in env2.mock.snapshot()[0], timeout=2.0)
            assert ok, env2.mock.snapshot()[0]
            assert "ags-J1" not in env2.mock.snapshot()[1]
            with open(journal) as f:
                assert not [x for x in f if x.strip()]
            env2.handshake("J2")
            st, r, _ = env2.chat_full("J2", "graceful test")
            assert st == 200
            env2.proc.send_signal(signal.SIGTERM)
            env2.proc.wait(timeout=5)
            events, active, _ = env2.mock.snapshot()
            assert ("close", "ags-J2") in events and not active, (events, active)
            with open(journal) as f:
                assert not [x for x in f if x.strip()]
        finally:
            env2.stop()
    finally:
        try:
            env.mock.close()
        except Exception:  # noqa: BLE001
            pass


def test_close_failure_retry():
    env = Env()
    try:
        env.handshake("retry", ttl_ms=200)
        st, _r, _ = env.chat_full("retry", "close retry")
        assert st == 200
        env.mock.fail_close_once = True
        assert wait_until(lambda: env.get("/v1/agent/sessions/retry")[0] == 404, timeout=3.0)
        assert wait_until(lambda: ("close", "ags-retry") in env.mock.snapshot()[0], timeout=2.0), env.mock.snapshot()[0]
        assert "ags-retry" not in env.mock.snapshot()[1]
        st, stats = env.get("/v1/agent/stats")
        assert st == 200 and stats["pending_closes"] == 0, stats
        assert stats["stats"]["engine_close_failures"] >= 1, stats
    finally:
        env.stop()


TESTS = [
    ("tombstone_retains_tools", test_tombstone_retains_tools_on_resync),
    ("ttl_idle_reclaim_and_resync", test_ttl_idle_reclaim_and_resync),
    ("sliding_ttl_hint", test_sliding_ttl_hint_extends_session),
    ("budget_priority_eviction", test_budget_priority_eviction_and_tombstone),
    ("max_active_sessions_lru", test_max_active_sessions_lru),
    ("expected_next_stale", test_expected_next_stale_evicted_before_lru),
    ("release_budget", test_release_closes_engine_and_frees_budget),
    ("inflight_budget_busy", test_inflight_protects_from_ttl_and_budget_busy),
    ("budget_exceeded", test_budget_exceeded_single_request),
    ("shutdown_orphan_journal", test_graceful_shutdown_and_orphan_journal),
    ("close_failure_retry", test_close_failure_retry),
]


def main():
    global TOKENIZER
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default=TOKENIZER)
    ap.add_argument("--filter", default="")
    args = ap.parse_args()
    TOKENIZER = args.tokenizer
    failed = 0
    for name, fn in TESTS:
        if args.filter and args.filter not in name:
            continue
        t0 = time.time()
        try:
            fn()
            print(f"PASS {name} ({time.time() - t0:.2f}s)", flush=True)
        except Exception as e:  # noqa: BLE001
            failed += 1
            import traceback
            print(f"FAIL {name}: {e!r}\n{traceback.format_exc()}", flush=True)
    print(f"\n{len(TESTS) - failed if not args.filter else 'filtered'} tests done, failed={failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
