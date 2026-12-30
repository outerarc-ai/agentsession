#!/usr/bin/env python3
"""P1 perf A/B: measure warm steady-state TTFT / host / wire across submission arms.

Arms (all warm prefix-cache, greedy, streaming, max_tokens=4, delta fresh ~400 tokens):
  A_direct_full_messages        client -> sglang full messages (P0 baseline)
  B_gw_full_messages            gateway full mode, engine gets messages (hop overhead)
  C_gw_delta_input_ids_minimal  gateway delta, engine gets input_ids + minimal messages
  D_gw_delta_input_ids_full     gateway delta, engine gets input_ids + full messages
  E_gw_delta_engine_messages     gateway delta, engine gets full messages (server renders)

For each target context length, state0 is shared and warmed once (cold TTFT recorded);
each (arm, round) uses unique delta tokens (unique call ids / filler seeds) so fresh
delta prefill is not served from another arm's radix cache.
"""

import argparse
import copy
import http.client
import json
import os
import signal
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ags_workload as wl  # noqa: E402

ARMS = [
    ("A_direct_full_messages", None, None, False, False),
    ("B_gw_full_messages", "messages", "full", False, True),
    ("C_gw_delta_input_ids_minimal", "input_ids", "minimal", True, True),
    ("D_gw_delta_input_ids_full", "input_ids", "full", True, True),
    ("E_gw_delta_engine_messages", "messages", "full", True, True),
]
GW_ARMS = {a[0] for a in ARMS if a[4]}


def stream_post(host, port, path, body, timeout=900):
    raw = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    conn.request("POST", path, body=raw, headers={"Content-Type": "application/json"})
    t_sent = time.perf_counter()
    resp = conn.getresponse()
    t_headers = time.perf_counter()
    if resp.status != 200:
        data = resp.read()
        conn.close()
        return {"status": resp.status, "raw": data[:500].decode("utf-8", "replace"), "client_body_bytes": len(raw)}
    t_first = None
    ttft = None
    n_content = 0
    usage = None
    meta_session = None
    finish = None
    try:
        while True:
            line = resp.readline()
            if not line:
                break
            if t_first is None:
                t_first = time.perf_counter()
            s = line.decode("utf-8", "replace").strip()
            if not s.startswith("data:"):
                continue
            p = s[5:].strip()
            if p == "[DONE]":
                break
            try:
                obj = json.loads(p)
            except Exception:  # noqa: BLE001
                continue
            if obj.get("agent_session"):
                meta_session = obj["agent_session"]
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices") or []:
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
                delta = ch.get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls"):
                    n_content += 1
                    if ttft is None:
                        ttft = time.perf_counter()
    finally:
        conn.close()
    t_end = time.perf_counter()
    if ttft is None:
        ttft = t_end
    out = {
        "status": 200,
        "client_body_bytes": len(raw),
        "connect_send_ms": round((t_sent - t0) * 1000.0, 3),
        "headers_ms": round((t_headers - t0) * 1000.0, 3),
        "ttft_ms": round((ttft - t0) * 1000.0, 3),
        "total_ms": round((t_end - t0) * 1000.0, 3),
        "first_line_ms": round(((t_first or t_end) - t0) * 1000.0, 3),
        "n_content_chunks": n_content,
        "finish_reason": finish,
        "usage": usage,
        "agent_session": meta_session,
    }
    return out


def extract_usage_fields(u):
    if not u:
        return {}
    details = u.get("prompt_tokens_details") or {}
    cached = details.get("cached_tokens")
    if cached is None:
        cached = u.get("cached_tokens")
    prompt = u.get("prompt_tokens")
    return {
        "prompt_tokens": prompt,
        "completion_tokens": u.get("completion_tokens"),
        "cached_tokens": cached,
        "fresh_tokens": (prompt - cached) if (prompt is not None and cached is not None) else None,
    }


def start_gateway(args, log_path):
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ags_gateway.py")
    cmd = [
        sys.executable, script,
        "--listen", f"127.0.0.1:{args.port}",
        "--upstream", f"http://{args.upstream_host}:{args.upstream_port}",
        "--tokenizer", args.tokenizer,
        "--model", args.model,
        "--log", log_path,
        "--max-context", str(args.max_context),
    ]
    if getattr(args, "engine_native_session", False):
        cmd.append("--engine-native-session")
    if getattr(args, "strict_verify", False):
        cmd.append("--strict-verify")
    out = open(log_path + ".stdout", "ab")
    proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT)
    deadline = time.time() + 180
    while time.time() < deadline:
        try:
            c = http.client.HTTPConnection("127.0.0.1", args.port, timeout=2)
            c.request("GET", "/health")
            r = c.getresponse()
            data = r.read()
            c.close()
            if r.status == 200 and b'"ok": true' in data or (r.status == 200 and b'"ok":true' in data):
                return proc
        except Exception:  # noqa: BLE001
            pass
        if proc.poll() is not None:
            raise RuntimeError("gateway exited early")
        time.sleep(0.4)
    raise RuntimeError("gateway failed to become healthy")


def pct(vals, q):
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[idx]


def summarize(records, key_fn, fields):
    groups = {}
    for r in records:
        k = key_fn(r)
        groups.setdefault(k, []).append(r)
    out = {}
    for k, rs in groups.items():
        row = {"n": len(rs)}
        for f in fields:
            vals = [r.get(f) for r in rs if isinstance(r.get(f), (int, float))]
            if not vals:
                row[f] = None
                continue
            row[f + "_median"] = round(statistics.median(vals), 2)
            row[f + "_mean"] = round(statistics.mean(vals), 2)
            row[f + "_min"] = round(min(vals), 2)
            row[f + "_max"] = round(max(vals), 2)
            row[f + "_p95"] = round(percentile(vals, 0.95), 2)
        out["/".join(map(str, k))] = row
    return out


def percentile(vals, q):
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--targets", default="16000,32000,38000")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--turns", type=int, default=3)
    ap.add_argument("--delta-tokens", type=int, default=400)
    ap.add_argument("--max-tokens", type=int, default=4)
    ap.add_argument("--upstream-host", default="127.0.0.1")
    ap.add_argument("--upstream-port", type=int, default=31000)
    ap.add_argument("--tokenizer", default="scratch/tokenizer-qwen3-8b")
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--port", type=int, default=31230)
    ap.add_argument("--max-context", type=int, default=40960)
    ap.add_argument("--gateway-log", default="")
    ap.add_argument("--engine-native-session", action="store_true")
    ap.add_argument("--strict-verify", action="store_true")
    ap.add_argument("--no-spawn", action="store_true")
    ap.add_argument("--arms", default="", help="optional comma-separated arm names")
    args = ap.parse_args()

    out_dir = os.path.dirname(os.path.abspath(args.out_json))
    os.makedirs(out_dir, exist_ok=True)
    glog = args.gateway_log or os.path.join(out_dir, "gateway.jsonl")
    if os.path.exists(glog):
        os.remove(glog)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    kw = {"enable_thinking": False}
    runid = time.strftime("%H%M%S") + "-" + os.urandom(2).hex()
    targets = [int(x) for x in args.targets.split(",")]
    arms = ARMS if not args.arms else [a for a in ARMS if a[0] in {x.strip() for x in args.arms.split(",")}]
    if not arms:
        raise SystemExit("no matching arms")
    proc = None
    try:
        if not args.no_spawn:
            proc = start_gateway(args, glog)
        records = []
        cold_records = []
        meta_all = []
        for target in targets:
            t_build0 = time.time()
            base_sys = f"Workspace snapshot id: p1bench-{runid}-ctx{target}.\n" + wl.SYSTEM_PROMPT
            initial, _, meta = wl.build_initial_and_deltas(
                tok, target, kw, wl.TOOLS, n_deltas=0, delta_result_tokens=args.delta_tokens, system_prompt=base_sys
            )
            meta["build_s"] = round(time.time() - t_build0, 2)
            print(f"[ctx~{target}] built initial: closed_tokens={meta['initial_closed_tokens']} steps={meta['initial_steps']} in {meta['build_s']}s", flush=True)
            meta_all.append(meta)

            # warm state0 once (cold prefill baseline for this context)
            st0_body = {
                "model": args.model, "messages": initial, "tools": wl.TOOLS, "tool_choice": "auto",
                "temperature": 0.0, "max_tokens": args.max_tokens, "stream": True,
                "stream_options": {"include_usage": True},
                "chat_template_kwargs": kw,
            }
            cold = stream_post(args.upstream_host, args.upstream_port, "/v1/chat/completions", st0_body)
            cold["target"] = target
            cold["kind"] = "cold_state0_direct"
            cold["usage_f"] = extract_usage_fields(cold.get("usage"))
            cold_records.append(cold)
            print(f"[ctx~{target}] cold state0 TTFT={cold.get('ttft_ms')}ms prompt={cold['usage_f'].get('prompt_tokens')} cached={cold['usage_f'].get('cached_tokens')}", flush=True)

            for rnd in range(args.rounds):
                # rotate arm order across rounds to decorrelate arm identity from time drift
                order = arms[rnd % len(arms):] + arms[: rnd % len(arms)]
                for arm, engine_input, engine_messages, uses_delta, is_gw in order:
                    arm_idx = [a[0] for a in ARMS].index(arm)
                    # unique deltas per arm/round so fresh prefill is not shared across arms/runs
                    deltas = []
                    for i in range(args.turns):
                        step = 100000 + target * 10 + arm_idx * 1000 + rnd * 100 + i
                        deltas.append(wl.make_pair(step, args.delta_tokens, tok))
                    states = [initial]
                    for d in deltas:
                        states.append(states[-1] + d)
                    sid = f"bench-{runid}-{target}-{arm_idx}-{rnd}"
                    if is_gw:
                        c = http.client.HTTPConnection("127.0.0.1", args.port, timeout=60)
                        body = {"session_id": sid, "ttl_ms": 600000, "tools": wl.TOOLS, "tool_choice": "auto"}
                        c.request("POST", "/v1/agent/sessions", body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
                        r = c.getresponse(); r.read(); c.close()
                        if r.status != 200:
                            raise RuntimeError(f"handshake failed {r.status}")
                    lease = None
                    for turn in range(args.turns + 1):
                        if is_gw:
                            if turn == 0 or not uses_delta:
                                req = {
                                    "session_id": sid, "mode": "full", "messages": states[turn],
                                    "temperature": 0.0, "max_tokens": args.max_tokens, "stream": True,
                                    "engine_input": engine_input, "engine_messages": engine_messages,
                                }
                            else:
                                req = {
                                    "session_id": sid, "mode": "delta", "parent_lease": lease, "messages": deltas[turn - 1],
                                    "temperature": 0.0, "max_tokens": args.max_tokens, "stream": True,
                                    "engine_input": engine_input, "engine_messages": engine_messages,
                                }
                            path = "/v1/agent/chat/completions"
                            res = stream_post("127.0.0.1", args.port, path, req)
                            if res.get("status") != 200:
                                raise RuntimeError(f"gateway request failed: {res}")
                            a = res.get("agent_session") or {}
                            if not a.get("lease_id"):
                                raise RuntimeError(f"missing agent_session meta: {res.get('finish_reason')} {res.get('agent_session')}")
                            lease = a["lease_id"]
                            gw = a.get("gw_ms") or {}
                            usage_f = extract_usage_fields(res.get("usage"))
                        else:
                            req = {
                                "model": args.model, "messages": states[turn], "tools": wl.TOOLS, "tool_choice": "auto",
                                "temperature": 0.0, "max_tokens": args.max_tokens, "stream": True,
                                "stream_options": {"include_usage": True},
                                "chat_template_kwargs": kw,
                            }
                            res = stream_post(args.upstream_host, args.upstream_port, "/v1/chat/completions", req)
                            if res.get("status") != 200:
                                raise RuntimeError(f"direct request failed: {res}")
                            usage_f = extract_usage_fields(res.get("usage"))
                            gw = {}
                        rec = {
                            "target": target,
                            "arm": arm,
                            "round": rnd,
                            "turn": turn,
                            "phase": "warmup_turn0" if turn == 0 else "delta_turn",
                            "ttft_ms": res.get("ttft_ms"),
                            "total_ms": res.get("total_ms"),
                            "headers_ms": res.get("headers_ms"),
                            "connect_send_ms": res.get("connect_send_ms"),
                            "client_body_bytes": res.get("client_body_bytes"),
                            "gateway_in_ms": res.get("agent_session", {}).get("gw_ms", {}).get("gw_total_ms") if res.get("agent_session") else None,
                            "gw_upstream_first_content_ms": gw.get("upstream_first_content_ms"),
                            "gw_resolve_ms": gw.get("resolve_ms"),
                            "gw_stitch_ms": gw.get("stitch_ms"),
                            "gw_json_encode_ms": gw.get("json_encode_ms"),
                            "gw_open_session_ms": gw.get("open_session_ms"),
                            "gw_build_body_ms": gw.get("build_body_ms"),
                            "engine_body_bytes": gw.get("engine_body_bytes"),
                            "prompt_expected": (res.get("agent_session") or {}).get("prompt_tokens_expected") if res.get("agent_session") else None,
                            "finish_reason": res.get("finish_reason"),
                            **usage_f,
                        }
                        records.append(rec)
                    if is_gw:
                        try:
                            c = http.client.HTTPConnection("127.0.0.1", args.port, timeout=30)
                            c.request("DELETE", f"/v1/agent/sessions/{sid}")
                            r = c.getresponse(); r.read(); c.close()
                        except Exception:  # noqa: BLE001
                            pass
                    print(f"[ctx~{target}] {arm} round {rnd} done", flush=True)

        # summaries
        delta_records = [r for r in records if r["phase"] == "delta_turn"]
        fields = [
            "ttft_ms", "total_ms", "headers_ms", "client_body_bytes", "engine_body_bytes",
            "prompt_tokens", "cached_tokens", "fresh_tokens",
            "gw_upstream_first_content_ms", "gw_resolve_ms", "gw_stitch_ms",
            "gw_json_encode_ms", "gw_open_session_ms", "gw_build_body_ms", "gateway_in_ms",
        ]
        summary = {
            "tag": "p1-bench-ab",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "runid": runid,
            "config": {
                "targets": targets, "rounds": args.rounds, "turns": args.turns,
                "delta_tokens": args.delta_tokens, "max_tokens": args.max_tokens,
                "upstream": f"{args.upstream_host}:{args.upstream_port}",
                "arms": [a[0] for a in ARMS],
            },
            "workload_meta": meta_all,
            "cold": cold_records,
            "summary_by_arm": summarize(delta_records, lambda r: (r["target"], r["arm"]), fields),
            "summary_by_arm_round": summarize(delta_records, lambda r: (r["target"], r["arm"], r["round"]), fields),
            "records": records,
        }
        with open(args.out_json, "w") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print("\n=== P1 perf A/B summary (delta turns, median) ===")
        for k, row in sorted(summary["summary_by_arm"].items()):
            print(f"{k:48s} n={row['n']:2d} ttft={row.get('ttft_ms_median')}ms total={row.get('total_ms_median')}ms "
                  f"cached={row.get('cached_tokens_median')} fresh={row.get('fresh_tokens_median')} "
                  f"clientB={row.get('client_body_bytes_median')} engineB={row.get('engine_body_bytes_median')}")
        print("\n=== cold state0 direct ===")
        for c in cold_records:
            print(f"target={c['target']} prompt={c['usage_f'].get('prompt_tokens')} cached={c['usage_f'].get('cached_tokens')} ttft={c['ttft_ms']}ms total={c['total_ms']}ms")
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
