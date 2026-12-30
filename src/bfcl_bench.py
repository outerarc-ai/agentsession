#!/usr/bin/env python3
"""Minimal BFCL multi-turn runner using the official BFCL dataset, handler and checker.

Requires a checkout of the official BFCL package (``bfcl_eval``) on PYTHONPATH,
e.g. ``PYTHONPATH=scratch/bfcl``. Generation talks to an OpenAI-compatible
endpoint (engine directly for vanilla, openai_delta_proxy for the delta arm).
"""
import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["generate", "evaluate", "all"], default="all")
    ap.add_argument("--category", default="multi_turn_base")
    ap.add_argument("--result", required=True)
    ap.add_argument("--limit", type=int, default=0, help="deterministic first-N by BFCL id order; 0 = all")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--ids", default="", help="comma-separated explicit ids")
    ap.add_argument("--temperature", type=float, default=0.001)
    ap.add_argument("--base-url", default="")
    ap.add_argument("--model-name", default="qwen3-8b")
    args = ap.parse_args()
    if args.base_url:
        os.environ["OPENAI_BASE_URL"] = args.base_url
        os.environ["OPENAI_API_KEY"] = "EMPTY"
    return args


def load_subset(args):
    from bfcl_eval.utils import load_dataset_entry, load_ground_truth_entry, sort_key

    entries = sorted(load_dataset_entry(args.category), key=sort_key)
    gts = {e["id"]: e for e in load_ground_truth_entry(args.category)}
    if args.ids:
        wanted = [x.strip() for x in args.ids.split(",") if x.strip()]
        by_id = {e["id"]: e for e in entries}
        entries = [by_id[i] for i in wanted]
    else:
        entries = entries[args.offset:]
        if args.limit:
            entries = entries[:args.limit]
    pairs = [(e, gts[e["id"]]["ground_truth"]) for e in entries]
    return pairs


def generate(args, pairs):
    from bfcl_eval.model_handler.api_inference.openai_completion import OpenAICompletionsHandler
    from bfcl_eval.utils import make_json_serializable, sort_key  # noqa: F401

    os.makedirs(os.path.dirname(os.path.abspath(args.result)), exist_ok=True)
    handler = OpenAICompletionsHandler(model_name=args.model_name, temperature=args.temperature,
                                       registry_name="local-" + args.model_name, is_fc_model=True)
    try:
        from openai_delta_proxy import session_key
    except Exception:
        session_key = None
    records = []
    if os.path.exists(args.result) and os.path.getsize(args.result) > 0:
        existing = {}
        for line in open(args.result, encoding="utf-8"):
            if line.strip():
                o = json.loads(line)
                existing[o["id"]] = o
        records = list(existing.values())
    done = {r["id"] for r in records}
    for i, (entry, gt) in enumerate(pairs):
        if entry["id"] in done:
            continue
        t0 = time.perf_counter()
        try:
            result, metadata = handler.inference_multi_turn_FC(entry, include_input_log=False, exclude_state_log=True)
            err = None
        except Exception as e:
            result, metadata, err = None, {}, repr(e)
        dt = time.perf_counter() - t0
        rec = {"id": entry["id"], "result": result, "wall_s": round(dt, 3),
               "n_turns": len(entry.get("question") or []),
               "context_chars": len(json.dumps(entry.get("question"))),
               "error": err,
               "latency_s": [round(x, 4) for turn in (metadata.get("latency") or []) for x in turn],
               "input_tokens": [x for turn in (metadata.get("input_token_count") or []) for x in turn],
               "output_tokens": [x for turn in (metadata.get("output_token_count") or []) for x in turn]}
        if session_key is not None:
            try:
                rec["key"] = session_key(entry["question"][0], args.model_name)
            except Exception:
                pass
        records.append(make_json_serializable(rec))
        with open(args.result + ".tmp", "w", encoding="utf-8") as f:
            for r in sorted(records, key=lambda x: sort_key(x)):
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(args.result + ".tmp", args.result)
        print(f"[{i+1}/{len(pairs)}] {entry['id']} {dt:.2f}s err={err} turns={len(entry.get('question') or [])}", flush=True)


def evaluate(args, pairs):
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import multi_turn_checker
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils import is_empty_execute_response
    from bfcl_eval.model_handler.api_inference.openai_completion import OpenAICompletionsHandler
    from bfcl_eval.utils import make_json_serializable

    handler = OpenAICompletionsHandler(model_name=args.model_name, temperature=args.temperature,
                                       registry_name="local-" + args.model_name, is_fc_model=True)
    res = {}
    for line in open(args.result, encoding="utf-8"):
        if line.strip():
            o = json.loads(line)
            res[o["id"]] = o
    valid = 0
    details = []
    for entry, gt in pairs:
        rec = res.get(entry["id"])
        err = None
        ok = False
        if rec is None:
            err = "missing"
        elif rec.get("error"):
            err = "inference_error:" + str(rec["error"])
        else:
            model_result = rec.get("result")
            if not isinstance(model_result, list) or len(model_result) != len(gt):
                err = f"turns_mismatch {len(model_result) if isinstance(model_result, list) else None} vs {len(gt)}"
            else:
                decoded = []
                for turn in model_result:
                    single = []
                    for item in turn:
                        try:
                            dec = handler.decode_execute(item, has_tool_call_tag=False)
                            if is_empty_execute_response(dec):
                                continue
                            single.append(dec)
                        except Exception:
                            continue
                    decoded.append(single)
                prompt = copy.deepcopy(entry)
                prompt.pop("function", None)
                try:
                    chk = multi_turn_checker(decoded, gt, prompt, args.category, handler.model_name_underline_replaced)
                    ok = bool(chk.get("valid"))
                    if not ok:
                        err = json.dumps(make_json_serializable(chk), ensure_ascii=False)[:500]
                except Exception as e:
                    err = "checker_error:" + repr(e)
        if ok:
            valid += 1
        details.append({"id": entry["id"], "valid": ok, "error": err, "wall_s": (rec or {}).get("wall_s"),
                        "key": (rec or {}).get("key"), "n_turns": len(entry.get("question") or []),
                        "n_steps": sum(len(t) for t in ((rec or {}).get("result") or [])) if isinstance((rec or {}).get("result"), list) else 0})
    summary = {"category": args.category, "n": len(pairs), "valid": valid,
               "accuracy": round(valid / len(pairs), 4) if pairs else 0.0,
               "details": details}
    out = args.result + ".eval.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: summary[k] for k in ("category", "n", "valid", "accuracy")}))
    print("wrote", out)


def main():
    args = parse_args()
    pairs = load_subset(args)
    if args.phase in ("generate", "all"):
        generate(args, pairs)
    if args.phase in ("evaluate", "all"):
        evaluate(args, pairs)


if __name__ == "__main__":
    main()
