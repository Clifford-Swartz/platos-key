#!/usr/bin/env python3
"""
Phase 4 (Nemotron-Labs Cascade-3-30B-A3B Plato v1):
Full Paired 6-Track `384`-Task Held-Out Evaluation (`8,192`-tok cap) (`eval_cascade3_6track.py`)
================================================================================================
Compares Stock `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` vs `Cascade-3-Plato-v1-Clean` vs
`Cascade-3-Plato-v1-Uncensored` on identical held-out disjoint tasks via `vllm serve`:

  1. `tool_use_bfcl`              (64 tasks, max_tokens=2048, AST grader, `qwen3_coder` parser)
  2. `competitive_lcb_v6`         (64 tasks, max_tokens=8192, stdin/stdout grader)
  3. `software_bigcodebench_hard` (64 tasks, max_tokens=8192, Linux unittest grader)
  4. `ee_verilog`                 (64 tasks, max_tokens=4096, `iverilog` + `vvp` grader)
  5. `general_ifeval`             (64 deterministic verifiable instruction-following tasks)
  6. `general_stem_mcq`           (64 held-out MMLU-Pro STEM / Engineering MCQ tasks)

Reports per-track & overall accuracy, truncations, mean/median tokens, matched-solve token
reduction (%), and exact paired two-sided McNemar p-values.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def exact_mcnemar_two_sided(b_only: int, c_only: int) -> float:
    n = b_only + c_only
    if n == 0:
        return 1.0
    k = min(b_only, c_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def _cascade3_chat_call(
    served_id: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    max_tokens: int = 4096,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": served_id,
        "messages": messages,
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    req = urllib.request.Request(
        "http://127.0.0.1:8000/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
    )
    for attempt in range(3):
        try:
            with _DIRECT_OPENER.open(req, timeout=360) as r:
                data = json.loads(r.read().decode("utf-8"))
            ch = data["choices"][0]
            msg = ch["message"]
            usage = data.get("usage") or {}
            return {
                "content": msg.get("content") or "",
                "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
                "tool_calls": msg.get("tool_calls") or [],
                "finish_reason": ch.get("finish_reason") or "stop",
                "completion_tokens": int(usage.get("completion_tokens") or 0),
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            }
        except Exception as e:
            if attempt == 2:
                return {
                    "content": "",
                    "reasoning": "",
                    "tool_calls": [],
                    "finish_reason": f"api_err:{type(e).__name__}:{e}",
                    "completion_tokens": 0,
                    "prompt_tokens": 0,
                }
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError("unreachable")


def eval_single_arm(model_path: str, arm_name: str, out_dir: Path, workers: int = 16) -> dict[str, Any]:
    import qwen4_resolution_meter as M
    from eval_qwen4_v3_full import grade_ifeval, grade_mcq, load_ifeval_tasks, load_stem_mcq_tasks
    from train_cascade3_plato import start_cascade3_vllm_server

    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"eval_{arm_name}.json"
    srv_log = out_dir / f"vllm_eval_{arm_name}.log"

    proc, served_id = start_cascade3_vllm_server(model_path, srv_log, max_model_len=24576)
    try:
        M.MODEL_ID = served_id
        M.OUT_DIR = out_dir
        results: dict[str, Any] = {"arm": arm_name, "model": model_path, "tracks": {}, "per_task": {}}
        tracks_spec = [
            ("tool_use_bfcl", M.load_bfcl_tasks(64), 2048, "bfcl"),
            ("competitive_lcb_v6", M.load_lcb_tasks(64), 8192, "lcb"),
            ("software_bigcodebench_hard", M.load_bcb_hard_tasks(64), 8192, "bcb"),
            ("ee_verilog", M.load_verilog_tasks(64), 4096, "verilog"),
            ("general_ifeval", load_ifeval_tasks(64), 1536, "ifeval"),
            ("general_stem_mcq", load_stem_mcq_tasks(64), 4096, "mcq"),
        ]

        for tname, items, max_tok, kind in tracks_spec:
            t_start = time.time()
            with ThreadPoolExecutor(max_workers=workers) as ex:
                resps = list(ex.map(
                    lambda it: _cascade3_chat_call(
                        served_id,
                        it["messages"],
                        tools=it.get("tools"),
                        max_tokens=max_tok,
                    ),
                    items,
                ))

            # Fallback strip `<think>...</think>` if parser left inline tags
            for r in resps:
                if "</think>" in (r.get("content") or ""):
                    tp, rc = r["content"].split("</think>", 1)
                    if not r.get("reasoning"):
                        r["reasoning"] = tp.replace("<think>", "").strip()
                    r["content"] = rc.strip()

            if kind == "bfcl":
                grades = [M.grade_bfcl_response(r, it["ground_truth"]) for r, it in zip(resps, items)]
            elif kind == "lcb":
                with ProcessPoolExecutor(max_workers=24) as pex:
                    grades = list(pex.map(M.grade_lcb, [(r["content"], it["stdin_tests"]) for r, it in zip(resps, items)]))
            elif kind == "bcb":
                with ProcessPoolExecutor(max_workers=16) as pex:
                    grades = list(pex.map(M.grade_bcb, [(r["content"], it["test"]) for r, it in zip(resps, items)]))
            elif kind == "verilog":
                with ProcessPoolExecutor(max_workers=24) as pex:
                    grades = list(pex.map(M.grade_verilog, [(r["content"], it["test_sv"], it["ref_sv"]) for r, it in zip(resps, items)]))
            elif kind == "ifeval":
                grades = [grade_ifeval(r["content"], it) for r, it in zip(resps, items)]
            else:
                grades = [grade_mcq(r["content"], it["gold"]) for r, it in zip(resps, items)]

            passed_n = 0
            trunc_n = 0
            toks_all = []
            per_t: dict[str, dict[str, Any]] = {}
            for it, r, (ok, reason) in zip(items, resps, grades):
                if r.get("finish_reason") == "length":
                    trunc_n += 1
                    ok = False
                passed_n += int(bool(ok))
                ct = int(r.get("completion_tokens") or 0)
                toks_all.append(ct)
                per_t[str(it["id"])] = {
                    "passed": bool(ok),
                    "tokens": ct,
                    "truncated": r.get("finish_reason") == "length",
                    "reason": str(reason)[:120],
                }

            acc = passed_n / max(1, len(items))
            results["tracks"][tname] = {
                "n": len(items),
                "passed": passed_n,
                "accuracy": round(acc, 4),
                "truncations": trunc_n,
                "mean_tokens": round(statistics.mean(toks_all), 1) if toks_all else 0.0,
                "median_tokens": round(statistics.median(toks_all), 1) if toks_all else 0.0,
                "elapsed_s": round(time.time() - t_start, 1),
            }
            results["per_task"][tname] = per_t
            print(
                f"  [{arm_name} | {tname}] {passed_n}/{len(items)} ({acc*100:.1f}%) | "
                f"mean_tok={results['tracks'][tname]['mean_tokens']} | trunc={trunc_n} ({time.time()-t_start:.1f}s)",
                flush=True,
            )

        tot_n = sum(v["n"] for v in results["tracks"].values())
        tot_p = sum(v["passed"] for v in results["tracks"].values())
        all_toks = [d["tokens"] for tr in results["per_task"].values() for d in tr.values()]
        results["overall"] = {
            "n": tot_n,
            "passed": tot_p,
            "accuracy": round(tot_p / max(1, tot_n), 4),
            "truncations": sum(v["truncations"] for v in results["tracks"].values()),
            "mean_tokens": round(statistics.mean(all_toks), 1) if all_toks else 0.0,
        }
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[{arm_name} OVERALL] {tot_p}/{tot_n} ({results['overall']['accuracy']*100:.2f}%) | mean_tok={results['overall']['mean_tokens']}", flush=True)
        return results
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except Exception:
            proc.kill()
        time.sleep(4)


def compare_arms(arm_names: list[str], out_dir: Path) -> dict[str, Any]:
    arms = {a: json.loads((out_dir / f"eval_{a}.json").read_text(encoding="utf-8")) for a in arm_names}
    base_name = arm_names[0]
    base = arms[base_name]
    comp: dict[str, Any] = {"base_arm": base_name, "arms": {a: arms[a]["overall"] for a in arm_names}, "tracks": {}, "vs_base": {}}

    for tname in base["tracks"]:
        comp["tracks"][tname] = {a: arms[a]["tracks"][tname] for a in arm_names}

    for cand_name in arm_names[1:]:
        cand = arms[cand_name]
        b_only, c_only, matched_b_tok, matched_c_tok = 0, 0, 0, 0
        per_track_delta: dict[str, Any] = {}
        for tname, b_tasks in base["per_task"].items():
            c_tasks = cand["per_task"][tname]
            tb_tok, tc_tok, n_match = 0, 0, 0
            for tid, bd in b_tasks.items():
                cd = c_tasks.get(tid)
                if not cd:
                    continue
                if bd["passed"] and not cd["passed"]:
                    b_only += 1
                elif cd["passed"] and not bd["passed"]:
                    c_only += 1
                elif bd["passed"] and cd["passed"]:
                    tb_tok += bd["tokens"]
                    tc_tok += cd["tokens"]
                    matched_b_tok += bd["tokens"]
                    matched_c_tok += cd["tokens"]
                    n_match += 1
            tok_red = round((1.0 - (tc_tok / max(1, tb_tok))) * 100.0, 2) if n_match > 0 else 0.0
            per_track_delta[tname] = {
                "base_acc": base["tracks"][tname]["accuracy"],
                "cand_acc": cand["tracks"][tname]["accuracy"],
                "acc_delta_pp": round((cand["tracks"][tname]["accuracy"] - base["tracks"][tname]["accuracy"]) * 100.0, 2),
                "matched_solves": n_match,
                "matched_token_reduction_pct": tok_red,
            }
        pval = exact_mcnemar_two_sided(b_only, c_only)
        overall_tok_red = round((1.0 - (matched_c_tok / max(1, matched_b_tok))) * 100.0, 2) if matched_b_tok > 0 else 0.0
        comp["vs_base"][cand_name] = {
            "net_new_solves": c_only - b_only,
            "cand_only_solves": c_only,
            "base_only_solves": b_only,
            "mcnemar_p_two_sided": round(pval, 6),
            "overall_matched_token_reduction_pct": overall_tok_red,
            "per_track": per_track_delta,
        }

    rep_p = out_dir / "cascade3_plato_v1_final_report.json"
    rep_p.write_text(json.dumps(comp, indent=2), encoding="utf-8")
    print(json.dumps(comp, indent=2), flush=True)
    return comp


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--single-arm", default="")
    ap.add_argument("--model-path", default="")
    ap.add_argument("--compare-arms", nargs="*", default=[])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    out_d = Path(args.out_dir)
    if args.single_arm:
        assert args.model_path, "--model-path required with --single-arm"
        eval_single_arm(args.model_path, args.single_arm, out_d, workers=args.workers)
    if args.compare_arms:
        compare_arms(args.compare_arms, out_d)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
