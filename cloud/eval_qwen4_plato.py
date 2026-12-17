r"""
Paired Held-Out Evaluation for Qwen4-35B-A3B Plato's Key:
  Base (`Qwen/Qwen4-35B-A3B`) vs `armA_sft` vs `armB_plato3depth`

Runs strictly on the 4 HELD-OUT 64-task slices ([:64] — 100% disjoint from Stage 2 train [64:]!):
  1. tool_use_bfcl             (64 tasks, native Qwen4 tool parser, AST grader)
  2. competitive_lcb_v6        (64 tasks, stdin/stdout execution grader)
  3. software_bigcodebench_hard(64 tasks, Linux unittest grader w/ full scientific Python stack)
  4. ee_verilog                (64 tasks, real iverilog -g2012 + vvp simulation)

Computes per-track accuracy, truncation counts, mean output tokens, and exact paired
two-sided McNemar p-values (`armA vs Base`, `armB vs Base`, `armB vs armA`).
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qwen4_resolution_meter as M  # noqa: E402


def exact_mcnemar(a_ok: list[bool], b_ok: list[bool], label: str) -> dict[str, Any]:
    new_only = sum(1 for a, b in zip(a_ok, b_ok) if (not a) and b)
    old_only = sum(1 for a, b in zip(a_ok, b_ok) if a and (not b))
    n = new_only + old_only
    if n == 0:
        p = 1.0
    else:
        k = min(new_only, old_only)
        # Exact two-sided binomial p-value for p=0.5
        tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
        p = min(1.0, 2.0 * tail)
    return {
        "pair": label,
        "n_shared": len(a_ok),
        "new_only": new_only,
        "old_only": old_only,
        "net": new_only - old_only,
        "p": round(p, 5),
    }


def eval_arm_via_vllm(model_path: str, arm_name: str, out_json: Path, workers: int = 16) -> dict[str, Any]:
    """Serve `model_path` in vLLM on :8000 (BF16 or merged), evaluate all 4 held-out tracks greedily (k=1, temp=0), stop server."""
    srv_log = out_json.parent / f"vllm_{arm_name}.log"
    cmd = [
        "vllm", "serve", model_path,
        "--trust-remote-code",
        "--enable-prefix-caching",
        "--tensor-parallel-size", "1",
        "--max-model-len", "32768",
        "--disable-flashinfer-autotune",
        "--language-model-only",
        "--enable-auto-tool-choice",
        "--tool-call-parser", "qwen4",
        "--reasoning-parser", "qwen4",
        "--port", "8000",
    ]
    with open(srv_log, "wb") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)

    try:
        t0 = time.time()
        while time.time() - t0 < 540:
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=3) as r:
                    if r.status == 200:
                        data = json.loads(r.read().decode("utf-8"))
                        served_id = data["data"][0]["id"]
                        print(f"[{arm_name}] vLLM READY in {time.time()-t0:.1f}s (model={served_id})", flush=True)
                        break
            except Exception:
                if proc.poll() is not None:
                    raise RuntimeError(f"vLLM exited early for {arm_name}: rc={proc.returncode}\n{srv_log.read_text(errors='replace')[-2000:]}")
                time.sleep(3)
        else:
            raise TimeoutError(f"vLLM timeout for {arm_name}")

        M.MODEL_ID = served_id
        M.OUT_DIR = out_json.parent
        # Run strictly greedy (k=1, temp=0.0) on all 4 held-out 64-task slices!
        results: dict[str, Any] = {"arm": arm_name, "model": model_path, "tracks": {}, "per_task": {}}
        tracks_spec = [
            ("tool_use_bfcl", M.load_bfcl_tasks(64), 2048, "bfcl"),
            ("competitive_lcb_v6", M.load_lcb_tasks(64), 4096, "lcb"),
            ("software_bigcodebench_hard", M.load_bcb_hard_tasks(64), 4096, "bcb"),
            ("ee_verilog", M.load_verilog_tasks(64), 3072, "verilog"),
        ]
        from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
        for tr_name, tasks, max_toks, kind in tracks_spec:
            t_tr = time.time()
            with ThreadPoolExecutor(max_workers=workers) as ex:
                resps = list(ex.map(
                    lambda it: M.chat_call(it["messages"], tools=it.get("tools"), temperature=0.0, max_tokens=max_toks, reasoning_effort="high"),
                    tasks,
                ))
            if kind == "bfcl":
                grades = [M.grade_bfcl_response(r, it["ground_truth"]) for r, it in zip(resps, tasks)]
            else:
                with ProcessPoolExecutor(max_workers=8) as pex:
                    if kind == "bcb":
                        grades = list(pex.map(M.grade_bcb, [(r["content"], it["test"]) for r, it in zip(resps, tasks)]))
                    elif kind == "lcb":
                        grades = list(pex.map(M.grade_lcb, [(r["content"], it["stdin_tests"]) for r, it in zip(resps, tasks)]))
                    else:
                        grades = list(pex.map(M.grade_verilog, [(r["content"], it["test_sv"], it["ref_sv"]) for r, it in zip(resps, tasks)]))
            passed = sum(1 for ok, _ in grades if ok)
            trunc = sum(1 for r in resps if r["finish_reason"] == "length")
            mean_toks = round(sum(r["completion_tokens"] for r in resps) / max(1, len(resps)), 1)
            results["tracks"][tr_name] = {
                "total": len(tasks),
                "passed": passed,
                "acc_pct": round(100.0 * passed / max(1, len(tasks)), 2),
                "truncated": trunc,
                "mean_tokens": mean_toks,
                "elapsed_s": round(time.time() - t_tr, 1),
            }
            results["per_task"][tr_name] = [
                {"id": it["id"], "passed": bool(ok), "reason": reason, "tokens": r["completion_tokens"], "finish": r["finish_reason"]}
                for it, r, (ok, reason) in zip(tasks, resps, grades)
            ]
            print(f"  [{arm_name}:{tr_name}] {passed}/{len(tasks)} ({results['tracks'][tr_name]['acc_pct']}%) | trunc={trunc} | mean_toks={mean_toks}", flush=True)

        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        return results
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except Exception:
            proc.kill()
        time.sleep(5)


def compare_arms(base_res: dict, sft_res: dict, plato_res: dict, out_path: Path) -> dict:
    report: dict[str, Any] = {"arms": {}, "mcnemar": {}}
    for name, d in (("base", base_res), ("armA_sft", sft_res), ("armB_plato3depth", plato_res)):
        tot = sum(v["total"] for v in d["tracks"].values())
        pas = sum(v["passed"] for v in d["tracks"].values())
        trc = sum(v["truncated"] for v in d["tracks"].values())
        report["arms"][name] = {
            "overall_passed": pas,
            "overall_total": tot,
            "overall_acc_pct": round(100.0 * pas / max(1, tot), 2),
            "overall_truncated": trc,
            "tracks": d["tracks"],
        }

    for pair_key, (na, da), (nb, db) in [
        ("sft_vs_base", ("base", base_res), ("armA_sft", sft_res)),
        ("plato_vs_base", ("base", base_res), ("armB_plato3depth", plato_res)),
        ("plato_vs_sft", ("armA_sft", sft_res), ("armB_plato3depth", plato_res)),
    ]:
        all_a, all_b = [], []
        per_tr = {}
        for tr in da["per_task"]:
            la = [x["passed"] for x in da["per_task"][tr]]
            lb = [x["passed"] for x in db["per_task"][tr]]
            all_a.extend(la)
            all_b.extend(lb)
            per_tr[tr] = exact_mcnemar(la, lb, f"{tr}: {na} -> {nb}")
        per_tr["OVERALL"] = exact_mcnemar(all_a, all_b, f"OVERALL: {na} -> {nb}")
        report["mcnemar"][pair_key] = per_tr

    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n================ PAIRED HELD-OUT EVAL REPORT ================")
    print(json.dumps(report, indent=2), flush=True)
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--single-arm", default="", help="Evaluate a single arm name (e.g. base, armA_sft, armB_plato3depth)")
    ap.add_argument("--model-path", default="", help="Model path for --single-arm")
    ap.add_argument("--compare-only", action="store_true", help="Only compute paired McNemar report from existing eval_*.json files")
    ap.add_argument("--base-model", default="")
    ap.add_argument("--sft-model", default="")
    ap.add_argument("--plato-model", default="")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.single_arm:
        assert args.model_path, "--model-path required with --single-arm"
        eval_arm_via_vllm(args.model_path, args.single_arm, out / f"eval_{args.single_arm}.json")
        return 0

    if args.compare_only:
        r_base = json.loads((out / "eval_base.json").read_text(encoding="utf-8"))
        r_sft = json.loads((out / "eval_armA_sft.json").read_text(encoding="utf-8"))
        r_plato = json.loads((out / "eval_armB_plato3depth.json").read_text(encoding="utf-8"))
        compare_arms(r_base, r_sft, r_plato, out / "qwen4_plato_final_ablation_report.json")
        return 0

    r_base = eval_arm_via_vllm(args.base_model, "base", out / "eval_base.json")
    r_sft = eval_arm_via_vllm(args.sft_model, "armA_sft", out / "eval_armA_sft.json")
    r_plato = eval_arm_via_vllm(args.plato_model, "armB_plato3depth", out / "eval_armB_plato3depth.json")
    compare_arms(r_base, r_sft, r_plato, out / "qwen4_plato_final_ablation_report.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
