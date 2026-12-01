"""
Stage 3B: Strictly Held-Out Evaluation via vLLM (Native Patched NVFP4/MXFP8 Checkpoints!)
Evaluates Arm A (Plain LoRA SFT) and Arm B (3-Pass Plato's Key LoRA) on the EXACT same:
  - 420 strictly held-out BFCL tasks (greedy temp=0.0, zero overlap with train)
  - 32 held-out VerilogEval forgetting-guard tasks
Compares both against Stage 1's Base Inkling-2-Mini baseline and computes exact paired McNemar p-values!
"""

from __future__ import annotations

import gc
import json
import math
import random
import re
import subprocess
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from bfcl_common import extract_final_text, grade_bfcl_output, load_bfcl_train_eval, render_inkling_prompt

WORK_DIR = Path("/workspace/stage3_run")
REASONING_EFFORT = "medium"


def exact_mcnemar_p(b_only: int, a_only: int) -> float:
    """Two-sided exact binomial McNemar p-value."""
    n = b_only + a_only
    if n == 0:
        return 1.0
    k = min(b_only, a_only)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def load_verilog_anchor(n_eval: int = 32) -> list[dict]:
    ve_dir = WORK_DIR / "verilog-eval"
    if not ve_dir.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/NVlabs/verilog-eval.git", str(ve_dir)], check=True)
    ds_dir = ve_dir / "dataset_spec-to-rtl"
    all_v = []
    for pf in sorted(ds_dir.glob("*_prompt.txt")):
        stem = pf.name.replace("_prompt.txt", "")
        tf, rf = ds_dir / f"{stem}_test.sv", ds_dir / f"{stem}_ref.sv"
        if not tf.exists() or not rf.exists():
            continue
        all_v.append({
            "id": stem,
            "messages": [
                {"role": "system", "content": "You are an expert Verilog/SystemVerilog RTL engineer. Output only a single complete ```verilog ... ``` code block defining TopModule with exact port names and widths matching the specification."},
                {"role": "user", "content": pf.read_text(encoding="utf-8").strip()},
            ],
            "tools": None,
            "test_sv": str(tf),
            "ref_sv": str(rf),
        })
    rng = random.Random(123)
    rng.shuffle(all_v)
    return all_v[:n_eval]


def grade_verilog(raw: str, test_sv: str, ref_sv: str) -> bool:
    txt = extract_final_text(raw)
    m = re.findall(r"```(?:systemverilog|verilog|sv)?\s*\n(.*?)```", txt, flags=re.DOTALL | re.IGNORECASE)
    code = m[-1].strip() if m else txt.strip()
    if "module" not in code:
        return False
    with tempfile.TemporaryDirectory() as td:
        dut_p, sim_p = Path(td) / "dut.sv", Path(td) / "sim.vvp"
        dut_p.write_text(code + "\n", encoding="utf-8")
        try:
            c = subprocess.run(["iverilog", "-g2012", "-o", str(sim_p), test_sv, ref_sv, str(dut_p)], capture_output=True, text=True, timeout=10)
            if c.returncode != 0:
                return False
            r = subprocess.run(["vvp", str(sim_p)], capture_output=True, text=True, timeout=10)
            mm = re.search(r"Mismatches:\s*(\d+)\s+in\s+(\d+)", (r.stdout or "") + "\n" + (r.stderr or ""))
            return bool(mm and int(mm.group(1)) == 0)
        except Exception:
            return False


def eval_one_checkpoint(model_path: str, eval_suite: list[dict], ve_eval: list[dict]) -> dict:
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    llm = LLM(model=model_path, gpu_memory_utilization=0.90, max_model_len=8192, trust_remote_code=True)
    end_tok_id = tok.convert_tokens_to_ids("<|content_model_end_sampling|>")
    stop_ids = [end_tok_id] if isinstance(end_tok_id, int) and end_tok_id >= 0 else None
    sp = SamplingParams(n=1, temperature=0.0, max_tokens=1536, skip_special_tokens=False, stop_token_ids=stop_ids)

    bfcl_prompts = [render_inkling_prompt(tok, it, REASONING_EFFORT) for it in eval_suite]
    outs = llm.generate(bfcl_prompts, sp)
    by_cat = defaultdict(lambda: {"n": 0, "pass": 0, "fails": Counter()})
    per_id = {}
    for it, req in zip(eval_suite, outs):
        ok, reason = grade_bfcl_output(req.outputs[0].text, it)
        c = by_cat[it["category"]]
        c["n"] += 1
        if ok:
            c["pass"] += 1
        else:
            c["fails"][reason] += 1
        per_id[it["id"]] = ok

    ve_prompts = [render_inkling_prompt(tok, it, REASONING_EFFORT) for it in ve_eval]
    ve_outs = llm.generate(ve_prompts, sp)
    ve_ok = sum(1 for it, req in zip(ve_eval, ve_outs) if grade_verilog(req.outputs[0].text, it["test_sv"], it["ref_sv"]))

    del llm
    gc.collect()
    torch.cuda.empty_cache()

    tot_ok = sum(v["pass"] for v in by_cat.values())
    return {
        "bfcl_total": len(eval_suite),
        "bfcl_passed": tot_ok,
        "bfcl_acc_pct": round(100.0 * tot_ok / len(eval_suite), 2),
        "bfcl_by_category": {
            k: {"n": v["n"], "pass": v["pass"], "acc_pct": round(100.0 * v["pass"] / v["n"], 2)}
            for k, v in sorted(by_cat.items())
        },
        "verilog_anchor": {"total": len(ve_eval), "passed": ve_ok, "acc_pct": round(100.0 * ve_ok / len(ve_eval), 2)},
        "per_id": per_id,
        "eval_s": round(time.time() - t0, 1),
    }


def main():
    import sys
    arm_arg = sys.argv[1] if len(sys.argv) > 1 else "ALL"
    _, eval_suite = load_bfcl_train_eval(seed=42)
    ve_eval = load_verilog_anchor(n_eval=32)

    if arm_arg in ("armA_sft", "armB_plato3pass"):
        res = eval_one_checkpoint(str(WORK_DIR / f"patched_{arm_arg}"), eval_suite, ve_eval)
        (WORK_DIR / f"eval_{arm_arg}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"EVAL {arm_arg}: BFCL={res['bfcl_passed']}/{res['bfcl_total']} ({res['bfcl_acc_pct']}%) | Verilog={res['verilog_anchor']['passed']}/{res['verilog_anchor']['total']} ({res['verilog_anchor']['acc_pct']}%)", flush=True)
        return

    # Aggregate final 3-arm report with exact paired McNemar p-values!
    base_rows = [json.loads(l) for l in (WORK_DIR / "bfcl_eval_baseline.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    base_per_id = {r["id"]: bool(r["ok"]) for r in base_rows}
    s1_sum = json.loads((WORK_DIR / "stage1_summary.json").read_text(encoding="utf-8"))
    armA = json.loads((WORK_DIR / "eval_armA_sft.json").read_text(encoding="utf-8"))
    armB = json.loads((WORK_DIR / "eval_armB_plato3pass.json").read_text(encoding="utf-8"))

    def compare_pair(name_new: str, new_map: dict, name_old: str, old_map: dict) -> dict:
        new_only = sum(1 for k in old_map if new_map.get(k, False) and not old_map[k])
        old_only = sum(1 for k in old_map if old_map[k] and not new_map.get(k, False))
        p = exact_mcnemar_p(new_only, old_only)
        return {
            "pair": f"{name_new} vs {name_old}",
            "new_only": new_only, "old_only": old_only, "net_gain": new_only - old_only,
            "mcnemar_p": round(p, 5),
        }

    final = {
        "arms": {
            "arm0_base": {
                "bfcl_passed": s1_sum["heldout_bfcl"]["passed"],
                "bfcl_total": s1_sum["heldout_bfcl"]["total"],
                "bfcl_acc_pct": s1_sum["heldout_bfcl"]["acc_pct"],
                "bfcl_by_category": {k: {"n": v["n"], "pass": v["pass"], "acc_pct": v["acc_pct"]} for k, v in s1_sum["heldout_bfcl"]["by_category"].items()},
                "verilog_anchor": s1_sum["heldout_verilog_anchor"],
            },
            "armA_sft": {k: v for k, v in armA.items() if k != "per_id"},
            "armB_plato3pass": {k: v for k, v in armB.items() if k != "per_id"},
        },
        "mcnemar": {
            "armA_vs_base": compare_pair("armA_sft", armA["per_id"], "arm0_base", base_per_id),
            "armB_vs_base": compare_pair("armB_plato3pass", armB["per_id"], "arm0_base", base_per_id),
            "armB_vs_armA": compare_pair("armB_plato3pass", armB["per_id"], "armA_sft", armA["per_id"]),
        },
    }
    (WORK_DIR / "final_ablation_report.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    print("\n================ FINAL 3-ARM HELD-OUT BFCL ABLATION ================", flush=True)
    for k, v in final["arms"].items():
        print(f"  {k:18s}: BFCL = {v['bfcl_passed']:3d}/{v['bfcl_total']} ({v['bfcl_acc_pct']:5.2f}%) | Verilog anchor = {v['verilog_anchor']['passed']}/{v['verilog_anchor']['total']} ({v['verilog_anchor']['acc_pct']:5.1f}%)", flush=True)
    print("\nMcNemar Exact Paired Tests:", flush=True)
    for k, m in final["mcnemar"].items():
        print(f"  {m['pair']:32s}: +{m['new_only']} / -{m['old_only']} (net {m['net_gain']:+d}) | p = {m['mcnemar_p']:.5f}", flush=True)


if __name__ == "__main__":
    main()
