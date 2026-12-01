"""
Stage 3B: Strictly Held-Out Coding Evaluation via vLLM (Native Patched NVFP4 Checkpoints!)
Evaluates Arm A (Plain LoRA SFT r=64) and Arm B (3-Pass DeepSeek-V4.1 Plato's Key LoRA r=64) on:
  - 200 strictly held-out BigCodeBench real-library Python tasks (greedy temp=0.0, max_tokens=4096)
  - 80 strictly held-out BFCL tool-use forgetting-guard tasks
Computes exact paired McNemar p-values + truncation reduction stats!
"""

from __future__ import annotations

import gc
import json
import math
import random
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from bfcl_common import grade_bfcl_output, load_bfcl_train_eval, render_inkling_prompt
from coding_common import grade_inkling_coding, load_coding_train_eval

WORK_DIR = Path("/workspace/coder_stage3")
REASONING_EFFORT = "medium"


def exact_mcnemar_p(b_only: int, a_only: int) -> float:
    n = b_only + a_only
    if n == 0:
        return 1.0
    k = min(b_only, a_only)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(0, k + 1)) * (0.5 ** n))


def _grade_worker(args):
    raw, item = args
    return grade_inkling_coding(raw, item)


def eval_one_checkpoint(model_path: str, bcb_eval: list[dict], bfcl_anchor: list[dict]) -> dict:
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    llm = LLM(model=model_path, gpu_memory_utilization=0.90, max_model_len=8192, trust_remote_code=True)
    end_tok_id = tok.convert_tokens_to_ids("<|content_model_end_sampling|>")
    stop_ids = [end_tok_id] if isinstance(end_tok_id, int) and end_tok_id >= 0 else None

    sp_code = SamplingParams(n=1, temperature=0.0, max_tokens=4096, skip_special_tokens=False, stop_token_ids=stop_ids)
    sp_bfcl = SamplingParams(n=1, temperature=0.0, max_tokens=1536, skip_special_tokens=False, stop_token_ids=stop_ids)

    bcb_prompts = [render_inkling_prompt(tok, it, REASONING_EFFORT) for it in bcb_eval]
    outs = llm.generate(bcb_prompts, sp_code)
    with ProcessPoolExecutor(max_workers=12) as ex:
        grades = list(ex.map(_grade_worker, [(req.outputs[0].text, it) for req, it in zip(outs, bcb_eval)]))

    per_id = {}
    fails = Counter()
    trunc = 0
    tot_toks = 0
    for it, req, (ok, reason) in zip(bcb_eval, outs, grades):
        o = req.outputs[0]
        tot_toks += len(o.token_ids)
        if o.finish_reason == "length":
            trunc += 1
        if not ok:
            fails[reason] += 1
        per_id[it["id"]] = ok

    bfcl_prompts = [render_inkling_prompt(tok, it, REASONING_EFFORT) for it in bfcl_anchor]
    bfcl_outs = llm.generate(bfcl_prompts, sp_bfcl)
    bfcl_ok = sum(1 for it, req in zip(bfcl_anchor, bfcl_outs) if grade_bfcl_output(req.outputs[0].text, it)[0])

    del llm
    gc.collect()
    torch.cuda.empty_cache()

    passed = sum(per_id.values())
    return {
        "bcb_total": len(bcb_eval),
        "bcb_passed": passed,
        "bcb_acc_pct": round(100.0 * passed / len(bcb_eval), 2),
        "bcb_truncated": trunc,
        "bcb_mean_toks": round(tot_toks / len(bcb_eval), 1),
        "bcb_top_fails": fails.most_common(6),
        "bfcl_anchor": {"total": len(bfcl_anchor), "passed": bfcl_ok, "acc_pct": round(100.0 * bfcl_ok / len(bfcl_anchor), 2)},
        "per_id": per_id,
        "eval_s": round(time.time() - t0, 1),
    }


def main():
    import sys
    arm_arg = sys.argv[1] if len(sys.argv) > 1 else "ALL"
    _, eval_suite_all = load_coding_train_eval(seed=42)
    bcb_eval = [x for x in eval_suite_all if x["category"] == "bigcodebench"]
    _, bfcl_eval_full = load_bfcl_train_eval(seed=42)
    bfcl_anchor = random.Random(77).sample(bfcl_eval_full, 80)

    if arm_arg in ("armA_sft", "armB_plato3pass"):
        res = eval_one_checkpoint(str(WORK_DIR / f"patched_{arm_arg}"), bcb_eval, bfcl_anchor)
        (WORK_DIR / f"eval_{arm_arg}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(
            f"EVAL {arm_arg}: BigCodeBench={res['bcb_passed']}/{res['bcb_total']} ({res['bcb_acc_pct']}%, trunc={res['bcb_truncated']}, avg_tok={res['bcb_mean_toks']}) | "
            f"BFCL anchor={res['bfcl_anchor']['passed']}/{res['bfcl_anchor']['total']} ({res['bfcl_anchor']['acc_pct']}%)",
            flush=True,
        )
        return

    base_rows = [json.loads(l) for l in (WORK_DIR / "coding_eval_baseline.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    base_per_id = {r["id"]: bool(r["ok"]) for r in base_rows if r.get("category") == "bigcodebench"}
    s1_sum = json.loads((WORK_DIR / "coder_stage1_summary.json").read_text(encoding="utf-8"))
    armA = json.loads((WORK_DIR / "eval_armA_sft.json").read_text(encoding="utf-8"))
    armB = json.loads((WORK_DIR / "eval_armB_plato3pass.json").read_text(encoding="utf-8"))

    def compare_pair(name_new: str, new_map: dict, name_old: str, old_map: dict) -> dict:
        new_only = sum(1 for k in old_map if new_map.get(k, False) and not old_map[k])
        old_only = sum(1 for k in old_map if old_map[k] and not new_map.get(k, False))
        return {
            "pair": f"{name_new} vs {name_old}",
            "new_only": new_only, "old_only": old_only, "net_gain": new_only - old_only,
            "mcnemar_p": round(exact_mcnemar_p(new_only, old_only), 5),
        }

    bcb_s1 = s1_sum["heldout_coding"]["by_category"]["bigcodebench"]
    final = {
        "arms": {
            "arm0_base": {
                "bcb_total": bcb_s1["n"], "bcb_passed": bcb_s1["pass"],
                "bcb_acc_pct": bcb_s1["acc_pct"], "bcb_truncated": bcb_s1["trunc"],
                "bcb_top_fails": bcb_s1["top_fails"],
                "bfcl_anchor": s1_sum["heldout_bfcl_anchor"],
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
    (WORK_DIR / "final_coder_ablation_report.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    print("\n================ FINAL DEEPSEEK-V4.1 -> INKLING-2-MINI CODER ABLATION ================", flush=True)
    for k, v in final["arms"].items():
        print(
            f"  {k:18s}: BigCodeBench = {v['bcb_passed']:3d}/{v['bcb_total']} ({v['bcb_acc_pct']:5.2f}%, trunc={v['bcb_truncated']}) | "
            f"BFCL anchor = {v['bfcl_anchor']['passed']}/{v['bfcl_anchor']['total']} ({v['bfcl_anchor']['acc_pct']:5.1f}%)",
            flush=True,
        )
    print("\nMcNemar Exact Paired Tests:", flush=True)
    for m in final["mcnemar"].values():
        print(f"  {m['pair']:32s}: +{m['new_only']} / -{m['old_only']} (net {m['net_gain']:+d}) | p = {m['mcnemar_p']:.5f}", flush=True)


if __name__ == "__main__":
    main()
