"""
Coder v2 Stage 3B: Strictly Held-Out 4-Benchmark Evaluation & Paired McNemar Analysis.
Evaluates arm0_base, armA_sft, and armB_plato3pass across ALL 5 held-out conditions:
  1. bcb_medium_8k : BigCodeBench (200) @ medium / 8,192 tok
  2. bcb_low_4k    : BigCodeBench (200) @ low / 4,096 tok
  3. leetcode_6k   : LeetCodeDataset official test (228) @ medium / 6,144 tok
  4. humaneval_4k  : HumanEval+ (164) @ medium / 4,096 tok
  5. bfcl_anchor   : BFCL forgetting anchor (80) @ medium / 1,536 tok
Plus computes exact paired McNemar p-values on every single benchmark AND aggregate 592-task coding!
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from bfcl_common import grade_bfcl_output, load_bfcl_train_eval, render_inkling_prompt
from coding_v2_common import (
    grade_inkling_coding,
    grade_livecodebench_inkling,
    grade_verilog_inkling,
    load_bigcodebench_splits,
    load_humaneval_plus_eval,
    load_leetcode_splits,
    load_livecodebench_ood_eval,
    load_verilog_ood_eval,
)

WORK_DIR = Path("/workspace/coder_v2_stage3")
SEED = 42


def exact_mcnemar(a_map: dict[str, bool], b_map: dict[str, bool], pair_name: str) -> dict:
    ids = sorted(set(a_map.keys()) & set(b_map.keys()))
    new_only = sum(1 for i in ids if b_map[i] and not a_map[i])
    old_only = sum(1 for i in ids if a_map[i] and not b_map[i])
    n = new_only + old_only
    if n == 0:
        p = 1.0
    else:
        k = min(new_only, old_only)
        p = min(1.0, 2.0 * sum(math.comb(n, j) for j in range(0, k + 1)) * (0.5 ** n))
    return {
        "pair": pair_name,
        "n_shared": len(ids),
        "new_only": new_only,
        "old_only": old_only,
        "net": new_only - old_only,
        "p": round(p, 5),
    }


def _grade_worker(args):
    raw, item = args
    cat = item.get("category")
    if cat == "livecodebench_ood":
        return grade_livecodebench_inkling(raw, item, timeout_s=4.0)
    if cat == "verilog_ood":
        return grade_verilog_inkling(raw, item, timeout_s=10.0)
    return grade_inkling_coding(raw, item, timeout_s=12.0)


def eval_coding_suite(llm: LLM, tok, items: list[dict], effort: str, max_tokens: int, stop_ids, arm_name: str, label: str) -> dict:
    t0 = time.time()
    prompts = [render_inkling_prompt(tok, it, effort) for it in items]
    sp = SamplingParams(n=1, temperature=0.0, max_tokens=max_tokens, skip_special_tokens=False, stop_token_ids=stop_ids)
    outs = llm.generate(prompts, sp)
    with ProcessPoolExecutor(max_workers=16) as ex:
        grades = list(ex.map(_grade_worker, [(req.outputs[0].text, it) for req, it in zip(outs, items)]))

    per_id = {}
    fails = Counter()
    trunc = 0
    toks_all, toks_fin = [], []
    fin_pass, fin_tot = 0, 0
    for it, req, (ok, reason) in zip(items, outs, grades):
        o = req.outputs[0]
        nt = len(o.token_ids)
        toks_all.append(nt)
        if o.finish_reason == "length":
            trunc += 1
        else:
            fin_tot += 1
            toks_fin.append(nt)
            if ok:
                fin_pass += 1
        per_id[it["id"]] = bool(ok)
        if not ok:
            fails[reason] += 1

    n_pass = sum(per_id.values())
    n_tot = len(items)
    res = {
        "total": n_tot,
        "passed": n_pass,
        "acc_pct": round(100.0 * n_pass / max(n_tot, 1), 2),
        "truncated": trunc,
        "finished": fin_tot,
        "finished_acc_pct": round(100.0 * fin_pass / max(fin_tot, 1), 2),
        "mean_toks_all": round(sum(toks_all) / max(len(toks_all), 1), 1),
        "mean_toks_fin": round(sum(toks_fin) / max(len(toks_fin), 1), 1),
        "top_fails": fails.most_common(5),
        "elapsed_s": round(time.time() - t0, 1),
        "per_id": per_id,
    }
    print(
        f"  [{arm_name:15s} | {label:14s}] PASS={n_pass:3d}/{n_tot:3d} ({res['acc_pct']:5.2f}%) | "
        f"trunc={trunc:2d} | fin_acc={res['finished_acc_pct']:5.1f}% | avg_tok={res['mean_toks_all']:.0f} (fin={res['mean_toks_fin']:.0f})",
        flush=True,
    )
    return res


def cmd_eval(arm_name: str):
    t0 = time.time()
    base_path = (WORK_DIR / "base_path.txt").read_text(encoding="utf-8").strip()
    model_path = base_path if arm_name == "arm0_base" else str(WORK_DIR / f"patched_{arm_name}")

    _, bcb_eval = load_bigcodebench_splits(seed=SEED)
    _, lc_eval = load_leetcode_splits(n_train=10, seed=SEED)
    he_eval = load_humaneval_plus_eval()
    lcb_eval = load_livecodebench_ood_eval(n_eval=150, seed=SEED)
    ve_eval = load_verilog_ood_eval()
    _, bfcl_eval_all = load_bfcl_train_eval(seed=SEED)
    bfcl_anchor = bfcl_eval_all[:80]

    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    llm = LLM(model=model_path, gpu_memory_utilization=0.92, max_model_len=10240, trust_remote_code=True)
    end_tok_id = tok.convert_tokens_to_ids("<|content_model_end_sampling|>")
    stop_ids = [end_tok_id] if isinstance(end_tok_id, int) and end_tok_id >= 0 else None

    conds = {
        "bcb_medium_8k": eval_coding_suite(llm, tok, bcb_eval, "medium", 8192, stop_ids, arm_name, "bcb_medium_8k"),
        "bcb_low_4k": eval_coding_suite(llm, tok, bcb_eval, "low", 4096, stop_ids, arm_name, "bcb_low_4k"),
        "leetcode_6k": eval_coding_suite(llm, tok, lc_eval, "medium", 6144, stop_ids, arm_name, "leetcode_6k"),
        "humaneval_4k": eval_coding_suite(llm, tok, he_eval, "medium", 4096, stop_ids, arm_name, "humaneval_4k"),
        "livecodebench_ood": eval_coding_suite(llm, tok, lcb_eval, "medium", 6144, stop_ids, arm_name, "livecodebench_ood"),
        "verilog_ood": eval_coding_suite(llm, tok, ve_eval, "medium", 4096, stop_ids, arm_name, "verilog_ood"),
    }

    bfcl_prompts = [render_inkling_prompt(tok, it, "medium") for it in bfcl_anchor]
    sp_bfcl = SamplingParams(n=1, temperature=0.0, max_tokens=1536, skip_special_tokens=False, stop_token_ids=stop_ids)
    bfcl_outs = llm.generate(bfcl_prompts, sp_bfcl)
    bfcl_per_id = {}
    for it, req in zip(bfcl_anchor, bfcl_outs):
        ok, _ = grade_bfcl_output(req.outputs[0].text, it)
        bfcl_per_id[it["id"]] = bool(ok)
    bfcl_pass = sum(bfcl_per_id.values())
    conds["bfcl_anchor"] = {
        "total": len(bfcl_anchor),
        "passed": bfcl_pass,
        "acc_pct": round(100.0 * bfcl_pass / max(len(bfcl_anchor), 1), 2),
        "per_id": bfcl_per_id,
    }
    print(f"  [{arm_name:15s} | bfcl_anchor   ] PASS={bfcl_pass:3d}/{len(bfcl_anchor):3d} ({conds['bfcl_anchor']['acc_pct']:5.2f}%)", flush=True)

    out_path = WORK_DIR / f"eval_{arm_name}.json"
    out_path.write_text(json.dumps({"arm": arm_name, "elapsed_s": round(time.time() - t0, 1), "conditions": conds}, indent=2), encoding="utf-8")


def cmd_aggregate():
    arms = ["arm0_base", "armA_sft", "armB_plato3pass"]
    loaded = {a: json.loads((WORK_DIR / f"eval_{a}.json").read_text(encoding="utf-8")) for a in arms}
    cond_names = ["bcb_medium_8k", "bcb_low_4k", "leetcode_6k", "humaneval_4k", "livecodebench_ood", "verilog_ood", "bfcl_anchor"]

    report = {"benchmarks": {}, "aggregates": {}}
    print("\n================ CODER v2 FINAL 6-BENCHMARK ABLATION REPORT ================", flush=True)

    for cname in cond_names:
        b_block = {"arms": {}, "mcnemar": {}}
        print(f"\n--- {cname} ---", flush=True)
        for a in arms:
            c = loaded[a]["conditions"][cname]
            b_block["arms"][a] = {k: v for k, v in c.items() if k != "per_id"}
            extra = f" | trunc={c['truncated']:2d} | fin_acc={c['finished_acc_pct']:5.1f}% | avg_tok={c['mean_toks_all']:.0f}" if "truncated" in c else ""
            print(f"  {a:18s}: {c['passed']:3d}/{c['total']:3d} ({c['acc_pct']:5.2f}%){extra}", flush=True)

        m0 = loaded["arm0_base"]["conditions"][cname]["per_id"]
        mA = loaded["armA_sft"]["conditions"][cname]["per_id"]
        mB = loaded["armB_plato3pass"]["conditions"][cname]["per_id"]
        b_block["mcnemar"] = {
            "armA_vs_base": exact_mcnemar(m0, mA, "armA_sft vs arm0_base"),
            "armB_vs_base": exact_mcnemar(m0, mB, "armB_plato3pass vs arm0_base"),
            "armB_vs_armA": exact_mcnemar(mA, mB, "armB_plato3pass vs armA_sft"),
        }
        for mv in b_block["mcnemar"].values():
            print(f"    McNemar {mv['pair']:32s}: +{mv['new_only']} / -{mv['old_only']} (net {mv['net']:+d}) | p = {mv['p']:.5f}", flush=True)
        report["benchmarks"][cname] = b_block

    agg_defs = [
        ("in_family_coding", ["bcb_medium_8k", "leetcode_6k"]),
        ("pure_ood_coding", ["humaneval_4k", "livecodebench_ood"]),
        ("all_coding", ["bcb_medium_8k", "leetcode_6k", "humaneval_4k", "livecodebench_ood"]),
        ("pure_ood_crossdomain", ["verilog_ood", "bfcl_anchor"]),
    ]
    for agg_name, keys in agg_defs:
        agg_maps = {}
        agg_block = {}
        print(f"\n--- AGGREGATE: {agg_name} ({' + '.join(keys)}) ---", flush=True)
        for a in arms:
            comb = {}
            for cname in keys:
                comb.update(loaded[a]["conditions"][cname]["per_id"])
            agg_maps[a] = comb
            n_p = sum(comb.values())
            n_t = len(comb)
            agg_block[a] = {"passed": n_p, "total": n_t, "acc_pct": round(100.0 * n_p / max(n_t, 1), 2)}
            print(f"  {a:18s}: {n_p:3d}/{n_t:3d} ({100.0*n_p/max(n_t,1):5.2f}%)", flush=True)
        agg_block["mcnemar"] = {
            "armA_vs_base": exact_mcnemar(agg_maps["arm0_base"], agg_maps["armA_sft"], "armA_sft vs arm0_base"),
            "armB_vs_base": exact_mcnemar(agg_maps["arm0_base"], agg_maps["armB_plato3pass"], "armB_plato3pass vs arm0_base"),
            "armB_vs_armA": exact_mcnemar(agg_maps["armA_sft"], agg_maps["armB_plato3pass"], "armB_plato3pass vs armA_sft"),
        }
        for mv in agg_block["mcnemar"].values():
            print(f"    McNemar {mv['pair']:32s}: +{mv['new_only']} / -{mv['old_only']} (net {mv['net']:+d}) | p = {mv['p']:.5f}", flush=True)
        report["aggregates"][agg_name] = agg_block

    (WORK_DIR / "v2_final_ablation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def main():
    mode = sys.argv[1]
    if mode == "eval":
        cmd_eval(sys.argv[2])
    elif mode == "aggregate":
        cmd_aggregate()
    else:
        raise ValueError(f"Unknown mode: {mode}")


if __name__ == "__main__":
    main()
