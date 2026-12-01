"""
ToolCoder Full 888-Task Paired Verification (Base vs Merged ToolUse+CoderV2):
  1. Directly patches W_base + dW_tool (BFCL armA_sft r=16) + dW_coder (CoderV2 armB_plato3pass r=32)
     onto the 20.2 GB Inkling-2-Mini HF safetensors in ~10s (zero BF16 unpacking!).
  2. Evaluates BOTH arm0_base and toolcoder_merged identically on:
       - Full BFCL (420 held-out tasks, exact seed=42 split as BFCL Stage 3!)
       - BigCodeBench medium_8k (200 held-out tasks)
       - LiveCodeBench v6 OOD (112 unseen 2025 stdin tasks)
       - VerilogEval OOD (156 unseen RTL tasks via iverilog/vvp)
  3. Computes exact paired McNemar p-values, truncation rates, token efficiency, and BFCL category breakdown.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from bfcl_common import grade_bfcl_output, load_bfcl_train_eval, render_inkling_prompt
from coding_v2_common import (
    grade_inkling_coding,
    grade_livecodebench_inkling,
    grade_verilog_inkling,
    load_bigcodebench_splits,
    load_livecodebench_ood_eval,
    load_verilog_ood_eval,
)

INKLING_ID = "thinkingmachines/Inkling-2-Mini"
WORK_DIR = Path("/workspace/eval_toolcoder")
SEED = 42

TF_TO_HF_LEAF = {
    "self_attn.q_proj.linear": "attn.wq_du",
    "self_attn.k_proj.linear": "attn.wk_dv",
    "self_attn.v_proj.linear": "attn.wv_dv",
    "self_attn.o_proj.linear": "attn.wo_ud",
    "self_attn.o_proj.gate_proj": "attn.gate_attn",
    "self_attn.sink_proj": "attn.attn_sink_proj",
    "self_attn.relative_position_bias.linear": "attn.wr_du",
    "q_message_gate.down_proj": "controllers.attn.down_weight",
    "k_message_gate.down_proj": "controllers.k.down_weight",
    "v_message_gate.down_proj": "controllers.v.down_weight",
    "mlp_message_gate.down_proj": "controllers.mlp.down_weight",
}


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


def patch_hf_multi_adapter(src_dir: Path, adapter_dirs: list[Path], dst_dir: Path):
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    for f in src_dir.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors"):
            shutil.copy2(f, dst_dir / f.name)

    idx = json.loads((src_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm = idx["weight_map"]

    combined_dW: dict[str, torch.Tensor] = {}
    for ad_dir in adapter_dirs:
        cfg = json.loads((ad_dir / "adapter_config.json").read_text(encoding="utf-8"))
        scale = float(cfg["lora_alpha"]) / float(cfg["r"])
        ad = load_file(str(ad_dir / "adapter_model.safetensors"))
        for k in sorted(ad.keys()):
            if not k.endswith(".lora_A.weight"):
                continue
            kb = k.replace(".lora_A.weight", ".lora_B.weight")
            rest = k.split(".layers.", 1)[1][:-len(".lora_A.weight")]
            layer_str, leaf = rest.split(".", 1)
            hf_leaf = TF_TO_HF_LEAF[leaf]
            hf_key = f"model.llm.layers.{layer_str}.{hf_leaf}" if hf_leaf.endswith("_weight") else f"model.llm.layers.{layer_str}.{hf_leaf}.weight"
            dW = scale * (ad[kb].float() @ ad[k].float())
            combined_dW[hf_key] = combined_dW[hf_key] + dW if hf_key in combined_dW else dW

    by_shard: dict[str, list[str]] = {}
    for hf_key in combined_dW:
        sf = wm[hf_key]
        by_shard.setdefault(sf, []).append(hf_key)

    patched = 0
    deltas = []
    for f in src_dir.iterdir():
        if not (f.is_file() and f.name.endswith(".safetensors")):
            continue
        if f.name not in by_shard:
            os.link(str(f), str(dst_dir / f.name))
            continue
        st = load_file(str(f))
        for hf_key in by_shard[f.name]:
            dW = combined_dW[hf_key]
            W = st[hf_key]
            if dW.shape == W.shape:
                W_new = (W.float() + dW).to(torch.bfloat16)
            elif dW.T.shape == W.shape:
                W_new = (W.float() + dW.T).to(torch.bfloat16)
            else:
                raise RuntimeError(f"Shape mismatch {hf_key}: W={list(W.shape)} dW={list(dW.shape)}")
            deltas.append(float((W_new.float() - W.float()).norm().item()))
            st[hf_key] = W_new
            patched += 1
        save_file(st, str(dst_dir / f.name))
    print(f"Patched {patched} BF16 tensors (mean L2 delta={sum(deltas)/max(len(deltas),1):.5f}) -> {dst_dir}", flush=True)


def _grade_worker(args):
    raw, item = args
    cat = item.get("category")
    if cat == "livecodebench_ood":
        return grade_livecodebench_inkling(raw, item, timeout_s=4.0)
    if cat == "verilog_ood":
        return grade_verilog_inkling(raw, item, timeout_s=10.0)
    return grade_inkling_coding(raw, item, timeout_s=12.0)


def eval_exec_suite(llm: LLM, tok, items: list[dict], effort: str, max_tokens: int, stop_ids, arm_name: str, label: str) -> dict:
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
        f"  [{arm_name:16s} | {label:16s}] PASS={n_pass:3d}/{n_tot:3d} ({res['acc_pct']:5.2f}%) | "
        f"trunc={trunc:2d} | fin_acc={res['finished_acc_pct']:5.1f}% | avg_tok={res['mean_toks_all']:.0f}",
        flush=True,
    )
    return res


def eval_bfcl_full(llm: LLM, tok, items: list[dict], stop_ids, arm_name: str) -> dict:
    t0 = time.time()
    prompts = [render_inkling_prompt(tok, it, "medium") for it in items]
    sp = SamplingParams(n=1, temperature=0.0, max_tokens=1536, skip_special_tokens=False, stop_token_ids=stop_ids)
    outs = llm.generate(prompts, sp)

    per_id = {}
    by_cat = defaultdict(lambda: [0, 0])
    trunc = 0
    toks_all = []
    for it, req in zip(items, outs):
        o = req.outputs[0]
        toks_all.append(len(o.token_ids))
        if o.finish_reason == "length":
            trunc += 1
        ok, _ = grade_bfcl_output(o.text, it)
        per_id[it["id"]] = bool(ok)
        cat = it.get("category", "unknown")
        by_cat[cat][1] += 1
        if ok:
            by_cat[cat][0] += 1

    n_pass = sum(per_id.values())
    n_tot = len(items)
    cat_summary = {k: {"passed": v[0], "total": v[1], "acc_pct": round(100.0 * v[0] / max(v[1], 1), 2)} for k, v in sorted(by_cat.items())}
    res = {
        "total": n_tot,
        "passed": n_pass,
        "acc_pct": round(100.0 * n_pass / max(n_tot, 1), 2),
        "truncated": trunc,
        "mean_toks_all": round(sum(toks_all) / max(len(toks_all), 1), 1),
        "by_category": cat_summary,
        "elapsed_s": round(time.time() - t0, 1),
        "per_id": per_id,
    }
    print(
        f"  [{arm_name:16s} | bfcl_full_420   ] PASS={n_pass:3d}/{n_tot:3d} ({res['acc_pct']:5.2f}%) | "
        f"trunc={trunc:2d} | avg_tok={res['mean_toks_all']:.0f}",
        flush=True,
    )
    return res


def cmd_prep():
    src_dir = Path(snapshot_download(INKLING_ID))
    (WORK_DIR / "base_path.txt").write_text(str(src_dir), encoding="utf-8")
    patch_hf_multi_adapter(
        src_dir,
        [WORK_DIR / "bfcl_armA_sft", WORK_DIR / "coder_v2_armB_plato3pass"],
        WORK_DIR / "patched_toolcoder_merged",
    )


def cmd_eval(arm_name: str):
    t0 = time.time()
    base_path = (WORK_DIR / "base_path.txt").read_text(encoding="utf-8").strip()
    model_path = base_path if arm_name == "arm0_base" else str(WORK_DIR / f"patched_{arm_name}")

    _, bfcl_eval = load_bfcl_train_eval(seed=SEED)
    _, bcb_eval = load_bigcodebench_splits(seed=SEED)
    lcb_eval = load_livecodebench_ood_eval(n_eval=150, seed=SEED)
    ve_eval = load_verilog_ood_eval()

    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    llm = LLM(model=model_path, gpu_memory_utilization=0.92, max_model_len=10240, trust_remote_code=True)
    end_tok_id = tok.convert_tokens_to_ids("<|content_model_end_sampling|>")
    stop_ids = [end_tok_id] if isinstance(end_tok_id, int) and end_tok_id >= 0 else None

    conds = {
        "bfcl_full_420": eval_bfcl_full(llm, tok, bfcl_eval, stop_ids, arm_name),
        "bcb_medium_8k": eval_exec_suite(llm, tok, bcb_eval, "medium", 8192, stop_ids, arm_name, "bcb_medium_8k"),
        "livecodebench_ood": eval_exec_suite(llm, tok, lcb_eval, "medium", 6144, stop_ids, arm_name, "livecodebench_ood"),
        "verilog_ood": eval_exec_suite(llm, tok, ve_eval, "medium", 4096, stop_ids, arm_name, "verilog_ood"),
    }
    (WORK_DIR / f"eval_{arm_name}.json").write_text(
        json.dumps({"arm": arm_name, "elapsed_s": round(time.time() - t0, 1), "conditions": conds}, indent=2),
        encoding="utf-8",
    )


def cmd_aggregate():
    a0 = json.loads((WORK_DIR / "eval_arm0_base.json").read_text(encoding="utf-8"))
    a1 = json.loads((WORK_DIR / "eval_toolcoder_merged.json").read_text(encoding="utf-8"))
    conds = ["bfcl_full_420", "bcb_medium_8k", "livecodebench_ood", "verilog_ood"]

    report = {"benchmarks": {}, "overall_all_888": {}}
    print("\n================ TOOLCODER MERGED (888-TASK) VERIFICATION REPORT ================", flush=True)
    all0, all1 = {}, {}
    for c in conds:
        c0 = a0["conditions"][c]
        c1 = a1["conditions"][c]
        mc = exact_mcnemar(c0["per_id"], c1["per_id"], "toolcoder_merged vs arm0_base")
        all0.update(c0["per_id"])
        all1.update(c1["per_id"])
        report["benchmarks"][c] = {
            "arm0_base": {k: v for k, v in c0.items() if k != "per_id"},
            "toolcoder_merged": {k: v for k, v in c1.items() if k != "per_id"},
            "mcnemar": mc,
        }
        print(f"\n--- {c} ---", flush=True)
        print(f"  arm0_base        : {c0['passed']:3d}/{c0['total']:3d} ({c0['acc_pct']:5.2f}%) | trunc={c0['truncated']:2d} | avg_tok={c0['mean_toks_all']:.0f}", flush=True)
        print(f"  toolcoder_merged : {c1['passed']:3d}/{c1['total']:3d} ({c1['acc_pct']:5.2f}%) | trunc={c1['truncated']:2d} | avg_tok={c1['mean_toks_all']:.0f}", flush=True)
        print(f"    McNemar: +{mc['new_only']} / -{mc['old_only']} (net {mc['net']:+d}) | p = {mc['p']:.5f}", flush=True)

    mc_all = exact_mcnemar(all0, all1, "toolcoder_merged vs arm0_base (ALL)")
    p0, p1, nt = sum(all0.values()), sum(all1.values()), len(all0)
    report["overall_all_888"] = {
        "arm0_base": {"passed": p0, "total": nt, "acc_pct": round(100.0 * p0 / max(nt, 1), 2)},
        "toolcoder_merged": {"passed": p1, "total": nt, "acc_pct": round(100.0 * p1 / max(nt, 1), 2)},
        "mcnemar": mc_all,
    }
    print(f"\n--- OVERALL ALL BENCHMARKS ({nt} tasks: BFCL + BigCodeBench + LiveCodeBench + VerilogEval) ---", flush=True)
    print(f"  arm0_base        : {p0:3d}/{nt:3d} ({100.0*p0/max(nt,1):5.2f}%)", flush=True)
    print(f"  toolcoder_merged : {p1:3d}/{nt:3d} ({100.0*p1/max(nt,1):5.2f}%)", flush=True)
    print(f"    McNemar: +{mc_all['new_only']} / -{mc_all['old_only']} (net {mc_all['net']:+d}) | p = {mc_all['p']:.5f}", flush=True)

    (WORK_DIR / "toolcoder_verification_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def main():
    mode = sys.argv[1]
    if mode == "prep":
        cmd_prep()
    elif mode == "eval":
        cmd_eval(sys.argv[2])
    elif mode == "aggregate":
        cmd_aggregate()
    else:
        raise ValueError(f"Unknown mode: {mode}")


if __name__ == "__main__":
    main()
