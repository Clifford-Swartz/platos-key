"""
Option 1 Truth Test (~12 min, ~$0.60 on 1x RTX PRO 6000 96GB):
  - Directly patches saved r=64 LoRA adapters (armA_sft, armB_plato3pass) onto the 20.2 GB
    NVFP4/MXFP8 Inkling-2-Mini HF safetensors in ~10s (zero BF16 unpacking needed!).
  - Evaluates all 3 arms (arm0_base, armA_sft, armB_plato3pass) on all 200 strictly held-out
    BigCodeBench tasks under TWO conditions:
      1. reasoning_effort="medium", max_tokens=10240 (uncapped truth test!)
      2. reasoning_effort="low",    max_tokens=4096  (fast daily-driver test!)
  - Computes exact paired McNemar p-values, truncation rates, mean token lengths, and finished accuracy.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from bfcl_common import render_inkling_prompt
from coding_common import grade_inkling_coding, load_coding_train_eval

INKLING_ID = "thinkingmachines/Inkling-2-Mini"
WORK_DIR = Path("/workspace/coder_truth")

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


def exact_mcnemar_p(b_only: int, a_only: int) -> float:
    n = b_only + a_only
    if n == 0:
        return 1.0
    k = min(b_only, a_only)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(0, k + 1)) * (0.5 ** n))


def patch_hf_directly_from_adapter(src_dir: Path, adapter_dir: Path, dst_dir: Path):
    """Apply saved PEFT LoRA adapter directly to original 20.2 GB HF safetensors BF16 keys (~10s!)."""
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    for f in src_dir.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors"):
            shutil.copy2(f, dst_dir / f.name)

    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    scale = float(cfg["lora_alpha"]) / float(cfg["r"])
    ad = load_file(str(adapter_dir / "adapter_model.safetensors"))

    idx = json.loads((src_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm = idx["weight_map"]

    by_shard: dict[str, list[tuple[str, str, str]]] = {}
    for k in sorted(ad.keys()):
        if not k.endswith(".lora_A.weight"):
            continue
        kb = k.replace(".lora_A.weight", ".lora_B.weight")
        rest = k.split(".layers.", 1)[1][:-len(".lora_A.weight")]
        layer_str, leaf = rest.split(".", 1)
        hf_leaf = TF_TO_HF_LEAF[leaf]
        hf_key = f"model.llm.layers.{layer_str}.{hf_leaf}" if hf_leaf.endswith("_weight") else f"model.llm.layers.{layer_str}.{hf_leaf}.weight"
        sf = wm[hf_key]
        by_shard.setdefault(sf, []).append((hf_key, k, kb))

    patched = 0
    deltas = []
    for f in src_dir.iterdir():
        if not (f.is_file() and f.name.endswith(".safetensors")):
            continue
        if f.name not in by_shard:
            os.link(str(f), str(dst_dir / f.name))
            continue
        st = load_file(str(f))
        for hf_key, ka, kb in by_shard[f.name]:
            A = ad[ka].float()
            B = ad[kb].float()
            dW = scale * (B @ A)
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
    return grade_inkling_coding(raw, item)


def cmd_prep():
    src_dir = Path(snapshot_download(INKLING_ID))
    (WORK_DIR / "base_path.txt").write_text(str(src_dir), encoding="utf-8")
    patch_hf_directly_from_adapter(src_dir, WORK_DIR / "adapters" / "armA_sft", WORK_DIR / "patched_armA_sft")
    patch_hf_directly_from_adapter(src_dir, WORK_DIR / "adapters" / "armB_plato3pass", WORK_DIR / "patched_armB_plato3pass")


def cmd_eval(arm_name: str):
    t0 = time.time()
    base_path = (WORK_DIR / "base_path.txt").read_text(encoding="utf-8").strip()
    model_path = base_path if arm_name == "arm0_base" else str(WORK_DIR / f"patched_{arm_name}")

    _, eval_all = load_coding_train_eval(seed=42)
    bcb_eval = [x for x in eval_all if x["category"] == "bigcodebench"]

    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    llm = LLM(model=model_path, gpu_memory_utilization=0.92, max_model_len=12288, trust_remote_code=True)
    end_tok_id = tok.convert_tokens_to_ids("<|content_model_end_sampling|>")
    stop_ids = [end_tok_id] if isinstance(end_tok_id, int) and end_tok_id >= 0 else None

    out_arm = {"arm": arm_name, "conditions": {}}
    for cond_name, effort, max_toks in [("medium_10k", "medium", 10240), ("low_4k", "low", 4096)]:
        tc = time.time()
        prompts = [render_inkling_prompt(tok, it, effort) for it in bcb_eval]
        sp = SamplingParams(n=1, temperature=0.0, max_tokens=max_toks, skip_special_tokens=False, stop_token_ids=stop_ids)
        outs = llm.generate(prompts, sp)
        with ProcessPoolExecutor(max_workers=12) as ex:
            grades = list(ex.map(_grade_worker, [(req.outputs[0].text, it) for req, it in zip(outs, bcb_eval)]))

        per_id = {}
        fails = Counter()
        trunc = 0
        toks_all = []
        toks_fin = []
        fin_pass = 0
        fin_tot = 0
        for it, req, (ok, reason) in zip(bcb_eval, outs, grades):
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
            if not ok:
                fails[reason] += 1
            per_id[it["id"]] = ok

        passed = sum(per_id.values())
        cond_res = {
            "total": len(bcb_eval),
            "passed": passed,
            "acc_pct": round(100.0 * passed / len(bcb_eval), 2),
            "truncated": trunc,
            "finished": fin_tot,
            "finished_acc_pct": round(100.0 * fin_pass / max(fin_tot, 1), 2),
            "mean_toks_all": round(sum(toks_all) / len(toks_all), 1),
            "mean_toks_fin": round(sum(toks_fin) / max(len(toks_fin), 1), 1),
            "top_fails": fails.most_common(5),
            "elapsed_s": round(time.time() - tc, 1),
            "per_id": per_id,
        }
        out_arm["conditions"][cond_name] = cond_res
        print(
            f"  [{arm_name} | {cond_name:10s}] PASS={passed:3d}/200 ({cond_res['acc_pct']:5.2f}%) | "
            f"trunc={trunc:2d} | fin_acc={cond_res['finished_acc_pct']:5.1f}% ({fin_pass}/{fin_tot}) | "
            f"avg_tok={cond_res['mean_toks_all']:.0f} (fin={cond_res['mean_toks_fin']:.0f})",
            flush=True,
        )

    out_arm["total_s"] = round(time.time() - t0, 1)
    (WORK_DIR / f"truth_{arm_name}.json").write_text(json.dumps(out_arm, indent=2), encoding="utf-8")


def cmd_aggregate():
    arms = {}
    for a in ["arm0_base", "armA_sft", "armB_plato3pass"]:
        arms[a] = json.loads((WORK_DIR / f"truth_{a}.json").read_text(encoding="utf-8"))

    def cmp(n_new, m_new, n_old, m_old):
        no = sum(1 for k in m_old if m_new.get(k, False) and not m_old[k])
        oo = sum(1 for k in m_old if m_old[k] and not m_new.get(k, False))
        return {"pair": f"{n_new} vs {n_old}", "new_only": no, "old_only": oo, "net": no - oo, "p": round(exact_mcnemar_p(no, oo), 5)}

    report = {"conditions": {}}
    print("\n================= BIGCODEBENCH (200) TRUTH TEST REPORT =================", flush=True)
    for cond in ["medium_10k", "low_4k"]:
        print(f"\n--- Condition: {cond} ---", flush=True)
        c_rep = {"arms": {}, "mcnemar": {}}
        for a in ["arm0_base", "armA_sft", "armB_plato3pass"]:
            d = arms[a]["conditions"][cond]
            c_rep["arms"][a] = {k: v for k, v in d.items() if k != "per_id"}
            print(
                f"  {a:18s}: {d['passed']:3d}/200 ({d['acc_pct']:5.2f}%) | trunc={d['truncated']:2d} | "
                f"fin_acc={d['finished_acc_pct']:5.1f}% | avg_tok={d['mean_toks_all']:.0f}",
                flush=True,
            )
        p0 = arms["arm0_base"]["conditions"][cond]["per_id"]
        pA = arms["armA_sft"]["conditions"][cond]["per_id"]
        pB = arms["armB_plato3pass"]["conditions"][cond]["per_id"]
        c_rep["mcnemar"]["armA_vs_base"] = cmp("armA_sft", pA, "arm0_base", p0)
        c_rep["mcnemar"]["armB_vs_base"] = cmp("armB_plato3pass", pB, "arm0_base", p0)
        c_rep["mcnemar"]["armB_vs_armA"] = cmp("armB_plato3pass", pB, "armA_sft", pA)
        for m in c_rep["mcnemar"].values():
            print(f"    McNemar {m['pair']:30s}: +{m['new_only']} / -{m['old_only']} (net {m['net']:+d}) | p = {m['p']:.5f}", flush=True)
        report["conditions"][cond] = c_rep

    (WORK_DIR / "truth_test_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def main():
    cmd = sys.argv[1]
    if cmd == "prep":
        cmd_prep()
    elif cmd == "eval":
        cmd_eval(sys.argv[2])
    elif cmd == "aggregate":
        cmd_aggregate()
    else:
        raise ValueError(cmd)


if __name__ == "__main__":
    main()
