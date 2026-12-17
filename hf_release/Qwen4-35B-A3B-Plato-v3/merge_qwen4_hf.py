#!/usr/bin/env python3
"""
Low-RAM Shard-by-Shard Hugging Face BF16 Merger for Qwen4-35B-A3B-Plato-v3.

Applies `plato_v3_clean_delta.safetensors` or `plato_v3_heretic_v2_delta.safetensors`
directly onto official `Qwen/Qwen4-35B-A3B` BF16 shards (streaming one shard at a time
in <4 GB RAM!) to produce a ready-to-serve vLLM / Transformers checkpoint.

Usage:
  python merge_qwen4_hf.py \
      --base-model Qwen/Qwen4-35B-A3B \
      --delta plato_v3_heretic_v2_delta.safetensors \
      --out-dir ./Qwen4-35B-A3B-Plato-v3-Heretic
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

NUM_LAYERS = 40
GGUF_TO_HF_LEAF = {
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "ssm_out.weight": "linear_attn.out_proj.weight",
    "ssm_alpha.weight": "linear_attn.in_proj_a.weight",
    "ssm_beta.weight": "linear_attn.in_proj_b.weight",
    "hc_attn_down.weight": "attn_hyper_connection.input_mix_weight_down.weight",
    "hc_attn_inject.weight": "attn_hyper_connection.block_inject_weight.weight",
    "hc_ffn_down.weight": "mlp_hyper_connection.input_mix_weight_down.weight",
    "hc_ffn_inject.weight": "mlp_hyper_connection.block_inject_weight.weight",
    "ffn_gate_shexp.weight": "mlp.shared_expert.gate_proj.weight",
    "ffn_up_shexp.weight": "mlp.shared_expert.up_proj.weight",
    "ffn_down_shexp.weight": "mlp.shared_expert.down_proj.weight",
}


def gguf_key_to_hf_candidates(g_key: str) -> tuple[str, str]:
    # blk.{i}.{suffix} -> model.language_model.layers.{i}.{hf_leaf}
    parts = g_key.split(".", 2)
    idx, suffix = int(parts[1]), parts[2]
    leaf = GGUF_TO_HF_LEAF[suffix]
    return (
        f"model.language_model.layers.{idx}.{leaf}",
        f"language_model.layers.{idx}.{leaf}",
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-model", default="Qwen/Qwen4-35B-A3B", help="Local path or HF repo ID")
    ap.add_argument("--delta", required=True, help="Path to plato_v3_*_delta.safetensors")
    ap.add_argument("--out-dir", required=True, help="Output merged Hugging Face model directory")
    ap.add_argument("--scale", type=float, default=1.0)
    args = ap.parse_args()

    t0 = time.time()
    base_dir = Path(args.base_model)
    if not base_dir.is_dir():
        base_dir = Path(snapshot_download(repo_id=args.base_model))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load all 410 BF16 deltas into CPU RAM (~1.6 GB)
    deltas_raw: dict[str, torch.Tensor] = {}
    with safe_open(args.delta, framework="pt", device="cpu") as sf:
        for k in sf.keys():
            deltas_raw[k] = sf.get_tensor(k).float() * float(args.scale)

    idx_path = base_dir / "model.safetensors.index.json"
    weight_map = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]

    # Map each HF tensor name -> delta tensor
    hf_deltas: dict[str, torch.Tensor] = {}
    for g_key, dw in deltas_raw.items():
        c1, c2 = gguf_key_to_hf_candidates(g_key)
        hf_key = c1 if c1 in weight_map else (c2 if c2 in weight_map else None)
        if hf_key is None:
            raise KeyError(f"Could not find {c1} or {c2} in {idx_path}")
        hf_deltas[hf_key] = dw

    # Copy all non-weight files (tokenizer, config, chat template, index, etc.)
    for item in base_dir.iterdir():
        if item.is_file() and not item.name.endswith(".safetensors"):
            shutil.copy2(item, out_dir / item.name)

    # Stream shards: copy untouched shards verbatim, patch touched shards in BF16
    shards_touched: dict[str, set[str]] = {}
    for hf_k in hf_deltas:
        shards_touched.setdefault(weight_map[hf_k], set()).add(hf_k)

    all_shards = sorted(set(weight_map.values()))
    patched_count = 0
    for s_name in all_shards:
        src_s = base_dir / s_name
        dst_s = out_dir / s_name
        if s_name not in shards_touched:
            shutil.copy2(src_s, dst_s)
            continue
        tensors_out = {}
        with safe_open(str(src_s), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                t = sf.get_tensor(k)
                if k in hf_deltas:
                    orig_dtype = t.dtype
                    t = (t.float() + hf_deltas[k]).to(orig_dtype)
                    patched_count += 1
                tensors_out[k] = t
        save_file(tensors_out, str(dst_s))
        print(f"  Patched shard {s_name} ({len(shards_touched[s_name])} matrices)", flush=True)

    assert patched_count == len(deltas_raw), f"Expected {len(deltas_raw)}, patched {patched_count}"
    print(f"DONE: Merged all {patched_count}/410 surgical matrices into {out_dir} in {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
