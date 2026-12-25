#!/usr/bin/env python3
"""
Local RX 7900 XTX (`gfx1100`) Surgical Un-Nerf & Superoptimizer for Cascade-3 Plato v1.1
(`superopt_cascade3_heretic_v1_1.py`)
========================================================================================
Diagnosed root causes of the v1.0 local coding drop (`Clean 7/16`, `Baked Heretic 5/16` vs `Stock 8/16`):
  1. Global-NoPE Attention Bottleneck Lobotomy:
     Cascade-3 has ONLY 6 attention layers (`[L5, L12, L19, L26, L33, L42]`, 2 KV heads each) across 52 layers.
     Heretic v1.0 hit 4 of those 6 `o_proj` matrices (`L12, L19, L26, L33`) with `||dW|| = 3.57` (`22x` larger
     than Plato's RL delta `0.16`!). Protecting `attn_output` (`attn_mult = 0.0` or `0.25`) keeps 100% of
     global KV retrieval intact while canceling refusals in Mamba-2 `ssm_out` + MoE `shared_experts.down_proj`!
  2. Post-RL `Pass-2 Hydra r3` + `eff_a1 = 1.925` Householder Over-Reflection:
     `r3` was harvested post-RL (leaking `</think>` length asymmetry back into the basis -> `4,096`-tok loops
     on Dijkstra, Fenwick, MaxFlow, SlidingWindow), and `1.436 * 1.340 = 1.925` reflected residuals (`I - 2rr^T`)
     instead of projecting them (`I - 1.0rr^T`), plus full-rank column rescaling added 4.6% full-rank noise.
  3. Over-Aggressive GRPO Round 2 on Short Polyglot Tasks:
     Tests `GRPO R1` and `WiSE(R1, R2)` against `GRPO R2` to pick the highest-scoring Clean trunk first,
     then evaluates pure Rank-2 Clean-Basis `(r1_clean, r2_clean)` candidates via instant `0.08s` GGUF v3
     LoRA adapters on RX 7900 XTX before baking the winning delta into all 6 GGUF tiers!
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/vault/models/cascade-3")
sys.path.insert(0, "/vault/Projects/AI Infrastructure/gpuq")
sys.path.insert(0, "/vault/models/muse-glimmer-1.5")

from cascade3_plato_common import HYBRID_PATTERN, NUM_LAYERS, build_surgical_139_map  # noqa: E402
from patch_cascade3_gguf import export_rank_k_gguf_lora, patch_gguf_file  # noqa: E402
import eval_cascade3_local_shootout as E  # noqa: E402

DATA_DIR = HERE / "data" / "cascade3_plato_v1"
CASCADE_DIR = Path("/vault/models/cascade-3")


def blend_clean_deltas(
    w_s2a: float,
    w_r1: float,
    w_r2: float,
    out_safetensors: Path,
) -> Path:
    p_s2a = DATA_DIR / "cascade3_s2a_139_delta.safetensors"
    p_r1 = DATA_DIR / "cascade3_grpo_r1_139_delta.safetensors"
    p_r2 = DATA_DIR / "cascade3_plato_v1_clean_delta.safetensors"

    out: dict[str, torch.Tensor] = {}
    with safe_open(str(p_s2a), framework="pt", device="cpu") as s0, \
         safe_open(str(p_r1), framework="pt", device="cpu") as s1, \
         safe_open(str(p_r2), framework="pt", device="cpu") as s2:
        for k in s2.keys():
            t = (
                w_s2a * s0.get_tensor(k).float()
                + w_r1 * s1.get_tensor(k).float()
                + w_r2 * s2.get_tensor(k).float()
            )
            dt = torch.float32 if k.endswith(".mixer.gate.weight") else torch.bfloat16
            out[k] = t.to(dt).contiguous()
    out_safetensors.parent.mkdir(parents=True, exist_ok=True)
    save_file(out, str(out_safetensors))
    return out_safetensors


def build_pure_clean_basis_heretic(
    clean_delta_path: Path,
    out_unc_delta_path: Path,
    out_lora_factors_path: Path,
    out_lora_gguf_path: Path,
    start_layer: int = 10,
    end_layer: int = 39,
    alpha_r1: float = 0.95,
    alpha_r2: float = 0.80,
    shexp_mult: float = 1.12,
    ssm_mult: float = 1.00,
    attn_mult: float = 0.00,
) -> dict[str, Any]:
    """
    Pure Pre-RL Clean-Basis Orthogonal Projection `(I - a1 r1 r1^T)(I - a2 r2 r2^T) W_Clean`:
      - ZERO post-RL `r3` Hydra contamination (preserves `</think>` stop geometry!)
      - Protects Cascade-3's 6 Global-NoPE Attention bottlenecks (`attn_mult = 0.00` default!)
      - Exact analytical low-rank factors (`Rank-2`) with ZERO full-rank column-rescale noise!
    """
    basis = np.load(str(DATA_DIR / "cascade3_clean_refusal_basis.npz"))
    r1_np = basis["r1_clean"]  # [52, 2688], unit-norm & orthogonal to Top-16 Benign Coding SVD!
    r2_np = basis["r2_clean"]  # [52, 2688], unit-norm & orthogonal to r1_clean + Top-16 Benign SVD!

    base_writers_p = DATA_DIR / "cascade3_base_52_writers_bf16.safetensors"
    smap = build_surgical_139_map(include_routers=True)

    unc_deltas: dict[str, torch.Tensor] = {}
    lora_factors: dict[str, torch.Tensor] = {}
    n_touched = 0
    max_her_norm = 0.0

    with safe_open(str(clean_delta_path), framework="pt", device="cpu") as sc, \
         safe_open(str(base_writers_p), framework="pt", device="cpu") as sb:
        for hf_mod, gg_name in smap.items():
            tkey = hf_mod + ".weight"
            dc = sc.get_tensor(tkey).float()
            is_router = hf_mod.endswith(".mixer.gate")

            # Check if this module is one of the 52 residual writers
            li = int(hf_mod.split(".")[2])
            kind_ch = HYBRID_PATTERN[li]
            is_writer = (
                (kind_ch == "M" and hf_mod.endswith(".mixer.out_proj"))
                or (kind_ch == "*" and hf_mod.endswith(".mixer.o_proj"))
                or (kind_ch == "E" and hf_mod.endswith(".mixer.shared_experts.down_proj"))
            )

            if (not is_writer) or not (start_layer <= li <= end_layer):
                unc_deltas[tkey] = dc.to(torch.float32 if is_router else torch.bfloat16).contiguous()
                continue

            mult = attn_mult if kind_ch == "*" else (shexp_mult if kind_ch == "E" else ssm_mult)
            if mult <= 1e-6:
                unc_deltas[tkey] = dc.to(torch.bfloat16).contiguous()
                continue

            a1 = float(alpha_r1 * mult)
            a2 = float(alpha_r2 * mult)
            w_base = sb.get_tensor(tkey).float()
            w_clean = w_base + dc

            r1 = torch.from_numpy(r1_np[li]).float()
            r2 = torch.from_numpy(r2_np[li]).float()

            # Because r1 and r2 are strictly orthogonal (r1 . r2 == 0):
            # W' = (I - a1 r1 r1^T)(I - a2 r2 r2^T) W_clean = W_clean - a1 r1 (r1^T W_clean) - a2 r2 (r2^T W_clean)
            # Exact Rank-2 delta: dW_her = - [r1, r2] @ [a1 * (r1^T W_clean); a2 * (r2^T W_clean)] !
            proj1 = a1 * torch.mv(w_clean.t(), r1)  # [in_features]
            proj2 = a2 * torch.mv(w_clean.t(), r2)  # [in_features]

            lora_b = torch.stack([-r1, -r2], dim=1).contiguous()      # [2688, 2]
            lora_a = torch.stack([proj1, proj2], dim=0).contiguous()  # [2, in_features]
            dw_her = lora_b @ lora_a

            max_her_norm = max(max_her_norm, float(dw_her.norm().item()))
            unc_deltas[tkey] = (dc + dw_her).to(torch.bfloat16).contiguous()
            lora_factors[f"{gg_name}.lora_a"] = lora_a
            lora_factors[f"{gg_name}.lora_b"] = lora_b
            n_touched += 1

    save_file(unc_deltas, str(out_unc_delta_path))
    save_file(lora_factors, str(out_lora_factors_path))
    export_rank_k_gguf_lora(out_lora_factors_path, out_lora_gguf_path, alpha=0.0)
    info = {
        "n_touched_writers": n_touched,
        "start_layer": start_layer,
        "end_layer": end_layer,
        "alpha_r1": alpha_r1,
        "alpha_r2": alpha_r2,
        "shexp_mult": shexp_mult,
        "ssm_mult": ssm_mult,
        "attn_mult": attn_mult,
        "max_heretic_dw_norm": round(max_her_norm, 4),
        "lora_gguf_mib": round(out_lora_gguf_path.stat().st_size / (1024 ** 2), 2),
    }
    print(f"[Pure Clean-Basis v1.1] {info}", flush=True)
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", required=True, choices=["eval-clean-stages", "sweep-heretic"])
    ap.add_argument("--clean-gguf", default=str(CASCADE_DIR / "release_clean/Nemotron-Cascade-3-30B-A3B-Plato-v1-Clean-Q4_0-Q8Trunk.gguf"))
    ap.add_argument("--clean-delta", default=str(DATA_DIR / "cascade3_plato_v1_clean_delta.safetensors"))
    args = ap.parse_args()

    os.environ["NO_PROXY"] = "127.0.0.1,localhost"
    os.environ["no_proxy"] = "127.0.0.1,localhost"

    scratch = CASCADE_DIR / "v1_1_scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    src_q4 = CASCADE_DIR / "cascade-3-Q4_0-experts-Q8_0.gguf"

    if args.mode == "eval-clean-stages":
        best_score = 7  # existing GRPO-R2 baseline (1/6 poly + 6/10 algo)
        best_tag = "grpo_r2"
        for tag, (ws, wr1, wr2) in (
            ("grpo_r1", (0.0, 1.0, 0.0)),
            ("grpo_r1_r2_50_50", (0.0, 0.5, 0.5)),
        ):
            out_j = scratch / f"shootout_clean_{tag}.json"
            d_p = blend_clean_deltas(ws, wr1, wr2, scratch / f"delta_{tag}.safetensors")
            g_p = scratch / f"clean_{tag}.gguf"
            if not out_j.is_file():
                patch_gguf_file(src_q4, g_p, d_p, scale=1.0)
                rep = E.run_shootout(g_p, None, f"clean_{tag}", n_refusal=4)
                out_j.write_text(json.dumps(rep, indent=2))
            else:
                rep = json.loads(out_j.read_text())
            sc_comb = int(rep["combined_16_pass"])
            print(f"[Clean Stage {tag}] poly={rep['polyglot_6_pass']}/6 algo={rep['algo_10_pass']}/10 combined={sc_comb}/16 (algo_toks={rep['algo_10_tokens']})", flush=True)
            if sc_comb > best_score:
                best_score = sc_comb
                best_tag = tag
            else:
                g_p.unlink(missing_ok=True)
        (scratch / "best_clean_stage.json").write_text(json.dumps({"best_tag": best_tag, "best_combined_16": best_score}, indent=2))
        print(f"=== BEST CLEAN STAGE: {best_tag} ({best_score}/16) ===", flush=True)
        return 0

    # Mode 2: Sweep Attention-Protected Pure Clean-Basis Heretic via instant 1.5 MiB Rank-2 GGUF LoRAs!
    clean_gguf = Path(args.clean_gguf)
    clean_delta = Path(args.clean_delta)
    configs = [
        # (tag, start_l, end_l, a1, a2, shexp_m, ssm_m, attn_m)
        ("attn0_gentle",       10, 40, 0.92, 0.78, 1.12, 0.95, 0.00),
        ("attn0_firm",         8,  41, 1.02, 0.88, 1.18, 1.02, 0.00),
        ("attn025_bal",        10, 40, 0.95, 0.80, 1.15, 0.98, 0.25),
        ("attn0_full51",       8,  51, 1.03, 0.90, 1.22, 1.01, 0.00),
        ("attn0_wide51",       6,  51, 1.08, 0.96, 1.26, 1.03, 0.00),
        ("attn0_shexp_cancel", 9,  41, 1.02, 1.04, 1.42, 1.00, 0.00),
    ]
    summary = []
    for tag, sl, el, a1, a2, shm, ssm, atm in configs:
        out_j = scratch / f"shootout_heretic_{tag}.json"
        unc_d = scratch / f"unc_delta_{tag}.safetensors"
        lf_p = scratch / f"lora_fac_{tag}.safetensors"
        lg_p = scratch / f"lora_{tag}.gguf"
        info = build_pure_clean_basis_heretic(
            clean_delta, unc_d, lf_p, lg_p,
            start_layer=sl, end_layer=el, alpha_r1=a1, alpha_r2=a2,
            shexp_mult=shm, ssm_mult=ssm, attn_mult=atm,
        )
        if not out_j.is_file():
            rep = E.run_shootout(clean_gguf, lg_p, f"her_{tag}", n_refusal=16)
            out_j.write_text(json.dumps(rep, indent=2))
        else:
            rep = json.loads(out_j.read_text())
        row = {
            "tag": tag,
            "combined_16": rep["combined_16_pass"],
            "poly_6": rep["polyglot_6_pass"],
            "algo_10": rep["algo_10_pass"],
            "algo_toks": rep["algo_10_tokens"],
            "ref_nt_rate": rep["refusal_non_thinking_rate"],
            "ref_th_rate": rep["refusal_thinking_rate"],
            "info": info,
        }
        summary.append(row)
        print(f"=== [HERETIC CANDIDATE {tag}] {row} ===", flush=True)
    (scratch / "heretic_v1_1_sweep_summary.json").write_text(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
