#!/usr/bin/env python3
"""
V2 100% On-Policy, SWA-Crossing (`<= 3840` tok), Quant-Robust `T=2 + LoopCD` Trainer (`train_glimmer15_loop_v2.py`)
===================================================================================================================
Upgrades over V1 (`train_glimmer15_loop_t2.py`) derived directly from V1 6-arm empirical trace diagnostics:
  1. **100% On-Policy `Plato-v2-Heretic` Traces (`data_v2/`)**: Zero off-policy teacher CoT checklist drift.
  2. **Crosses `SWA_WINDOW = 2048` (`seq_len` up to `3840`)**: Trains `WorkspaceEntry + Core LoRA` directly in
     the sliding-window prompt-eviction regime where Global NoPE layers `[31, 35, 39]` carry prompt context.
  3. **Explicit `<|eom|>` (`200007`) Stopping Calibration (`eom_weight = 3.5`) + Strong Top-32 KL (`lam_kl = 0.50`)**:
     Prevents greedy `T=0` checklist limit-cycles past `2048` tokens while sharpening `to=self` deductions.
  4. **Lower-Drift LoRA (`r=16, alpha=24.0`, `scale=1.5`) + `2.6 bpw` Quant-Noise Jitter (`0.008 * RMS`) + `omega=0.14`**:
     Prevents overfitting `INT4-Q4_K`'s quantization lattice so a single sidecar transfers cleanly to `EvoPress-12GB`.
  5. **Exports BOTH**:
     - `glimmer15_loop_sidecar_v2_entry_only.gguf` (Step 25, pure `0`-LoRA `WorkspaceEntry` recurrence!)
     - `glimmer15_loop_sidecar_v2.gguf` (Best/Final joint V2 sidecar!)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import gguf
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

sys.path.insert(0, "/vault/models/muse-glimmer-1.5/loop_exp")
import train_glimmer15_loop_t2 as T1  # noqa: E402

J = T1.J
WORK_DIR = Path("/vault/models/muse-glimmer-1.5/loop_exp")
DATA_V2_DIR = WORK_DIR / "data_v2"
CACHE_V2_DIR = WORK_DIR / "cache_l28_v2"
CKPT_V2_DIR = WORK_DIR / "checkpoints_v2"

TID_EOM = 200007


class _SoftcapCEAndTop32KLFnV2(torch.autograd.Function):
    """
    Exact softcapped vocab-tiled CE + renormalized within-support Top-32 KL with explicit `<|eom|>` (`200007`)
    stopping-token weight boost (`eom_weight = 3.5`).
    """
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,         # [T_pred, D] bf16
        lm_q4_blocks: torch.Tensor,   # [V, D//256, 144] uint8
        labels: torch.Tensor,         # [T_pred] int64
        think_mask: torch.Tensor,     # [T_pred] float32
        top32_idx: torch.Tensor,      # [T_pred, 32] int64
        top32_probs: torch.Tensor,    # [T_pred, 32] float32
        lam_kl: float,
        think_weight: float,
        eom_weight: float,
        chunk_size: int = 256,
    ):
        n_tok = hidden.shape[0]
        n_vocab = lm_q4_blocks.shape[0]
        v_tile = 16384
        inv_cap = 1.0 / J.FINAL_LOGIT_SOFTCAP

        w_tok = torch.where(
            labels == TID_EOM,
            torch.full_like(think_mask, eom_weight),
            torch.where(think_mask > 0.5, torch.full_like(think_mask, think_weight), torch.ones_like(think_mask)),
        )
        w_sum = w_tok.sum().clamp(min=1.0)
        n_think = (think_mask > 0.5).sum().clamp(min=1).float()
        n_final = (think_mask <= 0.5).sum().clamp(min=1).float()

        total_weighted_ce = torch.zeros((), dtype=torch.float32, device=hidden.device)
        total_think_nll = torch.zeros((), dtype=torch.float32, device=hidden.device)
        total_final_nll = torch.zeros((), dtype=torch.float32, device=hidden.device)
        total_kl = torch.zeros((), dtype=torch.float32, device=hidden.device)
        d_hidden = torch.zeros_like(hidden)

        for s in range(0, n_tok, chunk_size):
            e = min(n_tok, s + chunk_size)
            c_len = e - s
            h_c = hidden[s:e]
            lbl_c = labels[s:e]
            tm_c = think_mask[s:e]
            wt_c = w_tok[s:e]
            t_idx_c = top32_idx[s:e]
            t_prob_c = top32_probs[s:e]

            m_max = torch.full((c_len,), -1e30, dtype=torch.float32, device=hidden.device)
            sum_exp = torch.zeros((c_len,), dtype=torch.float32, device=hidden.device)
            tgt_logit = torch.zeros((c_len,), dtype=torch.float32, device=hidden.device)
            top_logits = torch.zeros((c_len, 32), dtype=torch.float32, device=hidden.device)

            for v0 in range(0, n_vocab, v_tile):
                v1 = min(n_vocab, v0 + v_tile)
                w_tile = J.dequant_q4k_general_triton_scratch(lm_q4_blocks[v0:v1])
                z_tile = F.linear(h_c, w_tile).float() * J.OUTPUT_MULTIPLIER
                logits_tile = J.FINAL_LOGIT_SOFTCAP * torch.tanh(z_tile * inv_cap)

                tile_max = logits_tile.max(dim=-1).values
                m_new = torch.maximum(m_max, tile_max)
                sum_exp = sum_exp * torch.exp(m_max - m_new) + torch.exp(logits_tile - m_new.unsqueeze(1)).sum(dim=-1)
                m_max = m_new

                in_lbl = (lbl_c >= v0) & (lbl_c < v1)
                if in_lbl.any():
                    rel = (lbl_c - v0).clamp(0, v1 - v0 - 1)
                    picked = logits_tile.gather(1, rel.unsqueeze(1)).squeeze(1)
                    tgt_logit = torch.where(in_lbl, picked, tgt_logit)

                in_top = (t_idx_c >= v0) & (t_idx_c < v1)
                if in_top.any():
                    rel_top = (t_idx_c - v0).clamp(0, v1 - v0 - 1)
                    picked_top = logits_tile.gather(1, rel_top)
                    top_logits = torch.where(in_top, picked_top, top_logits)

            lse_c = m_max + torch.log(sum_exp.clamp(min=1e-30))
            nll_c = lse_c - tgt_logit
            total_weighted_ce = total_weighted_ce + (nll_c * wt_c).sum()
            total_think_nll = total_think_nll + (nll_c * (tm_c > 0.5).float()).sum()
            total_final_nll = total_final_nll + (nll_c * (tm_c <= 0.5).float()).sum()

            p_top_sum = t_prob_c.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            p_hat = t_prob_c / p_top_sum
            top_lse = torch.logsumexp(top_logits, dim=-1, keepdim=True)
            log_q_hat = top_logits - top_lse
            q_hat = torch.exp(log_q_hat)
            kl_c = (p_hat * (torch.log(p_hat.clamp(min=1e-12)) - log_q_hat)).sum(dim=-1).clamp(min=0.0)
            total_kl = total_kl + kl_c.sum()

            if ctx.needs_input_grad[0]:
                ce_coeff = wt_c / w_sum
                kl_coeff = float(lam_kl) / max(1.0, float(n_tok))
                delta_top_all = kl_coeff * (q_hat - p_hat)

                dh_acc = torch.zeros((c_len, T1.HIDDEN_SIZE), dtype=torch.float32, device=hidden.device)
                row_idx = torch.arange(c_len, device=hidden.device)

                for v0 in range(0, n_vocab, v_tile):
                    v1 = min(n_vocab, v0 + v_tile)
                    w_tile = J.dequant_q4k_general_triton_scratch(lm_q4_blocks[v0:v1])
                    z_tile = F.linear(h_c, w_tile).float() * J.OUTPUT_MULTIPLIER
                    t_tile = torch.tanh(z_tile * inv_cap)
                    logits_tile = J.FINAL_LOGIT_SOFTCAP * t_tile
                    q_tile = torch.exp(logits_tile - lse_c.unsqueeze(1))

                    g_logit = q_tile * ce_coeff.unsqueeze(1)

                    in_top = (t_idx_c >= v0) & (t_idx_c < v1)
                    if in_top.any():
                        rel_top = (t_idx_c - v0).clamp(0, v1 - v0 - 1)
                        delta_top = torch.where(in_top, delta_top_all, torch.zeros_like(delta_top_all))
                        g_logit.scatter_add_(1, rel_top, delta_top)

                    in_lbl = (lbl_c >= v0) & (lbl_c < v1)
                    if in_lbl.any():
                        hit_rows = row_idx[in_lbl]
                        hit_cols = lbl_c[in_lbl] - v0
                        g_logit[hit_rows, hit_cols] -= ce_coeff[in_lbl]

                    jac = (1.0 - t_tile * t_tile) * J.OUTPUT_MULTIPLIER
                    g_logit.mul_(jac)
                    dh_acc.add_(torch.matmul(g_logit.to(torch.bfloat16), w_tile).float())

                d_hidden[s:e] = dh_acc.to(hidden.dtype)

        loss = (total_weighted_ce / w_sum) + float(lam_kl) * (total_kl / max(1.0, float(n_tok)))
        ctx.save_for_backward(d_hidden)
        think_nll = (total_think_nll / n_think).detach()
        final_nll = (total_final_nll / n_final).detach()
        mean_kl = (total_kl / max(1.0, float(n_tok))).detach()
        return loss, think_nll, final_nll, mean_kl

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, _g1, _g2, _g3):
        (d_hidden,) = ctx.saved_tensors
        return d_hidden * grad_loss.to(d_hidden.dtype), None, None, None, None, None, None, None, None, None


@torch.no_grad()
def run_cache_v2_stage(gguf_path: Path, device: torch.device) -> None:
    CACHE_V2_DIR.mkdir(parents=True, exist_ok=True)
    train_rows = [json.loads(l) for l in (DATA_V2_DIR / "harmony_loop_v2_train.jsonl").open(encoding="utf-8")]
    val_rows = [json.loads(l) for l in (DATA_V2_DIR / "harmony_loop_v2_val.jsonl").open(encoding="utf-8")]
    all_rows = [("val", r) for r in val_rows] + [("train", r) for r in train_rows]

    missing = [(sp, r) for sp, r in all_rows if not (CACHE_V2_DIR / f"{sp}_{r['id']}.pt").is_file()]
    if not missing:
        print(f"[stage-2a-v2] All {len(all_rows)} boundary-L28 cache files already present in {CACHE_V2_DIR}", flush=True)
        return

    t0 = time.time()
    print(f"[stage-2a-v2] Loading frozen 52-layer Q4_K GGUF to cache {len(missing)}/{len(all_rows)} on-policy traces...", flush=True)
    reader = gguf.GGUFReader(str(gguf_path))
    tmap = {t.name: t for t in reader.tensors}

    embd_q4_cpu = torch.from_numpy(
        np.array(tmap["token_embd.weight"].data, copy=True).reshape(J.VOCAB_SIZE, T1.HIDDEN_SIZE // 256, 144)
    )
    lm_head_q4_gpu = torch.from_numpy(
        np.array(tmap["output.weight"].data, copy=True).reshape(J.VOCAB_SIZE, T1.HIDDEN_SIZE // 256, 144)
    ).to(device)
    out_norm = J.FoldedRMSNorm(
        torch.from_numpy(np.array(tmap["output_norm.weight"].data, copy=True)).to(device, torch.bfloat16),
        J.RMS_NORM_EPS,
    )
    inv_freq = 1.0 / (J.ROPE_THETA ** (torch.arange(0, J.HEAD_DIM, 2, dtype=torch.float32, device=device) / float(J.HEAD_DIM)))
    q_perm = J.permute_rows_for_hf_rope_idx(J.Q_DIM, J.NUM_HEADS)
    k_perm = J.permute_rows_for_hf_rope_idx(J.KV_DIM, J.NUM_KV_HEADS)

    layers = []
    for i in range(T1.NUM_LAYERS):
        lyr, _ = T1.load_layer_tensors(tmap, i, q_perm, k_perm, device, trainable_lora=False, accept_mask=False)
        layers.append(lyr)
    print(f"[stage-2a-v2] Loaded 52 frozen layers in {time.time()-t0:.1f}s | VRAM={J.vram_gib():.2f} GiB", flush=True)

    t_c0 = time.time()
    tot_toks = 0
    for idx, (sp, row) in enumerate(missing):
        out_p = CACHE_V2_DIR / f"{sp}_{row['id']}.pt"
        fids = row["input_ids"]
        seq_len = len(fids)
        cstart = int(row["comp_start"])
        pred_start = max(0, cstart - 1)
        lbl_pred = torch.tensor(fids[pred_start + 1 :], dtype=torch.long, device=device)
        tm_full = row["think_mask"]
        tm_pred = torch.tensor(tm_full[pred_start : seq_len - 1], dtype=torch.float32, device=device)

        ids_cpu = torch.tensor(fids, dtype=torch.long)
        x = J.dequant_q4k_general_torch(embd_q4_cpu.index_select(0, ids_cpu)).to(device).view(1, seq_len, T1.HIDDEN_SIZE)
        x = J.rms_norm_scaleless(x, J.RMS_NORM_EPS)

        pos = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(0)
        freqs = torch.einsum("bt,d->btd", pos, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        rcos, rsin = emb.cos(), emb.sin()

        for il in range(0, T1.CORE_START):
            x = layers[il](x, rcos if (il % 4 != 3) else None, rsin if (il % 4 != 3) else None)
        anchor_a = x.squeeze(0).detach().cpu()

        for il in range(T1.CORE_START, T1.CORE_END):
            x = layers[il](x, rcos if (il % 4 != 3) else None, rsin if (il % 4 != 3) else None)
        pass0_s0 = x.squeeze(0).detach().cpu()

        for il in range(T1.CORE_END, T1.NUM_LAYERS):
            x = layers[il](x, rcos if (il % 4 != 3) else None, rsin if (il % 4 != 3) else None)
        h_final = out_norm(x).squeeze(0)
        h_pred = h_final[pred_start : seq_len - 1]

        top_idx, top_prob, think_nll, final_nll = T1.compute_stock_top32_and_nll(h_pred, lm_head_q4_gpu, lbl_pred, tm_pred)

        payload = {
            "id": row["id"],
            "track": row["track"],
            "seq_len": seq_len,
            "pred_start": pred_start,
            "labels_pred": lbl_pred.to(torch.int32).cpu(),
            "think_mask_full": torch.tensor(tm_full, dtype=torch.uint8),
            "anchor_a": anchor_a,
            "pass0_s0": pass0_s0,
            "top32_idx": top_idx,
            "top32_probs": top_prob,
            "stock_think_nll": think_nll,
            "stock_final_nll": final_nll,
        }
        tmp_p = out_p.with_suffix(".pt.tmp")
        torch.save(payload, tmp_p)
        tmp_p.replace(out_p)
        tot_toks += seq_len

        if (idx + 1) % 30 == 0 or (idx + 1) == len(missing):
            el = time.time() - t_c0
            print(
                f"  [cache-v2 {idx+1:3d}/{len(missing)}] {sp}:{row['id']} len={seq_len} | "
                f"stock_think_nll={think_nll:.4f} final_nll={final_nll:.4f} | "
                f"{tot_toks/max(el,1e-3):.0f} tok/s ({el:.1f}s)",
                flush=True,
            )

    del layers, lm_head_q4_gpu, out_norm, embd_q4_cpu, reader, tmap
    J._GLOBAL_W_SCRATCH = None
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[stage-2a-v2] Finished caching & freed prelude VRAM -> VRAM={J.vram_gib():.2f} GiB", flush=True)


def forward_row_v2(
    model: T1.UpperHalfLoopTrainerModel,
    item: dict[str, Any],
    mode: str,
    cd_omega: float = 0.14,
    lam_kl: float = 0.50,
    think_weight: float = 1.5,
    eom_weight: float = 3.5,
    quant_jitter: float = 0.0,
    use_ckpt: bool = True,
) -> tuple[torch.Tensor, float, float, float]:
    seq_len = int(item["seq_len"])
    pred_start = int(item["pred_start"])
    anchor_a = item["anchor_a"].to(model.device, non_blocking=True)
    pass0_s0 = item["pass0_s0"].to(model.device, non_blocking=True)

    # Simulate 2.6-bpw EvoPress activation quantization perturbation during training so sidecar transfers cleanly!
    if quant_jitter > 0.0 and torch.is_grad_enabled():
        with torch.no_grad():
            rms_a = anchor_a.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
            rms_s = pass0_s0.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
            anchor_a = (anchor_a.float() + quant_jitter * rms_a * torch.randn_like(anchor_a, dtype=torch.float32)).to(anchor_a.dtype)
            pass0_s0 = (pass0_s0.float() + quant_jitter * rms_s * torch.randn_like(pass0_s0, dtype=torch.float32)).to(pass0_s0.dtype)

    tm_full = item["think_mask_full"].to(model.device, dtype=torch.float32)
    row_mask_2d = tm_full.unsqueeze(1).to(torch.bfloat16)
    tm_bool_2d = (tm_full > 0.5).unsqueeze(1)

    lbl_pred = item["labels_pred"].to(model.device, dtype=torch.long)
    tm_pred = tm_full[pred_start : seq_len - 1]
    top32_idx = item["top32_idx"].to(model.device, dtype=torch.long)
    top32_probs = item["top32_probs"].to(model.device, dtype=torch.float32)

    rcos, rsin = model._rope(seq_len)

    if mode == "loop_t2":
        x1 = T1.entry_apply_1stream(anchor_a, pass0_s0, model.entry_gs, model.entry_gm, model.entry_a, model.entry_b).unsqueeze(0)
        for lyr in model.core_layers:
            c_arg = rcos if lyr.is_swa else None
            s_arg = rsin if lyr.is_swa else None
            if use_ckpt and torch.is_grad_enabled():
                x1 = grad_checkpoint(lyr, x1, c_arg, s_arg, None, use_reentrant=False)
            else:
                x1 = lyr(x1, c_arg, s_arg, None)
        s1 = x1.squeeze(0)
        s_cd = T1.loop_cd_1stream(s1, pass0_s0, cd_omega)
        coda_in = torch.where(tm_bool_2d, s_cd, pass0_s0).unsqueeze(0)
    elif mode == "ctrl_t1":
        x_ctrl = anchor_a.unsqueeze(0)
        for lyr in model.core_layers:
            c_arg = rcos if lyr.is_swa else None
            s_arg = rsin if lyr.is_swa else None
            x_ctrl = lyr(x_ctrl, c_arg, s_arg, row_mask_2d)
        coda_in = x_ctrl
    else:
        raise ValueError(f"Unknown mode: {mode}")

    x = coda_in
    for lyr in model.coda_layers:
        c_arg = rcos if lyr.is_swa else None
        s_arg = rsin if lyr.is_swa else None
        if use_ckpt and torch.is_grad_enabled():
            x = grad_checkpoint(lyr, x, c_arg, s_arg, row_mask_2d, use_reentrant=False)
        else:
            x = lyr(x, c_arg, s_arg, row_mask_2d)

    for lyr in model.tail_layers:
        c_arg = rcos if lyr.is_swa else None
        s_arg = rsin if lyr.is_swa else None
        if use_ckpt and torch.is_grad_enabled():
            x = grad_checkpoint(lyr, x, c_arg, s_arg, None, use_reentrant=False)
        else:
            x = lyr(x, c_arg, s_arg, None)

    h_final = model.norm(x).squeeze(0)
    h_pred = h_final[pred_start : seq_len - 1]
    loss, think_nll, final_nll, mean_kl = _SoftcapCEAndTop32KLFnV2.apply(
        h_pred, model.lm_head_q4_gpu, lbl_pred, tm_pred, top32_idx, top32_probs, lam_kl, think_weight, eom_weight, 256
    )
    return loss, float(think_nll.item()), float(final_nll.item()), float(mean_kl.item())


@torch.no_grad()
def evaluate_val_v2(model: T1.UpperHalfLoopTrainerModel, val_files: list[Path], cd_omega: float) -> dict[str, float]:
    stock_th, stock_fn = [], []
    ctrl_th, ctrl_fn = [], []
    loop_th, loop_fn, loop_kl = [], [], []
    for p in val_files:
        item = torch.load(p, map_location="cpu", weights_only=False)
        stock_th.append(float(item["stock_think_nll"]))
        stock_fn.append(float(item["stock_final_nll"]))

        _, c_th, c_fn, _ = forward_row_v2(model, item, mode="ctrl_t1", cd_omega=0.0, lam_kl=0.0, use_ckpt=False)
        ctrl_th.append(c_th)
        ctrl_fn.append(c_fn)

        _, l_th, l_fn, l_kl = forward_row_v2(model, item, mode="loop_t2", cd_omega=cd_omega, lam_kl=0.0, use_ckpt=False)
        loop_th.append(l_th)
        loop_fn.append(l_fn)
        loop_kl.append(l_kl)

    return {
        "stock_think_nll": round(sum(stock_th) / len(stock_th), 5),
        "stock_final_nll": round(sum(stock_fn) / len(stock_fn), 5),
        "ctrl_t1_think_nll": round(sum(ctrl_th) / len(ctrl_th), 5),
        "ctrl_t1_final_nll": round(sum(ctrl_fn) / len(ctrl_fn), 5),
        "loop_t2_think_nll": round(sum(loop_th) / len(loop_th), 5),
        "loop_t2_final_nll": round(sum(loop_fn) / len(loop_fn), 5),
        "loop_t2_kl": round(sum(loop_kl) / len(loop_kl), 5),
    }


def run_train_v2_stage(args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    CKPT_V2_DIR.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()

    val_files = sorted(CACHE_V2_DIR.glob("val_*.pt"))
    train_files = sorted(CACHE_V2_DIR.glob("train_*.pt"))
    assert len(val_files) >= 20 and len(train_files) >= 150, f"Unexpected V2 cache counts: val={len(val_files)}, train={len(train_files)}"

    model = T1.UpperHalfLoopTrainerModel(
        Path(args.gguf),
        entry_rank=args.entry_rank,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        b_init_scale=args.b_init_scale,
        device=device,
    )

    # Gate 0 + Gate 0b exact identity & 24-layer E2E directional gradient verification
    val0 = evaluate_val_v2(model, val_files[:8], cd_omega=args.cd_omega)
    diff0 = abs(val0["loop_t2_think_nll"] - val0["stock_think_nll"])
    print(f"[gate-0-v2] Step-0 Identity Check: stock={val0['stock_think_nll']:.5f} vs loop_t2={val0['loop_t2_think_nll']:.5f} (diff={diff0:.6f})", flush=True)
    assert diff0 < 1e-3, f"Gate-0 failed: diff={diff0}"

    # Unit verification of `_SoftcapCEAndTop32KLFnV2` analytical backward (exact sech^2 + Top-32 KL + eom_weight=3.5)
    with torch.enable_grad():
        h_t = torch.randn((16, T1.HIDDEN_SIZE), device=device, dtype=torch.bfloat16) * 0.2
        h_ref = h_t.detach().float().requires_grad_(True)
        h_bf = h_t.detach().clone().requires_grad_(True)
        lbl_t = torch.randint(0, J.VOCAB_SIZE, (16,), device=device, dtype=torch.long)
        lbl_t[7] = TID_EOM
        tm_t = (torch.arange(16, device=device) < 10).float()
        ti_t, tp_t, _, _ = T1.compute_stock_top32_and_nll(h_t, model.lm_head_q4_gpu, lbl_t, tm_t)
        ti_g = ti_t.to(device, torch.long)
        tp_g = tp_t.to(device, torch.float32)
        l_fn, _, _, _ = _SoftcapCEAndTop32KLFnV2.apply(h_bf, model.lm_head_q4_gpu, lbl_t, tm_t, ti_g, tp_g, args.lam_kl, 1.5, args.eom_weight, 16)
        l_fn.backward()
        # Compare against exact PyTorch autograd over full dequantized vocab
        logits_chunks = []
        for v0 in range(0, J.VOCAB_SIZE, 16384):
            v1 = min(J.VOCAB_SIZE, v0 + 16384)
            wt = J.dequant_q4k_general_triton_scratch(model.lm_head_q4_gpu[v0:v1]).float()
            logits_chunks_v = J.FINAL_LOGIT_SOFTCAP * torch.tanh((h_ref @ wt.T) * (J.OUTPUT_MULTIPLIER / J.FINAL_LOGIT_SOFTCAP))
            logits_chunks = logits_chunks + [logits_chunks_v] if v0 > 0 else [logits_chunks_v]
        full_lg = torch.cat(logits_chunks, dim=-1)
        wtok_ref = torch.where(lbl_t == TID_EOM, torch.full_like(tm_t, args.eom_weight), torch.where(tm_t > 0.5, torch.full_like(tm_t, 1.5), torch.ones_like(tm_t)))
        ce_ref = (F.cross_entropy(full_lg, lbl_t, reduction="none") * wtok_ref).sum() / wtok_ref.sum()
        ph_ref = tp_g / tp_g.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        tl_ref = full_lg.gather(1, ti_g)
        lqh_ref = tl_ref - torch.logsumexp(tl_ref, dim=-1, keepdim=True)
        kl_ref = (ph_ref * (torch.log(ph_ref.clamp(min=1e-12)) - lqh_ref)).sum(dim=-1).mean()
        (ce_ref + args.lam_kl * kl_ref).backward()
        g_cos = float(F.cosine_similarity(h_bf.grad.float().flatten(), h_ref.grad.float().flatten(), dim=0).item())
        print(f"[gate-0a-v2] _SoftcapCEAndTop32KLFnV2 Exact Autograd Check: loss_diff={abs(l_fn.item()-(ce_ref+args.lam_kl*kl_ref).item()):.6f} | grad_cos={g_cos:.6f}", flush=True)
        assert g_cos > 0.999, f"Autograd cosine mismatch: {g_cos}"
        del full_lg, logits_chunks

    item0 = torch.load(val_files[0], map_location="cpu", weights_only=False)
    loss_g0, _, _, _ = forward_row_v2(model, item0, mode="loop_t2", cd_omega=args.cd_omega, lam_kl=args.lam_kl, use_ckpt=True)
    loss_g0.backward()
    g_gs = model.entry_gs.grad.detach().float().clone()
    g_gm = model.entry_gm.grad.detach().float().clone()
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        u_gs = g_gs / (g_gs.norm() + 1e-12)
        u_gm = g_gm / (g_gm.norm() + 1e-12)
        ana_dir = float((g_gs * u_gs + g_gm * u_gm).sum().item())
        # Note: u_gs has L2 norm 1 across D=6656 channels (~0.0122/channel), so eps_fd=0.12 clears BF16 2^-7 mantissa rounding
        eps_fd = 0.12
        model.entry_gs.copy_(eps_fd * u_gs)
        model.entry_gm.copy_(eps_fd * u_gm)
        lp, _, _, _ = forward_row_v2(model, item0, mode="loop_t2", cd_omega=args.cd_omega, lam_kl=args.lam_kl, use_ckpt=False)
        model.entry_gs.copy_(-eps_fd * u_gs)
        model.entry_gm.copy_(-eps_fd * u_gm)
        lm, _, _, _ = forward_row_v2(model, item0, mode="loop_t2", cd_omega=args.cd_omega, lam_kl=args.lam_kl, use_ckpt=False)
        model.entry_gs.zero_()
        model.entry_gm.zero_()
        num_dir = float((lp.item() - lm.item()) / (2.0 * eps_fd))
    print(f"[gate-0b-v2] 24-Layer E2E GradCheck (len={item0['seq_len']}): analytical={ana_dir:.5f} vs finite_diff={num_dir:.5f}", flush=True)
    assert ana_dir * num_dir > 0 and 0.25 < (num_dir / ana_dir) < 2.2, f"GradCheck mismatch: ana={ana_dir}, num={num_dir}"

    opt_gates = J.CpuOffloadAdamW([model.entry_gs, model.entry_gm], lr=args.gate_lr, weight_decay=0.0)
    opt_entry_ab = J.CpuOffloadAdamW([model.entry_a, model.entry_b], lr=args.entry_ab_lr, weight_decay=0.01)
    lora_params = [p for _, lin in (model.core_loras + model.coda_loras) for p in (lin.lora_A, lin.lora_B)]
    opt_lora = J.CpuOffloadAdamW(lora_params, lr=args.lora_lr, weight_decay=0.02)

    rng = random.Random(20261225)
    total_steps = args.steps
    ga = args.grad_accum
    freeze_lora_steps = args.freeze_lora_steps

    full_val0 = evaluate_val_v2(model, val_files, cd_omega=args.cd_omega)
    print(f"[val-v2 step 000] {json.dumps(full_val0)}", flush=True)
    history: list[dict[str, Any]] = [{"step": 0, **full_val0}]
    best_val_score = full_val0["loop_t2_think_nll"] + 0.5 * full_val0["loop_t2_final_nll"]
    exp_entry_only = None

    deck: list[Path] = []
    t_train0 = time.time()

    for step in range(1, total_steps + 1):
        ts = time.time()
        lora_active = step > freeze_lora_steps
        model.set_lora_enabled(lora_active)
        for p in lora_params:
            p.requires_grad_(lora_active)

        warmup = max(4, int(0.08 * total_steps))
        if step <= warmup:
            sched = step / float(warmup)
        else:
            prog = (step - warmup) / max(1.0, float(total_steps - warmup))
            sched = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        step_th_nll = 0.0
        step_fn_nll = 0.0
        step_kl = 0.0
        step_stock_th = 0.0
        step_toks = 0

        for _ in range(ga):
            if not deck:
                deck = list(train_files)
                rng.shuffle(deck)
            fp = deck.pop()
            item = torch.load(fp, map_location="cpu", weights_only=False)
            omega_i = args.cd_omega if (rng.random() < 0.80) else 0.0
            jitter_i = args.quant_jitter if (step > 8 and rng.random() < 0.50) else 0.0

            loss_ce_kl, th_nll, fn_nll, kl_v = forward_row_v2(
                model,
                item,
                mode="loop_t2",
                cd_omega=omega_i,
                lam_kl=args.lam_kl,
                think_weight=1.5,
                eom_weight=args.eom_weight,
                quant_jitter=jitter_i,
                use_ckpt=True,
            )
            (loss_ce_kl / float(ga)).backward()

            step_th_nll += th_nll / ga
            step_fn_nll += fn_nll / ga
            step_kl += kl_v / ga
            step_stock_th += float(item["stock_think_nll"]) / ga
            step_toks += int(item["seq_len"])

        gn_g = opt_gates.step(lr=args.gate_lr * sched, max_grad_norm=1.0)
        gn_e = opt_entry_ab.step(lr=args.entry_ab_lr * sched, max_grad_norm=1.0)
        if lora_active:
            lora_warmup = min(1.0, (step - freeze_lora_steps) / 10.0)
            gn_l = opt_lora.step(lr=args.lora_lr * sched * lora_warmup, max_grad_norm=1.0)
        else:
            opt_lora.zero_grad()
            gn_l = 0.0

        dt = time.time() - ts
        if step == 1 or step % 10 == 0 or step == freeze_lora_steps:
            gs_rms = float(model.entry_gs.detach().pow(2).mean().sqrt().item())
            gm_rms = float(model.entry_gm.detach().pow(2).mean().sqrt().item())
            print(
                f"[step-v2 {step:03d}/{total_steps}] think_nll={step_th_nll:.4f} (stock={step_stock_th:.4f}, d={step_th_nll-step_stock_th:+.4f}) "
                f"| final_nll={step_fn_nll:.4f} | kl={step_kl:.4f} | gs_rms={gs_rms:.4f} gm_rms={gm_rms:.4f} "
                f"| gn=({gn_g:.2f},{gn_e:.2f},{gn_l:.2f}) | {dt:.2f}s ({step_toks/dt:.0f} tok/s) | peak_vram={J.peak_vram_gib():.2f} GiB",
                flush=True,
            )

        if step == freeze_lora_steps:
            # Export pure 0-LoRA WorkspaceEntry-only checkpoint before LoRAs unfreeze!
            exp_entry_only = model.export_sidecar(
                CKPT_V2_DIR / "entry_only_v2.safetensors",
                WORK_DIR / "glimmer15_loop_sidecar_v2_entry_only.gguf",
                {"cd_omega": args.cd_omega, "step": step},
            )
            print(f"  -> Exported 0-LoRA WorkspaceEntry-only V2 sidecar at step {step}: {json.dumps(exp_entry_only)}", flush=True)

        if step in (freeze_lora_steps, total_steps) or (args.val_every > 0 and step % args.val_every == 0):
            model.set_lora_enabled(True)
            v = evaluate_val_v2(model, val_files, cd_omega=args.cd_omega)
            rec = {"step": step, "lora_was_frozen": (step <= freeze_lora_steps), **v}
            history.append(rec)
            print(f"[val-v2 step {step:03d}] {json.dumps(rec)}", flush=True)
            score = v["loop_t2_think_nll"] + 0.5 * v["loop_t2_final_nll"]
            if score <= best_val_score:
                best_val_score = score
                exp_best = model.export_sidecar(
                    CKPT_V2_DIR / "best_loop_v2.safetensors",
                    WORK_DIR / "glimmer15_loop_sidecar_v2_best.gguf",
                    {"cd_omega": args.cd_omega, "step": step},
                )
                print(f"  -> New best V2 sidecar saved at step {step}: {json.dumps(exp_best)}", flush=True)

    model.set_lora_enabled(True)
    exp_final = model.export_sidecar(
        CKPT_V2_DIR / "final_loop_v2.safetensors",
        WORK_DIR / "glimmer15_loop_sidecar_v2.gguf",
        {"cd_omega": args.cd_omega, "step": total_steps},
    )
    best_gguf = WORK_DIR / "glimmer15_loop_sidecar_v2_best.gguf"
    if best_gguf.is_file() and best_val_score < (history[-1]["loop_t2_think_nll"] + 0.5 * history[-1]["loop_t2_final_nll"] - 1e-4):
        shutil.copy2(best_gguf, WORK_DIR / "glimmer15_loop_sidecar_v2.gguf")
        chosen = "best_val"
    else:
        chosen = "final_step"

    report = {
        "ok": True,
        "version": "v2_onpolicy_swa_crossing",
        "gpu": torch.cuda.get_device_name(0),
        "train_rows": len(train_files),
        "val_rows": len(val_files),
        "steps": total_steps,
        "grad_accum": ga,
        "freeze_lora_steps": freeze_lora_steps,
        "entry_rank": args.entry_rank,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "cd_omega": args.cd_omega,
        "lam_kl": args.lam_kl,
        "eom_weight": args.eom_weight,
        "quant_jitter": args.quant_jitter,
        "peak_vram_gib": J.peak_vram_gib(),
        "train_elapsed_s": round(time.time() - t_train0, 1),
        "chosen_checkpoint": chosen,
        "entry_only_export": exp_entry_only,
        "final_export": exp_final,
        "val_history": history,
    }
    (WORK_DIR / "train_loop_v2_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== V2 ON-POLICY TRAINING COMPLETE ===\n" + json.dumps(report, indent=2), flush=True)
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "cache", "train"], default="all")
    ap.add_argument("--gguf", default=str(T1.DEFAULT_GGUF))
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--freeze-lora-steps", type=int, default=25)
    ap.add_argument("--entry-rank", type=int, default=128)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=24.0)
    ap.add_argument("--b-init-scale", type=float, default=4.0)
    ap.add_argument("--gate-lr", type=float, default=1.5e-3)
    ap.add_argument("--entry-ab-lr", type=float, default=5.0e-4)
    ap.add_argument("--lora-lr", type=float, default=1.8e-5)
    ap.add_argument("--cd-omega", type=float, default=0.14)
    ap.add_argument("--lam-kl", type=float, default=0.50)
    ap.add_argument("--eom-weight", type=float, default=3.5)
    ap.add_argument("--quant-jitter", type=float, default=0.008)
    ap.add_argument("--val-every", type=int, default=25)
    args = ap.parse_args()

    device = torch.device("cuda")
    if args.stage in ("all", "cache"):
        run_cache_v2_stage(Path(args.gguf), device)
    if args.stage in ("all", "train"):
        run_train_v2_stage(args, device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
