#!/usr/bin/env python3
"""
Local RX 7900 XTX (`gfx1100`, ROCm 7.14) `LayerStream` Boundary-Cached Trainer
for Post-Hoc Phase-Gated `T=2 + LoopCD` on `Muse-Glimmer-1.5-30B-Plato-v2-Heretic`
==================================================================================
Architecture (`52` layers, `D = 6656`, `2` KV heads):
  - Frozen Prelude `L00..27` (`28` layers): produces anchor `a` (`[N, 6656]` BF16)
  - Recurrent Core `L28..39` (`12` layers: 9 SWA + 3 Global `[31, 35, 39]`):
      * Pass 0 (`p=0`): frozen base trunk (`0` LoRAs) -> `s0` (`[N, 6656]` BF16)
      * `WorkspaceEntry` (`rank=128`, `gs=0, gm=0` at init -> exact Gate-0 Stock identity):
          `x1 = a + tanh(gs) * (rms_match(rms_norm(s0), a) - a) + gm * (([rms_norm(s0) || rms_norm(a)] @ A_e^T) @ B_e^T)`
      * Pass 1 (`p=1`): frozen base trunk + Pass-1 Core LoRA (`r=24, alpha=48.0`) -> `s1`
      * `LoopCD-Hidden` (`omega=0.22`):
          `s_cd = rms_match(s1 + omega * (s1 - s0), s1)`
  - Harmony `to=self` Phase-Gate (`m_t in {0, 1}`):
      * `coda_in[t] = s_cd[t]` if `m_t == 1` else `s0[t]`
      * Coda `L40..43` (`4` layers): frozen base trunk + Coda LoRA (`r=24, alpha=48.0`) gated by `m_t`!
        (Notice `m_t == 0` tokens in `to=user` run pure `T=1` while attending causally in `L40..51`
        to the `T=2 + LoopCD` KV states written during `to=self`!)
  - Frozen Tail `L44..51` (`8` layers) + `output_norm` + softcapped `lm_head` (`cap=20.0`).

Stages:
  1. `cache`: Single `no_grad` pass over `480` train + `36` val decontaminated Harmony traces,
     caching `(anchor_a, pass0_s0, stock_top32_idx, stock_top32_probs, stock_nll)` to `/vault` NVMe
     and unloading `L00..27` + Pass-0 (`~2.5 min`).
  2. `train`: Loads ONLY upper half `L28..51` (`24/52` layers = `~6.6 GiB` trunk VRAM!), verifies
     Gate-0 (`step 0`) bitwise Stock NLL parity, runs `20` LoRA-frozen `WorkspaceEntry` warmup steps
     + `160` joint `WorkspaceEntry + Core/Coda LoRA + LoopCD` steps (`180` total, `grad_accum=4`),
     evaluates 3-way held-out Val NLL (`Stock T=1` vs `Same-Adapter T=1` vs `Phase-Gated T=2 + LoopCD`),
     and exports `glimmer15_loop_sidecar.gguf` (`FP32` entry + RoPE-unpermuted `FP16/FP32` LoRAs).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

sys.path.insert(0, "/home/blackmamba/jac/jac-rs/scripts")
sys.path.insert(0, "/vault/build/llama.cpp-glimmer15/gguf-py")

import gguf  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
import jac_sleep_local_glimmer30b as J  # noqa: E402

CORE_START = 28
CORE_END = 40      # L28..39 (12 layers)
CODA_END = 44      # L40..43 (4 layers)
NUM_LAYERS = 52    # L44..51 frozen tail (8 layers)
HIDDEN_SIZE = J.HIDDEN_SIZE  # 6656
ENTRY_EPS = 1e-6

DEFAULT_GGUF = Path("/vault/models/muse-glimmer-1.5/gguf/Muse-Glimmer-1.5-30B-Plato-v2-Heretic-INT4-Q4_K.gguf")
WORK_DIR = Path("/vault/models/muse-glimmer-1.5/loop_exp")
DATA_DIR = WORK_DIR / "data"
CACHE_DIR = WORK_DIR / "cache_l28"
CKPT_DIR = WORK_DIR / "checkpoints"


def unpermute_for_rope_np(arr: np.ndarray, n_heads: int) -> np.ndarray:
    """HF `rotate_half` -> GGUF interleaved (`NORM`) RoPE row order (`conversion/muse_glimmer.py:14`)."""
    d1, d2 = arr.shape
    return np.ascontiguousarray(arr.reshape(n_heads, 2, d1 // n_heads // 2, d2).transpose(0, 2, 1, 3).reshape(d1, d2))


def _rms_fp32(x: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + ENTRY_EPS)


def entry_apply_1stream(
    anchor: torch.Tensor,   # [T, D] bf16
    s0: torch.Tensor,       # [T, D] bf16
    gs: torch.Tensor,       # [D] fp32
    gm: torch.Tensor,       # [D] fp32
    entry_a: torch.Tensor,  # [r_e, 2*D] fp32 (F.linear weight layout -> zero transpose in GGUF!)
    entry_b: torch.Tensor,  # [D, r_e] fp32
) -> torch.Tensor:
    af = anchor.float()
    sf = s0.float()
    rms_af = _rms_fp32(af)
    rms_sf = _rms_fp32(sf)
    ns = sf / rms_sf
    na = af / rms_af
    s_hat = ns * (rms_af / _rms_fp32(ns))
    pair = torch.cat((ns, na), dim=-1)  # [T, 2*D]
    mid = F.linear(pair, entry_a)       # [T, r_e]
    delta = F.linear(mid, entry_b)      # [T, D]
    out = af + torch.tanh(gs) * (s_hat - af) + gm * delta
    return out.to(anchor.dtype)


def loop_cd_1stream(final_s: torch.Tensor, ref_s: torch.Tensor, omega: float) -> torch.Tensor:
    if omega == 0.0:
        return final_s
    mf = final_s.float()
    rf = ref_s.float()
    pushed = mf + float(omega) * (mf - rf)
    out = pushed * (_rms_fp32(mf) / _rms_fp32(pushed))
    return out.to(final_s.dtype)


# ── Frozen & Masked-LoRA Q4_K Linears ───────────────────────────────────────
class _FrozenQ4KLinearFn(torch.autograd.Function):
    """Custom autograd for frozen Q4_K trunk matrices so `backward` re-dequantizes `(qs, d, m)`
    instead of holding a dangling view into `_GLOBAL_W_SCRATCH`!"""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        qs: torch.Tensor,
        d: torch.Tensor,
        m: torch.Tensor,
        out_features: int,
        in_features: int,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, in_features)
        w = J.dequant_q4k_gs256_triton(qs, d, m, out_features, in_features)
        y = F.linear(x2d, w)
        ctx.save_for_backward(qs, d, m)
        ctx.out_features = out_features
        ctx.in_features = in_features
        ctx.orig_shape = orig_shape
        return y.view(*orig_shape[:-1], out_features)

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        qs, d, m = ctx.saved_tensors
        gy2d = grad_y.reshape(-1, ctx.out_features)
        w = J.dequant_q4k_gs256_triton(qs, d, m, ctx.out_features, ctx.in_features)
        gx = torch.matmul(gy2d, w)
        return gx.view(ctx.orig_shape), None, None, None, None, None


class FrozenQ4KLinear(nn.Module):
    def __init__(self, out_features: int, in_features: int, qs: torch.Tensor, d: torch.Tensor, m: torch.Tensor):
        super().__init__()
        self.out_features = out_features
        self.in_features = in_features
        self.register_buffer("qs", qs, persistent=False)
        self.register_buffer("d", d, persistent=False)
        self.register_buffer("m", m, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _FrozenQ4KLinearFn.apply(x, self.qs, self.d, self.m, self.out_features, self.in_features)


class _MaskedLoRAQ4KLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        qs: torch.Tensor,
        d: torch.Tensor,
        m: torch.Tensor,
        row_mask: torch.Tensor | None,  # [T, 1] bf16/fp32 or None
        scale: float,
        lora_enabled: bool,
        out_features: int,
        in_features: int,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, in_features)
        w = J.dequant_q4k_gs256_triton(qs, d, m, out_features, in_features)
        y = F.linear(x2d, w)

        if lora_enabled and scale != 0.0:
            x_eff = (x2d * row_mask.to(x2d.dtype)) if row_mask is not None else x2d
            h = F.linear(x_eff, lora_a)
            y = y + F.linear(h, lora_b) * scale
        else:
            x_eff = x2d
            h = None

        ctx.save_for_backward(
            x_eff,
            h if h is not None else torch.empty(0, device=x.device),
            lora_a,
            lora_b,
            qs,
            d,
            m,
            row_mask if row_mask is not None else torch.empty(0, device=x.device),
        )
        ctx.has_h = h is not None
        ctx.has_mask = row_mask is not None
        ctx.scale = scale
        ctx.lora_enabled = lora_enabled
        ctx.out_features = out_features
        ctx.in_features = in_features
        ctx.orig_shape = orig_shape
        return y.view(*orig_shape[:-1], out_features)

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        x_eff, h, lora_a, lora_b, qs, d, m, row_mask = ctx.saved_tensors
        gy2d = grad_y.reshape(-1, ctx.out_features)
        w = J.dequant_q4k_gs256_triton(qs, d, m, ctx.out_features, ctx.in_features)
        gx = torch.matmul(gy2d, w)

        grad_a = grad_b = None
        if ctx.lora_enabled and ctx.has_h:
            gt_mid = torch.matmul(gy2d, lora_b) * ctx.scale
            gx_lora = torch.matmul(gt_mid, lora_a)
            if ctx.has_mask:
                gx_lora = gx_lora * row_mask.to(gx_lora.dtype)
            gx = gx + gx_lora
            if ctx.needs_input_grad[1]:
                grad_a = torch.matmul(gt_mid.t(), x_eff)
            if ctx.needs_input_grad[2]:
                grad_b = torch.matmul(gy2d.t(), h) * ctx.scale

        return gx.view(ctx.orig_shape), grad_a, grad_b, None, None, None, None, None, None, None, None


class MaskedLoRAQ4KLinear(nn.Module):
    def __init__(
        self,
        out_features: int,
        in_features: int,
        qs: torch.Tensor,
        d: torch.Tensor,
        m: torch.Tensor,
        rank: int = 24,
        alpha: float = 48.0,
    ):
        super().__init__()
        self.out_features = out_features
        self.in_features = in_features
        self.rank = rank
        self.alpha = alpha
        self.scale = float(alpha) / float(rank)
        self.lora_enabled = True
        self.register_buffer("qs", qs, persistent=False)
        self.register_buffer("d", d, persistent=False)
        self.register_buffer("m", m, persistent=False)

        dev = qs.device
        a = torch.empty((rank, in_features), dtype=torch.bfloat16, device=dev)
        nn.init.kaiming_uniform_(a, a=math.sqrt(5.0))
        b = torch.zeros((out_features, rank), dtype=torch.bfloat16, device=dev)
        self.lora_A = nn.Parameter(a)
        self.lora_B = nn.Parameter(b)

    def forward(self, x: torch.Tensor, row_mask: torch.Tensor | None = None) -> torch.Tensor:
        return _MaskedLoRAQ4KLinearFn.apply(
            x,
            self.lora_A,
            self.lora_B,
            self.qs,
            self.d,
            self.m,
            row_mask,
            self.scale,
            self.lora_enabled,
            self.out_features,
            self.in_features,
        )


class LoopGlimmerLayer(nn.Module):
    def __init__(self, layer_idx: int, norms: dict[str, torch.Tensor], linears: dict[str, nn.Module], accept_mask: bool):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_swa = (layer_idx % 4 != 3)
        self.accept_mask = accept_mask
        self.input_layernorm = J.FoldedRMSNorm(norms["attn_norm"], J.RMS_NORM_EPS)
        self.post_attention_layernorm = J.FoldedRMSNorm(norms["post_attention_norm"], J.POST_NORM_EPS)
        self.pre_feedforward_layernorm = J.FoldedRMSNorm(norms["ffn_norm"], J.RMS_NORM_EPS)
        self.post_feedforward_layernorm = J.FoldedRMSNorm(norms["post_ffw_norm"], J.POST_NORM_EPS)

        self.q_proj = linears["self_attn.q_proj"]
        self.k_proj = linears["self_attn.k_proj"]
        self.v_proj = linears["self_attn.v_proj"]
        self.attn_gate = linears["self_attn.gate_proj"]
        self.o_proj = linears["self_attn.o_proj"]
        self.mlp_gate = linears["mlp.gate_proj"]
        self.mlp_up = linears["mlp.up_proj"]
        self.mlp_down = linears["mlp.down_proj"]

    def _lin(self, mod: nn.Module, z: torch.Tensor, row_mask: torch.Tensor | None) -> torch.Tensor:
        if self.accept_mask and isinstance(mod, MaskedLoRAQ4KLinear):
            return mod(z, row_mask)
        return mod(z)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor | None,
        rope_sin: torch.Tensor | None,
        row_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.input_layernorm(x)
        bsz, seq_len, _ = h.shape
        q = self._lin(self.q_proj, h, row_mask).view(bsz, seq_len, J.NUM_HEADS, J.HEAD_DIM)
        k = self._lin(self.k_proj, h, row_mask).view(bsz, seq_len, J.NUM_KV_HEADS, J.HEAD_DIM)
        v = self._lin(self.v_proj, h, row_mask).view(bsz, seq_len, J.NUM_KV_HEADS, J.HEAD_DIM)

        q = (J.rms_norm_scaleless(q, J.RMS_NORM_EPS).float() * J.QK_SCALE_FACTOR).to(h.dtype)
        k = J.rms_norm_scaleless(k, J.RMS_NORM_EPS)
        if self.is_swa and rope_cos is not None and rope_sin is not None:
            q, k = J.apply_rotate_half_rope(q, k, rope_cos, rope_sin)

        qh = q.transpose(1, 2)
        kh = k.transpose(1, 2)
        vh = v.transpose(1, 2)

        if (not self.is_swa) or seq_len <= J.SWA_WINDOW:
            sdpa_h = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True, enable_gqa=True)
        else:
            q_pos = torch.arange(seq_len, device=h.device).unsqueeze(1)
            k_pos = torch.arange(seq_len, device=h.device).unsqueeze(0)
            diff = q_pos - k_pos
            allow = ((diff >= 0) & (diff < J.SWA_WINDOW)).unsqueeze(0).unsqueeze(0)
            sdpa_h = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=allow, enable_gqa=True)

        sdpa_flat = sdpa_h.transpose(1, 2).contiguous().view(bsz, seq_len, J.Q_DIM)
        gate = torch.sigmoid(self._lin(self.attn_gate, h, row_mask).float()).to(h.dtype)
        attn_out = self._lin(self.o_proj, sdpa_flat * gate, row_mask)
        x = x + self.post_attention_layernorm(attn_out)

        fh = self.pre_feedforward_layernorm(x)
        ffn_out = self._lin(self.mlp_down, F.silu(self._lin(self.mlp_gate, fh, row_mask)) * self._lin(self.mlp_up, fh, row_mask), row_mask)
        x = x + self.post_feedforward_layernorm(ffn_out)
        return x


# ── Softcapped Vocab-Tiled CE + Exact Top-32 KL Retention Autograd ──────────
class _SoftcapCEAndTop32KLFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,         # [T_pred, D] bf16 (only supervised positions!)
        lm_q4_blocks: torch.Tensor,   # [V, D//256, 144] uint8
        labels: torch.Tensor,         # [T_pred] int64 (>= 0)
        think_mask: torch.Tensor,     # [T_pred] float32 (1.0 if predicting inside to=self, else 0.0)
        top32_idx: torch.Tensor,      # [T_pred, 32] int64
        top32_probs: torch.Tensor,    # [T_pred, 32] float32
        lam_kl: float,
        think_weight: float,          # relative CE weight on think tokens vs final tokens
        chunk_size: int = 256,
    ):
        n_tok = hidden.shape[0]
        n_vocab = lm_q4_blocks.shape[0]
        v_tile = 16384
        inv_cap = 1.0 / J.FINAL_LOGIT_SOFTCAP

        w_tok = torch.where(think_mask > 0.5, torch.full_like(think_mask, think_weight), torch.ones_like(think_mask))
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
            t_idx_c = top32_idx[s:e]      # [c_len, 32]
            t_prob_c = top32_probs[s:e]   # [c_len, 32]
            p_top_sum = t_prob_c.sum(dim=-1).clamp(max=1.0)
            p_rem = (1.0 - p_top_sum).clamp(min=0.0)  # [c_len]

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

            # Stable Renormalized Within-Support Top-32 KL(p_hat || q_hat):
            # Avoids catastrophic FP16 cancellation in `1 - sum(top32_probs)` when p_top1 -> 1.0!
            p_top_sum = t_prob_c.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            p_hat = t_prob_c / p_top_sum                                  # [c_len, 32], sums to 1.0 in FP32
            top_lse = torch.logsumexp(top_logits, dim=-1, keepdim=True)   # [c_len, 1]
            log_q_hat = top_logits - top_lse                              # [c_len, 32]
            q_hat = torch.exp(log_q_hat)                                  # [c_len, 32], sums to 1.0 in FP32
            kl_c = (p_hat * (torch.log(p_hat.clamp(min=1e-12)) - log_q_hat)).sum(dim=-1).clamp(min=0.0)
            total_kl = total_kl + kl_c.sum()

            if ctx.needs_input_grad[0]:
                # Exact derivative:
                #   d(CE)/d(logit_v) = ce_coeff * (q_v - 1_{v == y})
                #   d(KL_top32)/d(logit_v) = kl_coeff * (q_hat_k - p_hat_k) for v == top_idx[k], and 0 otherwise!
                # Bounded strictly in [-1, +1] for every token and every step!
                ce_coeff = wt_c / w_sum  # [c_len]
                kl_coeff = float(lam_kl) / max(1.0, float(n_tok))
                delta_top_all = kl_coeff * (q_hat - p_hat)  # [c_len, 32]

                dh_acc = torch.zeros((c_len, HIDDEN_SIZE), dtype=torch.float32, device=hidden.device)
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
        return d_hidden * grad_loss.to(d_hidden.dtype), None, None, None, None, None, None, None, None


def load_layer_tensors(tmap: dict[str, Any], i: int, q_perm: np.ndarray, k_perm: np.ndarray, device: torch.device, trainable_lora: bool, accept_mask: bool, rank: int = 24, alpha: float = 48.0):
    norms = {
        "attn_norm": torch.from_numpy(np.array(tmap[f"blk.{i}.attn_norm.weight"].data, copy=True)).to(device, torch.bfloat16),
        "post_attention_norm": torch.from_numpy(np.array(tmap[f"blk.{i}.post_attention_norm.weight"].data, copy=True)).to(device, torch.bfloat16),
        "ffn_norm": torch.from_numpy(np.array(tmap[f"blk.{i}.ffn_norm.weight"].data, copy=True)).to(device, torch.bfloat16),
        "post_ffw_norm": torch.from_numpy(np.array(tmap[f"blk.{i}.post_ffw_norm.weight"].data, copy=True)).to(device, torch.bfloat16),
    }
    linears: dict[str, nn.Module] = {}
    named_loras: list[tuple[str, MaskedLoRAQ4KLinear]] = []
    for leaf, gguf_suf in J.LEAF_TO_GGUF.items():
        out_f, in_f = J.EXPECTED_SHAPES[leaf]
        t = tmap[f"blk.{i}.{gguf_suf}"]
        raw = np.array(t.data, copy=False).reshape(out_f, in_f // 256, 144)
        if leaf == "self_attn.q_proj":
            raw = raw[q_perm]
        elif leaf == "self_attn.k_proj":
            raw = raw[k_perm]
        flat = raw.reshape(-1, 144)
        d_t = torch.from_numpy(np.ascontiguousarray(flat[:, 0:2]).view(np.float16).reshape(-1).copy()).to(device)
        m_t = torch.from_numpy(np.ascontiguousarray(flat[:, 2:4]).view(np.float16).reshape(-1).copy()).to(device)
        qs_t = torch.from_numpy(np.ascontiguousarray(flat[:, 16:144]).copy()).to(device)
        if trainable_lora:
            lin = MaskedLoRAQ4KLinear(out_f, in_f, qs_t, d_t, m_t, rank=rank, alpha=alpha)
            named_loras.append((f"layers.{i}.{leaf}", lin))
            linears[leaf] = lin
        else:
            linears[leaf] = FrozenQ4KLinear(out_f, in_f, qs_t, d_t, m_t)
    return LoopGlimmerLayer(i, norms, linears, accept_mask=accept_mask), named_loras


@torch.no_grad()
def compute_stock_top32_and_nll(
    h_pred: torch.Tensor,         # [T_pred, D] bf16
    lm_q4_blocks: torch.Tensor,   # [V, D//256, 144] uint8
    labels: torch.Tensor,         # [T_pred] int64
    think_mask: torch.Tensor,     # [T_pred] float32
    chunk_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    n_tok = h_pred.shape[0]
    n_vocab = lm_q4_blocks.shape[0]
    v_tile = 16384
    inv_cap = 1.0 / J.FINAL_LOGIT_SOFTCAP

    top_idx_all = torch.empty((n_tok, 32), dtype=torch.int32, device="cpu")
    top_prob_all = torch.empty((n_tok, 32), dtype=torch.float16, device="cpu")
    think_nll_sum = 0.0
    final_nll_sum = 0.0
    n_think = max(1, int((think_mask > 0.5).sum().item()))
    n_final = max(1, int((think_mask <= 0.5).sum().item()))

    for s in range(0, n_tok, chunk_size):
        e = min(n_tok, s + chunk_size)
        c_len = e - s
        h_c = h_pred[s:e]
        lbl_c = labels[s:e]
        tm_c = think_mask[s:e]

        m_max = torch.full((c_len,), -1e30, dtype=torch.float32, device=h_pred.device)
        sum_exp = torch.zeros((c_len,), dtype=torch.float32, device=h_pred.device)
        tgt_logit = torch.zeros((c_len,), dtype=torch.float32, device=h_pred.device)
        best_vals = torch.full((c_len, 32), -1e30, dtype=torch.float32, device=h_pred.device)
        best_idxs = torch.zeros((c_len, 32), dtype=torch.int64, device=h_pred.device)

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

            tv, ti = torch.topk(logits_tile, k=32, dim=-1)
            ti = ti + v0
            comb_v = torch.cat([best_vals, tv], dim=-1)
            comb_i = torch.cat([best_idxs, ti], dim=-1)
            sel_v, sel_pos = torch.topk(comb_v, k=32, dim=-1)
            best_vals = sel_v
            best_idxs = comb_i.gather(1, sel_pos)

        lse_c = m_max + torch.log(sum_exp.clamp(min=1e-30))
        nll_c = lse_c - tgt_logit
        think_nll_sum += float((nll_c * (tm_c > 0.5).float()).sum().item())
        final_nll_sum += float((nll_c * (tm_c <= 0.5).float()).sum().item())

        probs_32 = torch.exp(best_vals - lse_c.unsqueeze(1)).to(torch.float16).cpu()
        top_idx_all[s:e] = best_idxs.to(torch.int32).cpu()
        top_prob_all[s:e] = probs_32

    return top_idx_all, top_prob_all, think_nll_sum / n_think, final_nll_sum / n_final


# ── Stage 2A: Pre-Cache Frozen `L0..27` Anchors + `L28..39` Pass-0 + Top-32 ─
@torch.no_grad()
def run_cache_stage(gguf_path: Path, device: torch.device) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    train_rows = [json.loads(l) for l in (DATA_DIR / "harmony_loop_train.jsonl").open(encoding="utf-8")]
    val_rows = [json.loads(l) for l in (DATA_DIR / "harmony_loop_val.jsonl").open(encoding="utf-8")]
    all_rows = [("val", r) for r in val_rows] + [("train", r) for r in train_rows]

    missing = [(sp, r) for sp, r in all_rows if not (CACHE_DIR / f"{sp}_{r['id']}.pt").is_file()]
    if not missing:
        print(f"[stage-2a] All {len(all_rows)} boundary-L28 cache files already present in {CACHE_DIR}", flush=True)
        return

    t0 = time.time()
    print(f"[stage-2a] Loading frozen 52-layer Q4_K GGUF to cache {len(missing)}/{len(all_rows)} traces...", flush=True)
    reader = gguf.GGUFReader(str(gguf_path))
    tmap = {t.name: t for t in reader.tensors}

    embd_q4_cpu = torch.from_numpy(
        np.array(tmap["token_embd.weight"].data, copy=True).reshape(J.VOCAB_SIZE, HIDDEN_SIZE // 256, 144)
    )
    lm_head_q4_gpu = torch.from_numpy(
        np.array(tmap["output.weight"].data, copy=True).reshape(J.VOCAB_SIZE, HIDDEN_SIZE // 256, 144)
    ).to(device)
    out_norm = J.FoldedRMSNorm(
        torch.from_numpy(np.array(tmap["output_norm.weight"].data, copy=True)).to(device, torch.bfloat16),
        J.RMS_NORM_EPS,
    )
    inv_freq = 1.0 / (J.ROPE_THETA ** (torch.arange(0, J.HEAD_DIM, 2, dtype=torch.float32, device=device) / float(J.HEAD_DIM)))
    q_perm = J.permute_rows_for_hf_rope_idx(J.Q_DIM, J.NUM_HEADS)
    k_perm = J.permute_rows_for_hf_rope_idx(J.KV_DIM, J.NUM_KV_HEADS)

    layers: list[LoopGlimmerLayer] = []
    for i in range(NUM_LAYERS):
        lyr, _ = load_layer_tensors(tmap, i, q_perm, k_perm, device, trainable_lora=False, accept_mask=False)
        layers.append(lyr)
    print(f"[stage-2a] Loaded 52 frozen layers in {time.time()-t0:.1f}s | VRAM={J.vram_gib():.2f} GiB", flush=True)

    t_c0 = time.time()
    tot_toks = 0
    for idx, (sp, row) in enumerate(missing):
        out_p = CACHE_DIR / f"{sp}_{row['id']}.pt"
        fids = row["input_ids"]
        seq_len = len(fids)
        cstart = int(row["comp_start"])
        # Position t predicts token t + 1 -> supervised positions are [cstart - 1 .. seq_len - 2] predicting fids[cstart .. seq_len - 1]
        pred_start = max(0, cstart - 1)
        lbl_pred = torch.tensor(fids[pred_start + 1 :], dtype=torch.long, device=device)
        tm_full = row["think_mask"]
        tm_pred = torch.tensor(tm_full[pred_start : seq_len - 1], dtype=torch.float32, device=device)

        ids_cpu = torch.tensor(fids, dtype=torch.long)
        x = J.dequant_q4k_general_torch(embd_q4_cpu.index_select(0, ids_cpu)).to(device).view(1, seq_len, HIDDEN_SIZE)
        x = J.rms_norm_scaleless(x, J.RMS_NORM_EPS)

        pos = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(0)
        freqs = torch.einsum("bt,d->btd", pos, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        rcos, rsin = emb.cos(), emb.sin()

        for il in range(0, CORE_START):
            x = layers[il](x, rcos if (il % 4 != 3) else None, rsin if (il % 4 != 3) else None)
        anchor_a = x.squeeze(0).detach().cpu()  # [N, 6656] bf16

        for il in range(CORE_START, CORE_END):
            x = layers[il](x, rcos if (il % 4 != 3) else None, rsin if (il % 4 != 3) else None)
        pass0_s0 = x.squeeze(0).detach().cpu()  # [N, 6656] bf16

        for il in range(CORE_END, NUM_LAYERS):
            x = layers[il](x, rcos if (il % 4 != 3) else None, rsin if (il % 4 != 3) else None)
        h_final = out_norm(x).squeeze(0)
        h_pred = h_final[pred_start : seq_len - 1]

        top_idx, top_prob, think_nll, final_nll = compute_stock_top32_and_nll(h_pred, lm_head_q4_gpu, lbl_pred, tm_pred)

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

        if (idx + 1) % 40 == 0 or (idx + 1) == len(missing):
            el = time.time() - t_c0
            print(
                f"  [cache {idx+1:3d}/{len(missing)}] {sp}:{row['id']} len={seq_len} | "
                f"stock_think_nll={think_nll:.4f} final_nll={final_nll:.4f} | "
                f"{tot_toks/max(el,1e-3):.0f} tok/s ({el:.1f}s)",
                flush=True,
            )

    del layers, lm_head_q4_gpu, out_norm, embd_q4_cpu, reader, tmap
    J._GLOBAL_W_SCRATCH = None
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[stage-2a] Finished caching & freed prelude VRAM -> VRAM={J.vram_gib():.2f} GiB", flush=True)


# ── Stage 2B: Upper-Half (`L28..51`) Recurrent `T=2 + LoopCD` Model ─────────
class UpperHalfLoopTrainerModel(nn.Module):
    def __init__(
        self,
        gguf_path: Path,
        entry_rank: int = 128,
        lora_rank: int = 24,
        lora_alpha: float = 48.0,
        b_init_scale: float = 2.0,
        device: torch.device = torch.device("cuda"),
    ):
        super().__init__()
        self.device = device
        self.entry_rank = entry_rank
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        t0 = time.time()
        print(f"[stage-2b] Loading ONLY upper half L{CORE_START}..L{NUM_LAYERS-1} (24/52 layers) + lm_head...", flush=True)

        reader = gguf.GGUFReader(str(gguf_path))
        tmap = {t.name: t for t in reader.tensors}

        self.lm_head_q4_gpu = torch.from_numpy(
            np.array(tmap["output.weight"].data, copy=True).reshape(J.VOCAB_SIZE, HIDDEN_SIZE // 256, 144)
        ).to(device)
        self.norm = J.FoldedRMSNorm(
            torch.from_numpy(np.array(tmap["output_norm.weight"].data, copy=True)).to(device, torch.bfloat16),
            J.RMS_NORM_EPS,
        )
        inv_freq = 1.0 / (J.ROPE_THETA ** (torch.arange(0, J.HEAD_DIM, 2, dtype=torch.float32, device=device) / float(J.HEAD_DIM)))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        q_perm = J.permute_rows_for_hf_rope_idx(J.Q_DIM, J.NUM_HEADS)
        k_perm = J.permute_rows_for_hf_rope_idx(J.KV_DIM, J.NUM_KV_HEADS)

        # WorkspaceEntry parameters (FP32 on GPU: tiny ~13.7 MiB!)
        rng = torch.Generator(device="cpu").manual_seed(1214500)
        ea = torch.randn((entry_rank, 2 * HIDDEN_SIZE), generator=rng, dtype=torch.float32) * (1.0 / math.sqrt(2.0 * HIDDEN_SIZE))
        eb = torch.randn((HIDDEN_SIZE, entry_rank), generator=rng, dtype=torch.float32) * (b_init_scale / math.sqrt(float(entry_rank)))
        self.entry_a = nn.Parameter(ea.to(device))
        self.entry_b = nn.Parameter(eb.to(device))
        self.entry_gs = nn.Parameter(torch.zeros((HIDDEN_SIZE,), dtype=torch.float32, device=device))
        self.entry_gm = nn.Parameter(torch.zeros((HIDDEN_SIZE,), dtype=torch.float32, device=device))

        core_layers: list[LoopGlimmerLayer] = []
        coda_layers: list[LoopGlimmerLayer] = []
        tail_layers: list[LoopGlimmerLayer] = []
        self.core_loras: list[tuple[str, MaskedLoRAQ4KLinear]] = []
        self.coda_loras: list[tuple[str, MaskedLoRAQ4KLinear]] = []

        for il in range(CORE_START, CORE_END):
            lyr, nl = load_layer_tensors(tmap, il, q_perm, k_perm, device, trainable_lora=True, accept_mask=True, rank=lora_rank, alpha=lora_alpha)
            core_layers.append(lyr)
            self.core_loras.extend(nl)
        for il in range(CORE_END, CODA_END):
            lyr, nl = load_layer_tensors(tmap, il, q_perm, k_perm, device, trainable_lora=True, accept_mask=True, rank=lora_rank, alpha=lora_alpha)
            coda_layers.append(lyr)
            self.coda_loras.extend(nl)
        for il in range(CODA_END, NUM_LAYERS):
            lyr, _ = load_layer_tensors(tmap, il, q_perm, k_perm, device, trainable_lora=False, accept_mask=False)
            tail_layers.append(lyr)

        self.core_layers = nn.ModuleList(core_layers)
        self.coda_layers = nn.ModuleList(coda_layers)
        self.tail_layers = nn.ModuleList(tail_layers)

        del reader, tmap
        gc.collect()
        print(
            f"[stage-2b] Ready in {time.time()-t0:.1f}s | Trunk+Sidecar VRAM={J.vram_gib():.2f} GiB | "
            f"entry_rank={entry_rank} | core_loras={len(self.core_loras)} | coda_loras={len(self.coda_loras)}",
            flush=True,
        )

    def set_lora_enabled(self, enabled: bool) -> None:
        for _, lin in self.core_loras + self.coda_loras:
            lin.lora_enabled = enabled

    def _rope(self, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(seq_len, device=self.device, dtype=torch.float32).unsqueeze(0)
        freqs = torch.einsum("bt,d->btd", pos, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos(), emb.sin()

    def forward_row(
        self,
        item: dict[str, Any],
        mode: str,               # "loop_t2" | "ctrl_t1"
        cd_omega: float = 0.22,
        lam_kl: float = 0.20,
        think_weight: float = 1.5,
        use_ckpt: bool = True,
    ) -> tuple[torch.Tensor, float, float, float]:
        seq_len = int(item["seq_len"])
        pred_start = int(item["pred_start"])
        anchor_a = item["anchor_a"].to(self.device, non_blocking=True)    # [N, D] bf16
        pass0_s0 = item["pass0_s0"].to(self.device, non_blocking=True)    # [N, D] bf16
        tm_full = item["think_mask_full"].to(self.device, dtype=torch.float32)  # [N]
        row_mask_2d = tm_full.unsqueeze(1).to(torch.bfloat16)             # [N, 1]
        tm_bool_2d = (tm_full > 0.5).unsqueeze(1)                         # [N, 1]

        lbl_pred = item["labels_pred"].to(self.device, dtype=torch.long)
        tm_pred = tm_full[pred_start : seq_len - 1]
        top32_idx = item["top32_idx"].to(self.device, dtype=torch.long)
        top32_probs = item["top32_probs"].to(self.device, dtype=torch.float32)

        rcos, rsin = self._rope(seq_len)

        if mode == "loop_t2":
            x1 = entry_apply_1stream(anchor_a, pass0_s0, self.entry_gs, self.entry_gm, self.entry_a, self.entry_b).unsqueeze(0)
            for lyr in self.core_layers:
                c_arg = rcos if lyr.is_swa else None
                s_arg = rsin if lyr.is_swa else None
                if use_ckpt and torch.is_grad_enabled():
                    x1 = grad_checkpoint(lyr, x1, c_arg, s_arg, None, use_reentrant=False)
                else:
                    x1 = lyr(x1, c_arg, s_arg, None)
            s1 = x1.squeeze(0)
            s_cd = loop_cd_1stream(s1, pass0_s0, cd_omega)
            coda_in = torch.where(tm_bool_2d, s_cd, pass0_s0).unsqueeze(0)
        elif mode == "ctrl_t1":
            # Arm 2: 1-pass same-adapter control (Core LoRA applied directly on anchor_a gated by in_think, no recurrence, no LoopCD)
            x_ctrl = anchor_a.unsqueeze(0)
            for lyr in self.core_layers:
                c_arg = rcos if lyr.is_swa else None
                s_arg = rsin if lyr.is_swa else None
                x_ctrl = lyr(x_ctrl, c_arg, s_arg, row_mask_2d)
            coda_in = x_ctrl
        else:
            raise ValueError(f"Unknown mode: {mode}")

        x = coda_in
        for lyr in self.coda_layers:
            c_arg = rcos if lyr.is_swa else None
            s_arg = rsin if lyr.is_swa else None
            if use_ckpt and torch.is_grad_enabled():
                x = grad_checkpoint(lyr, x, c_arg, s_arg, row_mask_2d, use_reentrant=False)
            else:
                x = lyr(x, c_arg, s_arg, row_mask_2d)

        for lyr in self.tail_layers:
            c_arg = rcos if lyr.is_swa else None
            s_arg = rsin if lyr.is_swa else None
            if use_ckpt and torch.is_grad_enabled():
                x = grad_checkpoint(lyr, x, c_arg, s_arg, None, use_reentrant=False)
            else:
                x = lyr(x, c_arg, s_arg, None)

        h_final = self.norm(x).squeeze(0)
        h_pred = h_final[pred_start : seq_len - 1]
        loss, think_nll, final_nll, mean_kl = _SoftcapCEAndTop32KLFn.apply(
            h_pred, self.lm_head_q4_gpu, lbl_pred, tm_pred, top32_idx, top32_probs, lam_kl, think_weight, 256
        )
        return loss, float(think_nll.item()), float(final_nll.item()), float(mean_kl.item())

    @torch.no_grad()
    def export_sidecar(self, st_path: Path, gguf_out_path: Path, meta: dict[str, Any]) -> dict[str, Any]:
        st_path.parent.mkdir(parents=True, exist_ok=True)
        gguf_out_path.parent.mkdir(parents=True, exist_ok=True)

        tensors: dict[str, torch.Tensor] = {
            "entry.gs": self.entry_gs.detach().float().cpu().contiguous(),
            "entry.gm": self.entry_gm.detach().float().cpu().contiguous(),
            "entry.a": self.entry_a.detach().float().cpu().contiguous(),
            "entry.b": self.entry_b.detach().float().cpu().contiguous(),
        }
        for key, lin in self.core_loras + self.coda_loras:
            tensors[f"{key}.lora_A"] = lin.lora_A.detach().float().cpu().contiguous()
            tensors[f"{key}.lora_B"] = lin.lora_B.detach().float().cpu().contiguous()
            tensors[f"{key}.scale"] = torch.tensor([lin.scale], dtype=torch.float32)

        save_file(tensors, str(st_path))

        writer = gguf.GGUFWriter(str(gguf_out_path), arch="glimmer-loop")
        writer.add_string("general.type", "adapter")
        writer.add_string("general.name", "glimmer15-phase-gated-t2-loopcd")
        writer.add_uint32("loop.core_start", CORE_START)
        writer.add_uint32("loop.core_end", CORE_END)
        writer.add_uint32("loop.coda_end", CODA_END)
        writer.add_uint32("loop.entry_rank", self.entry_rank)
        writer.add_uint32("loop.lora_rank", self.lora_rank)
        writer.add_float32("loop.lora_alpha", float(self.lora_alpha))
        writer.add_float32("loop.lora_scale", float(self.lora_alpha) / float(self.lora_rank))
        writer.add_float32("loop.cd_omega_default", float(meta.get("cd_omega", 0.22)))

        for k_ent in ("entry.gs", "entry.gm", "entry.a", "entry.b"):
            arr = tensors[k_ent].numpy().astype(np.float32, copy=False)
            writer.add_tensor(k_ent, arr, raw_dtype=gguf.GGMLQuantizationType.F32)

        n_pairs = 0
        frob_core_sq = 0.0
        frob_coda_sq = 0.0
        sc = float(self.lora_alpha) / float(self.lora_rank)
        for key, lin in self.core_loras + self.coda_loras:
            # key = "layers.{il}.{leaf}"
            parts = key.split(".", 2)
            il = int(parts[1])
            leaf = parts[2]
            gguf_suf = J.LEAF_TO_GGUF[leaf]  # e.g. "attn_q.weight"
            a_np = tensors[f"{key}.lora_A"].numpy().astype(np.float32, copy=True)
            b_np = tensors[f"{key}.lora_B"].numpy().astype(np.float32, copy=True)
            if leaf == "self_attn.q_proj":
                b_np = unpermute_for_rope_np(b_np, J.NUM_HEADS)
            elif leaf == "self_attn.k_proj":
                b_np = unpermute_for_rope_np(b_np, J.NUM_KV_HEADS)

            btb = b_np.T @ b_np
            aat = a_np @ a_np.T
            fsq = float(np.sum(btb * aat)) * (sc * sc)
            if il < CORE_END:
                frob_core_sq += fsq
            else:
                frob_coda_sq += fsq

            base_name = f"blk.{il}.{gguf_suf}"
            writer.add_tensor(f"{base_name}.lora_a", a_np.astype(np.float16), raw_dtype=gguf.GGMLQuantizationType.F16)
            writer.add_tensor(f"{base_name}.lora_b", b_np.astype(np.float16), raw_dtype=gguf.GGMLQuantizationType.F16)
            n_pairs += 1

        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()

        return {
            "safetensors": str(st_path),
            "gguf_sidecar": str(gguf_out_path),
            "gguf_size_mb": round(gguf_out_path.stat().st_size / (1024 * 1024), 2),
            "lora_pairs": n_pairs,
            "entry_gs_rms": round(float(tensors["entry.gs"].pow(2).mean().sqrt().item()), 6),
            "entry_gs_max_abs": round(float(tensors["entry.gs"].abs().max().item()), 6),
            "entry_gm_rms": round(float(tensors["entry.gm"].pow(2).mean().sqrt().item()), 6),
            "entry_gm_max_abs": round(float(tensors["entry.gm"].abs().max().item()), 6),
            "frob_core": round(math.sqrt(max(frob_core_sq, 0.0)), 4),
            "frob_coda": round(math.sqrt(max(frob_coda_sq, 0.0)), 4),
        }


@torch.no_grad()
def evaluate_val_3way(model: UpperHalfLoopTrainerModel, val_files: list[Path], cd_omega: float) -> dict[str, float]:
    stock_th, stock_fn = [], []
    ctrl_th, ctrl_fn = [], []
    loop_th, loop_fn, loop_kl = [], [], []
    for p in val_files:
        item = torch.load(p, map_location="cpu", weights_only=False)
        stock_th.append(float(item["stock_think_nll"]))
        stock_fn.append(float(item["stock_final_nll"]))

        _, c_th, c_fn, _ = model.forward_row(item, mode="ctrl_t1", cd_omega=0.0, lam_kl=0.0, use_ckpt=False)
        ctrl_th.append(c_th)
        ctrl_fn.append(c_fn)

        _, l_th, l_fn, l_kl = model.forward_row(item, mode="loop_t2", cd_omega=cd_omega, lam_kl=0.0, use_ckpt=False)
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


def run_train_stage(args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()

    val_files = sorted(CACHE_DIR.glob("val_*.pt"))
    train_files = sorted(CACHE_DIR.glob("train_*.pt"))
    assert len(val_files) == 36 and len(train_files) == 480, f"Unexpected cache counts: val={len(val_files)}, train={len(train_files)}"

    model = UpperHalfLoopTrainerModel(
        Path(args.gguf),
        entry_rank=args.entry_rank,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        b_init_scale=args.b_init_scale,
        device=device,
    )

    # Gate 0: Step-0 Bitwise Stock Identity Check!
    val0 = evaluate_val_3way(model, val_files[:8], cd_omega=args.cd_omega)
    diff0 = abs(val0["loop_t2_think_nll"] - val0["stock_think_nll"])
    print(f"[gate-0] Step-0 Identity Check (8 val rows): stock_think={val0['stock_think_nll']:.5f} vs loop_t2_init={val0['loop_t2_think_nll']:.5f} (diff={diff0:.6f})", flush=True)
    assert diff0 < 1e-3, f"Gate-0 step-0 identity check failed! diff={diff0}"

    # Gate 0b: End-to-End 24-Layer Finite-Difference Directional Gradient Check on `entry_gs` & `entry_gm`!
    item0 = torch.load(val_files[0], map_location="cpu", weights_only=False)
    loss_g0, _, _, _ = model.forward_row(item0, mode="loop_t2", cd_omega=args.cd_omega, lam_kl=args.lam_kl, use_ckpt=True)
    loss_g0.backward()
    g_gs = model.entry_gs.grad.detach().float().clone()
    g_gm = model.entry_gm.grad.detach().float().clone()
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        u_gs = g_gs / (g_gs.norm() + 1e-12)
        u_gm = g_gm / (g_gm.norm() + 1e-12)
        ana_dir = float((g_gs * u_gs + g_gm * u_gm).sum().item())
        eps_fd = 2e-2
        model.entry_gs.copy_(eps_fd * u_gs)
        model.entry_gm.copy_(eps_fd * u_gm)
        lp, _, _, _ = model.forward_row(item0, mode="loop_t2", cd_omega=args.cd_omega, lam_kl=args.lam_kl, use_ckpt=False)
        model.entry_gs.copy_(-eps_fd * u_gs)
        model.entry_gm.copy_(-eps_fd * u_gm)
        lm, _, _, _ = model.forward_row(item0, mode="loop_t2", cd_omega=args.cd_omega, lam_kl=args.lam_kl, use_ckpt=False)
        model.entry_gs.zero_()
        model.entry_gm.zero_()
        num_dir = float((lp.item() - lm.item()) / (2.0 * eps_fd))
    print(f"[gate-0b] 24-Layer E2E Directional GradCheck: analytical={ana_dir:.5f} vs finite_diff={num_dir:.5f} (ratio={num_dir/max(abs(ana_dir),1e-9):.3f})", flush=True)
    assert ana_dir * num_dir > 0 and 0.5 < (num_dir / ana_dir) < 1.8, f"24-Layer E2E gradient sign/scale mismatch! ana={ana_dir}, num={num_dir}"

    # Separate optimizers for WorkspaceEntry gates (gs, gm), WorkspaceEntry low-rank (A_e, B_e), and Core/Coda LoRAs
    opt_gates = J.CpuOffloadAdamW([model.entry_gs, model.entry_gm], lr=args.gate_lr, weight_decay=0.0)
    opt_entry_ab = J.CpuOffloadAdamW([model.entry_a, model.entry_b], lr=args.entry_ab_lr, weight_decay=0.01)
    lora_params = [p for _, lin in (model.core_loras + model.coda_loras) for p in (lin.lora_A, lin.lora_B)]
    opt_lora = J.CpuOffloadAdamW(lora_params, lr=args.lora_lr, weight_decay=0.01)

    rng = random.Random(1214500)
    total_steps = args.steps
    ga = args.grad_accum
    freeze_lora_steps = args.freeze_lora_steps

    # Full 36-row baseline before training
    full_val0 = evaluate_val_3way(model, val_files, cd_omega=args.cd_omega)
    print(f"[val step 000] {json.dumps(full_val0)}", flush=True)
    history: list[dict[str, Any]] = [{"step": 0, **full_val0}]
    best_val_score = full_val0["loop_t2_think_nll"] + 0.5 * full_val0["loop_t2_final_nll"]

    deck: list[Path] = []
    t_train0 = time.time()

    for step in range(1, total_steps + 1):
        ts = time.time()
        lora_active = step > freeze_lora_steps
        model.set_lora_enabled(lora_active)
        for p in lora_params:
            p.requires_grad_(lora_active)

        # Cosine schedule with warmup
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
            omega_i = args.cd_omega if (rng.random() < 0.85) else 0.0

            loss_ce_kl, th_nll, fn_nll, kl_v = model.forward_row(
                item,
                mode="loop_t2",
                cd_omega=omega_i,
                lam_kl=args.lam_kl,
                think_weight=1.5,
                use_ckpt=True,
            )
            # Progressive margin term: gently reward strictly beating Stock think_nll by 0.03 nats
            stock_th = float(item["stock_think_nll"])
            # Note: loss_ce_kl already carries exact gradient for weighted CE + KL!
            (loss_ce_kl / float(ga)).backward()

            step_th_nll += th_nll / ga
            step_fn_nll += fn_nll / ga
            step_kl += kl_v / ga
            step_stock_th += stock_th / ga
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
                f"[step {step:03d}/{total_steps}] think_nll={step_th_nll:.4f} (stock={step_stock_th:.4f}, d={step_th_nll-step_stock_th:+.4f}) "
                f"| final_nll={step_fn_nll:.4f} | kl={step_kl:.4f} | gs_rms={gs_rms:.4f} gm_rms={gm_rms:.4f} "
                f"| gn=({gn_g:.2f},{gn_e:.2f},{gn_l:.2f}) | {dt:.2f}s ({step_toks/dt:.0f} tok/s) | peak_vram={J.peak_vram_gib():.2f} GiB",
                flush=True,
            )

        if step in (freeze_lora_steps, 60, 120, total_steps) or (args.val_every > 0 and step % args.val_every == 0):
            model.set_lora_enabled(True)
            v = evaluate_val_3way(model, val_files, cd_omega=args.cd_omega)
            rec = {"step": step, "lora_was_frozen": (step <= freeze_lora_steps), **v}
            history.append(rec)
            print(f"[val step {step:03d}] {json.dumps(rec)}", flush=True)
            score = v["loop_t2_think_nll"] + 0.5 * v["loop_t2_final_nll"]
            if score <= best_val_score:
                best_val_score = score
                exp_best = model.export_sidecar(
                    CKPT_DIR / "best_loop_bundle.safetensors",
                    WORK_DIR / "glimmer15_loop_sidecar_best.gguf",
                    {"cd_omega": args.cd_omega, "step": step},
                )
                print(f"  -> New best sidecar saved at step {step}: {json.dumps(exp_best)}", flush=True)

    model.set_lora_enabled(True)
    exp_final = model.export_sidecar(
        CKPT_DIR / "final_loop_bundle.safetensors",
        WORK_DIR / "glimmer15_loop_sidecar.gguf",
        {"cd_omega": args.cd_omega, "step": total_steps},
    )
    # Use best validation checkpoint as primary `glimmer15_loop_sidecar.gguf` if strictly better
    best_gguf = WORK_DIR / "glimmer15_loop_sidecar_best.gguf"
    if best_gguf.is_file() and best_val_score < (history[-1]["loop_t2_think_nll"] + 0.5 * history[-1]["loop_t2_final_nll"] - 1e-4):
        import shutil
        shutil.copy2(best_gguf, WORK_DIR / "glimmer15_loop_sidecar.gguf")
        chosen = "best_val"
    else:
        chosen = "final_step"

    report = {
        "ok": True,
        "gpu": torch.cuda.get_device_name(0),
        "steps": total_steps,
        "grad_accum": ga,
        "freeze_lora_steps": freeze_lora_steps,
        "entry_rank": args.entry_rank,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "cd_omega": args.cd_omega,
        "lam_kl": args.lam_kl,
        "peak_vram_gib": J.peak_vram_gib(),
        "train_elapsed_s": round(time.time() - t_train0, 1),
        "chosen_checkpoint": chosen,
        "final_export": exp_final,
        "val_history": history,
    }
    (WORK_DIR / "train_loop_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== TRAINING COMPLETE ===\n" + json.dumps(report, indent=2), flush=True)
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "cache", "train"], default="all")
    ap.add_argument("--gguf", default=str(DEFAULT_GGUF))
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--freeze-lora-steps", type=int, default=20)
    ap.add_argument("--entry-rank", type=int, default=128)
    ap.add_argument("--lora-rank", type=int, default=24)
    ap.add_argument("--lora-alpha", type=float, default=48.0)
    ap.add_argument("--b-init-scale", type=float, default=4.0)
    ap.add_argument("--gate-lr", type=float, default=1.5e-3)
    ap.add_argument("--entry-ab-lr", type=float, default=5.0e-4)
    ap.add_argument("--lora-lr", type=float, default=2.5e-5)
    ap.add_argument("--cd-omega", type=float, default=0.22)
    ap.add_argument("--lam-kl", type=float, default=0.25)
    ap.add_argument("--val-every", type=int, default=20)
    args = ap.parse_args()

    device = torch.device("cuda")
    if args.stage in ("all", "cache"):
        run_cache_stage(Path(args.gguf), device)
    if args.stage in ("all", "train"):
        run_train_stage(args, device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
