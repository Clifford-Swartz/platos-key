#!/usr/bin/env python3
"""
Muse Glimmer 1.5 (30B) `Plato's Key` Core Engine (`glimmer15_plato_common.py`)
==============================================================================
Zero-bloat, bit-exact PyTorch + Harmony + QAD `gs=256` (`Q4_K`) engine matching:
  - `meta-models/Muse-Glimmer-1.5-30B` (Pure BF16 `safetensors`, 52 layers, d=6656)
  - `/vault/build/llama.cpp-glimmer15/src/models/muse-glimmer.cpp`
  - `/vault/build/llama.cpp-glimmer15/conversion/muse_glimmer.py`

Exact architectural invariants verified from C++ & converter source:
  1. Scaleless `embd_norm` (`eps=1e-5`) immediately after `embed_tokens`.
  2. `(1.0 + weight)` shift on all 4 per-layer RMSNorms:
       - `input_layernorm` (`eps=1e-5`), `pre_feedforward_layernorm` (`eps=1e-5`)
       - `post_attention_layernorm` (`eps=1e-8`), `post_feedforward_layernorm` (`eps=1e-8`)
     and `0.0` shift on final `model.language_model.norm` (`eps=1e-5`).
  3. Scaleless per-head QK-RMSNorm (`eps=1e-5`) with `qk_scale_factor = 3.87` on Q and `1.0` on K.
  4. `rotate_half` (NEOX) RoPE (`theta = 500000.0`) + causal SWA (`0 <= pos_q - pos_k < 2048`,
     i.e. `window_size=(2047, 0)`) on SWA layers (`i % 4 != 3`), and NoPE + full causal
     attention on Global layers (`i % 4 == 3`: `[3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51]`).
  5. Pre-SDPA attention gate: `o_proj(sdpa_out * sigmoid(gate_proj(attn_norm_out)))`.
  6. Output head: `z = F.linear(final_norm(h), lm_head) * 0.19611613513818404`,
     followed by `logits = 20.0 * tanh(z / 20.0)` (implemented in 512-token chunks via custom
     `torch.autograd.Function` with exact `sech^2` Jacobian — zero `[T, 202048]` FP32 tensor!).
  7. Lossless `fractional_q4` (`gs=256`, `sc=1, mn=1`, `non_uniform=0`) STE fake-quant &
     `block_q4_K` packer compatible with `/vault/build/llama.cpp-glimmer15/ggml/src/ggml-cuda/w4a8-gfx1100.cu`.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import struct
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

try:
    from flash_attn import flash_attn_func  # type: ignore
    HAS_FLASH_ATTN = True
except Exception:
    flash_attn_func = None
    HAS_FLASH_ATTN = False


# ============================================================================
# 1. Muse Glimmer 1.5 Architecture Constants & Surgical 416-Matrix Map
# ============================================================================
GLIMMER15_HF_ID = "meta-models/Muse-Glimmer-1.5-30B"
GLIMMER15_INT4_HF_ID = "meta-models/Muse-Glimmer-1.5-30B-INT4"
NUM_LAYERS = 52
HIDDEN_SIZE = 6656
INTERMEDIATE_SIZE = 19968
NUM_HEADS = 32
NUM_KV_HEADS = 2
HEAD_DIM = 128
Q_DIM = NUM_HEADS * HEAD_DIM       # 4096
KV_DIM = NUM_KV_HEADS * HEAD_DIM   # 256
VOCAB_SIZE = 202048

RMS_NORM_EPS = 1e-5
POST_NORM_EPS = 1e-8
QK_SCALE_FACTOR = 3.87
ROPE_THETA = 500000.0
SWA_WINDOW = 2048
OUTPUT_MULTIPLIER = 0.19611613513818404  # 1 / sqrt(26)
FINAL_LOGIT_SOFTCAP = 20.0

BOS_TOKEN_ID = 200000
EOT_TOKEN_ID = 200001
EOM_TOKEN_ID = 200008
PAD_TOKEN_ID = 200018

GLOBAL_NOPE_LAYERS: tuple[int, ...] = tuple(i for i in range(NUM_LAYERS) if i % 4 == 3)
SWA_LAYERS: tuple[int, ...] = tuple(i for i in range(NUM_LAYERS) if i % 4 != 3)

# 3-depth Global-NoPE full-context integration hooks for DeepSeek-V4.1-Flash-1214 CKA
CKA_HOOK_LAYERS: tuple[int, ...] = (15, 27, 39)
# Exact DFlash-2 assistant `target_layer_ids` (`Muse-Glimmer-1.5-30B-INT4-assistant/config.json`)
DFLASH_TAP_LAYERS: tuple[int, ...] = (1, 13, 25, 37, 49)

LEAF_TO_GGUF: dict[str, str] = {
    "self_attn.q_proj": "attn_q.weight",
    "self_attn.k_proj": "attn_k.weight",
    "self_attn.v_proj": "attn_v.weight",
    "self_attn.gate_proj": "attn_gate.weight",
    "self_attn.o_proj": "attn_output.weight",
    "mlp.gate_proj": "ffn_gate.weight",
    "mlp.up_proj": "ffn_up.weight",
    "mlp.down_proj": "ffn_down.weight",
}

EXPECTED_SHAPES_OUT_IN: dict[str, tuple[int, int]] = {
    "self_attn.q_proj": (Q_DIM, HIDDEN_SIZE),
    "self_attn.k_proj": (KV_DIM, HIDDEN_SIZE),
    "self_attn.v_proj": (KV_DIM, HIDDEN_SIZE),
    "self_attn.gate_proj": (Q_DIM, HIDDEN_SIZE),
    "self_attn.o_proj": (HIDDEN_SIZE, Q_DIM),
    "mlp.gate_proj": (INTERMEDIATE_SIZE, HIDDEN_SIZE),
    "mlp.up_proj": (INTERMEDIATE_SIZE, HIDDEN_SIZE),
    "mlp.down_proj": (HIDDEN_SIZE, INTERMEDIATE_SIZE),
}


def build_glimmer15_surgical_416_map() -> dict[str, str]:
    """Return ordered HF module prefix -> GGUF tensor name (`blk.{i}.*`) for all 416 trunk linears."""
    out: dict[str, str] = {}
    for i in range(NUM_LAYERS):
        for leaf, gguf_suffix in LEAF_TO_GGUF.items():
            out[f"layers.{i}.{leaf}"] = f"blk.{i}.{gguf_suffix}"
    return out


def hf_weight_key_from_mod_name(mod_name: str) -> str:
    """Convert internal module name (`layers.0.self_attn.q_proj`) to HF safetensors key."""
    return f"model.language_model.{mod_name}.weight"


def unpermute_for_rope(tensor: torch.Tensor, n_heads: int) -> torch.Tensor:
    """HF `rotate_half` -> GGUF interleaved (`NORM`) RoPE row order (`conversion/muse_glimmer.py:14`)."""
    dim1, dim2 = tensor.shape
    return tensor.view(n_heads, 2, dim1 // n_heads // 2, dim2).transpose(1, 2).reshape(dim1, dim2).contiguous()


def permute_for_hf_rope(tensor: torch.Tensor, n_heads: int) -> torch.Tensor:
    """Inverse of `unpermute_for_rope`: GGUF interleaved (`NORM`) -> HF `rotate_half` row order."""
    dim1, dim2 = tensor.shape
    return tensor.view(n_heads, dim1 // n_heads // 2, 2, dim2).transpose(1, 2).reshape(dim1, dim2).contiguous()


# ============================================================================
# 2. Exact `fractional_q4` (`gs=256`, `sc=1, mn=1`) STE & `block_q4_K` Packer
# ============================================================================
def fractional_q4_gs256_fake_quant(w: torch.Tensor) -> torch.Tensor:
    """
    Bit-exact PyTorch implementation of `k_quantize_fp32_to_q4k_gs256` (`sc=1, mn=1`):
      - Groups along `dim=-1` with `group_size = 256`
      - `d = fp16(max((vmax - vmin) / 15.0, 1e-7))`
      - `m = fp16(-vmin)`
      - `q = clamp(round((w + m) / d), 0, 15)`
      - `w_hat = q * d - m`
    """
    orig_dtype = w.dtype
    n_rows, k_cols = w.shape
    assert k_cols % 256 == 0, f"K={k_cols} must be divisible by 256"
    wg = w.float().view(n_rows, k_cols // 256, 256)
    vmin = wg.amin(dim=-1, keepdim=True)
    vmax = wg.amax(dim=-1, keepdim=True)
    d = ((vmax - vmin) * (1.0 / 15.0)).clamp(min=1e-7).to(torch.float16).float()
    m = (-vmin).to(torch.float16).float()
    inv_d = torch.where(d > 0.0, 1.0 / d, torch.zeros_like(d))
    q = torch.round((wg + m) * inv_d).clamp(0.0, 15.0)
    w_deq = (q * d - m).view(n_rows, k_cols)
    return w_deq.to(orig_dtype)


def fractional_q4_gs256_ste(w: torch.Tensor) -> torch.Tensor:
    """Straight-Through Estimator wrapper around exact `gs=256` `block_q4_K` (`sc=1, mn=1`) grid."""
    with torch.no_grad():
        wq = fractional_q4_gs256_fake_quant(w)
    return w + (wq - w).detach()


def snap_weight_gs256_bf16(w: torch.Tensor) -> torch.Tensor:
    """
    Idempotent BF16 snap onto uniform `gs=256` (`sc=1, mn=1`) `block_q4_K` grid:
    guarantees `fractional_q4_gs256_fake_quant(w_snap.float()).to(bfloat16) == w_snap` (`100.0%` bit match)
    so step-0 `LoRALinear(ste_gs256=True, lora_B=0)` has `0.000000` diff vs `lora_disabled(model)`.
    """
    w1 = fractional_q4_gs256_fake_quant(w.float()).to(torch.bfloat16)
    return fractional_q4_gs256_fake_quant(w1.float()).to(torch.bfloat16)


def unpack_meta_fractional_q4(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_offset: torch.Tensor,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """
    Bit-exact unpacker for `meta-models/Muse-Glimmer-1.5-30B-INT4` (`packed_quant_config.json`):
      - `weight_packed`: `uint8` `[N, K/2]` (`low_nibble_even_col`)
      - `weight_scale`: `float16` `[N, K/256]`
      - `weight_offset`: `float16` `[N, K/256]`
    """
    n_rows, half_k = weight_packed.shape
    k_cols = half_k * 2
    assert k_cols % 256 == 0, f"K={k_cols} not divisible by 256"
    q_even = weight_packed & 0x0F
    q_odd = weight_packed >> 4
    q = torch.stack([q_even, q_odd], dim=-1).reshape(n_rows, k_cols)
    w = (
        (q.float().view(n_rows, k_cols // 256, 256) + weight_offset.float().unsqueeze(-1))
        * weight_scale.float().unsqueeze(-1)
    ).reshape(n_rows, k_cols)
    return w.to(dtype)


def pack_fp32_to_q4k_gs256_fast(w: torch.Tensor) -> np.ndarray:
    """
    Device-accelerated (GPU or CPU) `block_q4_K` (`144` bytes per 256 weights) packer with uniform
    `scales[0..3]=1, scales[4..7]=1, scales[8..11]=0x11` (`sc=1, mn=1`, `non_uniform=0`).
    Bit-for-bit identical (`0.0` diff) to `fractional_q4_gs256_fake_quant(w.float())`.
    """
    wf = w.detach().float()
    n_rows, k_cols = wf.shape
    assert k_cols % 256 == 0, f"K={k_cols} not divisible by 256"
    n_blocks = n_rows * (k_cols // 256)
    wg = wf.reshape(n_blocks, 256)

    vmin = wg.amin(dim=-1, keepdim=True)
    vmax = wg.amax(dim=-1, keepdim=True)
    d_h = ((vmax - vmin) * (1.0 / 15.0)).clamp(min=1e-7).to(torch.float16)
    m_h = (-vmin).to(torch.float16)

    d_f = d_h.float()
    m_f = m_h.float()
    inv_d = torch.where(d_f > 0.0, 1.0 / d_f, torch.zeros_like(d_f))
    q = torch.round((wg + m_f) * inv_d).clamp(0.0, 15.0).to(torch.uint8)

    q4 = q.view(n_blocks, 4, 2, 32)
    qs = (q4[:, :, 0, :] | (q4[:, :, 1, :] << 4)).reshape(n_blocks, 128)

    out = torch.zeros((n_blocks, 144), dtype=torch.uint8, device=wf.device)
    out[:, 0:4] = torch.cat([d_h, m_h], dim=-1).view(torch.uint8)
    out[:, 4:12] = 1
    out[:, 12:16] = 0x11
    out[:, 16:144] = qs
    return out.cpu().numpy()


def pack_fp32_to_q4k_gs256_numpy(w: torch.Tensor) -> np.ndarray:
    """
    Pack `[N, K]` tensor into raw `block_q4_K` (`144` bytes per 256 weights) with uniform
    `scales[0..3]=1, scales[4..7]=1, scales[8..11]=0x11` (`sc=1, mn=1`, `non_uniform=0`).
    Returns `uint8` ndarray of shape `[N * (K // 256), 144]`.
    """
    wf = w.detach().float().cpu()
    n_rows, k_cols = wf.shape
    assert k_cols % 256 == 0, f"K={k_cols} not divisible by 256"
    n_blocks = n_rows * (k_cols // 256)
    wg = wf.view(n_blocks, 256)

    vmin = wg.amin(dim=-1, keepdim=True)
    vmax = wg.amax(dim=-1, keepdim=True)
    d_h = ((vmax - vmin) * (1.0 / 15.0)).clamp(min=1e-7).to(torch.float16)
    m_h = (-vmin).to(torch.float16)

    d_f = d_h.float()
    m_f = m_h.float()
    inv_d = torch.where(d_f > 0.0, 1.0 / d_f, torch.zeros_like(d_f))
    q = torch.round((wg + m_f) * inv_d).clamp(0.0, 15.0).to(torch.uint8)  # [B, 256]

    # Layout inside block_q4_K.qs[128]: for j in 0..3, lane in 0..31:
    #   qs[32*j + lane] = q[64*j + lane] | (q[64*j + 32 + lane] << 4)
    q4 = q.view(n_blocks, 4, 2, 32)
    qs = (q4[:, :, 0, :] | (q4[:, :, 1, :] << 4)).reshape(n_blocks, 128).numpy()

    out = np.zeros((n_blocks, 144), dtype=np.uint8)
    dm_bytes = torch.cat([d_h, m_h], dim=-1).numpy().view(np.uint8)  # [B, 4]
    out[:, 0:4] = dm_bytes
    out[:, 4:8] = 1
    out[:, 8:12] = 1
    out[:, 12:16] = 0x11
    out[:, 16:144] = qs
    return out


def dequant_q4k_gs256_bytes_to_torch(raw_bytes: bytes | np.ndarray, n_rows: int, k_cols: int) -> torch.Tensor:
    """Dequantize uniform `gs=256` `block_q4_K` bytes (`144 B/block`) to `[n_rows, k_cols]` FP32 tensor."""
    n_units = k_cols // 256
    n_blocks = n_rows * n_units
    arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(n_blocks, 144)
    dm = arr[:, 0:4].copy().view(np.float16).astype(np.float32)  # [B, 2] -> d, dmin
    sc0 = (arr[:, 4] & 0x3F).astype(np.float32)
    mn0 = (arr[:, 8] & 0x3F).astype(np.float32)
    # Verify uniformity across all 8 sub-blocks
    s_lo = arr[:, 4:8] & 0x3F
    m_lo = arr[:, 8:12] & 0x3F
    s_hi = (arr[:, 12:16] & 0x0F) | ((arr[:, 4:8] >> 6) << 4)
    m_hi = (arr[:, 12:16] >> 4) | ((arr[:, 8:12] >> 6) << 4)
    s_all = np.concatenate([s_lo, s_hi], axis=1)
    m_all = np.concatenate([m_lo, m_hi], axis=1)
    assert np.all(s_all == s_all[:, :1]) and np.all(m_all == m_all[:, :1]), "Non-uniform Q4_K block encountered!"

    d_eff = (dm[:, 0] * sc0)[:, None]  # [B, 1]
    m_eff = (dm[:, 1] * mn0)[:, None]  # [B, 1]
    qs = arr[:, 16:144].reshape(n_blocks, 4, 32)
    q_lo = (qs & 0x0F).astype(np.float32)
    q_hi = ((qs >> 4) & 0x0F).astype(np.float32)
    q_full = np.stack([q_lo, q_hi], axis=2).reshape(n_blocks, 256)
    w = q_full * d_eff - m_eff
    return torch.from_numpy(w.reshape(n_rows, k_cols))


# ============================================================================
# 3. Trainable `LoRALinear` (Supports Pure BF16 + Toggleable `gs=256` STE QAD)
# ============================================================================
class LoRALinear(nn.Module):
    """
    Frozen BF16 base `weight` (`[out, in]`) + FP32 trainable `lora_A` (`[r, in]`) and `lora_B` (`[out, r]`).
    - When `ste_gs256 == False` (Stages 2A & 2B): uses fast low-rank path `x @ W_0^T + scale * ((x @ A^T) @ B^T)`.
    - When `ste_gs256 == True` (Stage 3 QAD): forms `W_eff = W_0 + scale * (B @ A)` and applies exact
      `fractional_q4_gs256_ste(W_eff)` so gradients optimize directly on the uniform `gs=256` `Q4_K` lattice!
    """

    def __init__(
        self,
        base_linear: nn.Linear,
        r: int = 64,
        alpha: float = 64.0,
        ste_gs256: bool = False,
    ):
        super().__init__()
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.r = r
        self.alpha = float(alpha)
        self.scale = float(alpha) / float(r)
        self.ste_gs256 = ste_gs256
        self.lora_enabled = True

        self.weight = base_linear.weight
        self.weight.requires_grad_(False)

        dev = self.weight.device
        self.lora_A = nn.Parameter(torch.empty((r, self.in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self._allow_wq_cache = bool(
            dev.type == "cuda" and torch.cuda.get_device_properties(dev).total_memory >= 80 * (1024 ** 3)
        )
        self._cached_wq: Optional[torch.Tensor] = None
        self._cached_wq_ver: tuple[int, int, int, torch.dtype] = (-1, -1, -1, torch.float32)

    def merged_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        dt = dtype or self.weight.dtype
        delta = torch.matmul(self.lora_B, self.lora_A) * self.scale
        return (self.weight.float() + delta).to(dt)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.lora_enabled:
            return F.linear(x, self.weight)
        if self.ste_gs256:
            cur_ver = (self.weight._version, self.lora_A._version, self.lora_B._version, x.dtype)
            if self._allow_wq_cache and self._cached_wq is not None and self._cached_wq_ver == cur_ver:
                w_q = self._cached_wq
            else:
                with torch.no_grad():
                    w_eff = self.weight.float() + torch.matmul(self.lora_B, self.lora_A) * self.scale
                    w_q = fractional_q4_gs256_fake_quant(w_eff).to(x.dtype)
                if self._allow_wq_cache:
                    self._cached_wq = w_q
                    self._cached_wq_ver = cur_ver
            q_out = F.linear(x, w_q)
            if not torch.is_grad_enabled():
                return q_out
            # Fast rank-r STE backward: zero [out, in] FP32 autograd allocation, exact dL/dx, dL/dA, dL/dB!
            xa = F.linear(x.detach(), self.lora_A.to(x.dtype))
            lora_ste = F.linear(xa, self.lora_B.to(x.dtype)) * self.scale
            return q_out + (lora_ste - lora_ste.detach())
        base_out = F.linear(x, self.weight)
        xa = F.linear(x, self.lora_A.to(x.dtype))
        lora_out = F.linear(xa, self.lora_B.to(x.dtype)) * self.scale
        return base_out + lora_out


@contextmanager
def lora_disabled(model: nn.Module):
    """Temporarily disable all `LoRALinear` adapters (0.00 GB extra VRAM reference forward!)."""
    mods = [m for m in model.modules() if isinstance(m, LoRALinear)]
    prev = [m.lora_enabled for m in mods]
    try:
        for m in mods:
            m.lora_enabled = False
        yield
    finally:
        for m, st in zip(mods, prev):
            m.lora_enabled = st


# ============================================================================
# 4. Fused Chunked Softcapped Linear Cross-Entropy, LogProbs & KL Distillation
# ============================================================================
class _ChunkedSoftcapCELogProbFn(torch.autograd.Function):
    """
    Exact Muse Glimmer 1.5 output head:
      `z = F.linear(h, lm_head_w) * OUTPUT_MULTIPLIER`
      `logits = SOFTCAP * tanh(z / SOFTCAP)`
    Computes exact FP32 cross-entropy loss AND per-token log-probabilities in `chunk_size`-token tiles
    without ever allocating `[N, 202048]` FP32 logits (~8.3 GB transient VRAM saved at T=5120!).
    """

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,     # [N, 6656] BF16/FP32
        weight: torch.Tensor,     # [202048, 6656] BF16/FP32 (frozen lm_head)
        labels: torch.Tensor,     # [N] int64 (-100 = ignore)
        logit_scale: float = OUTPUT_MULTIPLIER,
        softcap: float = FINAL_LOGIT_SOFTCAP,
        chunk_size: int = 512,
    ):
        n_tok = hidden.shape[0]
        device = hidden.device
        token_logprobs = torch.zeros(n_tok, dtype=torch.float32, device=device)
        valid_mask = labels >= 0
        n_valid = valid_mask.sum().clamp(min=1)
        total_nll = torch.zeros((), dtype=torch.float32, device=device)
        inv_cap = 1.0 / softcap

        for s in range(0, n_tok, chunk_size):
            e = min(n_tok, s + chunk_size)
            lbl_c = labels[s:e]
            vm = lbl_c >= 0
            if not vm.any():
                continue
            h_c = hidden[s:e]
            z_c = F.linear(h_c, weight).float() * logit_scale
            logits_c = softcap * torch.tanh(z_c * inv_cap)
            lse_c = torch.logsumexp(logits_c, dim=-1)
            safe_lbl = lbl_c.clamp(min=0)
            tgt_logit = logits_c.gather(1, safe_lbl.unsqueeze(1)).squeeze(1)
            lp_c = (tgt_logit - lse_c) * vm.float()
            token_logprobs[s:e] = lp_c
            total_nll = total_nll - lp_c.sum()

        loss = total_nll / n_valid.float()
        ctx.save_for_backward(hidden, weight, labels, n_valid)
        ctx.logit_scale = logit_scale
        ctx.softcap = softcap
        ctx.chunk_size = chunk_size
        return loss, token_logprobs

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, grad_logprobs: Optional[torch.Tensor]):
        hidden, weight, labels, n_valid = ctx.saved_tensors
        logit_scale = ctx.logit_scale
        softcap = ctx.softcap
        chunk_size = ctx.chunk_size
        n_tok = hidden.shape[0]
        orig_dtype = hidden.dtype
        inv_cap = 1.0 / softcap

        d_hidden = torch.zeros_like(hidden)
        ce_scale = grad_loss.float() / n_valid.float()

        for s in range(0, n_tok, chunk_size):
            e = min(n_tok, s + chunk_size)
            lbl_c = labels[s:e]
            vm = lbl_c >= 0
            if not vm.any():
                continue
            h_c = hidden[s:e]
            z_c = F.linear(h_c, weight).float() * logit_scale
            t_c = torch.tanh(z_c * inv_cap)
            logits_c = softcap * t_c
            probs_c = torch.softmax(logits_c, dim=-1)

            if grad_logprobs is not None:
                w_tok = (ce_scale - grad_logprobs[s:e].float()) * vm.float()
            else:
                w_tok = ce_scale * vm.float()

            safe_lbl = lbl_c.clamp(min=0)
            probs_c.scatter_add_(
                1,
                safe_lbl.unsqueeze(1),
                torch.full((e - s, 1), -1.0, dtype=torch.float32, device=hidden.device),
            )
            # Chain rule through `logits = softcap * tanh(z / softcap)` and `z = logit_scale * (h @ W^T)`:
            # d(logits)/d(raw_mm) = logit_scale * (1 - tanh^2(z / softcap))
            jac = (1.0 - t_c * t_c) * (logit_scale * w_tok.unsqueeze(1))
            probs_c.mul_(jac)
            d_hidden[s:e] = torch.matmul(probs_c.to(weight.dtype), weight).to(orig_dtype)

        return d_hidden, None, None, None, None, None


def fused_chunked_softcap_ce_and_logprobs(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor,
    chunk_size: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _ChunkedSoftcapCELogProbFn.apply(
        hidden, lm_head_weight, labels, OUTPUT_MULTIPLIER, FINAL_LOGIT_SOFTCAP, chunk_size
    )


class _ChunkedSoftcapKLDistillFn(torch.autograd.Function):
    """
    Exact full-vocabulary (`V = 202,048`) KL divergence `KL(p_teacher || p_student)` across softcapped
    Muse Glimmer 1.5 logits in `chunk_size`-token tiles for Stage 3 QAD `gs=256` self-distillation!
    """

    @staticmethod
    def forward(
        ctx,
        h_student: torch.Tensor,   # [N, 6656] requires_grad=True
        h_teacher: torch.Tensor,   # [N, 6656] detached BF16 master final_norm hidden states
        weight: torch.Tensor,      # [202048, 6656] frozen lm_head
        valid_mask: torch.Tensor,  # [N] bool
        temp: float = 1.0,
        chunk_size: int = 256,
    ):
        n_tok = h_student.shape[0]
        n_valid = valid_mask.sum().clamp(min=1)
        total_kl = torch.zeros((), dtype=torch.float32, device=h_student.device)
        inv_cap = 1.0 / FINAL_LOGIT_SOFTCAP
        inv_t = 1.0 / temp

        for s in range(0, n_tok, chunk_size):
            e = min(n_tok, s + chunk_size)
            vm = valid_mask[s:e]
            if not vm.any():
                continue
            zt = F.linear(h_teacher[s:e], weight).float() * OUTPUT_MULTIPLIER
            zs = F.linear(h_student[s:e], weight).float() * OUTPUT_MULTIPLIER
            lt = (FINAL_LOGIT_SOFTCAP * torch.tanh(zt * inv_cap)) * inv_t
            ls = (FINAL_LOGIT_SOFTCAP * torch.tanh(zs * inv_cap)) * inv_t
            log_pt = F.log_softmax(lt, dim=-1)
            log_ps = F.log_softmax(ls, dim=-1)
            kl_tok = (torch.exp(log_pt) * (log_pt - log_ps)).sum(dim=-1) * vm.float()
            total_kl = total_kl + kl_tok.sum()

        loss = (total_kl / n_valid.float()) * (temp * temp)
        ctx.save_for_backward(h_student, h_teacher.detach(), weight, valid_mask, n_valid)
        ctx.temp = temp
        ctx.chunk_size = chunk_size
        return loss

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        h_student, h_teacher, weight, valid_mask, n_valid = ctx.saved_tensors
        temp = ctx.temp
        chunk_size = ctx.chunk_size
        n_tok = h_student.shape[0]
        orig_dtype = h_student.dtype
        inv_cap = 1.0 / FINAL_LOGIT_SOFTCAP
        inv_t = 1.0 / temp

        d_hs = torch.zeros_like(h_student)
        # L = T^2 / N_valid * sum_i KL(p_t || p_s); d(T^2 * KL)/d(logits_s_unscaled) = T * (p_s - p_t)
        scale_base = (grad_out.float() * temp) / n_valid.float()

        for s in range(0, n_tok, chunk_size):
            e = min(n_tok, s + chunk_size)
            vm = valid_mask[s:e]
            if not vm.any():
                continue
            zt = F.linear(h_teacher[s:e], weight).float() * OUTPUT_MULTIPLIER
            zs = F.linear(h_student[s:e], weight).float() * OUTPUT_MULTIPLIER
            ts = torch.tanh(zs * inv_cap)
            lt = (FINAL_LOGIT_SOFTCAP * torch.tanh(zt * inv_cap)) * inv_t
            ls = (FINAL_LOGIT_SOFTCAP * ts) * inv_t
            pt = torch.softmax(lt, dim=-1)
            ps = torch.softmax(ls, dim=-1)
            diff = ps - pt
            jac = (1.0 - ts * ts) * (OUTPUT_MULTIPLIER * scale_base * vm.float().unsqueeze(1))
            diff.mul_(jac)
            d_hs[s:e] = torch.matmul(diff.to(weight.dtype), weight).to(orig_dtype)

        return d_hs, None, None, None, None, None


def fused_chunked_softcap_kl_distill(
    h_student: torch.Tensor,
    h_teacher: torch.Tensor,
    lm_head_weight: torch.Tensor,
    valid_mask: torch.Tensor,
    temp: float = 1.0,
    chunk_size: int = 256,
) -> torch.Tensor:
    return _ChunkedSoftcapKLDistillFn.apply(h_student, h_teacher, lm_head_weight, valid_mask, temp, chunk_size)


# ============================================================================
# 5. Unbiased Song/Kornblith U-Statistic Linear CKA (`HSIC_1`)
# ============================================================================
def _unbiased_hsic_1(K: torch.Tensor, L: torch.Tensor) -> torch.Tensor:
    n = K.shape[0]
    mask = ~torch.eye(n, dtype=torch.bool, device=K.device)
    Kt = K * mask
    Lt = L * mask
    ks = Kt.sum(dim=-1)
    ls = Lt.sum(dim=-1)
    t1 = (Kt * Lt).sum()
    t2 = (ks.sum() * ls.sum()) / float((n - 1) * (n - 2))
    t3 = (2.0 / float(n - 2)) * torch.dot(ks, ls)
    return (t1 + t2 - t3) / float(n * (n - 3))


def unbiased_linear_cka_loss_single(
    x_student: torch.Tensor,   # [A, 6656]
    x_teacher: torch.Tensor,   # [A, 512]
    eps: float = 1e-6,
) -> torch.Tensor:
    if x_student.shape[0] < 5:
        return x_student.sum() * 0.0
    xs = x_student.float()
    xt = x_teacher.float()
    xs = xs - xs.mean(dim=0, keepdim=True)
    xt = xt - xt.mean(dim=0, keepdim=True)
    xs = F.normalize(xs, dim=-1, eps=eps)
    xt = F.normalize(xt, dim=-1, eps=eps)

    ks = torch.matmul(xs, xs.t())
    kt = torch.matmul(xt, xt.t())
    hsic_st = _unbiased_hsic_1(ks, kt)
    hsic_ss = torch.clamp(_unbiased_hsic_1(ks, ks), min=eps)
    hsic_tt = torch.clamp(_unbiased_hsic_1(kt, kt), min=eps)
    cka = hsic_st / torch.sqrt(hsic_ss * hsic_tt)
    return 1.0 - torch.clamp(cka, -1.0, 1.0)


# ============================================================================
# 6. Bit-Exact `MuseGlimmerTextModel` (`nn.Module`) + Hybrid SWA/Global KV Cache
# ============================================================================
def rms_norm_scaleless(x: torch.Tensor, eps: float = RMS_NORM_EPS) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return y.to(x.dtype)


class GlimmerRMSNorm(nn.Module):
    """RMSNorm with optional `+1.0` Gemma/Muse shift (`norm_shift=1.0` on layer norms, `0.0` on final norm)."""

    def __init__(self, dim: int, eps: float = RMS_NORM_EPS, shift: float = 1.0, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.eps = eps
        self.shift = shift
        self.weight = nn.Parameter(torch.zeros(dim, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        w = self.weight.float() + self.shift if self.shift != 0.0 else self.weight.float()
        return (normed * w).to(x.dtype)


class GlimmerRotaryEmbedding(nn.Module):
    """Standard HF `rotate_half` (NEOX) RoPE (`theta = 500000.0`, `head_dim = 128`)."""

    def __init__(self, head_dim: int = HEAD_DIM, theta: float = ROPE_THETA):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # positions: [B, T] int64
        freqs = torch.einsum("bt,d->btd", positions.float(), self.inv_freq)  # [B, T, D/2]
        emb = torch.cat([freqs, freqs], dim=-1)  # [B, T, D]
        return emb.cos(), emb.sin()


def apply_rotate_half_rope(
    q: torch.Tensor,  # [B, T, Hq, D]
    k: torch.Tensor,  # [B, T, Hkv, D]
    cos: torch.Tensor,  # [B, T, D]
    sin: torch.Tensor,  # [B, T, D]
) -> tuple[torch.Tensor, torch.Tensor]:
    orig_dtype = q.dtype
    c = cos.unsqueeze(2)  # [B, T, 1, D]
    s = sin.unsqueeze(2)
    qf = q.float()
    kf = k.float()
    half = qf.shape[-1] // 2
    q_rot = torch.cat([-qf[..., half:], qf[..., :half]], dim=-1)
    k_rot = torch.cat([-kf[..., half:], kf[..., :half]], dim=-1)
    q_out = (qf * c + q_rot * s).to(orig_dtype)
    k_out = (kf * c + k_rot * s).to(orig_dtype)
    return q_out, k_out


@dataclass
class GlimmerKVCache:
    """Memory-lean hybrid KV cache: rolling `2048`-token tail on 39 SWA layers, full KV on 13 Global layers."""

    k_cache: list[Optional[torch.Tensor]]
    v_cache: list[Optional[torch.Tensor]]
    seq_lens: torch.Tensor  # [B] current total tokens seen per batch item

    @classmethod
    def create(cls, batch_size: int, device: torch.device, n_layers: int = NUM_LAYERS) -> "GlimmerKVCache":
        return cls(
            k_cache=[None for _ in range(n_layers)],
            v_cache=[None for _ in range(n_layers)],
            seq_lens=torch.zeros(batch_size, dtype=torch.long, device=device),
        )


class MuseGlimmerAttention(nn.Module):
    def __init__(self, layer_idx: int, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_swa = (layer_idx % 4 != 3)
        self.q_proj = nn.Linear(HIDDEN_SIZE, Q_DIM, bias=False, dtype=dtype)
        self.k_proj = nn.Linear(HIDDEN_SIZE, KV_DIM, bias=False, dtype=dtype)
        self.v_proj = nn.Linear(HIDDEN_SIZE, KV_DIM, bias=False, dtype=dtype)
        self.gate_proj = nn.Linear(HIDDEN_SIZE, Q_DIM, bias=False, dtype=dtype)
        self.o_proj = nn.Linear(Q_DIM, HIDDEN_SIZE, bias=False, dtype=dtype)

    def forward(
        self,
        h: torch.Tensor,                                   # [B, T, 6656] pre-normed!
        rope_cos_sin: Optional[tuple[torch.Tensor, torch.Tensor]],
        kv_cache: Optional[GlimmerKVCache] = None,
        attn_valid_mask: Optional[torch.Tensor] = None,    # [B, S_total] bool for padded batched decode
    ) -> torch.Tensor:
        bsz, q_len, _ = h.shape
        q = self.q_proj(h).view(bsz, q_len, NUM_HEADS, HEAD_DIM)
        k = self.k_proj(h).view(bsz, q_len, NUM_KV_HEADS, HEAD_DIM)
        v = self.v_proj(h).view(bsz, q_len, NUM_KV_HEADS, HEAD_DIM)

        # Scaleless RMSNorm + qk_scale_factor (3.87 on Q, 1.0 on K)
        q = (rms_norm_scaleless(q, eps=RMS_NORM_EPS).float() * QK_SCALE_FACTOR).to(h.dtype)
        k = rms_norm_scaleless(k, eps=RMS_NORM_EPS)

        if self.is_swa and rope_cos_sin is not None:
            q, k = apply_rotate_half_rope(q, k, rope_cos_sin[0], rope_cos_sin[1])

        if kv_cache is not None:
            prev_k = kv_cache.k_cache[self.layer_idx]
            prev_v = kv_cache.v_cache[self.layer_idx]
            if prev_k is not None and prev_v is not None:
                k = torch.cat([prev_k, k], dim=1)
                v = torch.cat([prev_v, v], dim=1)
            if self.is_swa and k.shape[1] > SWA_WINDOW + q_len:
                keep = SWA_WINDOW if q_len == 1 else (SWA_WINDOW + q_len - 1)
                k = k[:, -keep:, :, :].contiguous()
                v = v[:, -keep:, :, :].contiguous()
            kv_cache.k_cache[self.layer_idx] = k
            kv_cache.v_cache[self.layer_idx] = v

        kv_len = k.shape[1]

        # Fast FlashAttention-2 path on Ampere/Hopper (sm_80 / sm_90); auto-fallback on Blackwell sm_100+ to cuDNN GQA SDPA!
        use_fa2 = (
            HAS_FLASH_ATTN
            and q.is_cuda
            and q.dtype in (torch.bfloat16, torch.float16)
            and attn_valid_mask is None
            and torch.cuda.get_device_capability(q.device)[0] in (8, 9)
        )
        if use_fa2:
            win = (SWA_WINDOW - 1, 0) if self.is_swa else (-1, -1)
            sdpa_out = flash_attn_func(q, k, v, causal=True, window_size=win)  # [B, T, 32, 128]
        else:
            # Native PyTorch cuDNN/Flash GQA SDPA (`enable_gqa=True` avoids 16x K/V expansion on 32:2 GQA!)
            qh = q.transpose(1, 2)  # [B, 32, q_len, 128]
            kh = k.transpose(1, 2)  # [B, 2, kv_len, 128]
            vh = v.transpose(1, 2)

            if q_len == 1 and kv_len <= (SWA_WINDOW if self.is_swa else kv_len) and attn_valid_mask is None:
                sdpa_h = F.scaled_dot_product_attention(qh, kh, vh, is_causal=False, enable_gqa=True)
            elif not self.is_swa and kv_len == q_len and attn_valid_mask is None:
                sdpa_h = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True, enable_gqa=True)
            else:
                q_pos = torch.arange(kv_len - q_len, kv_len, device=h.device).unsqueeze(1)
                k_pos = torch.arange(0, kv_len, device=h.device).unsqueeze(0)
                diff = q_pos - k_pos
                allow = ((diff >= 0) & (diff < SWA_WINDOW)) if self.is_swa else (diff >= 0)
                if attn_valid_mask is not None:
                    vm = attn_valid_mask[:, -kv_len:]
                    allow = (allow.unsqueeze(0) & vm.unsqueeze(1)).unsqueeze(1)
                else:
                    allow = allow.unsqueeze(0).unsqueeze(0)
                sdpa_h = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=allow, enable_gqa=True)
            sdpa_out = sdpa_h.transpose(1, 2).contiguous()

        sdpa_flat = sdpa_out.view(bsz, q_len, Q_DIM)
        gate = torch.sigmoid(self.gate_proj(h).float()).to(h.dtype)
        return self.o_proj(sdpa_flat * gate)


class MuseGlimmerMLP(nn.Module):
    def __init__(self, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.gate_proj = nn.Linear(HIDDEN_SIZE, INTERMEDIATE_SIZE, bias=False, dtype=dtype)
        self.up_proj = nn.Linear(HIDDEN_SIZE, INTERMEDIATE_SIZE, bias=False, dtype=dtype)
        self.down_proj = nn.Linear(INTERMEDIATE_SIZE, HIDDEN_SIZE, bias=False, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MuseGlimmerDecoderLayer(nn.Module):
    def __init__(self, layer_idx: int, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = GlimmerRMSNorm(HIDDEN_SIZE, eps=RMS_NORM_EPS, shift=1.0, dtype=dtype)
        self.self_attn = MuseGlimmerAttention(layer_idx, dtype=dtype)
        self.post_attention_layernorm = GlimmerRMSNorm(HIDDEN_SIZE, eps=POST_NORM_EPS, shift=1.0, dtype=dtype)
        self.pre_feedforward_layernorm = GlimmerRMSNorm(HIDDEN_SIZE, eps=RMS_NORM_EPS, shift=1.0, dtype=dtype)
        self.mlp = MuseGlimmerMLP(dtype=dtype)
        self.post_feedforward_layernorm = GlimmerRMSNorm(HIDDEN_SIZE, eps=POST_NORM_EPS, shift=1.0, dtype=dtype)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: Optional[torch.Tensor],
        rope_sin: Optional[torch.Tensor],
        kv_cache: Optional[GlimmerKVCache] = None,
        attn_valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.input_layernorm(x)
        rcs = (rope_cos, rope_sin) if (rope_cos is not None and rope_sin is not None) else None
        attn_out = self.self_attn(h, rcs, kv_cache=kv_cache, attn_valid_mask=attn_valid_mask)
        x = x + self.post_attention_layernorm(attn_out)
        ffn_out = self.mlp(self.pre_feedforward_layernorm(x))
        x = x + self.post_feedforward_layernorm(ffn_out)
        return x


class MuseGlimmerTextModel(nn.Module):
    def __init__(self, n_layers: int = NUM_LAYERS, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.n_layers = n_layers
        self.embed_tokens = nn.Embedding(VOCAB_SIZE, HIDDEN_SIZE, dtype=dtype)
        self.layers = nn.ModuleList([MuseGlimmerDecoderLayer(i, dtype=dtype) for i in range(n_layers)])
        self.norm = GlimmerRMSNorm(HIDDEN_SIZE, eps=RMS_NORM_EPS, shift=0.0, dtype=dtype)
        self.lm_head = nn.Linear(HIDDEN_SIZE, VOCAB_SIZE, bias=False, dtype=dtype)
        self.rotary_emb = GlimmerRotaryEmbedding(HEAD_DIM, ROPE_THETA)
        self.gradient_checkpointing = False

    def forward_hidden(
        self,
        input_ids: torch.Tensor,                         # [B, T]
        position_ids: Optional[torch.Tensor] = None,     # [B, T]
        capture_layers: Optional[set[int] | tuple[int, ...]] = None,
        kv_cache: Optional[GlimmerKVCache] = None,
        attn_valid_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        bsz, seq_len = input_ids.shape
        x = self.embed_tokens(input_ids)
        x = rms_norm_scaleless(x, eps=RMS_NORM_EPS)

        if position_ids is None:
            if kv_cache is not None and seq_len == 1:
                position_ids = kv_cache.seq_lens.unsqueeze(1)
            else:
                position_ids = torch.arange(seq_len, device=input_ids.device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)

        rope_cos, rope_sin = self.rotary_emb(position_ids)
        cap_set = set(capture_layers) if capture_layers else set()
        captured: dict[int, torch.Tensor] = {}

        use_ckpt = self.gradient_checkpointing and self.training and kv_cache is None
        if use_ckpt and not x.requires_grad:
            x = x.detach().requires_grad_(True)

        for idx, layer in enumerate(self.layers):
            c_arg = rope_cos if (idx % 4 != 3) else None
            s_arg = rope_sin if (idx % 4 != 3) else None
            if use_ckpt:
                x = grad_checkpoint(layer, x, c_arg, s_arg, None, attn_valid_mask, use_reentrant=False)
            else:
                x = layer(x, c_arg, s_arg, kv_cache=kv_cache, attn_valid_mask=attn_valid_mask)
            if idx in cap_set:
                captured[idx] = x

        if kv_cache is not None:
            if attn_valid_mask is not None and seq_len > 1:
                kv_cache.seq_lens = attn_valid_mask.sum(dim=-1).long()
            else:
                kv_cache.seq_lens = kv_cache.seq_lens + seq_len

        h_final = self.norm(x)
        return h_final, captured

    def compute_logits(self, h_final: torch.Tensor) -> torch.Tensor:
        z = F.linear(h_final, self.lm_head.weight).float() * OUTPUT_MULTIPLIER
        return FINAL_LOGIT_SOFTCAP * torch.tanh(z * (1.0 / FINAL_LOGIT_SOFTCAP))


# ============================================================================
# 7. Loaders (HF `safetensors` BF16 + Local `Q4_K` GGUF Oracle) & LoRA Attachment
# ============================================================================
def load_glimmer15_bf16_from_hf(
    model_id_or_dir: str | Path = GLIMMER15_HF_ID,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    n_layers: int = NUM_LAYERS,
) -> MuseGlimmerTextModel:
    """
    Stream-load Pure BF16 `Muse-Glimmer-1.5-30B` language trunk directly into `MuseGlimmerTextModel`,
    skipping the 809 `vision_*` tensors (~3.8 GB VRAM saved!).
    """
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    src_path = Path(model_id_or_dir)
    is_local = src_path.is_dir()

    def get_file(fname: str) -> Path:
        if is_local:
            return src_path / fname
        return Path(hf_hub_download(repo_id=str(model_id_or_dir), filename=fname))

    idx_path = get_file("model.safetensors.index.json")
    weight_map: dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]

    with torch.device("meta"):
        model = MuseGlimmerTextModel(n_layers=n_layers, dtype=dtype)

    # Map state_dict keys -> HF safetensors keys
    sd_to_hf: dict[str, str] = {
        "embed_tokens.weight": "model.language_model.embed_tokens.weight",
        "norm.weight": "model.language_model.norm.weight",
        "lm_head.weight": "lm_head.weight",
    }
    for i in range(n_layers):
        for sub in (
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "post_feedforward_layernorm.weight",
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.gate_proj.weight",
            "self_attn.o_proj.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
        ):
            sd_to_hf[f"layers.{i}.{sub}"] = f"model.language_model.layers.{i}.{sub}"

    by_shard: dict[str, list[tuple[str, str]]] = {}
    for sd_key, hf_key in sd_to_hf.items():
        shard = weight_map[hf_key]
        by_shard.setdefault(shard, []).append((sd_key, hf_key))

    dev = torch.device(device)
    loaded: dict[str, torch.Tensor] = {}
    for shard_name in sorted(by_shard.keys()):
        shard_file = get_file(shard_name)
        with safe_open(str(shard_file), framework="pt", device="cpu") as f:
            for sd_key, hf_key in by_shard[shard_name]:
                loaded[sd_key] = f.get_tensor(hf_key).to(device=dev, dtype=dtype)

    model.load_state_dict(loaded, assign=True, strict=True)
    # Recreate non-persistent buffers on target device (since init ran under meta device)
    model.rotary_emb = GlimmerRotaryEmbedding(HEAD_DIM, ROPE_THETA).to(dev)
    model.eval()
    return model


def load_glimmer15_int4_from_hf(
    model_id_or_dir: str | Path = GLIMMER15_INT4_HF_ID,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    n_layers: int = NUM_LAYERS,
    snap_trunk_gs256: bool = True,
) -> MuseGlimmerTextModel:
    """
    Stream-load official QAT `meta-models/Muse-Glimmer-1.5-30B-INT4` language model (shards 1-3 only, ~12 GB,
    skipping shard 4 vision completely!), unpacking `embed_tokens`, `lm_head`, and the `8 * n_layers` trunk
    linears via Meta's exact `packed_quant_config.json` `fractional_q4` formula and loading all `INT4`-calibrated
    `BF16` RMSNorms directly.
    When `snap_trunk_gs256=True`, applies idempotent `snap_weight_gs256_bf16` to the trunk linears so step-0
    `LoRALinear(ste_gs256=True)` has `0.000000` KL vs `lora_disabled(model)` and `generate_glimmer15_group_rollouts`.
    """
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    src_path = Path(model_id_or_dir)
    is_local = src_path.is_dir()

    def get_file(fname: str) -> Path:
        if is_local:
            return src_path / fname
        return Path(hf_hub_download(repo_id=str(model_id_or_dir), filename=fname))

    idx_path = get_file("model.safetensors.index.json")
    weight_map: dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]

    with torch.device("meta"):
        model = MuseGlimmerTextModel(n_layers=n_layers, dtype=dtype)

    # Unquantized BF16 norms: state_dict key -> HF key
    bf16_norm_to_hf: dict[str, str] = {
        "norm.weight": "model.language_model.norm.weight",
    }
    # Packed fractional_q4 modules: (state_dict key, HF prefix, is_trunk_linear)
    q4_specs: list[tuple[str, str, bool]] = [
        ("embed_tokens.weight", "model.language_model.embed_tokens", False),
        ("lm_head.weight", "lm_head", False),
    ]
    for i in range(n_layers):
        for nsub in (
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "post_feedforward_layernorm.weight",
        ):
            bf16_norm_to_hf[f"layers.{i}.{nsub}"] = f"model.language_model.layers.{i}.{nsub}"
        for lsub in (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.gate_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        ):
            q4_specs.append((f"layers.{i}.{lsub}.weight", f"model.language_model.layers.{i}.{lsub}", True))

    needed_hf_keys: set[str] = set(bf16_norm_to_hf.values())
    for _sd_k, hf_pref, _is_tr in q4_specs:
        for suf in ("weight_packed", "weight_scale", "weight_offset"):
            needed_hf_keys.add(f"{hf_pref}.{suf}")

    shards_to_keys: dict[str, list[str]] = {}
    for hfk in needed_hf_keys:
        sh = weight_map[hfk]
        shards_to_keys.setdefault(sh, []).append(hfk)

    dev = torch.device(device)
    raw_hf: dict[str, torch.Tensor] = {}
    for shard_name in sorted(shards_to_keys.keys()):
        shard_file = get_file(shard_name)
        with safe_open(str(shard_file), framework="pt", device="cpu") as f:
            for hfk in shards_to_keys[shard_name]:
                raw_hf[hfk] = f.get_tensor(hfk)

    loaded: dict[str, torch.Tensor] = {}
    for sd_key, hfk in bf16_norm_to_hf.items():
        loaded[sd_key] = raw_hf.pop(hfk).to(device=dev, dtype=dtype)

    for sd_key, hf_pref, is_trunk in q4_specs:
        wp = raw_hf.pop(f"{hf_pref}.weight_packed").to(device=dev)
        ws = raw_hf.pop(f"{hf_pref}.weight_scale").to(device=dev)
        wo = raw_hf.pop(f"{hf_pref}.weight_offset").to(device=dev)
        w = unpack_meta_fractional_q4(wp, ws, wo, dtype=dtype)
        if is_trunk and snap_trunk_gs256:
            w = snap_weight_gs256_bf16(w)
        loaded[sd_key] = w
        del wp, ws, wo

    model.load_state_dict(loaded, assign=True, strict=True)
    model.rotary_emb = GlimmerRotaryEmbedding(HEAD_DIM, ROPE_THETA).to(dev)
    model.eval()
    return model


def attach_lora_416(
    model: MuseGlimmerTextModel,
    r: int = 64,
    alpha: float = 64.0,
    ste_gs256: bool = False,
) -> list[nn.Parameter]:
    """Wrap all `8 * n_layers` trunk `nn.Linear` modules in `LoRALinear` and freeze all base weights."""
    for p in model.parameters():
        p.requires_grad_(False)

    trainable: list[nn.Parameter] = []
    for layer in model.layers:
        for attr in ("q_proj", "k_proj", "v_proj", "gate_proj", "o_proj"):
            base_lin = getattr(layer.self_attn, attr)
            assert isinstance(base_lin, nn.Linear)
            wrapped = LoRALinear(base_lin, r=r, alpha=alpha, ste_gs256=ste_gs256)
            setattr(layer.self_attn, attr, wrapped)
            trainable.extend([wrapped.lora_A, wrapped.lora_B])
        for attr in ("gate_proj", "up_proj", "down_proj"):
            base_lin = getattr(layer.mlp, attr)
            assert isinstance(base_lin, nn.Linear)
            wrapped = LoRALinear(base_lin, r=r, alpha=alpha, ste_gs256=ste_gs256)
            setattr(layer.mlp, attr, wrapped)
            trainable.extend([wrapped.lora_A, wrapped.lora_B])
    return trainable


def merge_and_unwrap_lora_416(model: MuseGlimmerTextModel, quantize_gs256: bool = False) -> None:
    """Fold `LoRALinear` adapters permanently into `nn.Linear` weights (optionally snapped to `gs=256`)."""
    with torch.no_grad():
        for layer in model.layers:
            for container, attrs in (
                (layer.self_attn, ("q_proj", "k_proj", "v_proj", "gate_proj", "o_proj")),
                (layer.mlp, ("gate_proj", "up_proj", "down_proj")),
            ):
                for attr in attrs:
                    m = getattr(container, attr)
                    if isinstance(m, LoRALinear):
                        w_merged = m.merged_weight(dtype=m.weight.dtype)
                        if quantize_gs256:
                            w_merged = fractional_q4_gs256_fake_quant(w_merged)
                        lin = nn.Linear(m.in_features, m.out_features, bias=False, device=w_merged.device, dtype=w_merged.dtype)
                        lin.weight.copy_(w_merged)
                        lin.weight.requires_grad_(False)
                        setattr(container, attr, lin)


def save_lora_416_safetensors(model: MuseGlimmerTextModel, out_path: Path) -> None:
    """Save compact FP32 `lora_A` / `lora_B` state dict (~1.68 GB at r=64) to `safetensors`."""
    from safetensors.torch import save_file

    tensors: dict[str, torch.Tensor] = {}
    for i, layer in enumerate(model.layers):
        for grp_name, grp, attrs in (
            ("self_attn", layer.self_attn, ("q_proj", "k_proj", "v_proj", "gate_proj", "o_proj")),
            ("mlp", layer.mlp, ("gate_proj", "up_proj", "down_proj")),
        ):
            for attr in attrs:
                m = getattr(grp, attr)
                assert isinstance(m, LoRALinear)
                prefix = f"layers.{i}.{grp_name}.{attr}"
                tensors[f"{prefix}.lora_A"] = m.lora_A.detach().cpu().contiguous()
                tensors[f"{prefix}.lora_B"] = m.lora_B.detach().cpu().contiguous()
                tensors[f"{prefix}.scale"] = torch.tensor([m.scale], dtype=torch.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_path))


def apply_lora_416_safetensors_inplace(
    model: MuseGlimmerTextModel,
    lora_path: Path,
    snap_gs256: bool = False,
) -> None:
    """Fold a saved `lora_416.safetensors` directly into `MuseGlimmerTextModel`'s base `nn.Linear` weights."""
    from safetensors import safe_open

    with torch.no_grad(), safe_open(str(lora_path), framework="pt", device="cpu") as f:
        for i, layer in enumerate(model.layers):
            for grp_name, grp, attrs in (
                ("self_attn", layer.self_attn, ("q_proj", "k_proj", "v_proj", "gate_proj", "o_proj")),
                ("mlp", layer.mlp, ("gate_proj", "up_proj", "down_proj")),
            ):
                for attr in attrs:
                    lin = getattr(grp, attr)
                    w_target = lin.weight
                    prefix = f"layers.{i}.{grp_name}.{attr}"
                    la = f.get_tensor(f"{prefix}.lora_A").to(device=w_target.device, dtype=torch.float32)
                    lb = f.get_tensor(f"{prefix}.lora_B").to(device=w_target.device, dtype=torch.float32)
                    sc = float(f.get_tensor(f"{prefix}.scale").item())
                    w_fp32 = w_target.float() + torch.matmul(lb, la) * sc
                    if snap_gs256:
                        w_new = snap_weight_gs256_bf16(w_fp32).to(w_target.dtype)
                    else:
                        w_new = w_fp32.to(w_target.dtype)
                    w_target.copy_(w_new)


def export_packed_q4k_gs256_archive(
    model: MuseGlimmerTextModel,
    out_npz_path: Path,
    compressed: bool = False,
) -> dict[str, Any]:
    """
    Export all `8 * model.n_layers` trunk matrices from `MuseGlimmerTextModel` (merged or `LoRALinear`) as exact
    GGUF-ready `block_q4_K` (`gs=256`, `sc=1, mn=1`, `non_uniform=0`) byte arrays on GPU/device, applying
    `unpermute_for_rope` on `q_proj` (`32` heads) and `k_proj` (`2` heads) to match `conversion/muse_glimmer.py`!
    Uses fast GPU quantization + uncompressed `np.savez` by default (<15s for 416 matrices vs 15 min CPU zlib).
    """
    arrays: dict[str, np.ndarray] = {}
    total_blocks = 0
    with torch.no_grad():
        for i, layer in enumerate(model.layers):
            for grp_name, grp, attrs in (
                ("self_attn", layer.self_attn, ("q_proj", "k_proj", "v_proj", "gate_proj", "o_proj")),
                ("mlp", layer.mlp, ("gate_proj", "up_proj", "down_proj")),
            ):
                for attr in attrs:
                    m = getattr(grp, attr)
                    w = m.merged_weight(torch.float32) if isinstance(m, LoRALinear) else m.weight.detach().float()
                    if grp_name == "self_attn" and attr == "q_proj":
                        w = unpermute_for_rope(w, NUM_HEADS)
                    elif grp_name == "self_attn" and attr == "k_proj":
                        w = unpermute_for_rope(w, NUM_KV_HEADS)
                    gguf_name = f"blk.{i}.{LEAF_TO_GGUF[f'{grp_name}.{attr}']}"
                    packed = pack_fp32_to_q4k_gs256_fast(w)
                    arrays[gguf_name] = packed
                    total_blocks += packed.shape[0]

    out_npz_path.parent.mkdir(parents=True, exist_ok=True)
    if compressed:
        np.savez_compressed(str(out_npz_path), **arrays)
    else:
        np.savez(str(out_npz_path), **arrays)
    return {"num_tensors": len(arrays), "total_q4k_blocks": total_blocks, "non_uniform_blocks": 0}


# ============================================================================
# 8. Binary GGUF Surgical Reader & Patcher (Zero Dependencies, `non_uniform=0`)
# ============================================================================
_GGUF_VAL_TYPES = {
    0: ("<B", 1),
    1: ("<b", 1),
    2: ("<H", 2),
    3: ("<h", 2),
    4: ("<I", 4),
    5: ("<i", 4),
    6: ("<f", 4),
    7: ("<?", 1),
    10: ("<Q", 8),
    11: ("<q", 8),
    12: ("<d", 8),
}


def parse_gguf_tensor_offsets(gguf_path: Path) -> tuple[int, dict[str, tuple[tuple[int, ...], int, int]]]:
    """
    Parse GGUF v3 header and return `(data_base_offset, {name: (ne_tuple, ggml_type, rel_offset)})`.
    """
    with open(gguf_path, "rb") as f:
        magic, version, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF" and version >= 2, f"Invalid GGUF header: {magic} v{version}"

        def read_str() -> str:
            (slen,) = struct.unpack("<Q", f.read(8))
            return f.read(slen).decode("utf-8")

        def skip_val(vtype: int):
            if vtype == 8:  # string
                (slen,) = struct.unpack("<Q", f.read(8))
                f.seek(slen, os.SEEK_CUR)
            elif vtype == 9:  # array
                elem_type, count = struct.unpack("<IQ", f.read(12))
                if elem_type in _GGUF_VAL_TYPES:
                    f.seek(_GGUF_VAL_TYPES[elem_type][1] * count, os.SEEK_CUR)
                else:
                    for _ in range(count):
                        skip_val(elem_type)
            else:
                f.seek(_GGUF_VAL_TYPES[vtype][1], os.SEEK_CUR)

        alignment = 32
        for _ in range(n_kv):
            key = read_str()
            (vtype,) = struct.unpack("<I", f.read(4))
            if key == "general.alignment" and vtype == 4:
                (alignment,) = struct.unpack("<I", f.read(4))
            else:
                skip_val(vtype)

        tensors: dict[str, tuple[tuple[int, ...], int, int]] = {}
        for _ in range(n_tensors):
            tname = read_str()
            (n_dims,) = struct.unpack("<I", f.read(4))
            ne = struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims))
            ttype, rel_off = struct.unpack("<IQ", f.read(12))
            tensors[tname] = (ne, ttype, rel_off)

        pos = f.tell()
        data_base = ((pos + alignment - 1) // alignment) * alignment
        return data_base, tensors


def patch_glimmer15_gguf_surgical(
    base_gguf_path: Path,
    q4k_npz_path: Path,
    out_gguf_path: Path,
) -> dict[str, Any]:
    """
    Copy `base_gguf_path` (`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`) -> `out_gguf_path` and surgically
    overwrite all 416 `blk.{i}.*` `Q4_K` trunk tensors from `q4k_npz_path`, leaving `token_embd`,
    `output`, all `313` `FP32` RMSNorms, and GGUF metadata/tokenizer 100% bit-identical!
    """
    data_base, tmap = parse_gguf_tensor_offsets(base_gguf_path)
    npz = np.load(str(q4k_npz_path))
    keys = sorted(npz.files)
    assert len(keys) == 416, f"Expected 416 surgical tensors in archive, found {len(keys)}"

    out_gguf_path.parent.mkdir(parents=True, exist_ok=True)
    if base_gguf_path.resolve() != out_gguf_path.resolve():
        shutil.copyfile(base_gguf_path, out_gguf_path)

    patched_bytes = 0
    with open(out_gguf_path, "r+b") as f:
        for tname in keys:
            assert tname in tmap, f"Tensor {tname} missing from base GGUF!"
            ne, ttype, rel_off = tmap[tname]
            assert ttype == 12, f"Expected GGML_TYPE_Q4_K (12) for {tname}, got {ttype}"  # 12 == GGML_TYPE_Q4_K
            k_cols, n_rows = int(ne[0]), int(ne[1])
            arr = npz[tname]
            expected_blocks = n_rows * (k_cols // 256)
            assert arr.shape == (expected_blocks, 144) and arr.dtype == np.uint8, (
                f"Shape mismatch for {tname}: {arr.shape} vs ({expected_blocks}, 144)"
            )
            # Strict uniformity guard for w4a8-gfx1100.cu (`sc=1, mn=1`)
            assert np.all(arr[:, 4:12] == 1) and np.all(arr[:, 12:16] == 0x11), f"Non-uniform block in {tname}!"
            raw = arr.tobytes()
            f.seek(data_base + rel_off)
            f.write(raw)
            patched_bytes += len(raw)

    return {
        "patched_tensors": len(keys),
        "patched_gib": round(patched_bytes / (1024 ** 3), 3),
        "non_uniform_blocks": 0,
        "out_gguf": str(out_gguf_path),
    }


# ============================================================================
# 9. Harmony Multi-Recipient & Native ATEM Tool-Call Serializer + Anchor Mapper
# ============================================================================
_TOOL_BLOCK_RE = re.compile(r"<tool_call>\s*<function=([^>\n]+)>\s*(.*?)\s*</function>\s*</tool_call>", re.DOTALL)
_PARAM_BLOCK_RE = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.DOTALL)


def parse_qwen4_tool_calls_to_harmony_dicts(ans_text: str, tools: Optional[list[dict]] = None) -> list[dict[str, Any]]:
    """
    Convert `<tool_call><function=NAME><parameter=K>V</parameter>...</function></tool_call>`
    (or JSON tool-call list) into OpenAI-style `tool_calls` dicts with deserialized `arguments` mapping
    for Meta's official `chat_template.jinja` (`render_atem`).
    """
    # Build parameter type lookup from tool schemas so ints/floats/bools/lists/dicts serialize cleanly in ATEM
    param_types: dict[tuple[str, str], str] = {}
    for t in tools or []:
        fn = t.get("function", t) if isinstance(t, dict) else {}
        fname = fn.get("name", "")
        props = (fn.get("parameters") or {}).get("properties") or {}
        for pname, pspec in props.items():
            ptype = pspec.get("type", "")
            if isinstance(ptype, list):
                ptype = ptype[0] if ptype else ""
            param_types[(fname, pname)] = str(ptype)

    calls: list[dict[str, Any]] = []
    for idx, m in enumerate(_TOOL_BLOCK_RE.finditer(ans_text)):
        fname = m.group(1).strip()
        body = m.group(2)
        args: dict[str, Any] = {}
        for pm in _PARAM_BLOCK_RE.finditer(body):
            k = pm.group(1).strip()
            v_raw = pm.group(2).strip()
            expected_t = param_types.get((fname, k), "")
            val: Any = v_raw
            if expected_t in ("integer", "number", "boolean", "array", "object"):
                try:
                    val = json.loads(v_raw)
                except Exception:
                    val = v_raw
            elif v_raw.startswith(("[", "{")) or v_raw in ("true", "false", "null"):
                try:
                    val = json.loads(v_raw)
                except Exception:
                    val = v_raw
            elif re.fullmatch(r"-?\d+", v_raw) and expected_t != "string":
                try:
                    val = int(v_raw)
                except Exception:
                    val = v_raw
            elif re.fullmatch(r"-?\d+\.\d+", v_raw) and expected_t != "string":
                try:
                    val = float(v_raw)
                except Exception:
                    val = v_raw
            args[k] = val
        calls.append({"id": f"call_{idx}", "type": "function", "function": {"name": fname, "arguments": args}})

    if calls:
        return calls

    # Fallback: raw JSON array of tool calls
    stripped = ans_text.strip().strip("`")
    if stripped.startswith("json"):
        stripped = stripped[4:].strip()
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            parsed = [parsed]
        if isinstance(parsed, list):
            for idx, item in enumerate(parsed):
                if isinstance(item, dict) and ("name" in item or "function" in item):
                    fn = item.get("function", item)
                    fname = fn.get("name", "")
                    fargs = fn.get("arguments", fn.get("parameters", {}))
                    if isinstance(fargs, str):
                        fargs = json.loads(fargs)
                    calls.append({"id": f"call_{idx}", "type": "function", "function": {"name": fname, "arguments": fargs}})
    except Exception:
        pass
    return calls


def split_think_and_answer(completion_text: str) -> tuple[str, str]:
    s = completion_text.strip()
    if "</think>" in s:
        th, ans = s.split("</think>", 1)
        th = th.replace("<think>", "").strip()
        return th, ans.strip()
    return "", s


def clean_ds41_thought_for_harmony(think: str, track: str) -> str:
    """Remove Qwen/DeepSeek-specific tool formatting instructions from thought while preserving reasoning."""
    if track == "tool_use_bfcl":
        think = re.sub(r"Output JSON array inside code block\.?\s*", "", think, flags=re.IGNORECASE)
    return think.strip()


def default_effort_for_track(track: str) -> str:
    """
    Map bimodal tracks onto Muse Glimmer 1.5's native Harmony `reasoning_effort` gears:
      - Fast reflex tracks (`tool_use_bfcl`, `ee_verilog`, `direct_compliance`): `'medium'` (`Reasoning strength: 32.`)
        so local/eval default `medium`/`high` learns crisp, zero-ramble reflex thoughts!
      - Deep algorithmic/math tracks (`competitive_lcb_v6`, `software_bigcodebench_hard`, `stem_math_reasoning`):
        `'high'` (`Reasoning strength: 256.`) so deep hypothesis-verify-backtrack is unlocked at high strength!
    """
    if track in ("tool_use_bfcl", "ee_verilog", "direct_compliance"):
        return "medium"
    return "high"


def encode_glimmer15_harmony_example(
    tokenizer: Any,
    row: dict[str, Any],
    max_seq_len: int = 5120,
    override_effort: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """
    Encode a training row into exact Harmony token IDs + `labels` (`-100` on prompt, active on assistant turn)
    + `anchor_indices` mapped from `rel_positions` across the assistant completion span!
    """
    track = row.get("track", "general")
    effort = override_effort or row.get("reasoning_effort") or default_effort_for_track(track)
    messages = [dict(m) for m in row["messages"]]
    tools = row.get("tools") or None

    # Render prompt prefix ending right at `<|start|>assistant`
    prompt_str = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort=effort,
        current_date="2026-12-18",
    )

    if "harmony_assistant_msg" in row and isinstance(row["harmony_assistant_msg"], dict):
        asst_msg = dict(row["harmony_assistant_msg"])
    else:
        think, ans = split_think_and_answer(row.get("completion_text", ""))
        think = clean_ds41_thought_for_harmony(think, track)
        if track == "tool_use_bfcl" or "<tool_call>" in ans:
            tcalls = parse_qwen4_tool_calls_to_harmony_dicts(ans, tools=tools)
            if not tcalls:
                return None
            asst_msg = {"role": "assistant", "reasoning_content": think, "content": "", "tool_calls": tcalls}
        else:
            asst_msg = {"role": "assistant", "reasoning_content": think, "content": ans}

    full_str = tokenizer.apply_chat_template(
        messages + [asst_msg],
        tools=tools,
        tokenize=False,
        add_generation_prompt=False,
        reasoning_effort=effort,
        current_date="2026-12-18",
    )

    # Note: `prompt_str` ends with `<|start|>assistant`, while `full_str` continues immediately with ` to=self<|message|>...<|eot|>`
    assert full_str.startswith(prompt_str), "Harmony full_str did not extend prompt_str cleanly!"

    prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    full_ids = tokenizer.encode(full_str, add_special_tokens=False)

    if len(full_ids) > max_seq_len or len(full_ids) <= len(prompt_ids) + 2:
        return None

    # Include ` to=self<|message|>...<|eot|>` in supervised assistant span
    asst_start = len(prompt_ids)
    asst_len = len(full_ids) - asst_start
    labels = [-100] * asst_start + full_ids[asst_start:]

    anchor_indices: list[int] = []
    pca_targets: list[list[list[float]]] = row.get("teacher_pca_targets") or []
    rel_positions: list[float] = row.get("rel_positions") or []
    if rel_positions and pca_targets:
        for rp in rel_positions:
            offset = int(round(float(rp) * max(1, asst_len - 1)))
            offset = max(0, min(asst_len - 1, offset))
            # Predicted at token index `idx - 1` or hidden state at `asst_start + offset`
            anchor_indices.append(asst_start + offset)

    return {
        "input_ids": full_ids,
        "labels": labels,
        "asst_start": asst_start,
        "asst_len": asst_len,
        "anchor_indices": anchor_indices,
        "teacher_pca_targets": pca_targets,
        "track": track,
        "effort": effort,
    }


# ============================================================================
# 10. Fast Batched KV-Cached BF16 Generator (`Dr. GRPO` On-Policy Rollouts)
# ============================================================================
@torch.no_grad()
def generate_glimmer15_batched(
    model: MuseGlimmerTextModel,
    prompt_id_batches: list[list[int]],
    max_new_tokens: int = 2048,
    temperature: float = 0.8,
    top_p: float = 0.95,
    eos_token_ids: tuple[int, ...] = (EOT_TOKEN_ID,),
) -> list[list[int]]:
    """
    Left-padded batched KV-cached generator with hybrid `2048`-ring SWA + full Global cache.
    Achieves 1,200-1,800+ aggregate tok/s directly inside PyTorch on 1x H200 / B300 without vLLM fork dependencies!
    """
    model.eval()
    dev = model.embed_tokens.weight.device
    bsz = len(prompt_id_batches)
    if bsz == 0:
        return []

    lens = [len(p) for p in prompt_id_batches]
    max_p = max(lens)
    pad_input = torch.full((bsz, max_p), PAD_TOKEN_ID, dtype=torch.long, device=dev)
    valid_mask = torch.zeros((bsz, max_p), dtype=torch.bool, device=dev)
    pos_ids = torch.zeros((bsz, max_p), dtype=torch.long, device=dev)

    for i, p in enumerate(prompt_id_batches):
         plen = len(p)
         start = max_p - plen
         pad_input[i, start:] = torch.tensor(p, dtype=torch.long, device=dev)
         valid_mask[i, start:] = True
         pos_ids[i, start:] = torch.arange(plen, dtype=torch.long, device=dev)

    kv = GlimmerKVCache.create(bsz, dev, n_layers=model.n_layers)
    h_prefill, _ = model.forward_hidden(pad_input, position_ids=pos_ids, kv_cache=kv, attn_valid_mask=valid_mask)
    next_logits = model.compute_logits(h_prefill[:, -1:, :])[:, 0, :]  # [B, V]

    generated: list[list[int]] = [[] for _ in range(bsz)]
    finished = torch.zeros(bsz, dtype=torch.bool, device=dev)
    eos_set = set(eos_token_ids)

    for _ in range(max_new_tokens):
        if temperature <= 1e-5:
            next_tok = torch.argmax(next_logits, dim=-1)
        else:
            scaled = next_logits / temperature
            probs = torch.softmax(scaled, dim=-1)
            if 0.0 < top_p < 1.0:
                sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                cum = torch.cumsum(sorted_probs, dim=-1)
                cutoff = cum - sorted_probs > top_p
                sorted_probs = sorted_probs.masked_fill(cutoff, 0.0)
                sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                sampled_rel = torch.multinomial(sorted_probs, num_samples=1)
                next_tok = sorted_idx.gather(-1, sampled_rel).squeeze(-1)
            else:
                next_tok = torch.multinomial(probs, num_samples=1).squeeze(-1)

        tok_list = next_tok.tolist()
        for i in range(bsz):
            if not bool(finished[i]):
                t_id = int(tok_list[i])
                generated[i].append(t_id)
                if t_id in eos_set:
                    finished[i] = True

        if bool(finished.all()):
            break

        step_in = torch.where(finished, torch.full_like(next_tok, PAD_TOKEN_ID), next_tok).unsqueeze(1)
        valid_mask = torch.cat([valid_mask, (~finished).unsqueeze(1)], dim=1)
        h_step, _ = model.forward_hidden(step_in, kv_cache=kv, attn_valid_mask=valid_mask)
        next_logits = model.compute_logits(h_step)[:, 0, :]

    return generated


@torch.no_grad()
def generate_glimmer15_group_rollouts(
    model: MuseGlimmerTextModel,
    unique_prompt_ids: list[list[int]],
    group_size: int = 4,
    max_new_tokens: int = 2048,
    temperature: float = 0.8,
    top_p: float = 0.95,
    eos_token_ids: tuple[int, ...] = (EOT_TOKEN_ID,),
) -> list[list[list[int]]]:
    """
    Prefill `U` unique prompts ONCE (`group_size`x faster prefill!), then `repeat_interleave(group_size)`
    the hybrid KV cache into `U * group_size` independent parallel stochastic rollouts!
    Returns `list` of length `U`, each containing `group_size` token-ID lists.
    """
    model.eval()
    dev = model.embed_tokens.weight.device
    u_cnt = len(unique_prompt_ids)
    if u_cnt == 0:
        return []

    lens = [len(p) for p in unique_prompt_ids]
    max_p = max(lens)
    pad_input = torch.full((u_cnt, max_p), PAD_TOKEN_ID, dtype=torch.long, device=dev)
    valid_mask = torch.zeros((u_cnt, max_p), dtype=torch.bool, device=dev)
    pos_ids = torch.zeros((u_cnt, max_p), dtype=torch.long, device=dev)

    for i, p in enumerate(unique_prompt_ids):
        plen = len(p)
        start = max_p - plen
        pad_input[i, start:] = torch.tensor(p, dtype=torch.long, device=dev)
        valid_mask[i, start:] = True
        pos_ids[i, start:] = torch.arange(plen, dtype=torch.long, device=dev)

    kv_u = GlimmerKVCache.create(u_cnt, dev, n_layers=model.n_layers)
    h_prefill, _ = model.forward_hidden(pad_input, position_ids=pos_ids, kv_cache=kv_u, attn_valid_mask=valid_mask)
    logits_u = model.compute_logits(h_prefill[:, -1:, :])[:, 0, :]  # [U, V]

    bsz = u_cnt * group_size
    kv = GlimmerKVCache(
        k_cache=[t.repeat_interleave(group_size, dim=0).contiguous() if t is not None else None for t in kv_u.k_cache],
        v_cache=[t.repeat_interleave(group_size, dim=0).contiguous() if t is not None else None for t in kv_u.v_cache],
        seq_lens=kv_u.seq_lens.repeat_interleave(group_size, dim=0).contiguous(),
    )
    del kv_u
    valid_mask = valid_mask.repeat_interleave(group_size, dim=0).contiguous()
    next_logits = logits_u.repeat_interleave(group_size, dim=0).contiguous()

    generated: list[list[int]] = [[] for _ in range(bsz)]
    finished = torch.zeros(bsz, dtype=torch.bool, device=dev)
    eos_set = set(eos_token_ids)

    for _ in range(max_new_tokens):
        if temperature <= 1e-5:
            next_tok = torch.argmax(next_logits, dim=-1)
        else:
            probs = torch.softmax(next_logits / temperature, dim=-1)
            if 0.0 < top_p < 1.0:
                sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                cum = torch.cumsum(sorted_probs, dim=-1)
                sorted_probs = sorted_probs.masked_fill((cum - sorted_probs) > top_p, 0.0)
                sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                sampled_rel = torch.multinomial(sorted_probs, num_samples=1)
                next_tok = sorted_idx.gather(-1, sampled_rel).squeeze(-1)
            else:
                next_tok = torch.multinomial(probs, num_samples=1).squeeze(-1)

        tok_list = next_tok.tolist()
        for i in range(bsz):
            if not bool(finished[i]):
                t_id = int(tok_list[i])
                generated[i].append(t_id)
                if t_id in eos_set:
                    finished[i] = True

        if bool(finished.all()):
            break

        step_in = torch.where(finished, torch.full_like(next_tok, PAD_TOKEN_ID), next_tok).unsqueeze(1)
        valid_mask = torch.cat([valid_mask, (~finished).unsqueeze(1)], dim=1)
        h_step, _ = model.forward_hidden(step_in, kv_cache=kv, attn_valid_mask=valid_mask)
        next_logits = model.compute_logits(h_step)[:, 0, :]

    return [generated[u * group_size : (u + 1) * group_size] for u in range(u_cnt)]


_HARMONY_MSG_RE = re.compile(
    r"(?:<\|start\|>assistant)?\s*to=([^\s<]+)<\|message\|>(.*?)(?=<\|eom\|>|<\|eot\|>|$)",
    re.DOTALL,
)
_ATEM_INVOKE_RE = re.compile(r'<atem:invoke\s+name="([^"]+)">\s*(.*?)\s*</atem:invoke>', re.DOTALL)
_ATEM_PARAM_RE = re.compile(r'<atem:parameter\s+name="([^"]+)">(.*?)</atem:parameter>', re.DOTALL)


def parse_harmony_raw_output(raw_asst_text: str) -> dict[str, Any]:
    """
    Parse decoded Harmony assistant continuation (` to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>...<|eot|>`)
    into `{"reasoning": str, "content": str, "tool_calls": list[dict], "terminated": bool}`.
    """
    terminated = "<|eot|>" in raw_asst_text
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []

    for m in _HARMONY_MSG_RE.finditer(raw_asst_text):
        recip = m.group(1).strip()
        body = m.group(2)
        if recip == "self":
            reasoning_parts.append(body.strip())
        elif recip in ("user", "commentary"):
            content_parts.append(body.strip())
        else:
            # Tool recipient (`to=<func_name>`) with `<atem:function_calls>`
            inv_m = _ATEM_INVOKE_RE.search(body)
            fname = inv_m.group(1).strip() if inv_m else recip
            p_src = inv_m.group(2) if inv_m else body
            args: dict[str, Any] = {}
            for pm in _ATEM_PARAM_RE.finditer(p_src):
                pk = pm.group(1).strip()
                pv = pm.group(2)
                pv_strip = pv.strip()
                if pv_strip in ("true", "false", "null") or pv_strip.startswith(("[", "{")):
                    try:
                        args[pk] = json.loads(pv_strip)
                        continue
                    except Exception:
                        pass
                if re.fullmatch(r"-?\d+", pv_strip):
                    try:
                        args[pk] = int(pv_strip)
                        continue
                    except Exception:
                        pass
                elif re.fullmatch(r"-?\d+\.\d+", pv_strip):
                    try:
                        args[pk] = float(pv_strip)
                        continue
                    except Exception:
                        pass
                args[pk] = pv_strip
            tool_calls.append({
                "id": f"call_{len(tool_calls)}",
                "type": "function",
                "function": {"name": fname, "arguments": json.dumps(args)},
            })

    return {
        "reasoning": "\n".join(reasoning_parts).strip(),
        "content": "\n".join(content_parts).strip(),
        "tool_calls": tool_calls,
        "terminated": terminated,
        "finish_reason": "stop" if terminated else "length",
    }


def reconstruct_glimmer15_full_hf_repo(
    base_model_id_or_dir: str | Path,
    lora_safetensors_paths: list[Path] | Path,
    out_dir: Path,
) -> dict[str, Any]:
    """
    Stream all 12 shards of Pure BF16 `meta-models/Muse-Glimmer-1.5-30B`, fold one or more 416-matrix
    `LoRA` checkpoints additively into BF16 in-flight, preserve all 809 `vision_*` tensors bit-for-bit,
    and copy config/tokenizer/processor files to create a complete standalone `Apache-2.0` HF checkpoint!
    """
    from huggingface_hub import HfApi, hf_hub_download
    from safetensors import safe_open
    from safetensors.torch import save_file

    lora_list = [lora_safetensors_paths] if isinstance(lora_safetensors_paths, Path) else list(lora_safetensors_paths)
    out_dir.mkdir(parents=True, exist_ok=True)
    src_path = Path(base_model_id_or_dir)
    is_local = src_path.is_dir()

    def get_file(fname: str) -> Path:
        if is_local:
            return src_path / fname
        return Path(hf_hub_download(repo_id=str(base_model_id_or_dir), filename=fname))

    if is_local:
        all_files = [p.name for p in src_path.iterdir() if p.is_file()]
    else:
        all_files = HfApi().list_repo_files(str(base_model_id_or_dir), repo_type="model")

    for fn in all_files:
        if not fn.endswith(".safetensors") and not fn.startswith(".git"):
            shutil.copy2(get_file(fn), out_dir / fn)

    idx_data = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: dict[str, str] = idx_data["weight_map"]
    shards = sorted(set(weight_map.values()))

    hf_to_lora_prefix: dict[str, str] = {}
    for mod_prefix in build_glimmer15_surgical_416_map().keys():
        hf_to_lora_prefix[f"model.language_model.{mod_prefix}.weight"] = mod_prefix

    lora_handles = [safe_open(str(lp), framework="pt", device="cpu") for lp in lora_list]
    patched_count = 0
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for shard_name in shards:
        shard_in = get_file(shard_name)
        out_tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(shard_in), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                t = sf.get_tensor(k)
                if k in hf_to_lora_prefix:
                    lp = hf_to_lora_prefix[k]
                    w_upd = t.to(dev, dtype=torch.float32)
                    for lf in lora_handles:
                        la = lf.get_tensor(f"{lp}.lora_A").to(dev, dtype=torch.float32)
                        lb = lf.get_tensor(f"{lp}.lora_B").to(dev, dtype=torch.float32)
                        sc = float(lf.get_tensor(f"{lp}.scale").item())
                        w_upd = w_upd + torch.matmul(lb, la) * sc
                    t = w_upd.to(dtype=torch.bfloat16).cpu().contiguous()
                    patched_count += 1
                out_tensors[k] = t
        save_file(out_tensors, str(out_dir / shard_name))

    assert patched_count == 416, f"Expected 416 patched HF matrices, patched {patched_count}"
    return {"shards": len(shards), "patched_matrices": patched_count, "loras_applied": len(lora_list), "out_dir": str(out_dir)}
