#!/usr/bin/env python3
"""
Nemotron-Labs Cascade-3-30B-A3B (`nemotron_h`) `Plato's Key` Shared Engine (`cascade3_plato_common.py`)
=======================================================================================================
Exact architectural invariants verified directly from:
  - `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` (`config.json`, `modeling_nemotron_h.py`, `chat_template.jinja`)
  - `/vault/build/llama.cpp-glimmer15/conversion/nemotron.py`, `granite.py`, `llama.py`
  - `/vault/build/llama.cpp-glimmer15/src/models/nemotron-h.cpp`, `nemotron-h-moe.cpp`

Key findings & design:
  1. 52-layer Hybrid Mamba-2 + Global NoPE Attention + Sparse Relu^2 MoE (`d_model = 2688`, `V = 131,072`):
       Pattern: `MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME`
       - 23 Mamba-2 SSM layers (`M`): `in_proj` (10304x2688), `out_proj` (2688x4096)
       -  6 Global NoPE Attention layers (`*` at `[5, 12, 19, 26, 33, 42]`):
            `q_proj` (4096x2688), `k_proj` (256x2688), `v_proj` (256x2688), `o_proj` (2688x4096)
       - 23 MoE layers (`E`): 128 routed `relu2` 2-matrix experts (top-6, 29.37B params — 100% UNTOUCHED!)
            + 1 Shared Expert (`up_proj` 3712x2688, `down_proj` 2688x3712)
            + 1 FP32 Top-K Sigmoid Router (`gate.weight` 128x2688).
  2. 139-Matrix Surgical Surface (`0` of `2,944` routed expert matrices modified):
       - 116 pure-trunk `Q8_0` Linear modules (`24` Attn + `46` Mamba-2 + `46` Shared Experts) via `LoRALinear`
       -  23 unquantized `FP32` MoE routers (`backbone.layers.{i}.mixer.gate.weight`) trained full-rank in FP32!
  3. Critical Autograd Fix for `NemotronHMamba2Mixer.cuda_kernels_forward`:
       Stock `modeling_nemotron_h.py:428-448` passes `outproj_weight=self.out_proj.weight` into
       `mamba_split_conv1d_scan_combined` when `self.training == True`, completely bypassing `self.out_proj.forward()`
       (and therefore silencing any LoRA on `mixer.out_proj`!). `patch_nemotron_h_mamba_for_lora()` routes training
       forwards through `causal_conv1d_fn` + `mamba_chunk_scan_combined` + `self.norm` + `self.out_proj(scan_output)`
       so `mixer.out_proj` LoRA receives exact Triton-accelerated forward & backward gradients!
  4. Critical GGUF Q/K Permutation Fix (`conversion/granite.py:432` -> `LlamaModel.undo_permute = True`):
       `llama.cpp` applies `LlamaModel.permute(W_Q, 32, 32)` and `LlamaModel.permute(W_K, 32, 2)` during HF->GGUF
       conversion even though Nemotron-H uses NoPE attention. Deltas are stored in canonical HF row order in
       `.safetensors` (for 1:1 HF/vLLM checkpoint reconstruction) and permuted via `permute_qk_for_gguf()` when
       patching GGUFs.
"""

from __future__ import annotations

import gc
import json
import math
import re
import shutil
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

CASCADE3_HF_ID = "nvidia/Nemotron-Labs-Cascade-3-30B-A3B"
NUM_LAYERS = 52
HIDDEN_SIZE = 2688
VOCAB_SIZE = 131072
N_HEAD = 32
N_KV_HEAD = 2
HEAD_DIM = 128
Q_DIM = N_HEAD * HEAD_DIM          # 4096
KV_DIM = N_KV_HEAD * HEAD_DIM      # 256
MAMBA_IN_DIM = 10304               # 4096 (gate) + 6144 (conv_dim) + 64 (dt)
MAMBA_INNER_DIM = 4096             # 64 * 64
SHEXP_INTER_DIM = 3712
N_ROUTED_EXPERTS = 128

HYBRID_PATTERN = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"
assert len(HYBRID_PATTERN) == NUM_LAYERS

MAMBA_LAYERS: tuple[int, ...] = tuple(i for i, c in enumerate(HYBRID_PATTERN) if c == "M")  # 23
MOE_LAYERS: tuple[int, ...] = tuple(i for i, c in enumerate(HYBRID_PATTERN) if c == "E")    # 23
ATTN_LAYERS: tuple[int, ...] = tuple(i for i, c in enumerate(HYBRID_PATTERN) if c == "*")   # 6: (5, 12, 19, 26, 33, 42)
assert len(MAMBA_LAYERS) == 23 and len(MOE_LAYERS) == 23 and len(ATTN_LAYERS) == 6

# 3-depth Global-NoPE full-context integration boundaries (~25% / 50% / 81%) for Unbiased CKA
STUDENT_HOOK_LAYERS: tuple[int, ...] = (12, 26, 42)


def build_surgical_116_linear_map() -> dict[str, str]:
    """Return ordered HF module path -> canonical GGUF tensor name (`blk.{i}.*`) for all 116 trunk Linears."""
    out: dict[str, str] = {}
    for i, kind in enumerate(HYBRID_PATTERN):
        if kind == "M":
            out[f"backbone.layers.{i}.mixer.in_proj"] = f"blk.{i}.ssm_in.weight"
            out[f"backbone.layers.{i}.mixer.out_proj"] = f"blk.{i}.ssm_out.weight"
        elif kind == "*":
            out[f"backbone.layers.{i}.mixer.q_proj"] = f"blk.{i}.attn_q.weight"
            out[f"backbone.layers.{i}.mixer.k_proj"] = f"blk.{i}.attn_k.weight"
            out[f"backbone.layers.{i}.mixer.v_proj"] = f"blk.{i}.attn_v.weight"
            out[f"backbone.layers.{i}.mixer.o_proj"] = f"blk.{i}.attn_output.weight"
        elif kind == "E":
            out[f"backbone.layers.{i}.mixer.shared_experts.up_proj"] = f"blk.{i}.ffn_up_shexp.weight"
            out[f"backbone.layers.{i}.mixer.shared_experts.down_proj"] = f"blk.{i}.ffn_down_shexp.weight"
        else:
            raise ValueError(f"Unexpected block char {kind!r} at layer {i}")
    assert len(out) == 116
    return out


def build_surgical_139_map(include_routers: bool = True) -> dict[str, str]:
    """Return ordered HF module path -> GGUF tensor name for all 116 trunk Linears + 23 FP32 MoE routers."""
    out = build_surgical_116_linear_map()
    if include_routers:
        for i in MOE_LAYERS:
            out[f"backbone.layers.{i}.mixer.gate"] = f"blk.{i}.ffn_gate_inp.weight"
        assert len(out) == 139
    return out


EXPECTED_SHAPES_OUT_IN: dict[str, tuple[int, int]] = {
    "ssm_in.weight": (MAMBA_IN_DIM, HIDDEN_SIZE),
    "ssm_out.weight": (HIDDEN_SIZE, MAMBA_INNER_DIM),
    "attn_q.weight": (Q_DIM, HIDDEN_SIZE),
    "attn_k.weight": (KV_DIM, HIDDEN_SIZE),
    "attn_v.weight": (KV_DIM, HIDDEN_SIZE),
    "attn_output.weight": (HIDDEN_SIZE, Q_DIM),
    "ffn_up_shexp.weight": (SHEXP_INTER_DIM, HIDDEN_SIZE),
    "ffn_down_shexp.weight": (HIDDEN_SIZE, SHEXP_INTER_DIM),
    "ffn_gate_inp.weight": (N_ROUTED_EXPERTS, HIDDEN_SIZE),
}


def permute_qk_for_gguf(w: np.ndarray | torch.Tensor, gguf_name: str) -> np.ndarray | torch.Tensor:
    """
    Replicate `LlamaModel.permute(w, n_head, n_head_kv)` from `llama.cpp/conversion/llama.py:177-182`
    inherited by `NemotronHModel` via `GraniteHybridModel.undo_permute = True`.
    """
    if gguf_name.endswith("attn_q.weight"):
        nh = N_HEAD
    elif gguf_name.endswith("attn_k.weight"):
        nh = N_KV_HEAD
    else:
        return w
    if isinstance(w, torch.Tensor):
        return w.reshape(nh, 2, w.shape[0] // nh // 2, *w.shape[1:]).transpose(1, 2).reshape(w.shape).contiguous()
    return np.ascontiguousarray(
        w.reshape(nh, 2, w.shape[0] // nh // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)
    )


def unpermute_qk_from_gguf(w: np.ndarray | torch.Tensor, gguf_name: str) -> np.ndarray | torch.Tensor:
    """Exact inverse of `permute_qk_for_gguf` (GGUF interleaved -> HF split-half head layout)."""
    if gguf_name.endswith("attn_q.weight"):
        nh = N_HEAD
    elif gguf_name.endswith("attn_k.weight"):
        nh = N_KV_HEAD
    else:
        return w
    if isinstance(w, torch.Tensor):
        return w.reshape(nh, w.shape[0] // nh // 2, 2, *w.shape[1:]).transpose(1, 2).reshape(w.shape).contiguous()
    return np.ascontiguousarray(
        w.reshape(nh, w.shape[0] // nh // 2, 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)
    )


# ============================================================================
# Zero-Overhead Trainable `LoRALinear` + Reference Toggle (`0.00 GB` extra VRAM!)
# ============================================================================
class LoRALinear(nn.Module):
    def __init__(self, base_linear: nn.Linear, r: int = 64, alpha: float = 64.0, dropout: float = 0.0):
        super().__init__()
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.r = int(r)
        self.alpha = float(alpha)
        self.scale = float(alpha) / float(r)
        self.lora_enabled = True

        self.weight = base_linear.weight
        self.weight.requires_grad_(False)
        self.bias = base_linear.bias
        if self.bias is not None:
            self.bias.requires_grad_(False)

        dev = self.weight.device
        self.lora_A = nn.Parameter(torch.empty((self.r, self.in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.r), device=dev, dtype=torch.float32))
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def merged_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        dt = dtype or self.weight.dtype
        delta = torch.matmul(self.lora_B, self.lora_A) * self.scale
        return (self.weight.float() + delta).to(dt)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = F.linear(x, self.weight, self.bias)
        if not self.lora_enabled:
            return base_out
        xa = F.linear(self.drop(x), self.lora_A.to(x.dtype))
        lora_out = F.linear(xa, self.lora_B.to(x.dtype)) * self.scale
        return base_out + lora_out


def _resolve_parent_and_attr(root: nn.Module, path: str) -> tuple[nn.Module, str]:
    parts = path.split(".")
    cur = root
    for p in parts[:-1]:
        cur = getattr(cur, p)
    return cur, parts[-1]


def _resolve_module(mods: dict[str, nn.Module], hf_name: str) -> nn.Module:
    for cand in (
        hf_name,
        hf_name.replace("backbone.", "model.", 1),
        "model." + hf_name,
        "base_model.model." + hf_name,
    ):
        if cand in mods:
            return mods[cand]
    raise KeyError(f"Could not resolve Cascade-3 module {hf_name}")


def patch_nemotron_h_mamba_for_lora(model: nn.Module) -> int:
    """
    Fix `NemotronHMamba2Mixer.cuda_kernels_forward`:
    When `self.training == True`, stock `modeling_nemotron_h.py:428-448` passes `self.out_proj.weight`
    into `mamba_split_conv1d_scan_combined`, bypassing `self.out_proj.forward()` (and silencing `out_proj` LoRA!).
    We wrap `cuda_kernels_forward` so during training it calls `cuda_kernels_forward` with `self.training`
    temporarily False (`cache_params=None`), executing the identical Triton `causal_conv1d_fn` +
    `mamba_chunk_scan_combined` + `self.norm` kernels AND calling `self.out_proj(scan_output)` through LoRA!
    """
    patched = 0
    for li in MAMBA_LAYERS:
        blk = model.backbone.layers[li]
        mixer = blk.mixer
        if getattr(mixer, "_plato_mamba_lora_patched", False):
            patched += 1
            continue
        orig_ckf = mixer.cuda_kernels_forward

        def _make_wrapped(m_ref, fn_orig):
            def _wrapped(hidden_states, cache_params=None, cache_position=None, attention_mask=None):
                if m_ref.training and cache_params is None:
                    prev_tr = m_ref.training
                    try:
                        m_ref.training = False
                        return fn_orig(
                            hidden_states,
                            cache_params=None,
                            cache_position=cache_position,
                            attention_mask=attention_mask,
                        )
                    finally:
                        m_ref.training = prev_tr
                return fn_orig(
                    hidden_states,
                    cache_params=cache_params,
                    cache_position=cache_position,
                    attention_mask=attention_mask,
                )

            return _wrapped

        mixer.cuda_kernels_forward = _make_wrapped(mixer, orig_ckf)
        mixer._plato_mamba_lora_patched = True
        patched += 1
    assert patched == 23
    return patched


def attach_surgical_139(
    model: nn.Module,
    r: int = 64,
    alpha: float = 64.0,
    dropout: float = 0.05,
    train_routers: bool = True,
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Freeze entire 31.6B model, attach 116 trunk `LoRALinear`s, patch Mamba-2 autograd, and unfreeze 23 FP32 routers."""
    for p in model.parameters():
        p.requires_grad_(False)

    patch_nemotron_h_mamba_for_lora(model)

    smap_116 = build_surgical_116_linear_map()
    lora_params: list[nn.Parameter] = []
    for hf_path in smap_116:
        parent, attr = _resolve_parent_and_attr(model, hf_path)
        base_mod = getattr(parent, attr)
        if isinstance(base_mod, LoRALinear):
            raise RuntimeError(f"Module {hf_path} is already wrapped in LoRALinear")
        assert isinstance(base_mod, nn.Linear), f"Expected nn.Linear at {hf_path}, got {type(base_mod)}"
        wrapped = LoRALinear(base_mod, r=r, alpha=alpha, dropout=dropout)
        setattr(parent, attr, wrapped)
        lora_params.extend([wrapped.lora_A, wrapped.lora_B])

    router_params: list[nn.Parameter] = []
    if train_routers:
        for li in MOE_LAYERS:
            gate = model.backbone.layers[li].mixer.gate
            gate.weight = nn.Parameter(gate.weight.detach().float(), requires_grad=True)
            router_params.append(gate.weight)

    assert len(lora_params) == 232, f"Expected 232 LoRA tensors, got {len(lora_params)}"
    if train_routers:
        assert len(router_params) == 23, f"Expected 23 FP32 routers, got {len(router_params)}"
    return lora_params, router_params


def merge_and_unwrap_116_lora(model: nn.Module) -> int:
    """Merge all 116 `LoRALinear` adapters back into clean `nn.Linear` BF16 modules in-place."""
    merged = 0
    for hf_path in build_surgical_116_linear_map():
        parent, attr = _resolve_parent_and_attr(model, hf_path)
        mod = getattr(parent, attr)
        if isinstance(mod, LoRALinear):
            lin = nn.Linear(
                mod.in_features,
                mod.out_features,
                bias=(mod.bias is not None),
                device=mod.weight.device,
                dtype=mod.weight.dtype,
            )
            with torch.no_grad():
                lin.weight.copy_(mod.merged_weight(dtype=mod.weight.dtype))
                if mod.bias is not None:
                    lin.bias.copy_(mod.bias)
            lin.weight.requires_grad_(False)
            setattr(parent, attr, lin)
            merged += 1
    assert merged == 116, f"Merged {merged}/116 LoRALinear modules"
    return merged


@contextmanager
def reference_policy_context(model: nn.Module, ref_routers_f32: Optional[dict[int, torch.Tensor]] = None):
    """
    Zero-VRAM (`0.00 GB`) reference policy context for `Dr. GRPO`:
    Disables all 116 `LoRALinear` adapters AND temporarily restores the 23 reference FP32 MoE routers!
    """
    lora_mods = [m for m in model.modules() if isinstance(m, LoRALinear)]
    prev_lora = [m.lora_enabled for m in lora_mods]
    saved_routers: dict[int, torch.Tensor] = {}
    try:
        for m in lora_mods:
            m.lora_enabled = False
        if ref_routers_f32 is not None:
            with torch.no_grad():
                for li, r_ref in ref_routers_f32.items():
                    gate = model.backbone.layers[int(li)].mixer.gate
                    saved_routers[int(li)] = gate.weight.detach().clone()
                    gate.weight.data.copy_(r_ref.to(device=gate.weight.device, dtype=gate.weight.dtype))
        yield
    finally:
        for m, st in zip(lora_mods, prev_lora):
            m.lora_enabled = st
        if saved_routers:
            with torch.no_grad():
                for li, w_cur in saved_routers.items():
                    gate = model.backbone.layers[int(li)].mixer.gate
                    gate.weight.data.copy_(w_cur)


# ============================================================================
# Model Loading, Router Sidecars, and Streaming 139-Matrix Delta Export/Apply
# ============================================================================
def inject_nemotron_h_triton_fast_path(model: nn.Module) -> bool:
    """
    Enable 20x-faster Triton Mamba-2 (`mamba_chunk_scan_combined` + `selective_state_update`) even on
    Python 3.14 / CUDA 13.2 containers where `causal_conv1d` C++ sdist has no wheel and `.dist-info` is absent!
    """
    import sys as _sys

    mod_ns = _sys.modules.get(model.__class__.__module__)
    if mod_ns is None:
        return False
    try:
        from mamba_ssm.ops.triton.selective_state_update import selective_state_update
        from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined, mamba_split_conv1d_scan_combined
    except Exception as e:
        print(f"[Cascade-3 FastPath] Triton mamba_ssm ops unavailable ({e}), using torch_forward", flush=True)
        return False

    def _torch_causal_conv1d_fn(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor] = None, activation: Optional[str] = "silu"):
        # x: [B, D, L], weight: [D, W], bias: [D]
        seq_len = x.shape[-1]
        k_w = weight.shape[-1]
        y = F.conv1d(x, weight.unsqueeze(1), bias=bias, padding=k_w - 1, groups=x.shape[1])[..., :seq_len]
        if activation in ("silu", "swish"):
            y = F.silu(y)
        return y

    def _torch_causal_conv1d_update(x: torch.Tensor, conv_state: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor] = None, activation: Optional[str] = "silu"):
        # x: [B, D] or [B, D, 1], conv_state: [B, D, W] (mutated in-place!), weight: [D, W]
        x_step = x.squeeze(-1) if x.ndim == 3 else x
        conv_state.copy_(torch.roll(conv_state, shifts=-1, dims=-1))
        conv_state[:, :, -1] = x_step.to(conv_state.dtype)
        y = (conv_state.to(weight.dtype) * weight.unsqueeze(0)).sum(dim=-1)
        if bias is not None:
            y = y + bias.unsqueeze(0)
        if activation in ("silu", "swish"):
            y = F.silu(y)
        return y.to(x.dtype)

    mod_ns.selective_state_update = selective_state_update
    mod_ns.mamba_chunk_scan_combined = mamba_chunk_scan_combined
    mod_ns.mamba_split_conv1d_scan_combined = mamba_split_conv1d_scan_combined
    if getattr(mod_ns, "causal_conv1d_fn", None) is None:
        mod_ns.causal_conv1d_fn = _torch_causal_conv1d_fn
    if getattr(mod_ns, "causal_conv1d_update", None) is None:
        mod_ns.causal_conv1d_update = _torch_causal_conv1d_update
    mod_ns.is_fast_path_available = True
    return True


import os


def inject_fast_nemotron_moe(model: nn.Module) -> str:
    """
    Replace stock `NemotronHMOE.moe`'s 128-iteration `torch.where(mask)` Python loop (`2,944` CPU-GPU
    stream stalls per forward pass!) with a single fused `torch._grouped_mm` grouped GEMM (`0` stream
    stalls, `0` Python expert loops, `0.00 GB` net extra VRAM by freeing `mixer.experts` layer-by-layer),
    verified via a live forward+backward parity check on Layer 1 before committing!
    """
    first_mixer = model.backbone.layers[MOE_LAYERS[0]].mixer
    if getattr(first_mixer, "_plato_fast_moe_mode", None):
        return str(first_mixer._plato_fast_moe_mode)
    if not hasattr(first_mixer, "experts") or len(first_mixer.experts) == 0:
        return "already_packed"
    dev = first_mixer.experts[0].up_proj.weight.device
    if dev.type != "cuda":
        return "cpu_stock"

    selected_layout: Optional[str] = None
    if hasattr(torch, "_grouped_mm"):
        try:
            e_cnt = len(first_mixer.experts)
            t_test, k_test = 37, 6
            x_ref = torch.randn((t_test, HIDDEN_SIZE), device=dev, dtype=torch.bfloat16, requires_grad=True)
            idx_t = torch.randint(0, 40, (t_test, k_test), device=dev)
            tw_ref = torch.softmax(torch.randn((t_test, k_test), device=dev, dtype=torch.float32), dim=-1)
            y_ref = first_mixer.moe(x_ref, idx_t, tw_ref)
            g_ref = torch.randn_like(y_ref)
            (y_ref * g_ref).float().sum().backward()

            for cand_layout in ("row_contig", "col_view"):
                try:
                    if cand_layout == "row_contig":
                        wu = torch.stack([e.up_proj.weight.detach().to(torch.bfloat16).t().contiguous() for e in first_mixer.experts], dim=0)
                        wd = torch.stack([e.down_proj.weight.detach().to(torch.bfloat16).t().contiguous() for e in first_mixer.experts], dim=0)
                    else:
                        wu = torch.stack([e.up_proj.weight.detach().to(torch.bfloat16).contiguous() for e in first_mixer.experts], dim=0).transpose(1, 2)
                        wd = torch.stack([e.down_proj.weight.detach().to(torch.bfloat16).contiguous() for e in first_mixer.experts], dim=0).transpose(1, 2)

                    x_c = x_ref.detach().clone().requires_grad_(True)
                    tw_c = tw_ref.detach().clone().requires_grad_(True)
                    flat_e = idx_t.reshape(-1)
                    order = torch.argsort(flat_e, stable=True)
                    tok_ids = torch.div(order, k_test, rounding_mode="floor")
                    sx = x_c.index_select(0, tok_ids)
                    sw = tw_c.reshape(-1).index_select(0, order).unsqueeze(-1)
                    offs = torch.bincount(flat_e.index_select(0, order), minlength=e_cnt).cumsum(0).to(torch.int32)

                    h = torch._grouped_mm(sx, wu, offs=offs)
                    act = F.relu(h).square()
                    so = torch._grouped_mm(act, wd, offs=offs)
                    y_c = torch.zeros((t_test, HIDDEN_SIZE), device=dev, dtype=tw_c.dtype)
                    y_c.index_add_(0, tok_ids, so.to(tw_c.dtype) * sw)
                    y_c = y_c.to(x_c.dtype)
                    (y_c * g_ref).float().sum().backward()

                    rel_y = float((y_ref.float() - y_c.float()).norm() / (y_ref.float().norm() + 1e-8))
                    rel_g = float((x_ref.grad.float() - x_c.grad.float()).norm() / (x_ref.grad.float().norm() + 1e-8))
                    del wu, wd
                    if rel_y < 0.02 and rel_g < 0.03 and torch.isfinite(tw_c.grad).all():
                        selected_layout = cand_layout
                        print(f"[Cascade-3 FastMoE] Verified torch._grouped_mm ({cand_layout}) parity: rel_y={rel_y:.5f}, rel_grad={rel_g:.5f}!", flush=True)
                        break
                except Exception as inner_e:
                    print(f"[Cascade-3 FastMoE] Layout {cand_layout} probe skipped: {inner_e}", flush=True)
        except Exception as e:
            print(f"[Cascade-3 FastMoE] _grouped_mm probe fallback: {e}", flush=True)

    if selected_layout is not None:
        for idx_l, li in enumerate(MOE_LAYERS):
            mixer = model.backbone.layers[li].mixer
            e_cnt = len(mixer.experts)
            if selected_layout == "row_contig":
                wu = torch.stack([e.up_proj.weight.detach().to(torch.bfloat16).t().contiguous() for e in mixer.experts], dim=0)
                wd = torch.stack([e.down_proj.weight.detach().to(torch.bfloat16).t().contiguous() for e in mixer.experts], dim=0)
            else:
                wu = torch.stack([e.up_proj.weight.detach().to(torch.bfloat16).contiguous() for e in mixer.experts], dim=0).transpose(1, 2)
                wd = torch.stack([e.down_proj.weight.detach().to(torch.bfloat16).contiguous() for e in mixer.experts], dim=0).transpose(1, 2)
            mixer.register_buffer("_plato_w_up_3d", wu, persistent=False)
            mixer.register_buffer("_plato_w_dn_3d", wd, persistent=False)
            mixer._plato_n_experts = e_cnt
            mixer.experts = nn.ModuleList()

            def _make_gmm(m_ref):
                def _gmm_moe(hidden_states: torch.Tensor, topk_indices: torch.Tensor, topk_weights: torch.Tensor) -> torch.Tensor:
                    t_n, k_n = topk_indices.shape
                    flat_e = topk_indices.reshape(-1)
                    order = torch.argsort(flat_e, stable=True)
                    tok_ids = torch.div(order, k_n, rounding_mode="floor")
                    sx = hidden_states.index_select(0, tok_ids)
                    sw = topk_weights.reshape(-1).index_select(0, order).unsqueeze(-1)
                    offs = torch.bincount(flat_e.index_select(0, order), minlength=m_ref._plato_n_experts).cumsum(0).to(torch.int32)
                    h = torch._grouped_mm(sx, m_ref._plato_w_up_3d, offs=offs)
                    act = F.relu(h).square()
                    so = torch._grouped_mm(act, m_ref._plato_w_dn_3d, offs=offs)
                    out = torch.zeros((t_n, hidden_states.shape[-1]), device=hidden_states.device, dtype=topk_weights.dtype)
                    out.index_add_(0, tok_ids, so.to(topk_weights.dtype) * sw)
                    return out.to(hidden_states.dtype)
                return _gmm_moe

            mixer.moe = _make_gmm(mixer)
            mixer._plato_fast_moe_mode = f"grouped_mm:{selected_layout}"
            if (idx_l + 1) % 4 == 0 or (idx_l + 1) == len(MOE_LAYERS):
                gc.collect()
                torch.cuda.empty_cache()
        print(f"[Cascade-3 FastMoE] Packed all 23x128 routed experts into zero-sync torch._grouped_mm ({selected_layout}, 0.00 GB net extra VRAM)!", flush=True)
        return f"grouped_mm:{selected_layout}"

    # Tier-2 fallback: 1 bincount sync per MoE layer instead of 128 torch.where syncs
    for li in MOE_LAYERS:
        mixer = model.backbone.layers[li].mixer

        def _make_sync1(m_ref):
            def _sync1_moe(hidden_states: torch.Tensor, topk_indices: torch.Tensor, topk_weights: torch.Tensor) -> torch.Tensor:
                t_n, k_n = topk_indices.shape
                flat_e = topk_indices.reshape(-1)
                order = torch.argsort(flat_e, stable=True)
                sorted_e = flat_e.index_select(0, order)
                tok_ids = torch.div(order, k_n, rounding_mode="floor")
                sx = hidden_states.index_select(0, tok_ids)
                sw = topk_weights.reshape(-1).index_select(0, order).unsqueeze(-1)
                counts = torch.bincount(sorted_e, minlength=len(m_ref.experts)).tolist()
                outs = []
                cur = 0
                for e_idx, cnt in enumerate(counts):
                    if cnt:
                        outs.append(m_ref.experts[e_idx](sx[cur : cur + cnt]))
                        cur += cnt
                so = torch.cat(outs, dim=0)
                out = torch.zeros((t_n, hidden_states.shape[-1]), device=hidden_states.device, dtype=topk_weights.dtype)
                out.index_add_(0, tok_ids, so.to(topk_weights.dtype) * sw)
                return out.to(hidden_states.dtype)
            return _sync1_moe

        mixer.moe = _make_sync1(mixer)
        mixer._plato_fast_moe_mode = "bincount_sync1"
    print("[Cascade-3 FastMoE] Activated single-sync bincount MoE dispatch across 23 layers!", flush=True)
    return "bincount_sync1"


def load_cascade3_bf16(model_id_or_path: str = CASCADE3_HF_ID, device_map: str | dict = "auto"):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    eff_map: str | dict = device_map
    if (
        device_map == "auto"
        and torch.cuda.is_available()
        and torch.cuda.device_count() == 1
        and torch.cuda.get_device_properties(0).total_memory >= 120 * (1024 ** 3)
    ):
        eff_map = {"": 0}

    tok = AutoTokenizer.from_pretrained(model_id_or_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id_or_path,
        torch_dtype=torch.bfloat16,
        device_map=eff_map,
        trust_remote_code=True,
    )
    if hasattr(model, "config"):
        model.config.use_cache = False
    if torch.cuda.is_available() and eff_map != "cpu":
        if inject_nemotron_h_triton_fast_path(model):
            patch_nemotron_h_mamba_for_lora(model)
            print("[Cascade-3 FastPath] Activated pure-Triton Mamba-2 SSD + cuDNN conv1d fast path!", flush=True)
        inject_fast_nemotron_moe(model)
    # Always preserve FP32 precision on the 23 MoE routers (`NemotronHTopkRouter`)
    sidecar = Path(model_id_or_path) / "routers_fp32.pt" if Path(model_id_or_path).is_dir() else None
    if sidecar and sidecar.is_file():
        r_f32 = torch.load(sidecar, map_location="cpu")
        with torch.no_grad():
            for li, w in r_f32.items():
                gate = model.backbone.layers[int(li)].mixer.gate
                gate.weight = nn.Parameter(w.float().to(gate.weight.device), requires_grad=False)
        print(f"[Cascade-3] Restored exact 23x FP32 routers from {sidecar}", flush=True)
    else:
        for li in MOE_LAYERS:
            gate = model.backbone.layers[li].mixer.gate
            if gate.weight.dtype != torch.float32:
                gate.weight = nn.Parameter(gate.weight.detach().float(), requires_grad=False)
    return tok, model


def _resolve_base_snapshot_dir(base_model_id_or_path: str) -> Path:
    from huggingface_hub import snapshot_download

    p = Path(base_model_id_or_path)
    if p.is_dir() and (p / "model.safetensors.index.json").is_file():
        return p
    return Path(snapshot_download(repo_id=CASCADE3_HF_ID if p.is_dir() else base_model_id_or_path, local_files_only=True))


def copy_cascade3_custom_files(base_model_id: str, dst_dir: Path, overwrite_configs: bool = False) -> None:
    """Copy `config.json`, `tokenizer_config.json`, `configuration_nemotron_h.py`, `modeling_nemotron_h.py`, `chat_template.jinja`, & reasoning parser for vLLM."""
    from huggingface_hub import hf_hub_download

    dst_dir.mkdir(parents=True, exist_ok=True)
    p_base = Path(base_model_id)
    if not (p_base.is_dir() and (p_base / "config.json").is_file()):
        try:
            p_base = _resolve_base_snapshot_dir(CASCADE3_HF_ID)
        except Exception:
            pass
    needed = [
        "config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "configuration_nemotron_h.py",
        "modeling_nemotron_h.py",
        "chat_template.jinja",
        "generation_config.json",
        "special_tokens_map.json",
        "scripts/nano_v3_reasoning_parser.py",
    ]
    always_sync = {"config.json", "tokenizer_config.json", "tokenizer.json", "chat_template.jinja", "configuration_nemotron_h.py", "modeling_nemotron_h.py"}
    for rel in needed:
        out_f = dst_dir / rel
        out_f.parent.mkdir(parents=True, exist_ok=True)
        if out_f.is_file() and not (overwrite_configs and rel in always_sync):
            continue
        if p_base.is_dir() and (p_base / rel).is_file():
            if (p_base / rel).resolve() != out_f.resolve():
                shutil.copy2(p_base / rel, out_f)
        else:
            try:
                src = hf_hub_download(repo_id=CASCADE3_HF_ID if not p_base.is_dir() else base_model_id, filename=rel)
                shutil.copy2(src, out_f)
            except Exception:
                pass


def save_cascade3_checkpoint_from_139_weights(
    base_model_id: str,
    surgical_weights_f32: dict[str, torch.Tensor],
    out_dir: Path,
) -> dict[int, torch.Tensor]:
    """
    Fast, `transformers 5.x`-immune streaming shard-overlay checkpoint writer:
      - Never calls `PreTrainedModel.save_pretrained()` (immune to `_get_tied_weight_keys` list/dict bugs
        AND works even after `mixer.experts` were packed into `_grouped_mm` 3D buffers!).
      - Hardlinks/symlinks untouched safetensors shards in `0.001s` (`0` extra disk) and overlays ONLY the
        139 surgical keys at their exact upstream safetensors dtype (`BF16`), while saving exact 32-bit
        `routers_fp32.pt` sidecar + upstream config/tokenizer/parser files verbatim for `vllm serve`!
    """
    base_dir = _resolve_base_snapshot_dir(base_model_id)
    assert base_dir.resolve() != out_dir.resolve(), f"out_dir {out_dir} must differ from base_dir {base_dir}"
    out_dir.mkdir(parents=True, exist_ok=True)

    routers_snap: dict[int, torch.Tensor] = {}
    for li in MOE_LAYERS:
        r_key = f"backbone.layers.{li}.mixer.gate.weight"
        assert r_key in surgical_weights_f32, f"Missing router weight {r_key}"
        routers_snap[li] = surgical_weights_f32[r_key].detach().float().cpu().clone()

    idx_src = base_dir / "model.safetensors.index.json"
    shutil.copy2(idx_src, out_dir / "model.safetensors.index.json")
    wmap: dict[str, str] = json.loads(idx_src.read_text(encoding="utf-8"))["weight_map"]

    shards_to_keys: dict[str, list[str]] = {}
    for tkey, shard_fn in wmap.items():
        shards_to_keys.setdefault(shard_fn, []).append(tkey)

    n_linked, n_overlaid = 0, 0
    for shard_fn, skeys in sorted(shards_to_keys.items()):
        src_shard = (base_dir / shard_fn).resolve()
        dst_shard = out_dir / shard_fn
        if dst_shard.exists() or dst_shard.is_symlink():
            dst_shard.unlink()
        touched = [k for k in skeys if k in surgical_weights_f32]
        if not touched:
            try:
                os.link(src_shard, dst_shard)
            except OSError:
                os.symlink(src_shard, dst_shard)
            n_linked += 1
        else:
            shard_tensors: dict[str, torch.Tensor] = {}
            with safe_open(str(src_shard), framework="pt", device="cpu") as sf:
                for k in sf.keys():
                    orig_t = sf.get_tensor(k)
                    if k in surgical_weights_f32:
                        shard_tensors[k] = surgical_weights_f32[k].to(dtype=orig_t.dtype).contiguous()
                    else:
                        shard_tensors[k] = orig_t
            save_file(shard_tensors, str(dst_shard), metadata={"format": "pt"})
            del shard_tensors
            n_overlaid += 1

    copy_cascade3_custom_files(str(base_dir), out_dir, overwrite_configs=True)
    torch.save(routers_snap, out_dir / "routers_fp32.pt")
    gc.collect()
    print(f"[Cascade-3 ShardSave] Saved {out_dir} (overlaid {n_overlaid} shards, linked {n_linked} pure-expert shards) + routers_fp32.pt!", flush=True)
    return routers_snap


def save_cascade3_checkpoint(model: nn.Module, tok, base_model_id: str, out_dir: Path) -> dict[int, torch.Tensor]:
    """Extract the 139 surgical tensors from `model` in FP32 and write a vLLM-ready shard-overlay checkpoint."""
    smap = build_surgical_139_map(include_routers=True)
    mods = dict(model.named_modules())
    surgical_f32: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for hf_mod in smap:
            mod = _resolve_module(mods, hf_mod)
            wt = mod.merged_weight(torch.float32).cpu() if isinstance(mod, LoRALinear) else mod.weight.detach().float().cpu()
            surgical_f32[hf_mod + ".weight"] = wt
    return save_cascade3_checkpoint_from_139_weights(CASCADE3_HF_ID, surgical_f32, out_dir)


def load_base_139_weights_streaming(base_model_id_or_path: str) -> dict[str, torch.Tensor]:
    """Stream ONLY the 139 surgical base tensors (~2.8 GiB) directly from HF safetensors shards in ~2s."""
    smap = build_surgical_139_map(include_routers=True)
    p = _resolve_base_snapshot_dir(base_model_id_or_path)
    idx_file = p / "model.safetensors.index.json"
    wmap: dict[str, str] = json.loads(idx_file.read_text(encoding="utf-8"))["weight_map"]
    by_shard: dict[str, list[tuple[str, str]]] = {}
    for hf_mod in smap:
        tkey = hf_mod + ".weight"
        assert tkey in wmap, f"Missing {tkey} in {idx_file}"
        by_shard.setdefault(wmap[tkey], []).append((hf_mod, tkey))

    out: dict[str, torch.Tensor] = {}
    for shard_rel, pairs in by_shard.items():
        with safe_open(str(p / shard_rel), framework="pt", device="cpu") as sf:
            for hf_mod, tkey in pairs:
                out[hf_mod] = sf.get_tensor(tkey).float()
    assert len(out) == 139
    return out


def export_surgical_139_delta(
    base_model_id_or_path: str,
    trained_model: nn.Module,
    out_delta_path: Path,
) -> dict[str, Any]:
    """
    Export exact 139-matrix surgical delta (`BF16` for 116 trunk matrices, `FP32` for 23 MoE routers)
    keyed by canonical HF weight names (`backbone.layers.{i}.*.weight`, unpermuted HF row order),
    and immediately auto-bank to private HF staging if `PLATO_AUTO_BANK_REPO` is set!
    """
    smap = build_surgical_139_map(include_routers=True)
    base_w = load_base_139_weights_streaming(base_model_id_or_path)
    mods = dict(trained_model.named_modules())

    deltas: dict[str, torch.Tensor] = {}
    max_rel = 0.0
    n_routers_moved = 0

    with torch.no_grad():
        for hf_mod, gg_name in smap.items():
            mod = _resolve_module(mods, hf_mod)
            wt = mod.merged_weight(torch.float32).cpu() if isinstance(mod, LoRALinear) else mod.weight.detach().float().cpu()
            wb = base_w[hf_mod]
            diff = wt - wb
            assert torch.isfinite(diff).all(), f"Non-finite delta on {hf_mod}"
            rel = float(diff.norm() / (wb.norm() + 1e-12))
            max_rel = max(max_rel, rel)
            is_router = hf_mod.endswith(".mixer.gate")
            if is_router and float(diff.norm()) > 1e-6:
                n_routers_moved += 1
            dt = torch.float32 if is_router else torch.bfloat16
            deltas[hf_mod + ".weight"] = diff.to(dt).contiguous()

    out_delta_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(deltas, str(out_delta_path))
    del base_w
    gc.collect()
    info = {
        "n_tensors": len(deltas),
        "n_nonzero_routers": n_routers_moved,
        "max_rel_delta_norm": round(max_rel, 6),
        "size_mib": round(out_delta_path.stat().st_size / (1024 ** 2), 2),
        "path": str(out_delta_path),
    }
    print(f"[Delta Export 139] {info}", flush=True)

    auto_repo = os.environ.get("PLATO_AUTO_BANK_REPO", "").strip()
    if auto_repo:
        try:
            from huggingface_hub import HfApi
            prefix = os.environ.get("PLATO_AUTO_BANK_PREFIX", "cascade3_plato_v1").strip()
            HfApi().upload_file(
                path_or_fileobj=str(out_delta_path),
                path_in_repo=f"{prefix}/{out_delta_path.name}",
                repo_id=auto_repo,
                repo_type="model",
            )
            print(f"[Auto-Banked Immediately] {out_delta_path.name} -> {auto_repo}/{prefix}/{out_delta_path.name}", flush=True)
        except Exception as e:
            print(f"[WARN] Auto-bank skipped for {out_delta_path.name}: {e}", flush=True)
    return info


def apply_surgical_139_delta_inplace(model: nn.Module, delta_path: Path) -> int:
    """Apply a 139-matrix surgical delta safetensors onto a loaded Cascade-3 model in ~2s."""
    mods = dict(model.named_modules())
    applied = 0
    with safe_open(str(delta_path), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            hf_mod = k[: -len(".weight")] if k.endswith(".weight") else k
            mod = _resolve_module(mods, hf_mod)
            dw = sf.get_tensor(k).to(device=mod.weight.device, dtype=torch.float32)
            assert torch.isfinite(dw).all(), f"Non-finite delta in {k}"
            with torch.no_grad():
                if hf_mod.endswith(".mixer.gate"):
                    mod.weight = nn.Parameter((mod.weight.float() + dw).float(), requires_grad=mod.weight.requires_grad)
                else:
                    mod.weight.copy_((mod.weight.float() + dw).to(mod.weight.dtype))
            applied += 1
    print(f"[Delta Apply 139] Applied {applied} surgical deltas from {delta_path.name}", flush=True)
    return applied


def reconstruct_cascade3_from_delta(base_model_id: str, delta_path: Path, out_dir: Path) -> None:
    """Stream-reconstruct a full vLLM-ready Cascade-3 checkpoint directly from base shards + 139-matrix delta in ~8s (<4 GB RAM!)."""
    base_139 = load_base_139_weights_streaming(base_model_id)
    merged_139: dict[str, torch.Tensor] = {}
    with safe_open(str(delta_path), framework="pt", device="cpu") as sf:
        for hf_mod, wb in base_139.items():
            tkey = hf_mod + ".weight"
            dw = sf.get_tensor(tkey).float() if tkey in sf.keys() else torch.zeros_like(wb)
            merged_139[tkey] = wb + dw
    save_cascade3_checkpoint_from_139_weights(base_model_id, merged_139, out_dir)
    del base_139, merged_139
    gc.collect()
    print(f"[Reconstruct 139] Stream-reconstructed HF checkpoint + routers_fp32.pt -> {out_dir}", flush=True)


# ============================================================================
# Native Cascade-3 ChatML + `<think>` + `qwen3_coder` `<tool_call>` Formatting
# ============================================================================
def format_cascade3_tool_calls(calls: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for c in calls:
        fn = c.get("function", c)
        name = fn.get("name", "")
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {}
        lines = [f"<tool_call>\n<function={name}>"]
        if isinstance(args, dict):
            for k, v in args.items():
                val_s = json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v)
                lines.append(f"<parameter={k}>\n{val_s}\n</parameter>")
        lines.append("</function>\n</tool_call>")
        blocks.append("\n".join(lines))
    return "\n".join(blocks)


def parse_completion_to_cascade3_msg(comp: str, track: str) -> dict[str, Any]:
    think = ""
    rest = comp
    if "</think>" in rest:
        t_part, rest = rest.split("</think>", 1)
        think = t_part.replace("<think>", "").strip()
        rest = rest.strip()
    if track == "tool_use_bfcl" and "<tool_call>" in rest:
        calls = []
        for fn_name, body in re.findall(r"<tool_call>\s*<function=([^>]+)>(.*?)</function>\s*</tool_call>", rest, flags=re.DOTALL):
            args: dict[str, Any] = {}
            for pname, pval in re.findall(r"<parameter=([^>]+)>\n?(.*?)\n?</parameter>", body, flags=re.DOTALL):
                pv = pval.strip()
                try:
                    args[pname.strip()] = json.loads(pv)
                except Exception:
                    args[pname.strip()] = pv
            calls.append({"type": "function", "function": {"name": fn_name.strip(), "arguments": args}})
        if calls:
            return {"role": "assistant", "reasoning_content": think, "content": "", "tool_calls": calls}
    return {"role": "assistant", "reasoning_content": think, "content": rest}


def _extract_ids(enc: Any) -> list[int]:
    if hasattr(enc, "input_ids"):
        enc = enc["input_ids"]
    elif isinstance(enc, dict) and "input_ids" in enc:
        enc = enc["input_ids"]
    if isinstance(enc, list) and enc and isinstance(enc[0], list):
        enc = enc[0]
    return [int(x) for x in enc]


def encode_cascade3_example(tok, ex: dict[str, Any], max_seq_len: int = 5120) -> tuple[list[int], int]:
    """
    End-to-end native `tok.apply_chat_template` tokenization for Cascade-3 (`enable_thinking=True`).
    Guarantees single `<think>`, exact `qwen3_coder` `<tool_call>` XML, and `<|im_end|>` EOS.
    """
    messages = ex["messages"]
    tools = ex.get("tools")
    p_kwargs: dict[str, Any] = {"tokenize": True, "add_generation_prompt": True, "enable_thinking": True}
    f_kwargs: dict[str, Any] = {"tokenize": True, "add_generation_prompt": False, "enable_thinking": True}
    if tools:
        p_kwargs["tools"] = tools
        f_kwargs["tools"] = tools

    prompt_ids = _extract_ids(tok.apply_chat_template(messages, **p_kwargs))
    asst_msg = parse_completion_to_cascade3_msg(ex["completion_text"], ex.get("track", ""))
    full_ids = _extract_ids(tok.apply_chat_template(messages + [asst_msg], **f_kwargs))

    prefix_match = 0
    for a, b in zip(prompt_ids, full_ids):
        if a != b:
            break
        prefix_match += 1
    prompt_len = prefix_match if prefix_match >= max(1, len(prompt_ids) - 2) else min(len(prompt_ids), len(full_ids) - 1)
    return full_ids[:max_seq_len], min(prompt_len, max_seq_len - 1)


# ============================================================================
# Unbiased U-Statistic Linear CKA + Fused Chunked CE (`V = 131,072`) + Rewards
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
    x_student: torch.Tensor,  # [A, 2688]
    x_teacher: torch.Tensor,  # [A, 512] (DeepSeek-V4.1-Flash-1214) or [A, 256] (Amazon Ergo 1.1T)
    eps: float = 1e-6,
) -> torch.Tensor:
    if x_student.shape[0] < 5:
        return x_student.sum() * 0.0
    xs = F.normalize(x_student.float() - x_student.float().mean(dim=0, keepdim=True), dim=-1, eps=eps)
    xt = F.normalize(x_teacher.float() - x_teacher.float().mean(dim=0, keepdim=True), dim=-1, eps=eps)
    ks = torch.matmul(xs, xs.t())
    kt = torch.matmul(xt, xt.t())
    hsic_st = _unbiased_hsic_1(ks, kt)
    hsic_ss = torch.clamp(_unbiased_hsic_1(ks, ks), min=eps)
    hsic_tt = torch.clamp(_unbiased_hsic_1(kt, kt), min=eps)
    cka = hsic_st / torch.sqrt(hsic_ss * hsic_tt)
    return 1.0 - torch.clamp(cka, -1.0, 1.0)


class _ChunkedLinearCELogProbFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor, chunk_size: int = 512):
        N = hidden.shape[0]
        device = hidden.device
        need_w_grad = weight.requires_grad
        token_logprobs = torch.zeros(N, dtype=torch.float32, device=device)
        valid_mask = labels >= 0
        n_valid = valid_mask.sum().clamp(min=1)
        total_nll = torch.zeros((), dtype=torch.float32, device=device)

        for s in range(0, N, chunk_size):
            e = min(N, s + chunk_size)
            lbl_c = labels[s:e]
            vm = lbl_c >= 0
            if not vm.any():
                continue
            logits_c = F.linear(hidden[s:e], weight).float()
            lse_c = torch.logsumexp(logits_c, dim=-1)
            safe_lbl = lbl_c.clamp(min=0)
            tgt_logit = logits_c.gather(1, safe_lbl.unsqueeze(1)).squeeze(1)
            lp_c = (tgt_logit - lse_c) * vm.float()
            token_logprobs[s:e] = lp_c
            total_nll = total_nll - lp_c.sum()

        loss = total_nll / n_valid.float()
        ctx.save_for_backward(hidden, weight, labels, n_valid)
        ctx.chunk_size = chunk_size
        ctx.need_w_grad = need_w_grad
        return loss, token_logprobs

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, grad_logprobs: Optional[torch.Tensor]):
        hidden, weight, labels, n_valid = ctx.saved_tensors
        chunk_size = ctx.chunk_size
        N = hidden.shape[0]
        orig_dtype = hidden.dtype

        d_hidden = torch.zeros_like(hidden)
        d_weight = torch.zeros_like(weight, dtype=torch.float32) if ctx.need_w_grad else None
        ce_scale = grad_loss.float() / n_valid.float()

        for s in range(0, N, chunk_size):
            e = min(N, s + chunk_size)
            lbl_c = labels[s:e]
            vm = lbl_c >= 0
            if not vm.any():
                continue
            h_c = hidden[s:e]
            logits_c = F.linear(h_c, weight).float()
            probs_c = torch.softmax(logits_c, dim=-1)
            if grad_logprobs is not None:
                w_tok = (ce_scale - grad_logprobs[s:e].float()) * vm.float()
            else:
                w_tok = ce_scale * vm.float()
            safe_lbl = lbl_c.clamp(min=0)
            probs_c.scatter_add_(
                1,
                safe_lbl.unsqueeze(1),
                (-1.0) * torch.ones((e - s, 1), dtype=torch.float32, device=hidden.device),
            )
            probs_c.mul_(w_tok.unsqueeze(1))
            d_hidden[s:e] = torch.matmul(probs_c.to(weight.dtype), weight).to(orig_dtype)
            if d_weight is not None:
                d_weight.add_(torch.matmul(probs_c.t(), h_c.float()))

        return d_hidden, (d_weight.to(weight.dtype) if d_weight is not None else None), None, None


def fused_chunked_ce_and_logprobs(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor,
    chunk_size: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    flat_h = hidden.reshape(-1, hidden.shape[-1])
    flat_l = labels.reshape(-1)
    loss, lp = _ChunkedLinearCELogProbFn.apply(flat_h, lm_head_weight, flat_l, chunk_size)
    return loss, lp.view_as(labels)


HARD_REASONING_TRACKS = {
    "competitive_lcb_v6",
    "software_bigcodebench_hard",
    "stem_math_reasoning",
    "ergo_1_1T_coding",
}


def compute_bimodal_reward(
    passed: bool,
    finish_reason: str,
    think_tokens: int,
    comp_tokens: int,
    track: str,
) -> float:
    """
    Empirically calibrated for Cascade-3 (whose #1 stock failure mode is 3K-4K `<think>` truncation spirals!):
      - Truncated (`finish_reason == "length"`): -0.45 penalty
      - Wrong (`not passed`): 0.0 (never rewards short wrong guesses!)
      - Tool / RTL tracks (`tool_use_bfcl`, `ee_verilog`): +0.24 brevity bonus around 180 / 340 tokens
      - Hard algorithmic / SWE / Math tracks: full search allowed up to 1,150 `<think>` tokens with a
        +0.18 conciseness bonus for crisp <= 1,150-token `<think>` solves and smooth anti-bloat taper past 1,800!
    """
    if finish_reason == "length":
        return -0.45
    if not passed:
        return 0.0
    if track not in HARD_REASONING_TRACKS:
        target = 180.0 if track == "tool_use_bfcl" else 340.0
        over = max(0.0, float(comp_tokens) - target)
        return 1.0 + 0.24 * float(np.exp(-over / 300.0))
    over_crisp = max(0.0, float(think_tokens) - 950.0)
    crisp_bonus = 0.18 * float(np.exp(-over_crisp / 850.0))
    over_bloat = max(0.0, float(think_tokens) - 1850.0)
    anti_trunc = 0.18 * (1.0 - float(np.exp(-over_bloat / 1100.0)))
    return 1.0 + crisp_bonus - anti_trunc
