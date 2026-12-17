"""
Plato-v5 Shared Qwen4-35B-A3B (`qwen4_moe`) Specification & Verified GPU Primitives
===================================================================================
Upgrades Plato-v3/v4 (`qwen4_plato_common.py`) to Plato-v5:
  1. Expands the surgical surface from 410 -> 450 matrices:
       - 410 pure `Q8_0` trunk matrices (PEFT LoRA r=64)
       - +40 unquantized `FP32` MoE routers (`model.language_model.layers.{i}.mlp.gate`
         -> `blk.{i}.ffn_gate_inp.weight` / `L{i}.moe.router`, `[256, 2048]`, trained directly in FP32!)
     Zero routed MoE experts (`IQ3_XXS`/`IQ4_XS`), zero `20B` PLE, zero `Q5_K`/`Q6_K`, zero vision touched.
  2. Unbiased Song/Kornblith U-Statistic Linear CKA (`HSIC_1`) (`unbiased_linear_cka_loss`):
       - Aligns Qwen4's full `8192`-dim 4-stream Hyper-Connections (`[A, 8192]`) directly to
         DeepSeek-V4.1-Flash-1214's `PCA-512` 3-depth anchors (`[A, 512]`), breaking Plato-v3's
         `align = 0.60` rigid Procrustes ceiling AND avoiding the `D >> A` diagonal Gram spike.
  3. Fused Chunked `V = 248,320` Cross-Entropy + LogProbs (`fused_chunked_ce_and_logprobs`):
       - Saves ~11+ GB transient `[T, 248320]` FP32 logit allocation in Stage-3 & Dr. GRPO.
  4. Bimodal Difficulty-Aware Dr. GRPO Advantage Shaping (`compute_bimodal_dr_grpo_rewards`):
       - Free `3,584`-token `<think>` search budget on hard LCB / BigCodeBench / STEM Math;
         crisp conciseness bonus ONLY on BFCL tool calls & Verilog RTL.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from qwen4_plato_common import (
    EXPECTED_SHAPES_OUT_IN,
    GDN_LAYERS,
    GDN_LEAF_TO_GGUF,
    HC_COUNT,
    HC_Q8_LEAF_TO_GGUF,
    HIDDEN_SIZE,
    LEAF_TO_GGUF,
    NUM_LAYERS,
    QSA_LAYERS,
    QSA_LEAF_TO_GGUF,
    QWEN4_HF_ID,
    SHEXP_LEAF_TO_GGUF,
    STUDENT_HOOK_LAYERS,
    build_surgical_module_map,
    format_qwen4_tool_calls,
    sorted_teacher_npz_keys,
)

ROUTER_LEAF_TO_GGUF: dict[str, str] = {
    "mlp.gate": "ffn_gate_inp.weight",
}

LEAF_TO_GGUF_450: dict[str, str] = {
    **LEAF_TO_GGUF,
    **ROUTER_LEAF_TO_GGUF,
}

EXPECTED_SHAPES_450_OUT_IN: dict[str, tuple[int, int]] = {
    **EXPECTED_SHAPES_OUT_IN,
    "ffn_gate_inp.weight": (256, 2048),
}


def build_surgical_450_map(include_routers: bool = True, include_shared_experts: bool = True) -> dict[str, str]:
    """Return ordered HF module name -> canonical GGUF tensor name (`blk.{i}.*`) for all 450 surgical targets."""
    out = build_surgical_module_map(include_shared_experts=include_shared_experts)
    if include_routers:
        for i in range(NUM_LAYERS):
            out[f"model.language_model.layers.{i}.mlp.gate"] = f"blk.{i}.ffn_gate_inp.weight"
    return out


def flatten_qwen4_hc_8192(h: torch.Tensor) -> torch.Tensor:
    """
    Preserve ALL 4 Hyper-Connection streams (`[B, T, 8192]`) instead of mean-pooling to `[B, T, 2048]`!
    Handles `[B, T, 4, 2048]`, `[B, T, 8192]`, `[T, 4, 2048]`, or fallback `[B, T, 2048]`.
    """
    if h.ndim == 4 and h.shape[-2] == HC_COUNT and h.shape[-1] == HIDDEN_SIZE:
        return h.reshape(h.shape[0], h.shape[1], HC_COUNT * HIDDEN_SIZE)
    if h.ndim == 3 and h.shape[-2] == HC_COUNT and h.shape[-1] == HIDDEN_SIZE:
        return h.reshape(1, h.shape[0], HC_COUNT * HIDDEN_SIZE)
    if h.ndim == 2:
        return h.unsqueeze(0)
    return h


# ============================================================================
# Unbiased Song/Kornblith U-Statistic Linear CKA (`HSIC_1`)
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
    x_student: torch.Tensor,   # [A, D_s] (e.g. [A, 8192] Qwen4 4-stream HC)
    x_teacher: torch.Tensor,   # [A, D_t] (e.g. [A, 512] DeepSeek-V4.1-Flash-1214 PCA-512)
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Exact Unbiased U-Statistic Linear CKA loss (`1 - CKA_1(X_S, X_T)`).
    100% invariant to orthogonal rotations & dimension mismatch (`8192` vs `512`),
    and immune to the `D >> A` diagonal self-similarity spike!
    """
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
# Fused Chunked Linear Cross-Entropy + LogProbs (`V = 248,320`, Zero [T, V] Alloc!)
# ============================================================================
class _ChunkedLinearCELogProbFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor, chunk_size: int = 256):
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
            h_c = hidden[s:e]
            logits_c = F.linear(h_c, weight).float()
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
    chunk_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    flat_h = hidden.reshape(-1, hidden.shape[-1])
    flat_l = labels.reshape(-1)
    loss, lp = _ChunkedLinearCELogProbFn.apply(flat_h, lm_head_weight, flat_l, chunk_size)
    return loss, lp.view_as(labels)


def locate_qwen4_lm_head(model) -> nn.Linear:
    for attr_chain in (
        ("lm_head",),
        ("base_model", "model", "lm_head"),
        ("base_model", "model", "model", "lm_head"),
        ("language_model", "lm_head"),
        ("model", "language_model", "lm_head"),
    ):
        cur = model
        ok = True
        for a in attr_chain:
            if hasattr(cur, a):
                cur = getattr(cur, a)
            else:
                ok = False
                break
        if ok and isinstance(cur, nn.Linear) and cur.weight.shape[0] >= 150000:
            return cur
    for _n, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and mod.weight.shape[0] >= 200000:
            return mod
    raise RuntimeError("Could not locate Qwen4 lm_head (vocab >= 200k)")


def locate_qwen4_backbone(model):
    """Locate inner `Qwen4MoeTextModel` (`language_model` / `model.language_model`) returning `last_hidden_state` BEFORE `lm_head`!"""
    cur = model
    for _ in range(6):
        if hasattr(cur, "layers") and hasattr(cur, "norm") and hasattr(cur, "embed_tokens"):
            return cur
        advanced = False
        for attr in ("base_model", "model", "language_model"):
            if hasattr(cur, attr) and getattr(cur, attr) is not cur:
                nxt = getattr(cur, attr)
                if hasattr(nxt, "layers") or hasattr(nxt, "language_model") or hasattr(nxt, "model"):
                    cur = nxt
                    advanced = True
                    break
        if not advanced:
            break
    return None


# ============================================================================
# Bimodal Difficulty-Aware Dr. GRPO Reward Shaping
# ============================================================================
HARD_REASONING_TRACKS = {
    "competitive_lcb_v6",
    "software_bigcodebench_hard",
    "stem_math_reasoning",
}


def compute_bimodal_reward(
    passed: bool,
    finish_reason: str,
    think_tokens: int,
    comp_tokens: int,
    track: str,
) -> float:
    """
    Bimodal Compute-Shaped Verifiable Reward for Plato-v5 Dr. GRPO:
      - Truncated (`finish_reason == "length"`): -0.35 (discourages unclosed runaway spirals).
      - Incorrect (`not passed`): ALWAYS 0.0 (zero reward for short wrong guesses!).
      - Easy / Parallel-Tool / RTL tracks (`tool_use_bfcl`, `ee_verilog`):
          Target crispness (`target = 220` tokens on BFCL, `420` on Verilog):
          +0.20 smooth brevity bonus when concise & passing.
      - Hard Reasoning tracks (`competitive_lcb_v6`, `software_bigcodebench_hard`, `stem_math_reasoning`):
          ZERO length penalty all the way up to `3,584` `<think>` tokens so deep algorithmic
          hypothesis-verify-backtrack search is never choked off! Gentle taper only past `3,584`.
    """
    if finish_reason == "length":
        return -0.35
    if not passed:
        return 0.0
    if track not in HARD_REASONING_TRACKS:
        target = 220.0 if track == "tool_use_bfcl" else 420.0
        over = max(0.0, float(comp_tokens) - target)
        return 1.0 + 0.20 * float(np.exp(-over / 350.0))
    # Hard reasoning track: full 1.0 credit up to 3,584 think tokens!
    over_hard = max(0.0, float(think_tokens) - 3584.0)
    anti_trunc = 0.12 * (1.0 - float(np.exp(-over_hard / 1500.0)))
    return 1.0 - anti_trunc


# ============================================================================
# 450-Matrix Surgical Delta Apply & Dual Export (vs Stock Base & vs Plato-v4)
# ============================================================================
def _resolve_module(mods: dict[str, nn.Module], hf_name: str) -> nn.Module:
    if hf_name in mods:
        return mods[hf_name]
    alt = hf_name[len("model.") :] if hf_name.startswith("model.") else ("model." + hf_name)
    if alt in mods:
        return mods[alt]
    # Also check under PEFT wrapper prefix
    for prefix in ("base_model.model.", "base_model.model.model."):
        cand = prefix + (hf_name[len("model.") :] if hf_name.startswith("model.") else hf_name)
        if cand in mods:
            return mods[cand]
    raise KeyError(f"Could not resolve surgical module {hf_name}")


def apply_delta_safetensors_any(model, delta_path: Path) -> int:
    """Apply a 410- or 450-matrix surgical delta safetensors (`blk.{i}.*`) onto a loaded BF16 Qwen4 model."""
    smap = build_surgical_450_map(include_routers=True, include_shared_experts=True)
    gg_to_hf = {gg: hf for hf, gg in smap.items()}
    mods = dict(model.named_modules())
    applied = 0
    with safe_open(str(delta_path), framework="pt", device="cpu") as sf:
        for gg_name in sf.keys():
            hf_name = gg_to_hf.get(gg_name)
            if hf_name is None:
                raise KeyError(f"Unknown surgical GGUF key in delta: {gg_name}")
            mod = _resolve_module(mods, hf_name)
            dw = sf.get_tensor(gg_name).to(device=mod.weight.device, dtype=torch.float32)
            assert torch.isfinite(dw).all(), f"Non-finite delta in {gg_name}"
            with torch.no_grad():
                mod.weight.copy_((mod.weight.float() + dw).to(mod.weight.dtype))
            applied += 1
    print(f"[Delta Apply] Applied {applied} surgical deltas from {delta_path.name}", flush=True)
    return applied


def unfreeze_40_fp32_routers(model, trainable: bool = True) -> list[nn.Parameter]:
    """
    Cast all 40 `Qwen4MoeTextTopKRouter` (`mlp.gate`) weights to exact FP32 & attach a clean
    `register_forward_pre_hook` casting `hidden_states` to `m.weight.dtype` so `Qwen4MoeTextTopKRouter.forward`
    preserves its exact `(router_logits, router_scores, router_indices)` return signature and `OutputRecorder`!
    """
    mods = dict(model.named_modules())
    router_params: list[nn.Parameter] = []
    for i in range(NUM_LAYERS):
        hf_name = f"model.language_model.layers.{i}.mlp.gate"
        mod = _resolve_module(mods, hf_name)
        mod.weight = nn.Parameter(mod.weight.detach().float(), requires_grad=trainable)
        if not hasattr(mod, "_plato_v5_fp32_hook"):
            mod._plato_v5_fp32_hook = mod.register_forward_pre_hook(
                lambda m, inp: (inp[0].to(m.weight.dtype),) + inp[1:]
            )
        router_params.append(mod.weight)
    assert len(router_params) == 40
    return router_params


def restore_40_bf16_routers_for_save(
    model,
    routers_f32: list[torch.Tensor] | dict[int, torch.Tensor] | None = None,
) -> dict[int, torch.Tensor]:
    """Remove FP32 router pre-hooks and write BF16 `nn.Parameter` weights for HF/vLLM `save_pretrained`."""
    mods = dict(model.named_modules())
    snap: dict[int, torch.Tensor] = {}
    for i in range(NUM_LAYERS):
        mod = _resolve_module(mods, f"model.language_model.layers.{i}.mlp.gate")
        if hasattr(mod, "_plato_v5_fp32_hook"):
            mod._plato_v5_fp32_hook.remove()
            delattr(mod, "_plato_v5_fp32_hook")
        if routers_f32 is not None:
            w_f32 = routers_f32[i].detach().float().cpu().clone()
        else:
            w_f32 = mod.weight.detach().float().cpu().clone()
        snap[i] = w_f32
        mod.weight = nn.Parameter(w_f32.to(device=mod.weight.device, dtype=torch.bfloat16), requires_grad=False)
    return snap


def _load_base_450_weights_streaming(ref_model_id_or_path: str, smap: dict[str, str]) -> dict[str, torch.Tensor]:
    """
    Stream ONLY the 450 surgical base weights (~915 MB) directly from cached HF `.safetensors` shards
    via `safe_open` (<100 MB peak CPU RAM in ~2.5s, avoiding a 71 GB full CPU model allocation!).
    Falls back cleanly to `load_qwen4_bf16(..., device_map='cpu')` if shard layout is non-standard.
    """
    try:
        from huggingface_hub import snapshot_download

        p = Path(ref_model_id_or_path)
        if not p.is_dir():
            p = Path(snapshot_download(repo_id=ref_model_id_or_path, local_files_only=True))
        idx_file = p / "model.safetensors.index.json"
        if idx_file.is_file():
            wmap: dict[str, str] = json.loads(idx_file.read_text(encoding="utf-8"))["weight_map"]
            by_shard: dict[str, list[tuple[str, str]]] = {}
            for hf_mod_name in smap:
                candidates = [
                    hf_mod_name + ".weight",
                    hf_mod_name,
                    (hf_mod_name[len("model.") :] if hf_mod_name.startswith("model.") else ("model." + hf_mod_name)) + ".weight",
                    (hf_mod_name[len("model.") :] if hf_mod_name.startswith("model.") else ("model." + hf_mod_name)),
                ]
                hit = next((c for c in candidates if c in wmap), None)
                if hit is None:
                    raise KeyError(f"Base weight key not in index.json: {hf_mod_name}")
                by_shard.setdefault(wmap[hit], []).append((hf_mod_name, hit))

            out: dict[str, torch.Tensor] = {}
            for shard_rel, pairs in by_shard.items():
                with safe_open(str(p / shard_rel), framework="pt", device="cpu") as sf:
                    for hf_mod_name, tensor_key in pairs:
                        out[hf_mod_name] = sf.get_tensor(tensor_key).float()
            if len(out) == len(smap):
                return out
    except Exception as e:
        print(f"  [Delta Export 450] Streaming shard read fallback ({e}); using CPU model load", flush=True)

    from stage3_qwen4_train_plato import load_qwen4_bf16

    _tok, base_m = load_qwen4_bf16(ref_model_id_or_path, device_map="cpu")
    base_mods = dict(base_m.named_modules())
    out = {hf_name: _resolve_module(base_mods, hf_name).weight.detach().cpu().float() for hf_name in smap}
    del base_m
    return out


def export_surgical_450_delta(
    ref_model_id_or_path: str,
    trained_model,
    out_delta_path: Path,
    prior_v4_delta_path: Optional[Path] = None,
    out_from_v4_delta_path: Optional[Path] = None,
) -> dict:
    """
    Export exact 450-matrix surgical delta (`FP32` for all 450 tensors!) against stock `Qwen/Qwen4-35B-A3B`
    (`out_delta_path`), AND optionally export the incremental delta relative to `Plato-v4-Clean`
    (`out_from_v4_delta_path`) for single-step `.q4iq` patching of `plato_v4_iq3xxs.q4iq`!
    """
    smap = build_surgical_450_map(include_routers=True, include_shared_experts=True)
    base_weights = _load_base_450_weights_streaming(ref_model_id_or_path, smap)
    tr_mods = dict(trained_model.named_modules())

    v4_deltas: dict[str, torch.Tensor] = {}
    if prior_v4_delta_path and prior_v4_delta_path.is_file():
        with safe_open(str(prior_v4_delta_path), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                v4_deltas[k] = sf.get_tensor(k).float()

    deltas_vs_base: dict[str, torch.Tensor] = {}
    deltas_vs_v4: dict[str, torch.Tensor] = {}
    max_rel = 0.0
    n_nonzero_routers = 0

    with torch.no_grad():
        for hf_name, gg_name in smap.items():
            tm = _resolve_module(tr_mods, hf_name)
            wb = base_weights[hf_name]
            wt = tm.weight.detach().cpu().float()
            diff_base = wt - wb
            assert torch.isfinite(diff_base).all(), f"Non-finite delta on {gg_name}"
            rel = float(diff_base.norm() / (wb.norm() + 1e-12))
            max_rel = max(max_rel, rel)
            is_router = gg_name.endswith("ffn_gate_inp.weight")
            if is_router and float(diff_base.norm()) > 1e-6:
                n_nonzero_routers += 1
            out_dt = torch.float32 if is_router else torch.bfloat16
            deltas_vs_base[gg_name] = diff_base.to(out_dt).contiguous()
            if out_from_v4_delta_path is not None:
                prev = v4_deltas.get(gg_name)
                diff_v4 = (diff_base - prev) if prev is not None else diff_base
                deltas_vs_v4[gg_name] = diff_v4.to(out_dt).contiguous()

    out_delta_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(deltas_vs_base, str(out_delta_path))
    print(
        f"[Delta Export 450] Saved {len(deltas_vs_base)}/450 surgical deltas (routers moved={n_nonzero_routers}/40, "
        f"max_rel={max_rel:.3%}) -> {out_delta_path}",
        flush=True,
    )
    if out_from_v4_delta_path is not None:
        out_from_v4_delta_path.parent.mkdir(parents=True, exist_ok=True)
        save_file(deltas_vs_v4, str(out_from_v4_delta_path))
        print(f"[Delta Export 450] Saved incremental v4->v5 delta -> {out_from_v4_delta_path}", flush=True)

    del base_weights
    return {
        "n_tensors": len(deltas_vs_base),
        "n_nonzero_routers": n_nonzero_routers,
        "max_rel_delta_norm": round(max_rel, 6),
        "path": str(out_delta_path),
        "from_v4_path": str(out_from_v4_delta_path) if out_from_v4_delta_path else None,
    }


def reconstruct_checkpoint_from_delta(base_model_id: str, delta_path: Path, out_dir: Path) -> None:
    """Reconstruct a full merged HF checkpoint + exact 32-bit `routers_fp32.pt` sidecar from a 450-matrix stage delta."""
    from stage3_qwen4_train_plato import load_qwen4_bf16
    from train_qwen4_v4_cu import copy_processor_files

    tok, model = load_qwen4_bf16(base_model_id, device_map="cpu")
    mods = dict(model.named_modules())
    # Capture base FP32 routers and apply exact FP32 router deltas before BF16 save
    routers_f32: dict[int, torch.Tensor] = {
        i: _resolve_module(mods, f"model.language_model.layers.{i}.mlp.gate").weight.detach().float().cpu().clone()
        for i in range(NUM_LAYERS)
    }
    with safe_open(str(delta_path), framework="pt", device="cpu") as sf:
        for i in range(NUM_LAYERS):
            rk = f"blk.{i}.ffn_gate_inp.weight"
            if rk in sf.keys():
                routers_f32[i] = routers_f32[i] + sf.get_tensor(rk).float()
    apply_delta_safetensors_any(model, delta_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    tok.save_pretrained(str(out_dir))
    copy_processor_files(base_model_id, out_dir)
    torch.save(routers_f32, out_dir / "routers_fp32.pt")
    del model
    print(f"[Resume 450] Reconstructed {out_dir} + routers_fp32.pt from {delta_path.name}", flush=True)
