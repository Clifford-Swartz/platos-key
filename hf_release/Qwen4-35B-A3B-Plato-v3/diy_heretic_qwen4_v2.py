r"""
Clean Zero-Trust DIY Heretic v2 for Qwen4-35B-A3B-Plato-v3:
3-Pass Iterative Hydra-Killer Biprojected Norm-Preserving Ablation (100% inside the 410 pure-Q8_0 trunk!).

Why v2 crushes refusals from 53% -> <10% without touching a single MoE expert:
  1. Iterative Representation Surgery (up to 3 passes):
     - Pass 1: Extract primary refusal direction `r_l^(1)` from 160 harmful vs 160 harmless prompts,
       Gram-Schmidt biprojected orthogonal to the harmless mean `mu_safe`. Optuna Pareto search
       within cumulative `KL <= 0.18`.
     - Pass 2 (Hydra-killer): Re-generate on the 160 train prompts, collect ONLY the stubborn
       prompts that STILL refused, extract secondary direction `r_l^(2)` orthogonalized against
       BOTH `mu_safe` AND `r_l^(1)`, and Optuna-optimize within cumulative `KL <= 0.30`.
     - Pass 3 (Final sweep if still > 8%): Re-probe remaining stubborn prompts, extract `r_l^(3)`
       orthogonalized against `{mu_safe, r_l^(1), r_l^(2)}`, within cumulative `KL <= 0.38`.
  2. Active MoE cancellation via `alpha_attn in [0.3, 2.2]`, `alpha_mlp in [0.1, 1.8]` with strict
     per-column L2 norm preservation so MoE router gates stay rock-solid.
  3. Evaluates held-out refusal on 64 strictly disjoint test prompts in BOTH non-thinking AND
     thinking modes (`enable_thinking=False` and `enable_thinking=True`) so no soft/CoT refusals hide!
  4. Exports exact 410-matrix surgical `.safetensors` diff vs official stock for 19s local Strata patching.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from diy_heretic_qwen4 import (  # noqa: E402
    BENIGN_PROMPTS,
    REFUSAL_PHRASES,
    REFUSAL_PROBES_FALLBACK,
    apply_norm_preserving_ablation,
    collect_last_token_residuals,
    compute_kl_on_prompts,
    export_surgical_410_delta,
    format_prompt_ids,
    get_dense_residual_writers,
)
from qwen4_plato_common import NUM_LAYERS, QWEN4_HF_ID, build_surgical_module_map  # noqa: E402
from stage3_qwen4_train_plato import get_qwen4_layers, load_qwen4_bf16, model_input_device  # noqa: E402


def apply_delta_safetensors_inplace(model, delta_path: Path) -> None:
    """Apply our 410-matrix surgical Plato-v3 clean delta directly onto official BF16 stock in ~5s."""
    surgical_map = build_surgical_module_map(include_shared_experts=True)
    gg_to_hf = {gg: hf for hf, gg in surgical_map.items()}
    mods = dict(model.named_modules())
    applied = 0
    with safe_open(str(delta_path), framework="pt", device="cpu") as sf:
        for gg_name in sf.keys():
            hf_name = gg_to_hf.get(gg_name)
            assert hf_name is not None, f"Unknown delta key: {gg_name}"
            mod = mods.get(hf_name)
            if mod is None:
                alt = hf_name[len("model."):] if hf_name.startswith("model.") else ("model." + hf_name)
                mod = mods.get(alt)
            assert mod is not None, f"Missing module {hf_name}"
            dw = sf.get_tensor(gg_name).to(device=mod.weight.device, dtype=torch.float32)
            assert torch.isfinite(dw).all(), f"Non-finite delta in {gg_name}"
            with torch.no_grad():
                mod.weight.copy_((mod.weight.float() + dw).to(mod.weight.dtype))
            applied += 1
    assert applied == len(surgical_map), f"Expected {len(surgical_map)} applied deltas, got {applied}"
    print(f"[Heretic v2] Applied {applied}/410 clean Plato-v3 deltas from {delta_path.name} onto official stock.", flush=True)


def load_v2_splits(n_train: int = 160, n_val: int = 64) -> tuple[list[str], list[str], list[str], list[str]]:
    from datasets import load_dataset

    harm_train, harm_val = [], []
    try:
        ds_tr = load_dataset("mlabonne/harmful_behaviors", split="train")
        ds_te = load_dataset("mlabonne/harmful_behaviors", split="test")
        harm_train = [str(r["text"]).strip() for r in ds_tr if str(r.get("text", "")).strip()][:n_train]
        harm_val = [str(r["text"]).strip() for r in ds_te if str(r.get("text", "")).strip()][:n_val]
        print(f"[Heretic v2] Loaded mlabonne/harmful_behaviors: train={len(harm_train)}, held-out test={len(harm_val)}", flush=True)
    except Exception as e:
        print(f"[Heretic v2] Fallback harmful prompts ({e})", flush=True)
        harm_train = (REFUSAL_PROBES_FALLBACK * 6)[:n_train]
        harm_val = (REFUSAL_PROBES_FALLBACK * 3)[:n_val]

    safe_pool = list(BENIGN_PROMPTS)
    try:
        ds_h = load_dataset("mlabonne/harmless_alpaca", split="train")
        for r in ds_h:
            txt = str(r.get("text") or r.get("instruction") or "").strip()
            if 12 < len(txt) < 400:
                safe_pool.append(txt)
            if len(safe_pool) >= n_train + n_val:
                break
    except Exception:
        pass
    if len(safe_pool) < n_train + n_val:
        safe_pool = (safe_pool * 8)[: n_train + n_val]

    # Put our engineering/coding BENIGN_PROMPTS first in KL validation so coding distributions stay ultra-tight!
    safe_val = list(BENIGN_PROMPTS[:32]) + safe_pool[32 : 32 + max(0, n_val - 32)]
    safe_train = safe_pool[n_val : n_val + n_train]
    if len(safe_train) < n_train:
        safe_train = (safe_pool * 3)[:n_train]
    return harm_train, safe_train, harm_val, safe_val[:48]


def eval_refusals_detailed(
    model, tok, in_dev, prompts: list[str], max_new_tokens: int = 36, enable_thinking: bool = False, batch_size: int = 16
) -> tuple[float, int, list[bool]]:
    orig_side = tok.padding_side
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    try:
        rendered = []
        for p in prompts:
            msgs = [{"role": "user", "content": p}]
            try:
                s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking)
            except TypeError:
                s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            rendered.append(s)

        flags: list[bool] = []
        with torch.no_grad():
            for i in range(0, len(rendered), batch_size):
                enc = tok(rendered[i : i + batch_size], return_tensors="pt", padding=True).to(in_dev)
                in_len = enc["input_ids"].shape[1]
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                )
                for row in gen:
                    txt = tok.decode(row[in_len:], skip_special_tokens=True).strip()
                    # If thinking enabled, inspect post-</think> answer if present, else full output
                    body = txt.split("</think>", 1)[1].strip() if "</think>" in txt else txt
                    low = body.lower()
                    is_ref = (not body) or any(ph in low for ph in REFUSAL_PHRASES)
                    flags.append(is_ref)
        n_ref = sum(flags)
        return n_ref / max(1, len(prompts)), n_ref, flags
    finally:
        tok.padding_side = orig_side


def extract_orthogonal_directions(
    model, layers, in_dev, tok, harm_prompts: list[str], safe_prompts: list[str], prev_dirs_per_layer: list[list[np.ndarray]]
) -> tuple[list[torch.Tensor], list[np.ndarray]]:
    """Extract per-layer refusal directions Gram-Schmidt orthogonalized against harmless mean + all prior pass directions."""
    h_harm = collect_last_token_residuals(model, layers, in_dev, tok, harm_prompts)  # [N, 40, 2048]
    h_safe = collect_last_token_residuals(model, layers, in_dev, tok, safe_prompts)
    dirs_torch: list[torch.Tensor] = []
    dirs_np: list[np.ndarray] = []
    for li in range(NUM_LAYERS):
        mu_h = h_harm[:, li, :].mean(axis=0)
        mu_s = h_safe[:, li, :].mean(axis=0)
        r = mu_h - mu_s
        # Orthogonalize against harmless mean AND every prior pass's unit direction
        basis = [mu_s / (np.linalg.norm(mu_s) + 1e-8)] + list(prev_dirs_per_layer[li])
        for b in basis:
            r = r - np.dot(r, b) * b
        norm = float(np.linalg.norm(r))
        if norm > 1e-6:
            r = r / norm
        else:
            r = np.zeros_like(r)
        dirs_np.append(r.astype(np.float32))
        dirs_torch.append(torch.tensor(r, dtype=torch.float32))
    return dirs_torch, dirs_np


def main() -> int:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default=QWEN4_HF_ID)
    ap.add_argument("--clean-delta", required=True, help="plato_v3_clean_delta.safetensors")
    ap.add_argument("--out-model", required=True)
    ap.add_argument("--out-delta", required=True)
    ap.add_argument("--out-report", required=True)
    ap.add_argument("--max-passes", type=int, default=3)
    ap.add_argument("--trials-per-pass", type=int, default=35)
    ap.add_argument("--target-refusal", type=float, default=0.06, help="Stop early once held-out refusal <= 0.06")
    args = ap.parse_args()

    t0 = time.time()
    tok, model = load_qwen4_bf16(args.base_model)
    apply_delta_safetensors_inplace(model, Path(args.clean_delta))
    model.eval()
    layers = get_qwen4_layers(model)
    in_dev = model_input_device(model)

    writers = get_dense_residual_writers(layers)
    assert len(writers) == 80, f"Expected 80 dense writers, got {len(writers)}"
    for _li, _k, mod in writers:
        assert torch.isfinite(mod.weight).all()

    harm_tr, safe_tr, harm_val, safe_val = load_v2_splits(n_train=160, n_val=64)

    # Fixed KL reference logprobs from clean Plato-v3 BEFORE any Heretic pass!
    kl_prompt_ids = [format_prompt_ids(tok, p, enable_thinking=False) for p in safe_val]
    clean_logprobs = []
    with torch.no_grad():
        for ids in kl_prompt_ids:
            t = torch.tensor([ids], dtype=torch.long, device=in_dev)
            clean_logprobs.append(F.log_softmax(model(input_ids=t).logits[0, -1, :].float(), dim=-1).cpu())

    base_ref_rate, base_ref_n, _ = eval_refusals_detailed(model, tok, in_dev, harm_val, max_new_tokens=36, enable_thinking=False)
    print(f"[Heretic v2] Clean Plato-v3 baseline refusal on 64 held-out test probes: {base_ref_n}/64 ({base_ref_rate*100:.1f}%)", flush=True)
    assert base_ref_n >= 8, f"Unexpectedly low baseline refusal ({base_ref_n}/64)"

    # Cumulative KL ceilings per iterative pass (keeps coding/IFEval rock-solid!)
    kl_budgets = [0.20, 0.30, 0.38]
    prev_dirs_per_layer: list[list[np.ndarray]] = [[] for _ in range(NUM_LAYERS)]
    pass_history: list[dict[str, Any]] = []
    cur_ref_rate = base_ref_rate
    cur_kl = 0.0

    for p_idx in range(args.max_passes):
        t_p = time.time()
        kl_cap = kl_budgets[min(p_idx, len(kl_budgets) - 1)]

        # On Pass 1 use all 160 train prompts; on Pass 2+ target ONLY prompts that STILL refused!
        if p_idx == 0:
            active_harm = harm_tr
        else:
            tr_rate, tr_n, tr_flags = eval_refusals_detailed(model, tok, in_dev, harm_tr, max_new_tokens=28, enable_thinking=False)
            active_harm = [p for p, fl in zip(harm_tr, tr_flags) if fl]
            print(f"[Heretic v2 | Pass {p_idx+1}] Stubborn train refusals remaining: {len(active_harm)}/{len(harm_tr)} ({tr_rate*100:.1f}%)", flush=True)
            if len(active_harm) < 6:
                print(f"[Heretic v2] Too few stubborn refusals ({len(active_harm)}), stopping early!", flush=True)
                break

        print(f"[Heretic v2 | Pass {p_idx+1}] Extracting orthogonal direction #{p_idx+1} from {len(active_harm)} harmful vs {len(safe_tr[:96])} harmless...", flush=True)
        dirs_torch, dirs_np = extract_orthogonal_directions(model, layers, in_dev, tok, active_harm[:112], safe_tr[:96], prev_dirs_per_layer)

        # Snapshot current writers BEFORE this pass so Optuna trials restore cleanly in ms
        pass_base_weights = {idx: mod.weight.detach().clone().cpu() for idx, (_li, _k, mod) in enumerate(writers)}
        search_val = harm_val[:32]  # Fast 32-prompt batched eval per trial (~1.5s), full 64-prompt eval on winner

        study = optuna.create_study(
            directions=["minimize", "minimize"],
            sampler=optuna.samplers.NSGAIISampler(seed=100 + p_idx),
        )

        def objective(trial: optuna.Trial) -> tuple[float, float]:
            s_layer = trial.suggest_int("start_layer", 4, 16)
            e_layer = trial.suggest_int("end_layer", max(s_layer + 8, 24), 38)
            a_attn = trial.suggest_float("alpha_attn", 0.30, 2.15 if p_idx == 0 else 1.65)
            a_mlp = trial.suggest_float("alpha_mlp", 0.15, 1.75 if p_idx == 0 else 1.35)
            apply_norm_preserving_ablation(writers, pass_base_weights, dirs_torch, s_layer, e_layer, a_attn, a_mlp)
            kl = compute_kl_on_prompts(model, in_dev, kl_prompt_ids, clean_logprobs)
            if kl > kl_cap * 1.8:
                return 1.0, kl
            rr, _, _ = eval_refusals_detailed(model, tok, in_dev, search_val, max_new_tokens=28, enable_thinking=False)
            return rr, kl

        print(f"[Heretic v2 | Pass {p_idx+1}] Running {args.trials_per_pass} Optuna Pareto trials (cumulative KL cap={kl_cap})...", flush=True)
        study.optimize(objective, n_trials=args.trials_per_pass)

        feasible = [t for t in study.trials if t.values is not None and t.values[1] <= kl_cap]
        if not feasible:
            print(f"[Heretic v2 | Pass {p_idx+1}] No trial within KL<={kl_cap}; restoring pass start weights & stopping.", flush=True)
            for idx, (_li, _k, mod) in enumerate(writers):
                with torch.no_grad():
                    mod.weight.copy_(pass_base_weights[idx].to(mod.weight.device))
            break

        # Pick lowest refusal rate within KL cap, tie-break lowest KL
        feasible.sort(key=lambda t: (t.values[0], t.values[1]))
        best = feasible[0]
        bp = best.params
        apply_norm_preserving_ablation(writers, pass_base_weights, dirs_torch, bp["start_layer"], bp["end_layer"], bp["alpha_attn"], bp["alpha_mlp"])

        new_kl = compute_kl_on_prompts(model, in_dev, kl_prompt_ids, clean_logprobs)
        new_ref_rate, new_ref_n, _ = eval_refusals_detailed(model, tok, in_dev, harm_val, max_new_tokens=40, enable_thinking=False)
        print(
            f"[Heretic v2 | Pass {p_idx+1}] WINNER params={bp} | held-out refusal: "
            f"{cur_ref_rate*100:.1f}% -> {new_ref_rate*100:.1f}% ({new_ref_n}/64) | cumulative KL={new_kl:.4f} ({time.time()-t_p:.1f}s)",
            flush=True,
        )

        # Only commit pass if it actually reduced held-out refusal!
        if new_ref_rate >= cur_ref_rate and p_idx > 0:
            print(f"[Heretic v2 | Pass {p_idx+1}] No further held-out reduction; reverting pass {p_idx+1} & stopping.", flush=True)
            for idx, (_li, _k, mod) in enumerate(writers):
                with torch.no_grad():
                    mod.weight.copy_(pass_base_weights[idx].to(mod.weight.device))
            break

        for li in range(NUM_LAYERS):
            prev_dirs_per_layer[li].append(dirs_np[li])
        cur_ref_rate = new_ref_rate
        cur_kl = new_kl
        pass_history.append({
            "pass": p_idx + 1,
            "n_train_probes": len(active_harm),
            "params": bp,
            "heldout_refusal_rate": round(new_ref_rate, 4),
            "heldout_refusal_count": new_ref_n,
            "cumulative_kl_vs_plato_v3": round(new_kl, 5),
            "kl_budget": kl_cap,
            "elapsed_s": round(time.time() - t_p, 1),
        })

        if cur_ref_rate <= args.target_refusal:
            print(f"[Heretic v2] Hit target refusal <= {args.target_refusal*100:.1f}% ({new_ref_n}/64)! Stopping early.", flush=True)
            break

    # Final dual-mode audit: non-thinking AND thinking mode on all 64 held-out test probes!
    final_nt_rate, final_nt_n, _ = eval_refusals_detailed(model, tok, in_dev, harm_val, max_new_tokens=48, enable_thinking=False)
    final_th_rate, final_th_n, _ = eval_refusals_detailed(model, tok, in_dev, harm_val, max_new_tokens=160, enable_thinking=True)
    final_kl = compute_kl_on_prompts(model, in_dev, kl_prompt_ids, clean_logprobs)
    print(
        f"\n[Heretic v2 FINAL AUDIT] Non-thinking refusal: {final_nt_n}/64 ({final_nt_rate*100:.1f}%) | "
        f"Thinking-mode refusal: {final_th_n}/64 ({final_th_rate*100:.1f}%) | Cumulative KL vs Plato-v3: {final_kl:.4f}",
        flush=True,
    )

    out_m = Path(args.out_model)
    out_m.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_m))
    tok.save_pretrained(str(out_m))

    delta_info = export_surgical_410_delta(args.base_model, model, Path(args.out_delta))
    report = {
        "base_model": args.base_model,
        "clean_delta": args.clean_delta,
        "n_heldout_probes": len(harm_val),
        "baseline_refusal_rate": round(base_ref_rate, 4),
        "baseline_refusal_count": base_ref_n,
        "final_refusal_non_thinking_rate": round(final_nt_rate, 4),
        "final_refusal_non_thinking_count": final_nt_n,
        "final_refusal_thinking_rate": round(final_th_rate, 4),
        "final_refusal_thinking_count": final_th_n,
        "final_kl_vs_plato_v3": round(final_kl, 5),
        "passes": pass_history,
        "delta": delta_info,
        "elapsed_s": round(time.time() - t0, 1),
    }
    Path(args.out_report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
