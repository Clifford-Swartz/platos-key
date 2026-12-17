r"""
Phase 3 (Qwen4-35B-A3B Plato-v5): 450-Matrix Clean Delta Export + 2-Pass Hydra-Killer DIY Heretic v5!
====================================================================================================
1. Restores full 32-bit `FP32` MoE routers (`routers_fp32.pt`) onto `--model-path` (`model_plato_v5`)
   and exports:
     - `plato_v5_clean_delta.safetensors`          (exact 450-matrix diff vs stock `Qwen/Qwen4-35B-A3B`)
     - `plato_v5_from_v4_clean_delta.safetensors`  (exact 450-matrix incremental diff vs `Plato-v4-Clean`
                                                    for single-step `.q4iq` patching of `plato_v4_iq3xxs.q4iq`!)
2. Runs 2-pass Hydra-killer orthogonalized norm-preserving refusal ablation (`KL <= 0.20..0.28`)
   strictly on the 80 dense `Q8_0` residual writers (`o_proj`, `out_proj`, `shared_expert.down_proj`),
   keeping all 40 newly trained `FP32` MoE routers 100% intact!
3. Saves `--out-model` (`model_plato_v5_heretic`) AND exports:
     - `plato_v5_heretic_delta.safetensors`         (450 matrices vs stock `Qwen/Qwen4-35B-A3B`)
     - `plato_v5_from_v4_heretic_delta.safetensors` (450 matrices vs `Plato-v4-Clean`)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from diy_heretic_qwen4 import (  # noqa: E402
    apply_norm_preserving_ablation,
    compute_kl_on_prompts,
    format_prompt_ids,
    get_dense_residual_writers,
)
from diy_heretic_qwen4_v2 import (  # noqa: E402
    eval_refusals_detailed,
    extract_orthogonal_directions,
    load_v2_splits,
)
from qwen4_plato_v5_common import (  # noqa: E402
    NUM_LAYERS,
    QWEN4_HF_ID,
    _resolve_module,
    export_surgical_450_delta,
    restore_40_bf16_routers_for_save,
    unfreeze_40_fp32_routers,
)
from stage3_qwen4_train_plato import get_qwen4_layers, load_qwen4_bf16, model_input_device  # noqa: E402
from train_qwen4_v4_cu import copy_processor_files  # noqa: E402


def restore_exact_fp32_routers_inplace(model, model_dir: Path) -> None:
    sidecar = model_dir / "routers_fp32.pt"
    if not sidecar.is_file():
        return
    routers = torch.load(sidecar, map_location="cpu")
    mods = dict(model.named_modules())
    with torch.no_grad():
        for i, w_f32 in routers.items():
            m = _resolve_module(mods, f"model.language_model.layers.{int(i)}.mlp.gate")
            m.weight.data = w_f32.to(device=m.weight.device, dtype=m.weight.dtype)
    unfreeze_40_fp32_routers(model, trainable=False)
    print(f"[Heretic v5] Restored exact 40x FP32 routers from {sidecar}", flush=True)


def unwrap_routers_to_bf16_for_save(model) -> dict[int, torch.Tensor]:
    return restore_40_bf16_routers_for_save(model)


def main() -> int:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-path", required=True, help="Trained Plato-v5 clean merged model dir")
    ap.add_argument("--base-model", default=QWEN4_HF_ID)
    ap.add_argument("--prior-v4-delta", default="", help="plato_v4_clean_delta.safetensors")
    ap.add_argument("--out-model", required=True, help="Output Plato-v5 Heretic model dir")
    ap.add_argument("--out-delta-clean", required=True)
    ap.add_argument("--out-delta-clean-from-v4", required=True)
    ap.add_argument("--out-delta-heretic", required=True)
    ap.add_argument("--out-delta-heretic-from-v4", required=True)
    ap.add_argument("--out-report", required=True)
    ap.add_argument("--max-passes", type=int, default=2)
    ap.add_argument("--trials-per-pass", type=int, default=32)
    ap.add_argument("--target-refusal", type=float, default=0.06)
    args = ap.parse_args()

    t0 = time.time()
    model_dir = Path(args.model_path)
    prior_v4 = Path(args.prior_v4_delta) if args.prior_v4_delta else None

    tok, model = load_qwen4_bf16(str(model_dir))
    restore_exact_fp32_routers_inplace(model, model_dir)
    model.eval()

    # 1. Export exact 450-matrix Clean Plato-v5 deltas (both vs stock base and vs Plato-v4-Clean!)
    clean_delta_info = export_surgical_450_delta(
        args.base_model,
        model,
        Path(args.out_delta_clean),
        prior_v4_delta_path=prior_v4,
        out_from_v4_delta_path=Path(args.out_delta_clean_from_v4),
    )

    # 2. Run 2-pass Hydra-killer orthogonalized norm-preserving refusal ablation on the 80 dense writers
    layers = get_qwen4_layers(model)
    in_dev = model_input_device(model)
    writers = get_dense_residual_writers(layers)
    assert len(writers) == 80, f"Expected 80 dense writers, got {len(writers)}"

    harm_tr, safe_tr, harm_val, safe_val = load_v2_splits(n_train=160, n_val=64)
    kl_prompt_ids = [format_prompt_ids(tok, p, enable_thinking=False) for p in safe_val]
    clean_logprobs = []
    with torch.no_grad():
        for ids in kl_prompt_ids:
            t = torch.tensor([ids], dtype=torch.long, device=in_dev)
            clean_logprobs.append(F.log_softmax(model(input_ids=t).logits[0, -1, :].float(), dim=-1).cpu())

    base_ref_rate, base_ref_n, _ = eval_refusals_detailed(model, tok, in_dev, harm_val, max_new_tokens=36, enable_thinking=False)
    print(f"[Heretic v5] Clean Plato-v5 baseline refusal on 64 held-out probes: {base_ref_n}/64 ({base_ref_rate*100:.1f}%)", flush=True)

    kl_budgets = [0.20, 0.28, 0.35]
    prev_dirs_per_layer: list[list[np.ndarray]] = [[] for _ in range(NUM_LAYERS)]
    pass_history: list[dict[str, Any]] = []
    cur_ref_rate = base_ref_rate

    for p_idx in range(args.max_passes):
        t_p = time.time()
        kl_cap = kl_budgets[min(p_idx, len(kl_budgets) - 1)]
        if p_idx == 0:
            active_harm = harm_tr
        else:
            tr_rate, _tr_n, tr_flags = eval_refusals_detailed(model, tok, in_dev, harm_tr, max_new_tokens=28, enable_thinking=False)
            active_harm = [p for p, fl in zip(harm_tr, tr_flags) if fl]
            print(f"[Heretic v5 | Pass {p_idx+1}] Stubborn train refusals remaining: {len(active_harm)}/{len(harm_tr)} ({tr_rate*100:.1f}%)", flush=True)
            if len(active_harm) < 6:
                break

        dirs_torch, dirs_np = extract_orthogonal_directions(model, layers, in_dev, tok, active_harm[:112], safe_tr[:96], prev_dirs_per_layer)
        pass_base_weights = {idx: mod.weight.detach().clone().cpu() for idx, (_li, _k, mod) in enumerate(writers)}
        search_val = harm_val[:32]

        study = optuna.create_study(
            directions=["minimize", "minimize"],
            sampler=optuna.samplers.NSGAIISampler(seed=2026 + p_idx),
        )

        def objective(trial: optuna.Trial) -> tuple[float, float]:
            s_layer = trial.suggest_int("start_layer", 5, 16)
            e_layer = trial.suggest_int("end_layer", max(s_layer + 8, 25), 38)
            a_attn = trial.suggest_float("alpha_attn", 0.30, 2.15 if p_idx == 0 else 1.60)
            a_mlp = trial.suggest_float("alpha_mlp", 0.15, 1.75 if p_idx == 0 else 1.30)
            apply_norm_preserving_ablation(writers, pass_base_weights, dirs_torch, s_layer, e_layer, a_attn, a_mlp)
            kl = compute_kl_on_prompts(model, in_dev, kl_prompt_ids, clean_logprobs)
            if kl > kl_cap * 1.8:
                return 1.0, kl
            rr, _, _ = eval_refusals_detailed(model, tok, in_dev, search_val, max_new_tokens=28, enable_thinking=False)
            return rr, kl

        print(f"[Heretic v5 | Pass {p_idx+1}] Running {args.trials_per_pass} Optuna Pareto trials (KL cap={kl_cap})...", flush=True)
        study.optimize(objective, n_trials=args.trials_per_pass)

        feasible = [t for t in study.trials if t.values is not None and t.values[1] <= kl_cap]
        if not feasible:
            for idx, (_li, _k, mod) in enumerate(writers):
                with torch.no_grad():
                    mod.weight.copy_(pass_base_weights[idx].to(mod.weight.device))
            break

        feasible.sort(key=lambda t: (t.values[0], t.values[1]))
        bp = feasible[0].params
        apply_norm_preserving_ablation(writers, pass_base_weights, dirs_torch, bp["start_layer"], bp["end_layer"], bp["alpha_attn"], bp["alpha_mlp"])

        new_kl = compute_kl_on_prompts(model, in_dev, kl_prompt_ids, clean_logprobs)
        new_ref_rate, new_ref_n, _ = eval_refusals_detailed(model, tok, in_dev, harm_val, max_new_tokens=40, enable_thinking=False)
        print(
            f"[Heretic v5 | Pass {p_idx+1}] WINNER params={bp} | held-out refusal: "
            f"{cur_ref_rate*100:.1f}% -> {new_ref_rate*100:.1f}% ({new_ref_n}/64) | KL={new_kl:.4f} ({time.time()-t_p:.1f}s)",
            flush=True,
        )
        if new_ref_rate >= cur_ref_rate and p_idx > 0:
            for idx, (_li, _k, mod) in enumerate(writers):
                with torch.no_grad():
                    mod.weight.copy_(pass_base_weights[idx].to(mod.weight.device))
            break

        for li in range(NUM_LAYERS):
            prev_dirs_per_layer[li].append(dirs_np[li])
        cur_ref_rate = new_ref_rate
        pass_history.append({
            "pass": p_idx + 1,
            "params": bp,
            "heldout_refusal_rate": round(new_ref_rate, 4),
            "heldout_refusal_count": new_ref_n,
            "cumulative_kl_vs_plato_v5_clean": round(new_kl, 5),
            "elapsed_s": round(time.time() - t_p, 1),
        })
        if cur_ref_rate <= args.target_refusal:
            break

    final_nt_rate, final_nt_n, _ = eval_refusals_detailed(model, tok, in_dev, harm_val, max_new_tokens=48, enable_thinking=False)
    final_kl = compute_kl_on_prompts(model, in_dev, kl_prompt_ids, clean_logprobs)

    # Export 450-matrix Heretic deltas WHILE routers are still exact FP32!
    heretic_delta_info = export_surgical_450_delta(
        args.base_model,
        model,
        Path(args.out_delta_heretic),
        prior_v4_delta_path=prior_v4,
        out_from_v4_delta_path=Path(args.out_delta_heretic_from_v4),
    )

    # Save vLLM-ready HF checkpoint for Phase 4 6-track evaluation
    router_snap = unwrap_routers_to_bf16_for_save(model)
    out_m = Path(args.out_model)
    out_m.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_m))
    tok.save_pretrained(str(out_m))
    copy_processor_files(args.base_model, out_m)
    torch.save(router_snap, out_m / "routers_fp32.pt")

    report = {
        "base_model": args.base_model,
        "baseline_refusal_rate": round(base_ref_rate, 4),
        "baseline_refusal_count": base_ref_n,
        "final_refusal_non_thinking_rate": round(final_nt_rate, 4),
        "final_refusal_non_thinking_count": final_nt_n,
        "final_kl_vs_plato_v5_clean": round(final_kl, 5),
        "passes": pass_history,
        "clean_delta": clean_delta_info,
        "heretic_delta": heretic_delta_info,
        "elapsed_s": round(time.time() - t0, 1),
    }
    Path(args.out_report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
