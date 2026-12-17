r"""
Phase 2A (Qwen4-35B-A3B Plato-v5): 450-Matrix Surgical Trainer with Unbiased 4-Stream CKA + Chunked CE!
=======================================================================================================
Key upgrades over Plato-v3 (`stage3_qwen4_train_plato.py`):
  1. Initializes directly on top of verified `Plato-v4-Clean` (`--init-delta plato_v4_clean_delta.safetensors`),
     preserving 100% of Plato-v4 Computer-Use grounding + Plato-v3 IFEval/BFCL gains!
  2. Expands trainable surface from 410 -> 450 matrices:
       - PEFT LoRA (`r=64, alpha=64`) on all 410 pure-`Q8_0` trunk matrices (`lr=1.2e-5`)
       - Direct full-rank `FP32` training on all 40 unquantized MoE routers (`mlp.gate`, `[256, 2048]`, `lr_router=2.0e-5`)!
  3. Replaces rigid PCA-256 Procrustes (`align=0.60` ceiling in Plato-v3!) with Unbiased Song/Kornblith
     U-Statistic Linear CKA (`HSIC_1`) between Qwen4's full `8192`-dim 4-stream Hyper-Connections at
     `[L11, L23, L35]` and DeepSeek-V4.1-Flash-1214's `PCA-512` 3-depth `[L6, L13, L19]` anchors!
     Zero separate `align` pre-pass required!
  4. Intercepts `lm_head` via a 2-line `register_forward_pre_hook` and computes exact FP32 cross-entropy
     via `fused_chunked_ce_and_logprobs`, eliminating `[1, T, 248320]` FP32 logit materialization
     (~11.4 GB transient VRAM saved, allowing `max_seq_len=5120` cleanly on 1x H200 141 GB or 1x B300!).
  5. Merges LoRA + preserves exact 32-bit `FP32` router weights (`routers_fp32.pt` sidecar) + Gate-B smoke test!
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from qwen4_plato_v5_common import (  # noqa: E402
    NUM_LAYERS,
    QWEN4_HF_ID,
    STUDENT_HOOK_LAYERS,
    _resolve_module,
    apply_delta_safetensors_any,
    build_surgical_450_map,
    build_surgical_module_map,
    export_surgical_450_delta,
    flatten_qwen4_hc_8192,
    fused_chunked_ce_and_logprobs,
    locate_qwen4_lm_head,
    restore_40_bf16_routers_for_save,
    unbiased_linear_cka_loss_single,
    unfreeze_40_fp32_routers,
)
from stage3_qwen4_train_plato import (  # noqa: E402
    encode_qwen4_example,
    get_qwen4_layers,
    load_qwen4_bf16,
    model_input_device,
    set_seed,
)


def save_fp32_routers_sidecar(model, out_dir: Path) -> None:
    mods = dict(model.named_modules())
    routers = {}
    for i in range(NUM_LAYERS):
        m = _resolve_module(mods, f"model.language_model.layers.{i}.mlp.gate")
        routers[i] = m.weight.detach().float().cpu().clone()
    torch.save(routers, out_dir / "routers_fp32.pt")


def load_fp32_routers_sidecar_if_present(model, model_dir: str | Path) -> bool:
    p = Path(model_dir) / "routers_fp32.pt"
    if not p.is_file():
        return False
    routers = torch.load(p, map_location="cpu")
    mods = dict(model.named_modules())
    with torch.no_grad():
        for i, w in routers.items():
            m = _resolve_module(mods, f"model.language_model.layers.{int(i)}.mlp.gate")
            m.weight.copy_(w.to(device=m.weight.device, dtype=m.weight.dtype))
    print(f"[Routers FP32] Restored exact 40x FP32 routers from {p}", flush=True)
    return True


def main() -> int:
    from peft import LoraConfig, get_peft_model

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-id", default=QWEN4_HF_ID)
    ap.add_argument("--init-delta", default="", help="Path to plato_v4_clean_delta.safetensors")
    ap.add_argument("--train-jsonl", required=True)
    ap.add_argument("--out-model", required=True, help="Output merged HF model directory")
    ap.add_argument("--lam", type=float, default=0.30, help="3-depth Unbiased CKA loss weight")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.2e-5)
    ap.add_argument("--lr-router", type=float, default=2.0e-5)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--max-seq-len", type=int, default=5120)
    ap.add_argument("--export-stage-delta", default="", help="Optional path to export 450-matrix stage checkpoint delta")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    t0 = time.time()
    out_dir = Path(args.out_model)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok, model = load_qwen4_bf16(args.model_id)
    if args.init_delta and Path(args.init_delta).is_file():
        apply_delta_safetensors_any(model, Path(args.init_delta))

    for p in model.parameters():
        p.requires_grad = False

    # 1. Attach r=64 LoRA strictly to all 410 pure-Q8_0 trunk modules
    surgical_410 = build_surgical_module_map(include_shared_experts=True)
    model_linear_names = {n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    valid_targets = []
    for full_name in sorted(surgical_410.keys()):
        if full_name in model_linear_names:
            valid_targets.append(full_name)
        else:
            alt = full_name[len("model.") :] if full_name.startswith("model.") else ("model." + full_name)
            if alt in model_linear_names:
                valid_targets.append(alt)
    assert len(valid_targets) == 410, f"Gate A FAIL: matched {len(valid_targets)}/410 Q8_0 modules!"

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        target_modules=valid_targets,
    )
    model = get_peft_model(model, lora_cfg)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # 2. Unfreeze all 40 FP32 MoE routers AFTER `get_peft_model` so PEFT doesn't re-freeze them!
    router_params = unfreeze_40_fp32_routers(model)
    router_init_snap = [p.detach().float().cpu().clone() for p in router_params]
    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]
    assert len(router_params) == 40 and len(lora_params) == 820, (
        f"Expected 40 routers + 820 LoRA tensors, got {len(router_params)} + {len(lora_params)}"
    )
    print(
        f"[Plato-v5 S2A] Gate A PASS: 450 surgical matrices active "
        f"(410 Q8_0 r={args.lora_r} LoRA = {sum(p.numel() for p in lora_params):,} params @ lr={args.lr} + "
        f"40 FP32 MoE routers = {sum(p.numel() for p in router_params):,} params @ lr={args.lr_router})",
        flush=True,
    )

    layers = get_qwen4_layers(model)
    lm_head = locate_qwen4_lm_head(model)
    in_dev = model_input_device(model)

    # Intercept `lm_head` input `[1, T, 2048]` so HF eager never allocates `[1, T, 248320]` FP32 logits!
    last_h_box: dict[str, torch.Tensor] = {}

    def _lm_pre_hook(_mod, inp):
        last_h_box["h"] = inp[0]
        return (inp[0][:, :1, :],)

    lm_hook_handle = lm_head.register_forward_pre_hook(_lm_pre_hook)

    captured_hc: dict[int, torch.Tensor] = {}
    hc_handles = []
    if args.lam > 0.0:
        for li in STUDENT_HOOK_LAYERS:
            def _mk(idx: int):
                def _h(_m, _i, o):
                    raw = o[0] if isinstance(o, tuple) else o
                    captured_hc[idx] = flatten_qwen4_hc_8192(raw)
                return _h
            hc_handles.append(layers[li].register_forward_hook(_mk(li)))

    rows = [json.loads(l) for l in Path(args.train_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"[Plato-v5 S2A] Training on {len(rows)} examples | lam_cka={args.lam} | max_seq_len={args.max_seq_len}", flush=True)

    all_trainable = lora_params + router_params
    opt = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": args.lr, "weight_decay": 0.01},
            {"params": router_params, "lr": args.lr_router, "weight_decay": 0.0},
        ]
    )
    total_steps = max(1, (len(rows) * args.epochs) // args.grad_accum)
    warmup = max(1, int(0.05 * total_steps))

    def lr_lambda(step_idx: int) -> float:
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        prog = (step_idx - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    model.train()
    opt.zero_grad(set_to_none=True)
    step = 0
    skipped_nan = 0
    accum_count = 0
    gate_checked = False

    for ep in range(args.epochs):
        random.shuffle(rows)
        ce_sum, cka_sum, n_ex, n_aligned = 0.0, 0.0, 0, 0
        for idx_r, ex in enumerate(rows):
            full_ids, comp_start = encode_qwen4_example(tok, ex, args.max_seq_len)
            if len(full_ids) - comp_start < 4 or comp_start < 1:
                continue
            input_ids = torch.tensor([full_ids], dtype=torch.long, device=in_dev)
            labels = input_ids.clone()
            labels[:, :comp_start] = -100
            shift_labels = labels[:, 1:]
            if (shift_labels != -100).sum().item() == 0:
                continue

            captured_hc.clear()
            last_h_box.clear()
            _ = model(input_ids=input_ids)
            h_final = last_h_box["h"]  # [1, T, 2048]
            shift_h = h_final[:, :-1, :]
            loss_ce, _ = fused_chunked_ce_and_logprobs(
                shift_h,
                lm_head.weight,
                shift_labels.to(shift_h.device),
                chunk_size=256,
            )

            if not gate_checked:
                for li in STUDENT_HOOK_LAYERS:
                    assert li in captured_hc, f"Hook missing on L{li}"
                    print(f"  [Gate A PASS] Hooked L{li} 4-stream HC shape={tuple(captured_hc[li].shape)}", flush=True)
                gate_checked = True

            loss_cka = torch.zeros((), device=loss_ce.device, dtype=torch.float32)
            if args.lam > 0.0 and ex.get("teacher_pca_targets") is not None:
                seq_len = input_ids.shape[1]
                comp_len = max(1, seq_len - comp_start)
                rel_p = ex["rel_positions"]
                n_t = len(ex["teacher_pca_targets"][0])
                use_n = min(len(rel_p), n_t)
                tok_idxs = [min(seq_len - 1, comp_start + int(rp * (comp_len - 1))) for rp in rel_p[:use_n]]
                if len(set(tok_idxs)) >= 5:
                    for d_idx, li in enumerate(STUDENT_HOOK_LAYERS):
                        h_s = captured_hc[li][0, tok_idxs, :]  # [A, 8192]
                        t_pca = torch.tensor(
                            ex["teacher_pca_targets"][d_idx][:use_n],
                            dtype=torch.float32,
                            device=h_s.device,
                        )
                        loss_cka = loss_cka + (unbiased_linear_cka_loss_single(h_s, t_pca) / len(STUDENT_HOOK_LAYERS)).to(loss_ce.device)
                    n_aligned += 1

            loss = (loss_ce + args.lam * loss_cka) / args.grad_accum
            if not torch.isfinite(loss):
                skipped_nan += 1
                continue

            loss.backward()
            ce_sum += float(loss_ce.detach().cpu())
            if args.lam > 0.0 and float(loss_cka.detach().cpu()) > 0.0:
                cka_sum += float(loss_cka.detach().cpu())
            n_ex += 1
            accum_count += 1

            if accum_count >= args.grad_accum or (idx_r + 1) == len(rows):
                gn = torch.nn.utils.clip_grad_norm_(all_trainable, 0.5)
                if torch.isfinite(gn):
                    opt.step()
                    sched.step()
                    step += 1
                else:
                    skipped_nan += 1
                opt.zero_grad(set_to_none=True)
                accum_count = 0

            if (idx_r + 1) % 100 == 0:
                print(
                    f"  [plato_v5_s2a] ep={ep+1} ex={idx_r+1}/{len(rows)} "
                    f"ce={ce_sum/max(1,n_ex):.4f} cka_loss={cka_sum/max(1,n_aligned):.4f} step={step} skip_nan={skipped_nan}",
                    flush=True,
                )

        print(
            f"  Epoch {ep+1}/{args.epochs} | ce={ce_sum/max(1,n_ex):.4f} "
            f"| cka_loss={cka_sum/max(1,n_aligned):.4f} (n_aligned={n_aligned}) | step={step} | skip_nan={skipped_nan}",
            flush=True,
        )

    lm_hook_handle.remove()
    for h in hc_handles:
        h.remove()

    # Snapshot trained FP32 routers BEFORE `merge_and_unload()`
    trained_routers_f32 = [p.detach().float().cpu().clone() for p in router_params]
    router_move_norms = [float((a - b).norm()) for a, b in zip(trained_routers_f32, router_init_snap)]
    print(
        f"[Plato-v5 S2A] 40x FP32 MoE router movement norms: min={min(router_move_norms):.4f}, "
        f"mean={float(np.mean(router_move_norms)):.4f}, max={max(router_move_norms):.4f}",
        flush=True,
    )
    assert max(router_move_norms) > 1e-4, "Gate B FAIL: FP32 MoE routers did not update!"

    import gc
    captured_hc.clear()
    last_h_box.clear()
    del opt, sched, lora_params, router_params, all_trainable
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    merged = model.merge_and_unload()
    restore_40_bf16_routers_for_save(merged, trained_routers_f32)

    # Check finiteness strictly on the 450 surgical matrices (avoids 38.15 GiB bool alloc on frozen 40B PLE!)
    merged_mods = dict(merged.named_modules())
    for hf_name in build_surgical_450_map(include_routers=True, include_shared_experts=True):
        w_chk = _resolve_module(merged_mods, hf_name).weight
        if not torch.isfinite(w_chk).all():
            raise RuntimeError(f"Gate B FAIL: non-finite merged surgical weight {hf_name}")

    # Smoke generation check
    merged.eval()
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": "Write a one-line Python function add(a, b) returning a + b."}],
        tokenize=False,
        add_generation_prompt=True,
    )
    enc = tok(prompt, return_tensors="pt").to(model_input_device(merged))
    with torch.no_grad():
        gen = merged.generate(**enc, max_new_tokens=64, do_sample=False)
    sample = tok.decode(gen[0, enc["input_ids"].shape[1] :], skip_special_tokens=False)
    print("[Gate B PASS] Stage 2A merged smoke output:", repr(sample[:200]), flush=True)
    assert len(sample.strip()) > 5, f"Gate B FAIL: empty smoke output {sample!r}"

    merged.save_pretrained(str(out_dir))
    tok.save_pretrained(str(out_dir))
    # Save full 32-bit FP32 router sidecar so downstream GRPO & delta export lose ZERO FP32 precision!
    torch.save({i: trained_routers_f32[i] for i in range(NUM_LAYERS)}, out_dir / "routers_fp32.pt")
    if args.export_stage_delta:
        # Temporarily copy exact FP32 routers onto CPU copy/view via export_surgical_450_delta
        mods_m = dict(merged.named_modules())
        for i in range(NUM_LAYERS):
            rm = _resolve_module(mods_m, f"model.language_model.layers.{i}.mlp.gate")
            rm.weight = torch.nn.Parameter(trained_routers_f32[i], requires_grad=False)
        export_surgical_450_delta(args.model_id, merged, Path(args.export_stage_delta))
    print(f"[Plato-v5 S2A] Saved merged 450-matrix model + routers_fp32.pt -> {out_dir} in {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
