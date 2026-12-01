"""
Stage 2 — Controlled Plato's Key Manifold Distillation Ablation (Arm A vs Arm B).

Runs two strictly apples-to-apples LoRA fine-tunes on the exact same Student, seed,
batches, optimizer, and LR:
  - Arm A (lambda = 0.0): Standard Next-Token LoRA SFT on verified teacher coding traces.
  - Arm B (lambda > 0.0): Exact same LoRA SFT + Plato's Key Procrustes Cosine-Manifold
    Loss at the top 3 automatically aligned (teacher_layer -> student_layer) pairs!

All Procrustes maps (R_l, s_l) are fit CLOSED-FORM on 512 code-line anchor states
BEFORE training starts (5-fold held-out CV cosine printed for verification).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from align_utils import (
    apply_plato_key,
    eval_cv_alignment,
    fit_plato_key,
    map_chars_to_token_indices,
)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_transformer_layers(model: torch.nn.Module) -> list[torch.nn.Module]:
    candidates = [
        ("base_model", "model", "model", "layers"),
        ("base_model", "model", "model", "language_model", "layers"),
        ("model", "layers"),
        ("model", "language_model", "layers"),
        ("transformer", "h"),
    ]
    for path in candidates:
        cur: Any = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and isinstance(cur, torch.nn.ModuleList) and len(cur) > 0:
            return list(cur)
    raise RuntimeError(f"Could not locate decoder layers on {type(model).__name__}")


def pick_5_layers(n_layers: int) -> list[int]:
    lo = max(1, int(n_layers * 0.25))
    hi = min(n_layers - 2, int(n_layers * 0.82))
    return sorted(list(set(int(x) for x in np.round(np.linspace(lo, hi, 5)))))


def prepare_student_examples(
    samples: list[dict[str, Any]],
    tok,
    max_seq_len: int,
) -> list[dict[str, Any]]:
    """Tokenize every sample for the Student and compute exact 1-to-1 line-end token maps."""
    prepared = []
    for s in samples:
        full_text = s["full_text"]
        code_start = s["code_char_start"]
        enc = tok(
            full_text,
            return_offsets_mapping=True,
            truncation=True,
            max_length=max_seq_len,
            add_special_tokens=True,
        )
        input_ids = enc["input_ids"]
        offsets = [tuple(x) for x in enc["offset_mapping"]]

        # Completion-only CE labels (mask prompt tokens with -100 so loss focuses on code!)
        labels = list(input_ids)
        for idx, (cs, ce) in enumerate(offsets):
            if ce <= code_start:
                labels[idx] = -100
        if all(l == -100 for l in labels):
            continue

        # Align teacher harvested line_chars -> student exact token positions
        s_tok_idxs = map_chars_to_token_indices(offsets, s["line_chars"], len(input_ids))
        paired_global_rows = []
        paired_s_toks = []
        seen = set()
        for local_i, st_i in enumerate(s_tok_idxs):
            if st_i >= 0 and st_i not in seen:
                paired_global_rows.append(s["offset_start"] + local_i)
                paired_s_toks.append(st_i)
                seen.add(st_i)
        if len(paired_s_toks) < 2:
            continue

        prepared.append({
            "task_id": s["task_id"],
            "input_ids": input_ids,
            "labels": labels,
            "teacher_rows": paired_global_rows,
            "student_toks": paired_s_toks,
        })
    return prepared


@torch.no_grad()
def fit_student_plato_keys(
    model: torch.nn.Module,
    examples: list[dict[str, Any]],
    harvest: Any,
    student_layers: list[int],
    procrustes_rank: int = 128,
    max_anchor_lines: int = 768,
) -> list[dict[str, Any]]:
    """
    Sweep 5x5 (teacher_layer -> student_layer) alignment on student anchor line states,
    pick top 3 non-overlapping student layers, and fit exact closed-form Plato's Key maps!
    """
    t_layers = [int(x) for x in harvest["hook_layers"]]
    layers = get_transformer_layers(model)

    captured: dict[int, torch.Tensor] = {}
    handles = []
    for sl in student_layers:
        def make_h(idx: int):
            def fn(_m, _i, out):
                h = out[0] if isinstance(out, tuple) else out
                captured[idx] = h.detach()
            return fn
        handles.append(layers[sl].register_forward_hook(make_h(sl)))

    s_buf: dict[int, list[np.ndarray]] = {sl: [] for sl in student_layers}
    t_row_indices: list[int] = []

    model.eval()
    for ex in tqdm(examples, desc="Extracting student anchors for Procrustes"):
        if len(t_row_indices) >= max_anchor_lines:
            break
        ids = torch.tensor([ex["input_ids"]], dtype=torch.long, device=model.device)
        captured.clear()
        _ = model(input_ids=ids, use_cache=False)
        idx_t = torch.tensor(ex["student_toks"], dtype=torch.long)
        for sl in student_layers:
            hf = captured[sl][0]
            s_buf[sl].append(hf.index_select(0, idx_t.to(hf.device)).float().cpu().numpy())
        t_row_indices.extend(ex["teacher_rows"])

    for h in handles:
        h.remove()

    t_rows = np.array(t_row_indices, dtype=np.int64)
    H_s_all = {sl: np.concatenate(s_buf[sl], axis=0) for sl in student_layers}

    print("\n  5-Fold Held-Out Cross-Family Line-Alignment Heatmap (Teacher L -> Student L):")
    print("  T\\S  " + " ".join(f"L{sl:>2d}  " for sl in student_layers))
    best_for_student: dict[int, tuple[float, int, float]] = {}
    for tl in t_layers:
        Zt = harvest[f"Z_L{tl}"][t_rows].astype(np.float32)
        row_s = []
        for sl in student_layers:
            cos_v, r2_v = eval_cv_alignment(Zt, H_s_all[sl], k=procrustes_rank, folds=5)
            row_s.append(f"{cos_v:0.3f}")
            if sl not in best_for_student or cos_v > best_for_student[sl][0]:
                best_for_student[sl] = (cos_v, tl, r2_v)
        print(f"  L{tl:>2d}: " + " ".join(row_s))

    # Pick top 3 student layers with strongest held-out alignment
    ranked = sorted(best_for_student.items(), key=lambda kv: kv[1][0], reverse=True)[:3]
    ranked.sort(key=lambda kv: kv[0])

    fitted: list[dict[str, Any]] = []
    print("\n  Selected Plato's Key Layer Pairs (closed-form Procrustes):")
    for sl, (cos_v, tl, r2_v) in ranked:
        Zt_anchor = harvest[f"Z_L{tl}"][t_rows].astype(np.float32)
        key = fit_plato_key(Zt_anchor, H_s_all[sl], k=procrustes_rank)
        # Pre-project ALL harvested teacher rows into Student space [total_lines, d_s] FP16!
        Z_full = harvest[f"Z_L{tl}"].astype(np.float32)
        H_target_full = apply_plato_key(key, Z_full).astype(np.float16)
        fitted.append({
            "teacher_layer": tl,
            "student_layer": sl,
            "cv_cos": cos_v,
            "cv_r2": r2_v,
            "mu_S": torch.tensor(key["mu_S"], dtype=torch.float32),
            "H_target_full": H_target_full,
        })
        print(f"    Teacher L{tl:>2d} -> Student L{sl:>2d} | CV cos={cos_v:.4f} | R^2={r2_v:.4f} | scale={key['scale']:.4f}")
    return fitted


def train_one_arm(
    student_id: str,
    arm_name: str,
    lam: float,
    train_examples: list[dict[str, Any]],
    val_examples: list[dict[str, Any]],
    aligned_layers: list[dict[str, Any]],
    out_dir: Path,
    epochs: int,
    lr: float,
    grad_accum: int,
    lora_r: int,
    seed: int,
) -> dict[str, Any]:
    print(f"\n==================== TRAINING {arm_name} (lambda={lam}) ====================")
    seed_everything(seed)

    base = AutoModelForCausalLM.from_pretrained(
        student_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    base.gradient_checkpointing_enable()
    base.config.use_cache = False

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base, lora_cfg)
    model.print_trainable_parameters()

    # Hook target student layers (keeping gradient graph attached!)
    hook_outs: dict[int, torch.Tensor] = {}
    handles = []
    if lam > 0.0:
        dec_layers = get_transformer_layers(model)
        for item in aligned_layers:
            sl = item["student_layer"]
            def make_h(idx: int):
                def fn(_m, _i, out):
                    h = out[0] if isinstance(out, tuple) else out
                    hook_outs[idx] = h
                return fn
            handles.append(dec_layers[sl].register_forward_hook(make_h(sl)))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = max(1, (len(train_examples) * epochs) // grad_accum)
    warmup = max(5, int(total_steps * 0.08))

    def lr_mult(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_mult)

    def compute_step_loss(ex: dict[str, Any]) -> tuple[torch.Tensor, float, float]:
        ids = torch.tensor([ex["input_ids"]], dtype=torch.long, device=model.device)
        lbl = torch.tensor([ex["labels"]], dtype=torch.long, device=model.device)
        hook_outs.clear()
        out = model(input_ids=ids, labels=lbl)
        ce_loss = out.loss

        if lam <= 0.0:
            return ce_loss, float(ce_loss.item()), 0.0

        man_losses = []
        s_toks = torch.tensor(ex["student_toks"], dtype=torch.long)
        t_rows = ex["teacher_rows"]
        for item in aligned_layers:
            sl = item["student_layer"]
            h_full = hook_outs[sl][0]  # [seq, d_s] WITH grad
            dev = h_full.device
            h_s = h_full.index_select(0, s_toks.to(dev)).float()
            h_t = torch.from_numpy(item["H_target_full"][t_rows].astype(np.float32)).to(dev)
            mu_s = item["mu_S"].to(dev)
            # Centered cosine alignment loss (scale-invariant, rock-solid gradients!)
            cos = F.cosine_similarity(h_s - mu_s, h_t - mu_s, dim=-1)
            man_losses.append((1.0 - cos).mean())

        man_loss = torch.stack(man_losses).mean()
        total = ce_loss + lam * man_loss
        return total, float(ce_loss.item()), float(man_loss.item())

    t0 = time.time()
    model.train()
    opt.zero_grad(set_to_none=True)
    global_step = 0
    ce_hist, man_hist = [], []

    for ep in range(epochs):
        order = list(range(len(train_examples)))
        random.Random(seed + ep).shuffle(order)
        pbar = tqdm(order, desc=f"{arm_name} ep {ep+1}/{epochs}")
        for i, idx in enumerate(pbar):
            loss, ce_v, man_v = compute_step_loss(train_examples[idx])
            (loss / grad_accum).backward()
            ce_hist.append(ce_v)
            man_hist.append(man_v)
            if (i + 1) % grad_accum == 0 or (i + 1) == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % 10 == 0:
                    pbar.set_postfix(ce=f"{np.mean(ce_hist[-20:]):.3f}", man=f"{np.mean(man_hist[-20:]):.3f}")

    # Validation pass
    model.eval()
    val_ce, val_man = [], []
    with torch.no_grad():
        for ex in val_examples:
            _, ce_v, man_v = compute_step_loss(ex)
            val_ce.append(ce_v)
            val_man.append(man_v)

    for h in handles:
        h.remove()

    save_dir = out_dir / arm_name
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(save_dir)
    elapsed = round(time.time() - t0, 1)
    stats = {
        "arm": arm_name,
        "lambda": lam,
        "val_ce": float(np.mean(val_ce)),
        "val_manifold_loss": float(np.mean(val_man)),
        "train_time_s": elapsed,
        "adapter_dir": str(save_dir),
    }
    print(f"  [{arm_name}] DONE in {elapsed}s | val_CE={stats['val_ce']:.4f} | val_manifold={stats['val_manifold_loss']:.4f}")

    del model, base, opt
    torch.cuda.empty_cache()
    return stats


def main():
    ap = argparse.ArgumentParser(description="Controlled Plato's Key Manifold LoRA Ablation")
    ap.add_argument("--student", default="Qwen/Qwen3-8B")
    ap.add_argument("--run-dir", default="runs/ablation_01")
    ap.add_argument("--lambdas", default="0.0,0.15", help="Comma-separated lambdas; 0.0 is Plain SFT baseline")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--max-seq-len", type=int, default=1024)
    ap.add_argument("--procrustes-rank", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    harvest = np.load(run_dir / "harvest.npz", allow_pickle=False)
    samples = [json.loads(line) for line in (run_dir / "samples.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]

    tok = AutoTokenizer.from_pretrained(args.student, trust_remote_code=True, use_fast=True)
    examples = prepare_student_examples(samples, tok, args.max_seq_len)
    print(f"Prepared {len(examples)} line-aligned training/val examples for Student {args.student}")

    # Deterministic 90/10 train/val split
    n_val = max(20, int(len(examples) * 0.1))
    val_examples = examples[:n_val]
    train_examples = examples[n_val:]

    # Fit closed-form Plato's Key once on the clean base student
    print("\nLoading base student once to fit closed-form Plato's Key Procrustes rotations...")
    base_probe = AutoModelForCausalLM.from_pretrained(
        args.student,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    s_layers = pick_5_layers(len(get_transformer_layers(base_probe)))
    aligned_layers = fit_student_plato_keys(
        base_probe,
        train_examples,
        harvest,
        s_layers,
        procrustes_rank=args.procrustes_rank,
    )
    del base_probe
    torch.cuda.empty_cache()

    lambdas = [float(x) for x in args.lambdas.split(",")]
    results = []
    for idx, lam in enumerate(lambdas):
        arm = "armA_sft" if abs(lam) < 1e-8 else f"armB_plato_l{str(lam).replace('.', 'p')}"
        st = train_one_arm(
            student_id=args.student,
            arm_name=arm,
            lam=lam,
            train_examples=train_examples,
            val_examples=val_examples,
            aligned_layers=aligned_layers,
            out_dir=run_dir,
            epochs=args.epochs,
            lr=args.lr,
            grad_accum=args.grad_accum,
            lora_r=args.lora_r,
            seed=args.seed,
        )
        results.append(st)

    summary = {
        "teacher": str(harvest["teacher_model"]),
        "student": args.student,
        "aligned_layers": [
            {
                "teacher_layer": a["teacher_layer"],
                "student_layer": a["student_layer"],
                "cv_cos": a["cv_cos"],
                "cv_r2": a["cv_r2"],
            }
            for a in aligned_layers
        ],
        "arms": results,
    }
    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nTraining ablation complete! Summary -> {run_dir / 'train_summary.json'}")


if __name__ == "__main__":
    main()
