"""
Qwen4-35B-A3B Stage 3: 3-Depth Orthogonal Procrustes Alignment & Controlled Surgical LoRA Training.

Mirrors the verified Plato Coder v2 pipeline (`stage3_v2_train_coder.py`) adapted for Qwen4-35B-A3B:
  - Loads native BF16 `Qwen/Qwen4-35B-A3B` directly (no NVFP4 unpacking required; 1x H200 / B200).
  - Hooks Qwen4's 3 QSA full-attention boundaries `STUDENT_HOOK_LAYERS = [11, 23, 35]` (30% / 60% / 90%),
    mean-pooling the 4 hyper-connection streams into `[B, T, 2048]` semantic residual vectors.
  - Fits 5-fold cross-validated Orthogonal Procrustes keys `Q^(d)` (`d in {0,1,2}`) mapping any
    3-depth teacher anchor `.npz` (DeepSeek-V4.1-Flash-1017 `[6,13,19]` or Ergo-1.1T `[20,42,58]`)
    into Qwen4's 3-depth manifold.
  - Trains TWO strictly controlled surgical BF16 LoRA arms strictly on the 410 pure-`Q8_0` matrices
    (QSA `q/k/v/o` + GDN `out/a/b` + 4-stream HC `down/inject` + shared experts; 0 routed experts,
    0 PLE, 0 MTP, 0 vision touched):
      * armA_sft          (lambda = 0.0)
      * armB_plato3depth  (lambda = 0.15, singular-value weighted across all 3 QSA depths)

Modes (OS-isolated for zero VRAM leakage):
  python stage3_qwen4_train_plato.py align  --teacher-npz ... --meta-json ... --out-dir ...
  python stage3_qwen4_train_plato.py train  --arm armA_sft --lam 0.0 --train-jsonl ... --keys-npz ... --out-dir ...
  python stage3_qwen4_train_plato.py train  --arm armB_plato3depth --lam 0.15 --train-jsonl ... --keys-npz ... --out-dir ...
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from qwen4_plato_common import (  # noqa: E402
    QWEN4_HF_ID,
    STUDENT_HOOK_LAYERS,
    build_surgical_module_map,
    pool_qwen4_hc_hidden,
    sorted_teacher_npz_keys,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def fit_procrustes_cv(T_pca: np.ndarray, S_raw: np.ndarray, r: int = 256, folds: int = 5) -> dict:
    """5-fold CV Orthogonal Procrustes between teacher PCA-r anchors and student hidden states."""
    from scipy.linalg import orthogonal_procrustes

    T = T_pca.astype(np.float64)
    S = S_raw.astype(np.float64)
    N = T.shape[0]
    mu_T = T.mean(axis=0)
    mu_S = S.mean(axis=0)
    Tc = T - mu_T
    Sc = S - mu_S

    _, sv_S, Vt_S = np.linalg.svd(Sc, full_matrices=False)
    r_eff = min(r, N - 2, Tc.shape[1], Vt_S.shape[0])
    P_S = Vt_S[:r_eff].T  # [d_S, r_eff]
    Z_S = Sc @ P_S        # [N, r_eff]
    Z_T = Tc[:, :r_eff]

    idx = np.arange(N)
    fold_cos = []
    for f in range(folds):
        val = (idx % folds) == f
        tr = ~val
        R_f, _ = orthogonal_procrustes(Z_T[tr], Z_S[tr])
        pred = Z_T[val] @ R_f
        true = Z_S[val]
        dots = np.sum(pred * true, axis=1)
        norms = np.linalg.norm(pred, axis=1) * np.linalg.norm(true, axis=1) + 1e-8
        fold_cos.append(float(np.mean(dots / norms)))

    R_full, _ = orthogonal_procrustes(Z_T, Z_S)
    # Weight vector proportional to sqrt(singular value) in aligned subspace
    sv_w = np.sqrt(np.maximum(sv_S[:r_eff], 1e-6))
    sv_w = sv_w / (np.mean(sv_w) + 1e-8)
    r_eff_energy = float((np.sum(sv_S[:r_eff] ** 2) ** 2) / (np.sum(sv_S[:r_eff] ** 4) + 1e-12))

    return {
        "mu_T": mu_T.astype(np.float32),
        "mu_S": mu_S.astype(np.float32),
        "P_S": P_S.astype(np.float32),
        "R": R_full.astype(np.float32),
        "sv_w": sv_w.astype(np.float32),
        "cv_cos_mean": float(np.mean(fold_cos)),
        "cv_cos_std": float(np.std(fold_cos)),
        "r_eff": round(r_eff_energy, 2),
        "n_anchors": int(N),
        "r": int(r_eff),
    }


def get_qwen4_layers(model):
    """Locate `model.language_model.layers` (handles PEFT-wrapped or raw Qwen4MoeForConditionalGeneration)."""
    cur = model
    for _ in range(6):
        if hasattr(cur, "layers") and isinstance(getattr(cur, "layers"), torch.nn.ModuleList):
            return cur.layers
        advanced = False
        for attr in ("base_model", "model", "language_model"):
            if hasattr(cur, attr) and getattr(cur, attr) is not cur:
                cur = getattr(cur, attr)
                advanced = True
                break
        if not advanced:
            break
    raise RuntimeError(f"Could not locate Qwen4 ModuleList `layers` under {type(model).__name__}")


def load_qwen4_bf16(model_id: str = QWEN4_HF_ID, device_map: str = "auto"):
    import gc
    from transformers import AutoModelForCausalLM, AutoTokenizer

    eff_map: str | dict = device_map
    if (
        device_map == "auto"
        and torch.cuda.is_available()
        and torch.cuda.device_count() == 1
        and torch.cuda.get_device_properties(0).total_memory >= 130 * (1024**3)
    ):
        eff_map = {"": 0}

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = None
    last_err = None
    # Qwen4-35B-A3B config.json declares Qwen4MoeForConditionalGeneration (ImageTextToText).
    try:
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            device_map=eff_map,
            trust_remote_code=True,
        )
    except Exception as e:
        last_err = str(e)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if model is None:
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                dtype=torch.bfloat16,
                device_map=eff_map,
                trust_remote_code=True,
            )
        except Exception as e:
            raise RuntimeError(f"Failed loading {model_id}: ImageTextToText={last_err}; CausalLM={e}") from e
    if hasattr(model, "config"):
        model.config.use_cache = False
    if hasattr(model, "language_model") and hasattr(model.language_model, "config"):
        model.language_model.config.use_cache = False
    return tok, model


def parse_completion_to_assistant_msg(comp: str, track: str) -> dict:
    """Parse `<think>...</think>answer` (and `<tool_call>` blocks for BFCL) into a native Qwen4 assistant message dict."""
    import re

    think = ""
    rest = comp
    if "</think>" in rest:
        t_part, rest = rest.split("</think>", 1)
        think = t_part.replace("<think>", "").strip()
        rest = rest.strip()
    if track == "tool_use_bfcl" and "<tool_call>" in rest:
        calls = []
        for fn_name, body in re.findall(r"<tool_call>\s*<function=([^>]+)>(.*?)</function>\s*</tool_call>", rest, flags=re.DOTALL):
            args = {}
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


def _extract_ids(enc) -> list[int]:
    if hasattr(enc, "input_ids"):
        enc = enc["input_ids"]
    elif isinstance(enc, dict) and "input_ids" in enc:
        enc = enc["input_ids"]
    if isinstance(enc, list) and enc and isinstance(enc[0], list):
        enc = enc[0]
    return [int(x) for x in enc]


def encode_qwen4_example(tok, ex: dict, max_seq_len: int) -> tuple[list[int], int]:
    """
    Use Qwen4's native `tok.apply_chat_template(..., tokenize=True)` end-to-end (NO string decode/re-tokenize!).
    Guarantees: single `<think>`, exact `encoding_qwen4.py` control tokens, native `<tool_call>` rendering,
    and exact `<|im_end|>` EOS termination.
    Returns `(full_ids[:max_seq_len], prompt_len)`.
    """
    messages = ex["messages"]
    tools = ex.get("tools")
    p_kwargs = {"tokenize": True, "add_generation_prompt": True}
    f_kwargs = {"tokenize": True, "add_generation_prompt": False}
    if tools:
        p_kwargs["tools"] = tools
        f_kwargs["tools"] = tools

    prompt_ids = _extract_ids(tok.apply_chat_template(messages, **p_kwargs))
    asst_msg = parse_completion_to_assistant_msg(ex["completion_text"], ex.get("track", ""))
    full_ids = _extract_ids(tok.apply_chat_template(messages + [asst_msg], **f_kwargs))

    # Sanity alignment: full_ids should share exact prefix with prompt_ids (up to `<think>`)
    prefix_match = 0
    for a, b in zip(prompt_ids, full_ids):
        if a != b:
            break
        prefix_match += 1
    prompt_len = prefix_match if prefix_match >= max(1, len(prompt_ids) - 2) else min(len(prompt_ids), len(full_ids) - 1)
    return full_ids[:max_seq_len], min(prompt_len, max_seq_len - 1)


def model_input_device(model) -> torch.device:
    try:
        emb = model.get_input_embeddings()
        if emb is not None and hasattr(emb, "weight"):
            return emb.weight.device
    except Exception:
        pass
    return next(model.parameters()).device


def cmd_align(args) -> int:
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok, model = load_qwen4_bf16(args.model_id)
    model.eval()

    layers = get_qwen4_layers(model)
    assert len(layers) == 40, f"Expected 40 Qwen4 layers, got {len(layers)}"
    in_dev = model_input_device(model)
    captured: dict[int, torch.Tensor] = {}

    def make_hook(li: int):
        def _hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            captured[li] = pool_qwen4_hc_hidden(h).detach()
        return _hook

    handles = [layers[li].register_forward_hook(make_hook(li)) for li in STUDENT_HOOK_LAYERS]

    teacher_npz = np.load(args.teacher_npz)
    meta = json.loads(Path(args.meta_json).read_text(encoding="utf-8"))
    teacher_keys = sorted_teacher_npz_keys(list(teacher_npz.files))
    assert len(teacher_keys) == len(STUDENT_HOOK_LAYERS), f"Expected 3 teacher depths, got {teacher_keys}"

    S_lists = {li: [] for li in STUDENT_HOOK_LAYERS}
    T_lists = {k: [] for k in teacher_keys}
    cursor = 0
    gate_checked = False
    with torch.no_grad():
        for ex_idx, ex in enumerate(meta["examples"]):
            n_anc = int(ex["n_anchors"])
            full_ids, comp_start = encode_qwen4_example(tok, ex, args.max_seq_len)
            input_ids = torch.tensor([full_ids], dtype=torch.long, device=in_dev)
            seq_len = input_ids.shape[1]
            # Map proportional anchor positions across the completion span
            comp_len = max(1, seq_len - comp_start)
            rel_pos = ex.get("rel_positions") or np.linspace(0.05, 0.95, n_anc).tolist()
            tok_idxs = [min(seq_len - 1, comp_start + int(rp * (comp_len - 1))) for rp in rel_pos[:n_anc]]

            captured.clear()
            _ = model(input_ids=input_ids)
            if not gate_checked:
                dec_comp = tok.decode(full_ids[comp_start:], skip_special_tokens=False)
                assert "<think><think>" not in tok.decode(full_ids, skip_special_tokens=False), "Gate A FAIL: double <think>!"
                assert "<|im_end|>" in dec_comp[-32:], f"Gate A FAIL: missing <|im_end|> EOS! tail={dec_comp[-60:]!r}"
                print(f"  [Gate A PASS] Native Qwen4 completion head={dec_comp[:90]!r} | tail={dec_comp[-60:]!r}", flush=True)
                for li in STUDENT_HOOK_LAYERS:
                    assert li in captured, f"Gate A FAIL: layer {li} hook did not fire!"
                    t = captured[li]
                    assert t.ndim == 3 and t.shape[-1] == 2048, f"Gate A FAIL: layer {li} pooled shape {tuple(t.shape)}"
                    assert torch.isfinite(t).all(), f"Gate A FAIL: non-finite values at layer {li}"
                print(
                    f"  [Gate A PASS] Hooked Qwen4 QSA layers {STUDENT_HOOK_LAYERS} cleanly: "
                    + ", ".join(f"L{li}={tuple(captured[li].shape)}" for li in STUDENT_HOOK_LAYERS),
                    flush=True,
                )
                gate_checked = True
            for li, tk in zip(STUDENT_HOOK_LAYERS, teacher_keys):
                h_sel = captured[li][0, tok_idxs, :].float().cpu().numpy()
                S_lists[li].append(h_sel)
                T_lists[tk].append(teacher_npz[tk][cursor:cursor + len(tok_idxs)])
            cursor += n_anc
            if (ex_idx + 1) % 100 == 0 or (ex_idx + 1) == len(meta["examples"]):
                print(f"  Aligned forward pass {ex_idx+1}/{len(meta['examples'])} ({cursor:,} anchors)", flush=True)

    for h in handles:
        h.remove()

    report = {"student": args.model_id, "student_layers": STUDENT_HOOK_LAYERS, "teacher_keys": teacher_keys, "depths": {}}
    save_dict = {}
    for d_idx, (li, tk) in enumerate(zip(STUDENT_HOOK_LAYERS, teacher_keys)):
        T_mat = np.concatenate(T_lists[tk], axis=0)
        S_mat = np.concatenate(S_lists[li], axis=0)
        km = fit_procrustes_cv(T_mat, S_mat, r=args.pca_dim, folds=5)
        for field in ("mu_T", "mu_S", "P_S", "R", "sv_w"):
            save_dict[f"d{d_idx}_{field}"] = km[field]
        report["depths"][f"L{li}_to_{tk}"] = {
            k: km[k] for k in ("n_anchors", "r", "cv_cos_mean", "cv_cos_std", "r_eff")
        }
        print(f"  Depth {d_idx} (QSA L{li} <-> {tk}): cv_cos={km['cv_cos_mean']:.4f} +/- {km['cv_cos_std']:.4f}, r_eff={km['r_eff']}", flush=True)

    np.savez(out_dir / "qwen4_plato_3depth_keys.npz", **save_dict)
    (out_dir / "qwen4_alignment_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved keys & alignment report to {out_dir} in {time.time() - t0:.1f}s", flush=True)
    return 0


def cmd_train(args) -> int:
    from peft import LoraConfig, get_peft_model

    set_seed(args.seed)
    t0 = time.time()
    out_dir = Path(args.out_dir) / args.arm
    out_dir.mkdir(parents=True, exist_ok=True)

    tok, model = load_qwen4_bf16(args.model_id)
    for p in model.parameters():
        p.requires_grad = False

    # Restrict PEFT LoRA strictly to the 410 pure-Q8_0 surgical modules!
    surgical_map = build_surgical_module_map(include_shared_experts=not args.no_shared_experts)
    # Match exact module names present on this loaded model (handles `model.language_model.layers.*` vs `language_model.layers.*`)
    model_linear_names = {
        name for name, mod in model.named_modules()
        if isinstance(mod, torch.nn.Linear)
    }
    valid_targets = []
    for full_name in sorted(surgical_map.keys()):
        if full_name in model_linear_names:
            valid_targets.append(full_name)
        else:
            # Strip leading `model.` if unwrapped CausalLM/VLM differs by one prefix level
            alt = full_name[len("model."):] if full_name.startswith("model.") else ("model." + full_name)
            if alt in model_linear_names:
                valid_targets.append(alt)
    expected_n = len(surgical_map)
    assert len(valid_targets) == expected_n, (
        f"Gate A FAIL: matched {len(valid_targets)}/{expected_n} surgical Q8_0 linear modules! "
        f"Sample model linear names: {sorted(n for n in model_linear_names if '.layers.3.' in n)[:8]}"
    )
    print(f"[{args.arm}] Gate A PASS: matched {len(valid_targets)}/{expected_n} pure-Q8_0 surgical modules", flush=True)

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        target_modules=valid_targets,
    )
    model = get_peft_model(model, lora_cfg)
    if args.grad_checkpoint:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.print_trainable_parameters()

    layers = get_qwen4_layers(model)
    in_dev = model_input_device(model)

    # Load Procrustes keys if lambda > 0 (on each hooked layer's actual device)
    keys = None
    if args.lam > 0.0:
        knpz = np.load(args.keys_npz)
        keys = []
        for d_idx, li in enumerate(STUDENT_HOOK_LAYERS):
            ldev = next(layers[li].parameters()).device
            keys.append({
                "mu_T": torch.tensor(knpz[f"d{d_idx}_mu_T"], dtype=torch.float32, device=ldev),
                "mu_S": torch.tensor(knpz[f"d{d_idx}_mu_S"], dtype=torch.float32, device=ldev),
                "P_S": torch.tensor(knpz[f"d{d_idx}_P_S"], dtype=torch.float32, device=ldev),
                "R": torch.tensor(knpz[f"d{d_idx}_R"], dtype=torch.float32, device=ldev),
                "sv_w": torch.tensor(knpz[f"d{d_idx}_sv_w"], dtype=torch.float32, device=ldev),
            })

    rows = [json.loads(l) for l in Path(args.train_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"[{args.arm}] Training on {len(rows)} examples | lam={args.lam} | r={args.lora_r} | lr={args.lr} | epochs={args.epochs}", flush=True)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    total_steps = max(1, (len(rows) * args.epochs) // args.grad_accum)
    warmup = max(1, int(0.05 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    captured: dict[int, torch.Tensor] = {}
    handles = []
    if args.lam > 0.0:
        for li in STUDENT_HOOK_LAYERS:
            def _mk(idx):
                def _h(_m, _i, o):
                    h = o[0] if isinstance(o, tuple) else o
                    captured[idx] = pool_qwen4_hc_hidden(h)
                return _h
            handles.append(layers[li].register_forward_hook(_mk(li)))

    model.train()
    opt.zero_grad()
    step = 0
    skipped_nan = 0
    accum_count = 0
    logged_tracks: set[str] = set()
    for ep in range(args.epochs):
        random.shuffle(rows)
        ce_sum, align_sum, n_ex, n_aligned = 0.0, 0.0, 0, 0
        for idx_r, ex in enumerate(rows):
            full_ids, comp_start = encode_qwen4_example(tok, ex, args.max_seq_len)
            tr = ex.get("track", "")
            if ep == 0 and tr not in logged_tracks:
                dec_c = tok.decode(full_ids[comp_start:], skip_special_tokens=False)
                print(f"  [{args.arm}] Sample {tr}: head={dec_c[:80]!r} | tail={dec_c[-60:]!r}", flush=True)
                logged_tracks.add(tr)
            input_ids = torch.tensor([full_ids], dtype=torch.long, device=in_dev)
            labels = input_ids.clone()
            labels[:, :comp_start] = -100
            if (labels != -100).sum().item() == 0:
                continue

            captured.clear()
            out = model(input_ids=input_ids, labels=labels)
            loss_ce = out.loss.float()
            loss_align = torch.zeros((), device=loss_ce.device, dtype=torch.float32)

            if args.lam > 0.0 and ex.get("teacher_pca_targets") is not None:
                seq_len = input_ids.shape[1]
                comp_len = max(1, seq_len - comp_start)
                tok_idxs = [min(seq_len - 1, comp_start + int(rp * (comp_len - 1))) for rp in ex["rel_positions"]]
                for d_idx, li in enumerate(STUDENT_HOOK_LAYERS):
                    h_s = captured[li][0, tok_idxs, :].float()
                    k = keys[d_idx]
                    r_eff = k["R"].shape[0]
                    z_s = (h_s - k["mu_S"]) @ k["P_S"]
                    t_pca = torch.tensor(ex["teacher_pca_targets"][d_idx], dtype=torch.float32, device=h_s.device)
                    z_t_mapped = ((t_pca - k["mu_T"])[:, :r_eff]) @ k["R"]
                    w = k["sv_w"]
                    cos = F.cosine_similarity(z_s * w, z_t_mapped * w, dim=-1, eps=1e-6)
                    loss_align = loss_align + ((1.0 - cos.mean()) / len(STUDENT_HOOK_LAYERS)).to(loss_ce.device)
                n_aligned += 1

            loss = (loss_ce + args.lam * loss_align) / args.grad_accum
            if not torch.isfinite(loss):
                skipped_nan += 1
                print(f"  [WARN {args.arm}] Skipping non-finite loss at ep={ep+1} ex={idx_r+1} (ce={loss_ce.item()}, align={loss_align.item()})", flush=True)
                continue

            loss.backward()
            ce_sum += float(loss_ce.detach().cpu())
            align_sum += float(loss_align.detach().cpu())
            n_ex += 1
            accum_count += 1

            if accum_count >= args.grad_accum or (idx_r + 1) == len(rows):
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, 0.5)
                if torch.isfinite(grad_norm):
                    opt.step()
                    sched.step()
                    step += 1
                else:
                    skipped_nan += 1
                    print(f"  [WARN {args.arm}] Skipped non-finite grad_norm={grad_norm} at ep={ep+1} ex={idx_r+1} (step={step})", flush=True)
                opt.zero_grad()
                accum_count = 0

            if (idx_r + 1) % 100 == 0:
                print(
                    f"  [{args.arm}] ep={ep+1} ex={idx_r+1}/{len(rows)} "
                    f"ce={ce_sum/max(1,n_ex):.4f} align={align_sum/max(1,n_aligned):.4f} step={step} skip_nan={skipped_nan}",
                    flush=True,
                )

        print(
            f"  Epoch {ep+1}/{args.epochs} | ce={ce_sum/max(1,n_ex):.4f} "
            f"| align={align_sum/max(1,n_aligned):.4f} (n_aligned={n_aligned}) | step={step} | skip_nan={skipped_nan}",
            flush=True,
        )

    for h in handles:
        h.remove()

    # Fail-fast Gate B: verify every trainable LoRA weight is 100% finite!
    for n, p in model.named_parameters():
        if p.requires_grad:
            assert torch.isfinite(p).all(), f"Gate B FAIL: non-finite parameter {n}!"
    assert n_ex > 0 and math.isfinite(ce_sum / max(1, n_ex)), f"Gate B FAIL: final CE non-finite!"

    model.save_pretrained(str(out_dir))
    summary = {
        "arm": args.arm,
        "lam": args.lam,
        "epochs": args.epochs,
        "lora_r": args.lora_r,
        "n_targets": len(valid_targets),
        "n_train_rows": len(rows),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[{args.arm}] Saved surgical PEFT adapter to {out_dir} ({summary['elapsed_s']}s)", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_al = sub.add_parser("align")
    p_al.add_argument("--model-id", default=QWEN4_HF_ID)
    p_al.add_argument("--teacher-npz", required=True)
    p_al.add_argument("--meta-json", required=True)
    p_al.add_argument("--out-dir", required=True)
    p_al.add_argument("--pca-dim", type=int, default=256)
    p_al.add_argument("--max-seq-len", type=int, default=3840)

    p_tr = sub.add_parser("train")
    p_tr.add_argument("--model-id", default=QWEN4_HF_ID)
    p_tr.add_argument("--arm", required=True)
    p_tr.add_argument("--lam", type=float, default=0.15)
    p_tr.add_argument("--train-jsonl", required=True)
    p_tr.add_argument("--keys-npz", default="")
    p_tr.add_argument("--out-dir", required=True)
    p_tr.add_argument("--epochs", type=int, default=2)
    p_tr.add_argument("--lr", type=float, default=1.5e-5)
    p_tr.add_argument("--grad-accum", type=int, default=4)
    p_tr.add_argument("--lora-r", type=int, default=32)
    p_tr.add_argument("--lora-alpha", type=int, default=64)
    p_tr.add_argument("--max-seq-len", type=int, default=3840)
    p_tr.add_argument("--no-shared-experts", action="store_true")
    p_tr.add_argument("--no-grad-checkpoint", dest="grad_checkpoint", action="store_false")
    p_tr.set_defaults(grad_checkpoint=True)
    p_tr.add_argument("--seed", type=int, default=42)

    args = ap.parse_args()
    return cmd_align(args) if args.cmd == "align" else cmd_train(args)


if __name__ == "__main__":
    raise SystemExit(main())
