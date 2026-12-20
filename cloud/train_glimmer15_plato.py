#!/usr/bin/env python3
"""
Muse Glimmer 1.5 (30B) `Plato's Key` End-to-End Trainer (`train_glimmer15_plato.py`)
====================================================================================
Subcommands:
  1. `build-mix`:
       Binds the 1,502 sandbox-verified `DeepSeek-V4.1-Flash-1214` bimodal trajectories +
       24,821 3-depth `[L6, L13, L19]` `PCA-512` anchors onto Muse Glimmer 1.5's Harmony
       multi-recipient + ATEM parallel-tool format (`glimmer15_train_mix.jsonl`).
  2. `sft-cka` (Stage 2A on Pure BF16 `meta-models/Muse-Glimmer-1.5-30B`):
       416-matrix `r=64` LoRA + Unbiased Song/Kornblith U-Statistic Linear CKA (`HSIC_1`)
       on Global-NoPE layers `[15, 27, 39]` + DFlash-2 tap cosine anchor on `[1, 13, 25, 37, 49]`
       (0.00 GB extra VRAM via `lora_disabled`) + chunked softcapped cross-entropy.
  3. `grpo` (Stage 2B on Pure BF16):
       Single-model in-VRAM bimodal `Dr. GRPO` across 5 verified sandboxed tracks
       (`competitive_lcb_v6`, `software_bigcodebench_hard`, `stem_math_reasoning`,
       `ee_verilog`, `tool_use_bfcl`) using 4x prefill-shared batched hybrid-KV generation
       + unbiased fixed-denominator (`2048.0`) clipped surrogate + Schulman `k3` reverse-KL.
  4. `qad-int4` (Stage 3 QAD `gs=256` Self-Distillation):
       Uses finished Pure BF16 `Glimmer-1.5-Plato` as its own exact logit + hidden-state teacher
       while optimizing a fresh `ste_gs256=True` QAD compensation LoRA directly on the uniform
       `sc=1, mn=1` `block_q4_K` (`gs=256`) grid, exporting `glimmer15_plato_q4k_gs256.npz`
       (`non_uniform = 0` guaranteed for `w4a8-gfx1100.cu`).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from glimmer15_plato_common import (  # noqa: E402
    CKA_HOOK_LAYERS,
    DFLASH_TAP_LAYERS,
    GLIMMER15_HF_ID,
    GLIMMER15_INT4_HF_ID,
    HIDDEN_SIZE,
    NUM_LAYERS,
    apply_lora_416_safetensors_inplace,
    attach_lora_416,
    default_effort_for_track,
    encode_glimmer15_harmony_example,
    export_packed_q4k_gs256_archive,
    fused_chunked_softcap_ce_and_logprobs,
    fused_chunked_softcap_kl_distill,
    generate_glimmer15_group_rollouts,
    load_glimmer15_bf16_from_hf,
    load_glimmer15_int4_from_hf,
    lora_disabled,
    merge_and_unwrap_lora_416,
    parse_harmony_raw_output,
    save_lora_416_safetensors,
    unbiased_linear_cka_loss_single,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================================
# 1. `build-mix`: Bind `DeepSeek-V4.1-Flash-1214` Verified Rows + 3-Depth Anchors
# ============================================================================
def sorted_npz_depth_keys(keys: list[str]) -> list[str]:
    z_keys = [k for k in keys if k.startswith("Z_l")]
    z_keys.sort(key=lambda k: int(k.split("_l")[1]))
    assert len(z_keys) == 3, f"Expected 3 Z_l* depth arrays, found {z_keys}"
    return z_keys


_INKLING_MSG_RE = re.compile(r"<\|message_(system|user|model)\|><\|content_text\|>(.*?)<\|end_message\|>", re.DOTALL)
_INKLING_THINK_RE = re.compile(r"<\|content_thinking\|>(.*?)<\|end_message\|>", re.DOTALL)
_INKLING_ANS_RE = re.compile(r"<\|content_text\|>(.*?)<\|end_message\|>", re.DOTALL)


def load_ergo_1_1T_harmony_rows(ergo_dir: Path, inkling_tokenizer_id: str = "thinkingmachines/Inkling-2-Mini") -> list[dict[str, Any]]:
    """
    Bind all 489 verified `Amazon-FMR/Ergo` (1.1T / 55B MoE) coding solves + 11,575 3-depth `[L20, L42, L58]`
    `PCA-256` hidden-state anchors onto Glimmer Harmony format with exact completion-relative anchor offsets.
    """
    from transformers import AutoTokenizer

    comb_p = ergo_dir / "ergo_1_1T_combined_coding.jsonl"
    meta_p = ergo_dir / "ergo_1_1T_aligned_meta.json"
    npz_p = ergo_dir / "ergo_1_1T_3depth_anchors.npz"
    assert comb_p.is_file() and meta_p.is_file() and npz_p.is_file(), f"Missing Ergo 1.1T files in {ergo_dir}"

    comb_rows = [json.loads(line) for line in comb_p.read_text(encoding="utf-8").splitlines() if line.strip()]
    meta_list = json.loads(meta_p.read_text(encoding="utf-8"))
    npz = np.load(str(npz_p))
    tkeys = sorted_npz_depth_keys(list(npz.files))
    t_arrs = [npz[tk] for tk in tkeys]

    ink_tok = AutoTokenizer.from_pretrained(inkling_tokenizer_id, use_fast=True)
    out_rows: list[dict[str, Any]] = []
    for m in meta_list:
        ex = comb_rows[int(m["ex_idx"])]
        msgs: list[dict[str, str]] = []
        for role_tag, body in _INKLING_MSG_RE.findall(ex["prompt"]):
            txt = body.strip()
            if role_tag == "system" and txt.startswith("Thinking effort level:"):
                continue
            role = "assistant" if role_tag == "model" else role_tag
            msgs.append({"role": role, "content": txt})
        if not msgs:
            continue

        comp = ex["completion"]
        comp_for_tok = comp if comp.endswith("<|content_model_end_sampling|>") else (comp + "<|content_model_end_sampling|>")
        th = "\n".join(x.strip() for x in _INKLING_THINK_RE.findall(comp) if x.strip())
        ans = "\n".join(x.strip() for x in _INKLING_ANS_RE.findall(comp) if x.strip())
        if not th or not ans:
            continue

        p_len = len(ink_tok(ex["prompt"], add_special_tokens=False)["input_ids"])
        c_len = len(ink_tok(comp_for_tok, add_special_tokens=False)["input_ids"])
        denom = float(max(1, c_len - 1))
        rel_positions = [max(0.0, min(1.0, (int(t_idx) - p_len) / denom)) for t_idx in m["tok_idxs"]]

        s, e = int(m["anchor_start"]), int(m["anchor_end"])
        pca_targets = [arr[s:e].astype(np.float32).tolist() for arr in t_arrs]

        out_rows.append({
            "id": m["id"],
            "track": "ergo_1_1T_coding",
            "category": m.get("category", ex.get("category", "coding")),
            "teacher": m.get("teacher") or ex.get("teacher") or "amazon_ergo_1_1T",
            "messages": msgs,
            "completion_text": f"<think>\n{th}\n</think>\n{ans}",
            "teacher_tokens": c_len,
            "n_anchors": e - s,
            "rel_positions": rel_positions,
            "teacher_pca_targets": pca_targets,
        })

    print(
        f"Loaded {len(out_rows)} verified Amazon-FMR/Ergo 1.1T coding rows ({t_arrs[0].shape[0]} [L20,L42,L58] PCA-256 anchors)!",
        flush=True,
    )
    return out_rows


def cmd_build_mix(args: argparse.Namespace) -> int:
    npz = np.load(args.anchors_npz)
    tkeys = sorted_npz_depth_keys(list(npz.files))
    t_arrs = [npz[tk] for tk in tkeys]
    raw_rows = [
        json.loads(line)
        for line in Path(args.verified_jsonl).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    cursor = 0
    by_track: dict[str, list[dict[str, Any]]] = {}
    for r in raw_rows:
        n_anc = int(r["n_anchors"])
        r["teacher_pca_targets"] = [arr[cursor : cursor + n_anc].astype(np.float32).tolist() for arr in t_arrs]
        cursor += n_anc
        r["reasoning_effort"] = default_effort_for_track(r["track"])
        by_track.setdefault(r["track"], []).append(r)

    assert cursor == t_arrs[0].shape[0], f"Anchor cursor mismatch: {cursor} vs {t_arrs[0].shape[0]}"
    print("Verified DeepSeek-V4.1-Flash-1214 pool by track:", {k: len(v) for k, v in by_track.items()}, flush=True)

    if getattr(args, "ergo_dir", "") and Path(args.ergo_dir).is_dir():
        ergo_rows = load_ergo_1_1T_harmony_rows(Path(args.ergo_dir), getattr(args, "inkling_tokenizer_id", "thinkingmachines/Inkling-2-Mini"))
        for r in ergo_rows:
            r["reasoning_effort"] = "high"
            by_track.setdefault(r["track"], []).append(r)

    rng = random.Random(args.seed)
    caps = {
        "ergo_1_1T_coding": 500,
        "competitive_lcb_v6": 320,
        "software_bigcodebench_hard": 400,
        "ee_verilog": 180,
        "tool_use_bfcl": 420,
        "stem_math_reasoning": 360,
    }
    med_frac = float(getattr(args, "medium_code_frac", 0.0))
    train_rows: list[dict[str, Any]] = []
    for tr, items in sorted(by_track.items()):
        pool = [dict(x) for x in items]
        if tr in ("tool_use_bfcl", "ee_verilog"):
            pool.sort(key=lambda x: x.get("teacher_tokens", 9999))
        else:
            rng.shuffle(pool)
        cap = caps.get(tr, 360)
        if len(pool) > cap:
            pool = pool[:cap]
        elif 0 < len(pool) < cap and tr != "ergo_1_1T_coding":
            mult = max(1, min(3, cap // len(pool)))
            pool = [dict(x) for x in (pool * mult)[:cap]]

        # Calibrate `medium` (`Reasoning strength: 32.`) on complete, verified 350-1,350-token deep coding/math
        # trajectories so default `medium` gear keeps its ~-40% token speedup WITHOUT starving multi-edge-case algos!
        if med_frac > 0.0 and tr in ("ergo_1_1T_coding", "competitive_lcb_v6", "software_bigcodebench_hard", "stem_math_reasoning"):
            target_med = int(round(len(pool) * med_frac))
            eligible_idxs = [i for i, row_i in enumerate(pool) if int(row_i.get("teacher_tokens", 800)) <= 1350]
            rng.shuffle(eligible_idxs)
            med_set = set(eligible_idxs[:target_med])
            for i, row_i in enumerate(pool):
                row_i["reasoning_effort"] = "medium" if i in med_set else "high"

        train_rows.extend(pool)

    if args.extra_jsonl and Path(args.extra_jsonl).is_file():
        extra = [
            json.loads(line)
            for line in Path(args.extra_jsonl).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        print(f"Loaded {len(extra)} extra Harmony rows from {args.extra_jsonl}", flush=True)
        train_rows.extend(extra)

    rng.shuffle(train_rows)
    out_p = Path(args.out_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r) + "\n")

    counts = dict(Counter(x["track"] for x in train_rows))
    eff_counts = dict(Counter((x["track"], x.get("reasoning_effort", "")) for x in train_rows))
    print(f"[build-mix] Wrote {len(train_rows)} rows to {out_p} | tracks={counts} | efforts={eff_counts}", flush=True)
    return 0


# ============================================================================
# 2. `sft-cka`: Stage 2A (Pure BF16 OR Native-INT4 `ste_gs256=True`) + Dual CKA
# ============================================================================
def cmd_sft_cka(args: argparse.Namespace) -> int:
    from transformers import AutoTokenizer

    set_seed(args.seed)
    t0 = time.time()
    use_int4 = bool(getattr(args, "native_int4", False))
    tok_id = args.tokenizer_id or (GLIMMER15_INT4_HF_ID if use_int4 and args.model_id == GLIMMER15_HF_ID else args.model_id)
    tok = AutoTokenizer.from_pretrained(tok_id)
    if use_int4:
        mid = GLIMMER15_INT4_HF_ID if args.model_id == GLIMMER15_HF_ID else args.model_id
        model = load_glimmer15_int4_from_hf(mid, device=args.device, dtype=torch.bfloat16, n_layers=args.n_layers, snap_trunk_gs256=True)
    else:
        model = load_glimmer15_bf16_from_hf(args.model_id, device=args.device, dtype=torch.bfloat16, n_layers=args.n_layers)

    for lp in args.init_loras:
        if lp and Path(lp).is_file():
            print(f"[sft-cka] Folding init LoRA {lp} into base weights (snap_gs256={use_int4})...", flush=True)
            apply_lora_416_safetensors_inplace(model, Path(lp), snap_gs256=use_int4)

    trainable = attach_lora_416(model, r=args.lora_r, alpha=args.lora_alpha, ste_gs256=use_int4)
    is_b300_240g = (
        torch.cuda.is_available()
        and torch.device(args.device).type == "cuda"
        and torch.cuda.get_device_properties(torch.device(args.device)).total_memory >= 240 * (1024 ** 3)
    )
    model.gradient_checkpointing = (not args.no_grad_ckpt) and (not is_b300_240g)
    n_train_params = sum(p.numel() for p in trainable)
    mode_tag = "Native-INT4 (ste_gs256=True)" if use_int4 else "Pure BF16"
    print(
        f"[sft-cka] Loaded {args.n_layers}L {mode_tag} Glimmer 1.5 | trainable LoRA params={n_train_params/1e6:.2f}M "
        f"| grad_ckpt={model.gradient_checkpointing}",
        flush=True,
    )

    raw_rows = [
        json.loads(line)
        for line in Path(args.train_jsonl).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.max_examples > 0:
        raw_rows = raw_rows[: args.max_examples]

    encoded_pool: list[dict[str, Any]] = []
    for r in raw_rows:
        enc = encode_glimmer15_harmony_example(tok, r, max_seq_len=args.max_seq_len)
        if enc is not None:
            encoded_pool.append(enc)
    print(f"[sft-cka] Encoded {len(encoded_pool)}/{len(raw_rows)} valid Harmony sequences (max_len={args.max_seq_len})", flush=True)
    assert len(encoded_pool) > 0, "Zero valid encoded examples!"

    cka_layers = tuple(li for li in CKA_HOOK_LAYERS if li < args.n_layers)
    dflash_layers = tuple(li for li in DFLASH_TAP_LAYERS if li < args.n_layers)
    capture_all = tuple(sorted(set(cka_layers) | (set(dflash_layers) if args.lam_dflash > 0.0 else set())))

    opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    total_steps = max(1, (len(encoded_pool) * args.epochs) // args.grad_accum)
    warmup = max(1, int(0.05 * total_steps))

    def lr_lambda(step_idx: int) -> float:
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        prog = (step_idx - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    dev = torch.device(args.device)

    model.train()
    opt.zero_grad(set_to_none=True)
    step, accum, skipped_nan = 0, 0, 0

    for ep in range(args.epochs):
        random.shuffle(encoded_pool)
        ce_sum, cka_sum, df_sum, n_ex, n_cka = 0.0, 0.0, 0.0, 0, 0
        t_ep = time.time()

        for idx, ex in enumerate(encoded_pool):
            ids_t = torch.tensor([ex["input_ids"]], dtype=torch.long, device=dev)
            lbl_t = torch.tensor([ex["labels"]], dtype=torch.long, device=dev)
            shift_lbl = lbl_t[:, 1:].reshape(-1)
            if int((shift_lbl >= 0).sum().item()) < 2:
                continue

            ref_taps: dict[int, torch.Tensor] = {}
            if args.lam_dflash > 0.0 and dflash_layers:
                model.eval()
                with lora_disabled(model), torch.no_grad():
                    _, ref_d = model.forward_hidden(ids_t, capture_layers=dflash_layers)
                    ref_taps = {li: ref_d[li].detach() for li in dflash_layers}
                model.train()

            h_final, captured = model.forward_hidden(ids_t, capture_layers=capture_all)
            shift_h = h_final[:, :-1, :].reshape(-1, HIDDEN_SIZE)
            loss_ce, _ = fused_chunked_softcap_ce_and_logprobs(shift_h, model.lm_head.weight, shift_lbl, chunk_size=512)

            loss_cka = torch.zeros((), dtype=torch.float32, device=dev)
            anc_idx = ex["anchor_indices"]
            pca_tgts = ex["teacher_pca_targets"]
            if args.lam_cka > 0.0 and cka_layers and anc_idx and pca_tgts:
                use_n = min(len(anc_idx), len(pca_tgts[0]))
                t_idxs = anc_idx[:use_n]
                if len(set(t_idxs)) >= 5:
                    for d_i, li in enumerate(cka_layers):
                        if d_i < len(pca_tgts):
                            hs = captured[li][0, t_idxs, :]  # [A, 6656]
                            ht = torch.tensor(pca_tgts[d_i][:use_n], dtype=torch.float32, device=dev)
                            loss_cka = loss_cka + unbiased_linear_cka_loss_single(hs, ht) / float(len(cka_layers))
                    n_cka += 1

            loss_df = torch.zeros((), dtype=torch.float32, device=dev)
            if args.lam_dflash > 0.0 and ref_taps:
                asst_s = ex["asst_start"]
                for li in dflash_layers:
                    cs = F.cosine_similarity(
                        captured[li][0, asst_s:, :].float(),
                        ref_taps[li][0, asst_s:, :].float(),
                        dim=-1,
                    )
                    loss_df = loss_df + (1.0 - cs.mean()) / float(len(dflash_layers))

            loss = (loss_ce + args.lam_cka * loss_cka + args.lam_dflash * loss_df) / float(args.grad_accum)
            if not torch.isfinite(loss):
                skipped_nan += 1
                continue

            loss.backward()
            ce_sum += float(loss_ce.detach().cpu())
            if float(loss_cka.detach().cpu()) > 0.0:
                cka_sum += float(loss_cka.detach().cpu())
            if float(loss_df.detach().cpu()) > 0.0:
                df_sum += float(loss_df.detach().cpu())
            n_ex += 1
            accum += 1

            if accum >= args.grad_accum or (idx + 1) == len(encoded_pool):
                gn = torch.nn.utils.clip_grad_norm_(trainable, 0.5)
                if torch.isfinite(gn):
                    opt.step()
                    sched.step()
                    step += 1
                else:
                    skipped_nan += 1
                opt.zero_grad(set_to_none=True)
                accum = 0

            if (idx + 1) % 100 == 0 or (idx + 1) == len(encoded_pool):
                print(
                    f"  [sft-cka] ep={ep+1}/{args.epochs} ex={idx+1}/{len(encoded_pool)} "
                    f"ce={ce_sum/max(1,n_ex):.4f} cka={cka_sum/max(1,n_cka):.4f} "
                    f"dflash={df_sum/max(1,n_ex):.5f} step={step} ({time.time()-t_ep:.1f}s)",
                    flush=True,
                )

    save_lora_416_safetensors(model, Path(args.out_lora))
    print(f"[sft-cka] Saved 416-matrix LoRA to {args.out_lora} in {time.time()-t0:.1f}s", flush=True)
    if getattr(args, "out_q4k_npz", ""):
        meta = export_packed_q4k_gs256_archive(model, Path(args.out_q4k_npz), compressed=False)
        print(f"[sft-cka] Exported Q4_K gs=256 archive: {meta}", flush=True)
    return 0


# ============================================================================
# 3. `grpo`: Stage 2B Single-Model In-VRAM Bimodal Compute-Shaped `Dr. GRPO`
# ============================================================================
MAX_NEW_TOK_BY_TRACK = {
    "competitive_lcb_v6": 2816,
    "software_bigcodebench_hard": 2304,
    "stem_math_reasoning": 1792,
    "ee_verilog": 896,
    "tool_use_bfcl": 640,
}


def compute_glimmer_bimodal_reward(
    passed: bool,
    think_tokens: int,
    total_tokens: int,
    terminated: bool,
    track: str,
) -> float:
    """
    Bimodal compute-shaped reward aligned to Harmony's `to=self` channel:
      - Fast reflex tracks (`tool_use_bfcl`, `ee_verilog`):
          Reward exact pass (`+1.0`) + crisp `to=self` brevity bonus (`+0.30` at <= 90/160 think tokens),
          mildly penalizing rambling > 380 think tokens (`-0.20`).
      - Deep algorithmic/SWE/math tracks (`competitive_lcb_v6`, `software_bigcodebench_hard`, `stem_math_reasoning`):
          Zero brevity penalty up to 2,200 think tokens so multi-case edge verification is protected!
    """
    if not terminated:
        return -0.50
    if not passed:
        return 0.0
    if track == "tool_use_bfcl":
        bonus = 0.30 * max(0.0, min(1.0, (200.0 - float(think_tokens)) / 140.0))
        ramble_pen = 0.15 if think_tokens > 360 else 0.0
        return 1.0 + bonus - ramble_pen
    if track == "ee_verilog":
        bonus = 0.25 * max(0.0, min(1.0, (280.0 - float(think_tokens)) / 180.0))
        ramble_pen = 0.15 if think_tokens > 480 else 0.0
        return 1.0 + bonus - ramble_pen
    # Deep tracks: pure verification accuracy + tiny tie-breaker against extreme runaway (>2400 tok)
    over = 0.08 if total_tokens > 2500 else 0.0
    return 1.0 - over


def _grade_harmony_choice_worker(job: tuple[dict[str, Any], dict[str, Any]]) -> tuple[bool, str]:
    import qwen4_resolution_meter as M
    from stage2_qwen4_v5_harvest_ds41_1214 import grade_math_ans

    parsed, item = job
    tr = item["track"]
    if not parsed.get("terminated", False):
        return False, "length"
    if tr == "tool_use_bfcl":
        return M.grade_bfcl_response(
            {"tool_calls": parsed.get("tool_calls", []), "content": parsed.get("content", "")},
            item["ground_truth"],
        )
    if tr == "software_bigcodebench_hard":
        return M.grade_bcb((parsed.get("content", ""), item["test"]))
    if tr == "competitive_lcb_v6":
        return M.grade_lcb((parsed.get("content", ""), item["stdin_tests"]))
    if tr == "ee_verilog":
        return M.grade_verilog((parsed.get("content", ""), item["test_sv"], item["ref_sv"]))
    if tr == "stem_math_reasoning":
        return grade_math_ans(parsed.get("content", ""), item["gold"])
    return False, "unknown_track"


def build_glimmer_grpo_tasks(round_idx: int, seed: int, max_tasks: int = 160) -> list[dict[str, Any]]:
    from stage2_qwen4_v5_harvest_ds41_1214 import (
        load_bcb_train_v5,
        load_bfcl_train_v5,
        load_lcb_train_v5,
        load_math_train_v5,
        load_verilog_train_v5,
    )

    rng = random.Random(seed + round_idx * 997)
    lcb = load_lcb_train_v5(eval_n=64, max_tasks=420)
    bcb = load_bcb_train_v5(eval_n=64, max_tasks=460)
    ve = load_verilog_train_v5(eval_n=64)
    bfcl = load_bfcl_train_v5(eval_n=64, max_train=420)
    mth = load_math_train_v5(max_train=360)

    def pick(pool: list[dict], k: int) -> list[dict]:
        p = list(pool)
        rng.shuffle(p)
        return p[: min(k, len(p))]

    scale = float(max_tasks) / 160.0
    tasks = (
        pick(lcb, max(1, int(round(40 * scale))))
        + pick(bcb, max(1, int(round(40 * scale))))
        + pick(bfcl, max(1, int(round(34 * scale))))
        + pick(ve, max(1, int(round(20 * scale))))
        + pick(mth, max(1, int(round(26 * scale))))
    )
    return tasks[:max_tasks]


def _seq_token_logprobs(model, ids_t: torch.Tensor, comp_start: int) -> torch.Tensor:
    h_final, _ = model.forward_hidden(ids_t)
    shift_h = h_final[0, comp_start - 1 : -1, :]
    targets = ids_t[0, comp_start:]
    _, tok_lp = fused_chunked_softcap_ce_and_logprobs(shift_h, model.lm_head.weight, targets, chunk_size=512)
    return tok_lp


def cmd_grpo(args: argparse.Namespace) -> int:
    from transformers import AutoTokenizer

    set_seed(args.seed + args.round)
    t0 = time.time()
    dev = torch.device(args.device)
    use_int4 = bool(getattr(args, "native_int4", False))
    tok_id = args.tokenizer_id or (GLIMMER15_INT4_HF_ID if use_int4 and args.model_id == GLIMMER15_HF_ID else args.model_id)
    tok = AutoTokenizer.from_pretrained(tok_id)
    if use_int4:
        mid = GLIMMER15_INT4_HF_ID if args.model_id == GLIMMER15_HF_ID else args.model_id
        model = load_glimmer15_int4_from_hf(mid, device=dev, dtype=torch.bfloat16, n_layers=args.n_layers, snap_trunk_gs256=True)
    else:
        model = load_glimmer15_bf16_from_hf(args.model_id, device=dev, dtype=torch.bfloat16, n_layers=args.n_layers)

    # Fold Stage 2A (+ any prior GRPO round) LoRAs permanently into base weights so `lora_disabled(model)` IS the exact KL reference!
    for lp in args.init_loras:
        if lp and Path(lp).is_file():
            print(f"[grpo r{args.round}] Folding reference LoRA {lp} into base weights (snap_gs256={use_int4})...", flush=True)
            apply_lora_416_safetensors_inplace(model, Path(lp), snap_gs256=use_int4)

    tasks = build_glimmer_grpo_tasks(args.round, args.seed, max_tasks=args.num_prompts)
    print(
        f"[grpo r{args.round}] Built {len(tasks)} bimodal prompts: {dict(Counter(t['track'] for t in tasks))}",
        flush=True,
    )

    # Prepare prompt token IDs grouped by track & length so left-padding waste is near zero!
    rng_eff = random.Random(args.seed + args.round * 131)
    med_frac = float(getattr(args, "medium_code_frac", 0.0))
    prepared: list[tuple[dict[str, Any], list[int]]] = []
    for it in tasks:
        tr = it["track"]
        if med_frac > 0.0 and tr in ("competitive_lcb_v6", "software_bigcodebench_hard", "stem_math_reasoning"):
            effort = "medium" if rng_eff.random() < med_frac else "high"
        else:
            effort = default_effort_for_track(tr)
        p_str = tok.apply_chat_template(
            it["messages"],
            tools=it.get("tools") or None,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=effort,
            current_date="2026-12-18",
        )
        p_ids = tok.encode(p_str, add_special_tokens=False)
        if len(p_ids) <= 2304:
            prepared.append((it, p_ids))

    # Group by track (so fast 640-tok BFCL batches don't wait for 2816-tok LCB batches!) and sort by prompt length
    by_tr: dict[str, list[tuple[dict[str, Any], list[int]]]] = {}
    for pair in prepared:
        by_tr.setdefault(pair[0]["track"], []).append(pair)

    all_rollout_groups: list[tuple[dict[str, Any], list[int], list[list[int]]]] = []
    t_gen = time.time()
    for tr, plist in by_tr.items():
        plist.sort(key=lambda x: len(x[1]))
        max_new = min(args.max_new_tokens_cap, MAX_NEW_TOK_BY_TRACK.get(tr, 2048))
        u_batch = args.prompts_per_batch
        for s in range(0, len(plist), u_batch):
            chunk = plist[s : s + u_batch]
            u_prompts = [x[1] for x in chunk]
            gen_groups = generate_glimmer15_group_rollouts(
                model,
                u_prompts,
                group_size=args.group_size,
                max_new_tokens=max_new,
                temperature=args.temperature,
                top_p=0.95,
            )
            for (it, p_ids), g_outs in zip(chunk, gen_groups):
                all_rollout_groups.append((it, p_ids, g_outs))
        print(f"  [grpo r{args.round}] Generated track={tr} ({len(plist)}x{args.group_size}) elapsed={time.time()-t_gen:.1f}s", flush=True)

    # Decode & sandbox-grade in parallel across CPU cores
    flat_jobs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    flat_meta: list[tuple[int, int, list[int], list[int], int]] = []
    for g_idx, (it, p_ids, g_outs) in enumerate(all_rollout_groups):
        for c_idx, out_ids in enumerate(g_outs):
            raw_txt = tok.decode(out_ids, skip_special_tokens=False)
            parsed = parse_harmony_raw_output(raw_txt)
            think_toks = len(tok.encode(parsed["reasoning"], add_special_tokens=False)) if parsed["reasoning"] else 0
            flat_jobs.append((parsed, it))
            flat_meta.append((g_idx, c_idx, p_ids, out_ids, think_toks))

    t_grade = time.time()
    with ProcessPoolExecutor(max_workers=min(24, args.workers)) as pex:
        grades = list(pex.map(_grade_harmony_choice_worker, flat_jobs))
    print(f"[grpo r{args.round}] Graded {len(grades)} rollouts in {time.time()-t_grade:.1f}s", flush=True)

    # Compute Dr. GRPO group-centered advantages (mean-centered without std division to avoid length/variance bias!)
    group_records: dict[int, list[dict[str, Any]]] = {}
    pass_by_track: dict[str, list[int]] = {}
    for (parsed, it), (g_idx, _c_idx, p_ids, out_ids, think_toks), (passed, reason) in zip(flat_jobs, flat_meta, grades):
        rew = compute_glimmer_bimodal_reward(
            passed=passed,
            think_tokens=think_toks,
            total_tokens=len(out_ids),
            terminated=parsed["terminated"],
            track=it["track"],
        )
        pass_by_track.setdefault(it["track"], []).append(1 if passed else 0)
        group_records.setdefault(g_idx, []).append({
            "track": it["track"],
            "prompt_ids": p_ids,
            "out_ids": out_ids,
            "passed": passed,
            "reason": reason,
            "think_tokens": think_toks,
            "reward": rew,
        })

    for tr, arr in sorted(pass_by_track.items()):
        print(f"  [grpo r{args.round} pass%] {tr}: {sum(arr)}/{len(arr)} ({100.0*sum(arr)/max(1,len(arr)):.1f}%)", flush=True)

    train_samples: list[dict[str, Any]] = []
    for _g_idx, recs in group_records.items():
        rews = [r["reward"] for r in recs]
        if max(rews) - min(rews) < 1e-4:
            continue
        mean_r = sum(rews) / float(len(rews))
        for r in recs:
            adv = r["reward"] - mean_r
            if abs(adv) > 1e-4:
                full_ids = r["prompt_ids"] + r["out_ids"]
                if len(full_ids) <= args.max_seq_len and len(r["out_ids"]) >= 4:
                    train_samples.append({
                        "full_ids": full_ids,
                        "comp_start": len(r["prompt_ids"]),
                        "advantage": adv,
                        "track": r["track"],
                    })

    print(f"[grpo r{args.round}] Active non-degenerate advantage rollouts: {len(train_samples)}", flush=True)
    if args.rollout_out:
        Path(args.rollout_out).write_text("\n".join(json.dumps(x) for x in train_samples) + "\n", encoding="utf-8")

    # Attach fresh round LoRA (with `lora_B = 0` at step 0, initial policy == reference policy!)
    trainable = attach_lora_416(model, r=args.lora_r, alpha=args.lora_alpha, ste_gs256=use_int4)
    is_b300_240g = (
        torch.cuda.is_available()
        and torch.device(args.device).type == "cuda"
        and torch.cuda.get_device_properties(torch.device(args.device)).total_memory >= 240 * (1024 ** 3)
    )
    model.gradient_checkpointing = (not args.no_grad_ckpt) and (not is_b300_240g)

    if len(train_samples) < 8:
        print(f"[grpo r{args.round}] Too few active samples ({len(train_samples)}); saving zero-delta LoRA.", flush=True)
        save_lora_416_safetensors(model, Path(args.out_lora))
        if getattr(args, "out_q4k_npz", ""):
            export_packed_q4k_gs256_archive(model, Path(args.out_q4k_npz), compressed=False)
        return 0

    if len(train_samples) > args.max_samples:
        train_samples.sort(key=lambda x: abs(x["advantage"]), reverse=True)
        train_samples = train_samples[: args.max_samples]
    random.shuffle(train_samples)

    # Because `lora_B == 0` at step 0, `ref_lp == old_lp` identically! One forward pass caches both!
    ref_old_lps: list[torch.Tensor] = []
    model.eval()
    with lora_disabled(model), torch.no_grad():
        for idx, s in enumerate(train_samples):
            ids_t = torch.tensor([s["full_ids"]], dtype=torch.long, device=dev)
            lp = _seq_token_logprobs(model, ids_t, s["comp_start"]).half().cpu()
            ref_old_lps.append(lp)

    opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    model.train()
    opt.zero_grad(set_to_none=True)
    clip_eps = 0.20
    step, accum, skipped_nan, kl_sum = 0, 0, 0, 0.0

    for idx, (s, ref_lp_cpu) in enumerate(zip(train_samples, ref_old_lps)):
        ids_t = torch.tensor([s["full_ids"]], dtype=torch.long, device=dev)
        cur_lp = _seq_token_logprobs(model, ids_t, s["comp_start"])
        old_lp = ref_lp_cpu.to(dev, dtype=torch.float32)
        ref_lp = old_lp

        log_ratio = torch.clamp(cur_lp - old_lp, -8.0, 8.0)
        ratio = torch.exp(log_ratio)
        adv_t = torch.tensor(float(s["advantage"]), dtype=torch.float32, device=dev)
        surr1 = ratio * adv_t
        surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
        pg_loss = -torch.minimum(surr1, surr2)

        kl_diff = torch.clamp(ref_lp - cur_lp, -8.0, 8.0)
        kl_tok = torch.exp(kl_diff) - kl_diff - 1.0

        loss = (pg_loss + args.beta_kl * kl_tok).sum() / (2048.0 * float(args.grad_accum))
        if not torch.isfinite(loss):
            skipped_nan += 1
            continue

        loss.backward()
        kl_sum += float(kl_tok.mean().detach().cpu())
        accum += 1

        if accum >= args.grad_accum or (idx + 1) == len(train_samples):
            gn = torch.nn.utils.clip_grad_norm_(trainable, 0.5)
            if torch.isfinite(gn):
                opt.step()
                step += 1
            else:
                skipped_nan += 1
            opt.zero_grad(set_to_none=True)
            accum = 0

        if (idx + 1) % 80 == 0 or (idx + 1) == len(train_samples):
            print(
                f"  [grpo-update r{args.round}] {idx+1}/{len(train_samples)} step={step} "
                f"mean_kl={kl_sum/max(1,idx+1):.5f} skip_nan={skipped_nan}",
                flush=True,
            )

    # Combine init_lora (already folded into base weights) + new round LoRA into a single cumulative LoRA
    # OR if `--base-model-for-delta` is given, export exact 416-matrix SVD/rank or save round LoRA directly!
    save_lora_416_safetensors(model, Path(args.out_lora))
    print(f"[grpo r{args.round}] Finished in {time.time()-t0:.1f}s -> {args.out_lora}", flush=True)
    if getattr(args, "out_q4k_npz", ""):
        t_pack = time.time()
        meta = export_packed_q4k_gs256_archive(model, Path(args.out_q4k_npz), compressed=False)
        print(f"[grpo r{args.round}] Exported zero-drift Q4_K gs=256 archive: {meta} in {time.time()-t_pack:.1f}s", flush=True)
    return 0


# ============================================================================
# 4. `qad-int4`: Stage 3 QAD `gs=256` Self-Distillation (BF16 Master -> Q4_K)
# ============================================================================
def cmd_qad_int4(args: argparse.Namespace) -> int:
    from transformers import AutoTokenizer

    set_seed(args.seed)
    t0 = time.time()
    dev = torch.device(args.device)
    tok = AutoTokenizer.from_pretrained(args.tokenizer_id or args.model_id)
    model = load_glimmer15_bf16_from_hf(args.model_id, device=dev, dtype=torch.bfloat16, n_layers=args.n_layers)

    for lp in args.apply_loras:
        if lp and Path(lp).is_file():
            print(f"[qad-int4] Folding Plato BF16 LoRA {lp} into master BF16 weights...", flush=True)
            apply_lora_416_safetensors_inplace(model, Path(lp))

    # Now `model`'s base BF16 weights ARE our finished Pure BF16 `Muse-Glimmer-1.5-30B-Plato` master!
    # When we attach a fresh `ste_gs256=True` QAD LoRA:
    #   - `with lora_disabled(model):` runs the EXACT unquantized Pure BF16 `Glimmer-1.5-Plato` teacher (`0` extra VRAM!)
    #   - normal forward runs the `fractional_q4` (`gs=256`, `sc=1, mn=1`) STE-quantized student!
    trainable = attach_lora_416(model, r=args.lora_r, alpha=args.lora_alpha, ste_gs256=True)
    model.gradient_checkpointing = not args.no_grad_ckpt

    raw_rows = [
        json.loads(line)
        for line in Path(args.train_jsonl).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    random.shuffle(raw_rows)
    calib_pool: list[dict[str, Any]] = []
    for r in raw_rows:
        enc = encode_glimmer15_harmony_example(tok, r, max_seq_len=min(args.max_seq_len, 3584))
        if enc is not None:
            calib_pool.append(enc)
        if len(calib_pool) >= args.calib_examples:
            break

    print(f"[qad-int4] Loaded {len(calib_pool)} calibration sequences for gs=256 STE self-distillation", flush=True)
    dflash_layers = tuple(li for li in DFLASH_TAP_LAYERS if li < args.n_layers)

    opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    total_steps = max(1, len(calib_pool) // args.grad_accum)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=args.lr * 0.1)

    opt.zero_grad(set_to_none=True)
    kl_before, kl_running, n_seen, step, accum = None, 0.0, 0, 0, 0

    for idx, ex in enumerate(calib_pool):
        ids_t = torch.tensor([ex["input_ids"]], dtype=torch.long, device=dev)
        lbl_t = torch.tensor([ex["labels"]], dtype=torch.long, device=dev)
        valid_mask = (lbl_t[:, 1:] >= 0).reshape(-1)
        if int(valid_mask.sum().item()) < 2:
            continue

        # 1. Exact Pure BF16 `Glimmer-1.5-Plato` teacher forward (`0` extra GB VRAM!)
        model.eval()
        with lora_disabled(model), torch.no_grad():
            h_teach, taps_teach = model.forward_hidden(ids_t, capture_layers=dflash_layers)
            h_teach = h_teach.detach()
            taps_teach = {li: taps_teach[li].detach() for li in dflash_layers}

        # 2. Exact `gs=256` (`sc=1, mn=1`) STE-quantized student forward
        model.train()
        h_stud, taps_stud = model.forward_hidden(ids_t, capture_layers=dflash_layers)

        loss_kl = fused_chunked_softcap_kl_distill(
            h_stud[:, :-1, :].reshape(-1, HIDDEN_SIZE),
            h_teach[:, :-1, :].reshape(-1, HIDDEN_SIZE),
            model.lm_head.weight,
            valid_mask,
            temp=1.0,
            chunk_size=256,
        )
        loss_tap = torch.zeros((), dtype=torch.float32, device=dev)
        if dflash_layers:
            asst_s = ex["asst_start"]
            for li in dflash_layers:
                cs = F.cosine_similarity(
                    taps_stud[li][0, asst_s:, :].float(),
                    taps_teach[li][0, asst_s:, :].float(),
                    dim=-1,
                )
                loss_tap = loss_tap + (1.0 - cs.mean()) / float(len(dflash_layers))

        kl_val = float(loss_kl.detach().cpu())
        if kl_before is None:
            kl_before = kl_val

        loss = (loss_kl + 0.15 * loss_tap) / float(args.grad_accum)
        if not torch.isfinite(loss):
            continue
        loss.backward()
        kl_running += kl_val
        n_seen += 1
        accum += 1

        if accum >= args.grad_accum or (idx + 1) == len(calib_pool):
            gn = torch.nn.utils.clip_grad_norm_(trainable, 0.5)
            if torch.isfinite(gn):
                opt.step()
                sched.step()
                step += 1
            opt.zero_grad(set_to_none=True)
            accum = 0

        if (idx + 1) % 60 == 0 or (idx + 1) == len(calib_pool):
            print(
                f"  [qad-int4] {idx+1}/{len(calib_pool)} step={step} "
                f"kl_bf16_to_q4k={kl_running/max(1,n_seen):.5f} (init_ptq_kl={kl_before:.5f})",
                flush=True,
            )

    if args.out_qad_lora:
        save_lora_416_safetensors(model, Path(args.out_qad_lora))

    if args.out_q4k_npz:
        meta = export_packed_q4k_gs256_archive(model, Path(args.out_q4k_npz))
        print(f"[qad-int4] Exported lossless Q4_K gs=256 archive: {meta} in {time.time()-t0:.1f}s", flush=True)
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_mix = sub.add_parser("build-mix")
    p_mix.add_argument("--verified-jsonl", required=True)
    p_mix.add_argument("--anchors-npz", required=True)
    p_mix.add_argument("--ergo-dir", default="")
    p_mix.add_argument("--inkling-tokenizer-id", default="thinkingmachines/Inkling-2-Mini")
    p_mix.add_argument("--medium-code-frac", type=float, default=0.0)
    p_mix.add_argument("--extra-jsonl", default="")
    p_mix.add_argument("--out-jsonl", required=True)
    p_mix.add_argument("--seed", type=int, default=20261218)

    p_sft = sub.add_parser("sft-cka")
    p_sft.add_argument("--model-id", default=GLIMMER15_HF_ID)
    p_sft.add_argument("--native-int4", action="store_true")
    p_sft.add_argument("--tokenizer-id", default="")
    p_sft.add_argument("--init-loras", nargs="*", default=[])
    p_sft.add_argument("--train-jsonl", required=True)
    p_sft.add_argument("--out-lora", required=True)
    p_sft.add_argument("--out-q4k-npz", default="")
    p_sft.add_argument("--n-layers", type=int, default=NUM_LAYERS)
    p_sft.add_argument("--lora-r", type=int, default=64)
    p_sft.add_argument("--lora-alpha", type=float, default=64.0)
    p_sft.add_argument("--lam-cka", type=float, default=0.30)
    p_sft.add_argument("--lam-dflash", type=float, default=0.05)
    p_sft.add_argument("--lr", type=float, default=1.4e-5)
    p_sft.add_argument("--epochs", type=int, default=2)
    p_sft.add_argument("--grad-accum", type=int, default=8)
    p_sft.add_argument("--max-seq-len", type=int, default=5120)
    p_sft.add_argument("--max-examples", type=int, default=0)
    p_sft.add_argument("--no-grad-ckpt", action="store_true")
    p_sft.add_argument("--device", default="cuda")
    p_sft.add_argument("--seed", type=int, default=42)

    p_grpo = sub.add_parser("grpo")
    p_grpo.add_argument("--model-id", default=GLIMMER15_HF_ID)
    p_grpo.add_argument("--native-int4", action="store_true")
    p_grpo.add_argument("--medium-code-frac", type=float, default=0.0)
    p_grpo.add_argument("--tokenizer-id", default="")
    p_grpo.add_argument("--init-loras", nargs="*", default=[])
    p_grpo.add_argument("--out-lora", required=True)
    p_grpo.add_argument("--out-q4k-npz", default="")
    p_grpo.add_argument("--rollout-out", default="")
    p_grpo.add_argument("--round", type=int, default=1)
    p_grpo.add_argument("--num-prompts", type=int, default=160)
    p_grpo.add_argument("--prompts-per-batch", type=int, default=8)
    p_grpo.add_argument("--group-size", type=int, default=4)
    p_grpo.add_argument("--temperature", type=float, default=0.80)
    p_grpo.add_argument("--max-new-tokens-cap", type=int, default=2816)
    p_grpo.add_argument("--n-layers", type=int, default=NUM_LAYERS)
    p_grpo.add_argument("--lora-r", type=int, default=64)
    p_grpo.add_argument("--lora-alpha", type=float, default=128.0)
    p_grpo.add_argument("--lr", type=float, default=1.2e-5)
    p_grpo.add_argument("--beta-kl", type=float, default=0.04)
    p_grpo.add_argument("--grad-accum", type=int, default=8)
    p_grpo.add_argument("--max-samples", type=int, default=480)
    p_grpo.add_argument("--max-seq-len", type=int, default=5120)
    p_grpo.add_argument("--workers", type=int, default=16)
    p_grpo.add_argument("--no-grad-ckpt", action="store_true")
    p_grpo.add_argument("--device", default="cuda")
    p_grpo.add_argument("--seed", type=int, default=42)

    p_qad = sub.add_parser("qad-int4")
    p_qad.add_argument("--model-id", default=GLIMMER15_HF_ID)
    p_qad.add_argument("--tokenizer-id", default="")
    p_qad.add_argument("--apply-loras", nargs="*", default=[])
    p_qad.add_argument("--train-jsonl", required=True)
    p_qad.add_argument("--out-qad-lora", default="")
    p_qad.add_argument("--out-q4k-npz", required=True)
    p_qad.add_argument("--calib-examples", type=int, default=480)
    p_qad.add_argument("--n-layers", type=int, default=NUM_LAYERS)
    p_qad.add_argument("--lora-r", type=int, default=64)
    p_qad.add_argument("--lora-alpha", type=float, default=64.0)
    p_qad.add_argument("--lr", type=float, default=2.0e-5)
    p_qad.add_argument("--grad-accum", type=int, default=8)
    p_qad.add_argument("--max-seq-len", type=int, default=3584)
    p_qad.add_argument("--no-grad-ckpt", action="store_true")
    p_qad.add_argument("--device", default="cuda")
    p_qad.add_argument("--seed", type=int, default=42)

    return ap


def main() -> int:
    args = build_arg_parser().parse_args()
    if args.cmd == "build-mix":
        return cmd_build_mix(args)
    if args.cmd == "sft-cka":
        return cmd_sft_cka(args)
    if args.cmd == "grpo":
        return cmd_grpo(args)
    if args.cmd == "qad-int4":
        return cmd_qad_int4(args)
    raise ValueError(f"Unknown subcommand: {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
