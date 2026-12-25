#!/usr/bin/env python3
"""
Nemotron-Labs Cascade-3-30B-A3B `Plato's Key v1` Trainer (`train_cascade3_plato.py`)
====================================================================================
Subcommands:
  1. `build-mix`:
       Binds the dual-teacher verified trajectories + 3-depth manifold anchors staged in private
       `smoothovalrock/plato-v5-staging`:
         - `DeepSeek-V4.1-Flash-1214` (763B MoE): 1,502 sandbox-verified bimodal coding/BFCL/LCB-v6/BCB-Hard/Verilog/Math
           rows + 24,821 3-depth `[L6, L13, L19]` `PCA-512` anchors
         - `Amazon-FMR/Ergo 1.1T` (1.1T / 55B MoE): 489 verified coding solves + 11,575 3-depth `[L20, L42, L58]` `PCA-256` anchors
       onto Cascade-3's native ChatML + `<think>` + `qwen3_coder` `<tool_call>` format!
  2. `sft-cka` (Stage 2A):
       139-matrix surgical trainer (`116` pure-trunk `r=64` `LoRALinear` + `23` `FP32` MoE routers;
       `0` of `2,944` routed experts touched!) with Unbiased Song/Kornblith U-Statistic Linear CKA (`HSIC_1`)
       on Cascade-3's 3 Global-NoPE full-attention boundaries `[L12, L26, L42]` + Fused Chunked `V = 131,072` CE.
  3. `grpo-rollout` & `grpo-update` (Stage 2B):
       OS-isolated Bimodal Compute-Shaped `Dr. GRPO` across all 5 sandboxed tracks (`tool_use_bfcl`,
       `competitive_lcb_v6`, `software_bigcodebench_hard`, `ee_verilog`, `stem_math_reasoning`), using
       `vllm serve` (`--mamba-cache-mode align --reasoning-parser nano_v3 --tool-call-parser qwen3_coder`)
       for high-throughput rollouts and `reference_policy_context` (`0.00 GB` extra reference VRAM!) for
       exact clipped-surrogate + Schulman `k3` KL updates on all 139 surgical matrices!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import qwen4_resolution_meter as M  # noqa: E402
from cascade3_plato_common import (  # noqa: E402
    CASCADE3_HF_ID,
    MOE_LAYERS,
    STUDENT_HOOK_LAYERS,
    attach_surgical_139,
    compute_bimodal_reward,
    copy_cascade3_custom_files,
    encode_cascade3_example,
    export_surgical_139_delta,
    format_cascade3_tool_calls,
    fused_chunked_ce_and_logprobs,
    load_cascade3_bf16,
    merge_and_unwrap_116_lora,
    reference_policy_context,
    save_cascade3_checkpoint,
    unbiased_linear_cka_loss_single,
)
from stage2_qwen4_v5_harvest_ds41_1214 import (  # noqa: E402
    grade_math_ans,
    load_bcb_train_v5,
    load_bfcl_train_v5,
    load_lcb_train_v5,
    load_math_train_v5,
    load_verilog_train_v5,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sorted_z_keys(keys: list[str]) -> list[str]:
    zk = [k for k in keys if k.startswith("Z_l")]
    zk.sort(key=lambda k: int(k.split("_l")[1]))
    assert len(zk) == 3, f"Expected 3 Z_l* arrays, got {zk}"
    return zk


_INKLING_MSG_RE = re.compile(r"<\|message_(system|user|model)\|><\|content_text\|>(.*?)<\|end_message\|>", re.DOTALL)
_INKLING_THINK_RE = re.compile(r"<\|content_thinking\|>(.*?)<\|end_message\|>", re.DOTALL)
_INKLING_ANS_RE = re.compile(r"<\|content_text\|>(.*?)<\|end_message\|>", re.DOTALL)


def load_ergo_1_1T_cascade_rows(ergo_dir: Path) -> list[dict[str, Any]]:
    from transformers import AutoTokenizer

    comb_p = ergo_dir / "ergo_1_1T_combined_coding.jsonl"
    meta_p = ergo_dir / "ergo_1_1T_aligned_meta.json"
    npz_p = ergo_dir / "ergo_1_1T_3depth_anchors.npz"
    if not (comb_p.is_file() and meta_p.is_file() and npz_p.is_file()):
        print(f"[build-mix] Ergo 1.1T optional files not found in {ergo_dir}, skipping.", flush=True)
        return []

    comb_rows = [json.loads(l) for l in comb_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    meta_list = json.loads(meta_p.read_text(encoding="utf-8"))
    npz = np.load(str(npz_p))
    tkeys = _sorted_z_keys(list(npz.files))
    t_arrs = [npz[tk] for tk in tkeys]

    ink_tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini", use_fast=True)
    out: list[dict[str, Any]] = []
    for m in meta_list:
        ex = comb_rows[int(m["ex_idx"])]
        msgs = []
        for role_tag, body in _INKLING_MSG_RE.findall(ex["prompt"]):
            txt = body.strip()
            if role_tag == "system" and txt.startswith("Thinking effort level:"):
                continue
            msgs.append({"role": ("assistant" if role_tag == "model" else role_tag), "content": txt})
        if not msgs:
            continue
        comp = ex["completion"]
        comp_tok = comp if comp.endswith("<|content_model_end_sampling|>") else (comp + "<|content_model_end_sampling|>")
        th = "\n".join(x.strip() for x in _INKLING_THINK_RE.findall(comp) if x.strip())
        ans = "\n".join(x.strip() for x in _INKLING_ANS_RE.findall(comp) if x.strip())
        if not th or not ans:
            continue
        p_len = len(ink_tok(ex["prompt"], add_special_tokens=False)["input_ids"])
        c_len = len(ink_tok(comp_tok, add_special_tokens=False)["input_ids"])
        denom = float(max(1, c_len - 1))
        rel_pos = [max(0.0, min(1.0, (int(ti) - p_len) / denom)) for ti in m["tok_idxs"]]
        s, e = int(m["anchor_start"]), int(m["anchor_end"])
        out.append({
            "id": m["id"],
            "track": "ergo_1_1T_coding",
            "teacher": "amazon_ergo_1_1T",
            "messages": msgs,
            "completion_text": f"<think>\n{th}\n</think>\n{ans}",
            "teacher_tokens": c_len,
            "n_anchors": e - s,
            "rel_positions": rel_pos,
            "teacher_pca_targets": [arr[s:e].astype(np.float32).tolist() for arr in t_arrs],
        })
    print(f"[build-mix] Loaded {len(out)} verified Amazon-FMR/Ergo 1.1T coding rows!", flush=True)
    return out


def cmd_build_mix(args: argparse.Namespace) -> int:
    rng = random.Random(args.seed)
    npz = np.load(args.anchors_npz)
    tkeys = _sorted_z_keys(list(npz.files))
    t_arrs = [npz[tk] for tk in tkeys]
    ds_rows = [json.loads(l) for l in Path(args.verified_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]

    cursor = 0
    by_track: dict[str, list[dict[str, Any]]] = {}
    for r in ds_rows:
        n_anc = int(r["n_anchors"])
        r["teacher_pca_targets"] = [arr[cursor : cursor + n_anc].astype(np.float32).tolist() for arr in t_arrs]
        cursor += n_anc
        by_track.setdefault(r["track"], []).append(r)
    assert cursor == npz[tkeys[0]].shape[0], f"Anchor cursor mismatch {cursor} vs {npz[tkeys[0]].shape[0]}"

    caps = {
        "competitive_lcb_v6": 340,
        "software_bigcodebench_hard": 440,
        "ee_verilog": 185,
        "tool_use_bfcl": 420,
        "stem_math_reasoning": 360,
    }
    train_rows: list[dict[str, Any]] = []
    for tr, items in sorted(by_track.items()):
        pool = list(items)
        if tr in ("tool_use_bfcl", "ee_verilog"):
            pool.sort(key=lambda x: x.get("teacher_tokens", 9999))
        else:
            # Prefer concise verified solves (<= 2,400 tokens) to cure Cascade-3's `<think>` spiral habit
            concise = [x for x in pool if int(x.get("teacher_tokens", 9999)) <= 2400]
            longer = [x for x in pool if int(x.get("teacher_tokens", 9999)) > 2400]
            rng.shuffle(concise)
            rng.shuffle(longer)
            pool = concise + longer
        cap = caps.get(tr, 360)
        if len(pool) > cap:
            pool = pool[:cap]
        elif 0 < len(pool) < cap:
            mult = max(1, min(3, cap // len(pool)))
            pool = (pool * mult)[:cap]
        train_rows.extend(pool)

    if args.ergo_dir:
        ergo_rows = load_ergo_1_1T_cascade_rows(Path(args.ergo_dir))
        rng.shuffle(ergo_rows)
        train_rows.extend(ergo_rows[:380])

    rng.shuffle(train_rows)
    out_p = Path(args.out_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text("\n".join(json.dumps(x) for x in train_rows) + "\n", encoding="utf-8")
    print(f"[build-mix] Wrote {len(train_rows)} dual-teacher rows -> {out_p} | {dict(Counter(x['track'] for x in train_rows))}", flush=True)
    return 0


# ============================================================================
# Stage 2A: 139-Matrix Surgical SFT + 3-Depth `[L12, L26, L42]` Unbiased CKA
# ============================================================================
def cmd_sft_cka(args: argparse.Namespace) -> int:
    set_seed(args.seed)
    t0 = time.time()

    tok, model = load_cascade3_bf16(args.model_id)
    lora_params, router_params = attach_surgical_139(
        model,
        r=args.lora_r,
        alpha=args.lora_alpha,
        dropout=0.05,
        train_routers=True,
    )
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    print(
        f"[Cascade-3 S2A] Gate A PASS: 139 surgical matrices active "
        f"(116 Q8_0 trunk r={args.lora_r} LoRA = {sum(p.numel() for p in lora_params):,} params @ lr={args.lr} + "
        f"23 FP32 MoE routers = {sum(p.numel() for p in router_params):,} params @ lr={args.lr_router})",
        flush=True,
    )

    layers = model.backbone.layers
    lm_head = model.lm_head
    in_dev = model.get_input_embeddings().weight.device

    last_h_box: dict[str, torch.Tensor] = {}
    lm_hook = lm_head.register_forward_pre_hook(lambda _m, inp: (last_h_box.update({"h": inp[0]}) or (inp[0][:, :1, :],)))

    captured_h: dict[int, torch.Tensor] = {}
    cka_hooks = []
    if args.lam_cka > 0.0:
        for li in STUDENT_HOOK_LAYERS:
            def _mk(idx: int):
                def _h(_m, _i, o):
                    raw = o[0] if isinstance(o, tuple) else o
                    captured_h[idx] = raw
                return _h
            cka_hooks.append(layers[li].register_forward_hook(_mk(li)))

    rows = [json.loads(l) for l in Path(args.train_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"[Cascade-3 S2A] Training on {len(rows)} rows | epochs={args.epochs} | lam_cka={args.lam_cka} | max_seq_len={args.max_seq_len}", flush=True)

    all_trainable = lora_params + router_params
    opt = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": args.lr, "weight_decay": 0.01},
            {"params": router_params, "lr": args.lr_router, "weight_decay": 0.0},
        ]
    )
    total_steps = max(1, (len(rows) * args.epochs) // args.grad_accum)
    warmup = max(1, int(0.05 * total_steps))

    def lr_fn(step_idx: int) -> float:
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        prog = (step_idx - warmup) / max(1, total_steps - warmup)
        return 0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    model.train()
    opt.zero_grad(set_to_none=True)
    step, accum, skipped_nan = 0, 0, 0
    gate_checked = False

    for ep in range(args.epochs):
        random.shuffle(rows)
        ce_sum, cka_sum, n_used, n_cka = 0.0, 0.0, 0, 0
        for idx_r, ex in enumerate(rows):
            full_ids, comp_start = encode_cascade3_example(tok, ex, max_seq_len=args.max_seq_len)
            if len(full_ids) - comp_start < 4 or comp_start < 1:
                continue
            input_ids = torch.tensor([full_ids], dtype=torch.long, device=in_dev)
            labels = input_ids.clone()
            labels[:, :comp_start] = -100
            shift_labels = labels[:, 1:]
            if (shift_labels != -100).sum().item() == 0:
                continue

            captured_h.clear()
            last_h_box.clear()
            _ = model(input_ids=input_ids, use_cache=False)
            h_final = last_h_box["h"]
            loss_ce, _ = fused_chunked_ce_and_logprobs(
                h_final[:, :-1, :],
                lm_head.weight,
                shift_labels.to(h_final.device),
                chunk_size=512,
            )

            if not gate_checked:
                dec_full = tok.decode(full_ids, skip_special_tokens=False)
                assert "<think><think>" not in dec_full, "Gate A FAIL: duplicate <think>!"
                for li in STUDENT_HOOK_LAYERS:
                    assert li in captured_h, f"Hook missing on L{li}"
                    print(f"  [Gate A PASS] Hooked Global-NoPE L{li} shape={tuple(captured_h[li].shape)}", flush=True)
                gate_checked = True

            loss_cka = torch.zeros((), device=loss_ce.device, dtype=torch.float32)
            if args.lam_cka > 0.0 and ex.get("teacher_pca_targets") is not None:
                seq_len = input_ids.shape[1]
                comp_len = max(1, seq_len - comp_start)
                rel_p = ex.get("rel_positions") or []
                n_t = len(ex["teacher_pca_targets"][0])
                use_n = min(len(rel_p), n_t)
                tok_idxs = [min(seq_len - 1, comp_start + int(rp * (comp_len - 1))) for rp in rel_p[:use_n]]
                if len(set(tok_idxs)) >= 5:
                    for d_idx, li in enumerate(STUDENT_HOOK_LAYERS):
                        h_s = captured_h[li][0, tok_idxs, :]
                        t_pca = torch.tensor(
                            ex["teacher_pca_targets"][d_idx][:use_n],
                            dtype=torch.float32,
                            device=h_s.device,
                        )
                        loss_cka = loss_cka + (unbiased_linear_cka_loss_single(h_s, t_pca) / len(STUDENT_HOOK_LAYERS))
                    n_cka += 1

            loss = (loss_ce + args.lam_cka * loss_cka) / args.grad_accum
            if not torch.isfinite(loss):
                skipped_nan += 1
                continue
            loss.backward()

            # Verify on very first backward pass that Mamba-2 `out_proj` LoRA actually received non-zero gradients!
            if step == 0 and accum == 0:
                b_grad = model.backbone.layers[0].mixer.out_proj.lora_B.grad
                assert b_grad is not None and float(b_grad.norm().item()) > 0.0, "Mamba-2 out_proj LoRA grad missing or zero!"
                m0_out_grad = float(b_grad.norm().item())
                print(f"  [Gate A Autograd PASS] Mamba-2 L0 out_proj.lora_B grad_norm > 0 ({m0_out_grad:.3e})", flush=True)

            ce_sum += float(loss_ce.detach().item())
            cka_sum += float(loss_cka.detach().item())
            n_used += 1
            accum += 1

            if accum >= args.grad_accum or (idx_r + 1) == len(rows):
                gn = torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
                if torch.isfinite(gn):
                    opt.step()
                    sched.step()
                    step += 1
                else:
                    skipped_nan += 1
                opt.zero_grad(set_to_none=True)
                accum = 0
                if step > 0 and (step % 25 == 0 or (idx_r + 1) == len(rows)):
                    print(
                        f"  [S2A ep={ep+1}/{args.epochs} step={step}/{total_steps}] ex={idx_r+1}/{len(rows)} "
                        f"ce={ce_sum/max(n_used,1):.4f} cka={cka_sum/max(n_cka,1):.4f} lr={sched.get_last_lr()[0]:.2e} nan={skipped_nan}",
                        flush=True,
                    )

    lm_hook.remove()
    for h in cka_hooks:
        h.remove()
    del opt, sched, lora_params, router_params, all_trainable
    gc.collect()
    torch.cuda.empty_cache()

    model.eval()
    merge_and_unwrap_116_lora(model)
    if args.export_stage_delta:
        export_surgical_139_delta(args.model_id, model, Path(args.export_stage_delta))
    save_cascade3_checkpoint(model, tok, args.model_id, Path(args.out_model))
    print(f"[Cascade-3 S2A] Finished & saved -> {args.out_model} in {time.time()-t0:.1f}s", flush=True)
    return 0


# ============================================================================
# Stage 2B: Bimodal Compute-Shaped Dr. GRPO (vLLM Rollout + Zero-Ref-VRAM Update)
# ============================================================================
MAX_TOK_BY_TRACK = {
    "competitive_lcb_v6": 5632,
    "software_bigcodebench_hard": 4608,
    "stem_math_reasoning": 4096,
    "ee_verilog": 2560,
    "tool_use_bfcl": 1536,
}


def build_rollout_pool(round_idx: int, seed: int = 42) -> list[dict[str, Any]]:
    rng = random.Random(seed + round_idx * 997)
    lcb = load_lcb_train_v5(eval_n=64, max_tasks=560)
    bcb = load_bcb_train_v5(eval_n=64, max_tasks=660)
    ve = load_verilog_train_v5(eval_n=64)
    bfcl = load_bfcl_train_v5(eval_n=64, max_train=600)
    mth = load_math_train_v5(max_train=460)

    def pick(pool: list[dict], n: int) -> list[dict]:
        p = list(pool)
        rng.shuffle(p)
        return p[: min(n, len(p))]

    sel = pick(lcb, 68) + pick(bcb, 68) + pick(bfcl, 44) + pick(ve, 32) + pick(mth, 38)
    rng.shuffle(sel)
    return sel


def _vllm_chat_multi(
    messages: list[dict],
    model_id: str,
    n: int,
    max_tokens: int,
    tools: list[dict] | None = None,
    temperature: float = 0.80,
) -> list[dict[str, Any]]:
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "temperature": temperature,
        "top_p": 0.95,
        "max_tokens": max_tokens,
        "n": n,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    if tools:
        payload["tools"] = tools
    req = urllib.request.Request(
        "http://127.0.0.1:8000/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for attempt in range(3):
        try:
            with opener.open(req, timeout=360) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
            out = []
            for ch in obj.get("choices", []):
                msg = ch.get("message") or {}
                raw_c = msg.get("content") or ""
                reas = msg.get("reasoning_content") or msg.get("reasoning") or ""
                if not reas and "</think>" in raw_c:
                    tp, raw_c = raw_c.split("</think>", 1)
                    reas = tp.replace("<think>", "").strip()
                    raw_c = raw_c.strip()
                out.append({
                    "reasoning": reas,
                    "content": raw_c,
                    "tool_calls": msg.get("tool_calls") or [],
                    "finish_reason": ch.get("finish_reason") or "stop",
                })
            return out
        except Exception as e:
            if attempt == 2:
                return [{"reasoning": "", "content": "", "tool_calls": [], "finish_reason": f"error:{e}"}] * n
            time.sleep(2)
    return []


def _grade_choice(args_pair: tuple[dict[str, Any], dict[str, Any]]) -> tuple[bool, str]:
    ch, item = args_pair
    tr = item["track"]
    if ch.get("finish_reason") == "length" or str(ch.get("finish_reason", "")).startswith("error:"):
        return False, str(ch.get("finish_reason"))
    if tr == "tool_use_bfcl":
        return M.grade_bfcl_response({"tool_calls": ch.get("tool_calls", []), "content": ch.get("content", "")}, item["ground_truth"])
    if tr == "software_bigcodebench_hard":
        return M.grade_bcb((ch.get("content", ""), item["test"]))
    if tr == "competitive_lcb_v6":
        return M.grade_lcb((ch.get("content", ""), item["stdin_tests"]))
    if tr == "ee_verilog":
        return M.grade_verilog((ch.get("content", ""), item["test_sv"], item["ref_sv"]))
    if tr == "stem_math_reasoning":
        return grade_math_ans(ch.get("content", ""), item["gold"])
    return False, "unknown"


def start_cascade3_vllm_server(model_path: str, log_path: Path, max_model_len: int = 24576) -> tuple[subprocess.Popen, str]:
    from huggingface_hub import hf_hub_download

    p_mod = Path(model_path)
    if p_mod.is_dir() and ((p_mod / "config.json").is_file() or (p_mod / "model.safetensors.index.json").is_file()):
        copy_cascade3_custom_files(CASCADE3_HF_ID, p_mod)
        parser_p = p_mod / "scripts" / "nano_v3_reasoning_parser.py"
    else:
        parser_p = Path(hf_hub_download(repo_id=CASCADE3_HF_ID, filename="scripts/nano_v3_reasoning_parser.py"))

    env = {**os.environ, "VLLM_USE_DEEP_GEMM": "0", "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"}

    def _build_cmd(with_mamba_align: bool = True) -> list[str]:
        c = [
            "vllm", "serve", model_path,
            "--served-model-name", "nemotron-cascade-3",
            "--host", "127.0.0.1",
            "--port", "8000",
            "--tensor-parallel-size", "1",
            "--dtype", "bfloat16",
            "--gpu-memory-utilization", "0.90",
            "--max-model-len", str(max_model_len),
            "--enable-prefix-caching",
            "--mamba-ssm-cache-dtype", "float32",
            "--max-num-seqs", "128",
            "--trust-remote-code",
            "--enable-auto-tool-choice",
            "--tool-call-parser", "qwen3_coder",
        ]
        if with_mamba_align:
            c.extend(["--mamba-cache-mode", "align"])
        if parser_p.is_file():
            c.extend(["--reasoning-parser", "nano_v3", "--reasoning-parser-plugin", str(parser_p)])
        else:
            c.extend(["--reasoning-parser", "deepseek_r1"])
        return c

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for attempt_align in (False, True):
        cmd = _build_cmd(with_mamba_align=attempt_align)
        with open(log_path, "wb") as lf:
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)

        t0 = time.time()
        failed_early = False
        while time.time() - t0 < 540:
            try:
                with opener.open("http://127.0.0.1:8000/v1/models", timeout=3) as r:
                    if r.status == 200:
                        sid = json.loads(r.read().decode("utf-8"))["data"][0]["id"]
                        print(f"[vLLM Cascade-3] READY in {time.time()-t0:.1f}s ({sid}, mamba_align={attempt_align})", flush=True)
                        return proc, sid
            except Exception:
                if proc.poll() is not None:
                    tail_err = log_path.read_text(errors="replace")[-2500:]
                    if attempt_align and ("mamba-cache-mode" in tail_err or "prefix-caching" in tail_err or "unrecognized" in tail_err):
                        print(f"[vLLM Cascade-3] Retrying without --mamba-cache-mode align...", flush=True)
                        failed_early = True
                        break
                    raise RuntimeError(f"vLLM exited early rc={proc.returncode}:\n{tail_err}")
                time.sleep(3)
        if not failed_early:
            proc.kill()
            raise TimeoutError("vLLM startup timeout for Cascade-3")
    raise RuntimeError("vLLM failed all startup attempts")


import os  # noqa: E402


def cmd_grpo_rollout(args: argparse.Namespace) -> int:
    t0 = time.time()
    out_jsonl = Path(args.out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    srv_log = out_jsonl.parent / f"vllm_cascade3_grpo_r{args.round}.log"

    tasks = build_rollout_pool(args.round, seed=args.seed)
    print(f"[Cascade-3 GRPO r{args.round}] Built {len(tasks)} prompts: {dict(Counter(x['track'] for x in tasks))}", flush=True)

    proc, served_id = start_cascade3_vllm_server(args.model_path, srv_log, max_model_len=16384)
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)

        t_gen = time.time()
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            all_choices = list(ex.map(
                lambda it: _vllm_chat_multi(
                    it["messages"],
                    model_id=served_id,
                    n=args.group_size,
                    max_tokens=MAX_TOK_BY_TRACK.get(it["track"], 4096),
                    tools=it.get("tools"),
                    temperature=args.temperature,
                ),
                tasks,
            ))
        print(f"[Cascade-3 GRPO r{args.round}] Generated {len(tasks)*args.group_size} rollouts in {time.time()-t_gen:.1f}s", flush=True)

        flat_inputs = [(ch, it) for it, choices in zip(tasks, all_choices) for ch in choices]
        with ProcessPoolExecutor(max_workers=24) as pex:
            flat_grades = list(pex.map(_grade_choice, flat_inputs))

        training_samples = []
        stats = Counter()
        cursor = 0
        for it, choices in zip(tasks, all_choices):
            tr = it["track"]
            grades = flat_grades[cursor : cursor + len(choices)]
            cursor += len(choices)
            group_rows = []
            for ch, (ok, reason) in zip(choices, grades):
                stats[f"{tr}:total"] += 1
                if ok:
                    stats[f"{tr}:pass"] += 1
                if ch.get("finish_reason") == "length":
                    stats[f"{tr}:trunc"] += 1
                reasoning = (ch.get("reasoning") or "").strip()
                content = (ch.get("content") or "").strip()
                tcalls = ch.get("tool_calls") or []
                if tr == "tool_use_bfcl" and tcalls:
                    norm_calls = []
                    for tc in tcalls:
                        fn = tc.get("function") or {}
                        ra = fn.get("arguments", "{}")
                        try:
                            ao = json.loads(ra) if isinstance(ra, str) else ra
                        except Exception:
                            ao = {}
                        norm_calls.append({"name": fn.get("name", ""), "arguments": ao})
                    ans_text = format_cascade3_tool_calls(norm_calls)
                else:
                    ans_text = content
                comp_text = (f"<think>\n{reasoning}\n</think>\n" if reasoning else "") + ans_text
                think_toks = len(tok.encode(reasoning, add_special_tokens=False)) if reasoning else 0
                comp_toks = len(tok.encode(comp_text, add_special_tokens=False))
                rew = compute_bimodal_reward(ok, str(ch.get("finish_reason")), think_toks, comp_toks, tr)
                group_rows.append({
                    "id": it["id"],
                    "track": tr,
                    "messages": it["messages"],
                    "tools": it.get("tools"),
                    "completion_text": comp_text,
                    "passed": bool(ok),
                    "reason": reason,
                    "finish_reason": ch.get("finish_reason"),
                    "think_tokens": think_toks,
                    "comp_tokens": comp_toks,
                    "reward": rew,
                })
            mean_r = float(np.mean([r["reward"] for r in group_rows]))
            for r in group_rows:
                adv = r["reward"] - mean_r
                if abs(adv) >= 0.025 and r["comp_tokens"] >= 6:
                    r["advantage"] = round(float(adv), 5)
                    training_samples.append(r)

        out_jsonl.write_text("\n".join(json.dumps(x) for x in training_samples) + "\n", encoding="utf-8")
        print(f"[Cascade-3 GRPO r{args.round}] Kept {len(training_samples)} rollouts | stats={dict(stats)} | {time.time()-t0:.1f}s", flush=True)
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except Exception:
            proc.kill()
        time.sleep(4)


def _seq_token_logprobs(model, lm_head, box: dict, input_ids: torch.Tensor, comp_start: int) -> torch.Tensor:
    box.clear()
    _ = model(input_ids=input_ids, use_cache=False)
    h_final = box["h"]
    shift_h = h_final[0, comp_start - 1 : -1, :]
    targets = input_ids[0, comp_start:].to(shift_h.device)
    _, tok_lp = fused_chunked_ce_and_logprobs(shift_h, lm_head.weight, targets, chunk_size=512)
    return tok_lp


def cmd_grpo_update(args: argparse.Namespace) -> int:
    set_seed(args.seed + args.round)
    t0 = time.time()

    rows = [json.loads(l) for l in Path(args.rollout_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(rows) < 16:
        print(f"[Cascade-3 GRPO r{args.round}] Too few rollouts ({len(rows)}), copying unchanged.", flush=True)
        shutil.copytree(args.model_path, args.out_model, dirs_exist_ok=True)
        return 0
    if len(rows) > args.max_samples:
        rows.sort(key=lambda r: abs(r["advantage"]), reverse=True)
        rows = rows[: args.max_samples]
    random.shuffle(rows)

    tok, model = load_cascade3_bf16(args.model_path)
    ref_routers_f32: dict[int, torch.Tensor] = {
        li: model.backbone.layers[li].mixer.gate.weight.detach().float().cpu().clone()
        for li in MOE_LAYERS
    }
    if args.ref_routers_pt and Path(args.ref_routers_pt).is_file():
        ref_routers_f32 = torch.load(args.ref_routers_pt, map_location="cpu")

    lora_params, router_params = attach_surgical_139(
        model,
        r=args.lora_r,
        alpha=args.lora_alpha,
        dropout=0.0,
        train_routers=True,
    )
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lm_head = model.lm_head
    in_dev = model.get_input_embeddings().weight.device
    box: dict[str, torch.Tensor] = {}
    lm_hook = lm_head.register_forward_pre_hook(lambda _m, inp: (box.update({"h": inp[0]}) or (inp[0][:, :1, :],)))

    # Precompute old_lp AND ref_lp in-VRAM (`0.00 GB` extra reference model VRAM!)
    encoded_rows = []
    model.eval()
    with torch.no_grad():
        for idx, r in enumerate(rows):
            full_ids, comp_start = encode_cascade3_example(tok, r, max_seq_len=args.max_seq_len)
            if len(full_ids) - comp_start < 4 or comp_start < 1:
                continue
            ids_t = torch.tensor([full_ids], dtype=torch.long, device=in_dev)
            old_lp = _seq_token_logprobs(model, lm_head, box, ids_t, comp_start).half().cpu()
            with reference_policy_context(model, ref_routers_f32=ref_routers_f32):
                ref_lp = _seq_token_logprobs(model, lm_head, box, ids_t, comp_start).half().cpu()
            encoded_rows.append((full_ids, comp_start, float(r["advantage"]), old_lp, ref_lp))
            if (idx + 1) % 160 == 0 or (idx + 1) == len(rows):
                print(f"  [GRPO r{args.round}] Precomputed old+ref logprobs {idx+1}/{len(rows)}", flush=True)

    all_trainable = lora_params + router_params
    opt = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": args.lr, "weight_decay": 0.0},
            {"params": router_params, "lr": args.lr_router, "weight_decay": 0.0},
        ]
    )
    model.train()
    opt.zero_grad(set_to_none=True)
    loss_sum, kl_sum, n_used, step, skipped_nan, accum = 0.0, 0.0, 0, 0, 0, 0
    clip_eps = 0.20

    for i, (full_ids, comp_start, adv, old_lp_cpu, ref_lp_cpu) in enumerate(encoded_rows):
        ids_t = torch.tensor([full_ids], dtype=torch.long, device=in_dev)
        cur_lp = _seq_token_logprobs(model, lm_head, box, ids_t, comp_start)
        old_lp = old_lp_cpu.to(cur_lp.device, dtype=torch.float32)
        ref_lp = ref_lp_cpu.to(cur_lp.device, dtype=torch.float32)

        ratio = torch.exp(torch.clamp(cur_lp - old_lp, -10.0, 10.0))
        adv_t = torch.tensor(adv, dtype=torch.float32, device=cur_lp.device)
        pg_loss = -torch.minimum(ratio * adv_t, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t)

        kl_diff = torch.clamp(ref_lp - cur_lp, -10.0, 10.0)
        kl_tok = torch.exp(kl_diff) - kl_diff - 1.0
        loss = (pg_loss + args.beta_kl * kl_tok).sum() / (2048.0 * args.grad_accum)
        if not torch.isfinite(loss):
            skipped_nan += 1
            continue
        loss.backward()

        loss_sum += float(loss.detach().item() * args.grad_accum)
        kl_sum += float(kl_tok.detach().mean().item())
        n_used += 1
        accum += 1

        if accum >= args.grad_accum or (i + 1) == len(encoded_rows):
            gn = torch.nn.utils.clip_grad_norm_(all_trainable, 0.5)
            if torch.isfinite(gn):
                opt.step()
                step += 1
            else:
                skipped_nan += 1
            opt.zero_grad(set_to_none=True)
            accum = 0
            if step > 0 and (step % 10 == 0 or (i + 1) == len(encoded_rows)):
                print(
                    f"  [GRPO r{args.round}] step={step} ex={i+1}/{len(encoded_rows)} "
                    f"loss={loss_sum/max(n_used,1):.4f} kl={kl_sum/max(n_used,1):.4f} nan={skipped_nan}",
                    flush=True,
                )

    lm_hook.remove()
    del opt, lora_params, router_params, all_trainable
    gc.collect()
    torch.cuda.empty_cache()

    model.eval()
    merge_and_unwrap_116_lora(model)
    if args.export_stage_delta:
        export_surgical_139_delta(CASCADE3_HF_ID, model, Path(args.export_stage_delta))
    save_cascade3_checkpoint(model, tok, CASCADE3_HF_ID, Path(args.out_model))
    print(f"[Cascade-3 GRPO r{args.round}] Merged 139 matrices & saved -> {args.out_model} in {time.time()-t0:.1f}s", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    pm = sub.add_parser("build-mix")
    pm.add_argument("--verified-jsonl", required=True)
    pm.add_argument("--anchors-npz", required=True)
    pm.add_argument("--ergo-dir", default="")
    pm.add_argument("--out-jsonl", required=True)
    pm.add_argument("--seed", type=int, default=20261224)

    ps = sub.add_parser("sft-cka")
    ps.add_argument("--model-id", default=CASCADE3_HF_ID)
    ps.add_argument("--train-jsonl", required=True)
    ps.add_argument("--out-model", required=True)
    ps.add_argument("--export-stage-delta", default="")
    ps.add_argument("--lora-r", type=int, default=64)
    ps.add_argument("--lora-alpha", type=int, default=64)
    ps.add_argument("--lam-cka", type=float, default=0.25)
    ps.add_argument("--lr", type=float, default=1.4e-5)
    ps.add_argument("--lr-router", type=float, default=2.0e-5)
    ps.add_argument("--epochs", type=int, default=2)
    ps.add_argument("--grad-accum", type=int, default=8)
    ps.add_argument("--max-seq-len", type=int, default=5120)
    ps.add_argument("--seed", type=int, default=42)

    pr = sub.add_parser("grpo-rollout")
    pr.add_argument("--model-path", required=True)
    pr.add_argument("--out-jsonl", required=True)
    pr.add_argument("--round", type=int, default=1)
    pr.add_argument("--group-size", type=int, default=6)
    pr.add_argument("--temperature", type=float, default=0.80)
    pr.add_argument("--workers", type=int, default=16)
    pr.add_argument("--seed", type=int, default=42)

    pu = sub.add_parser("grpo-update")
    pu.add_argument("--model-path", required=True)
    pu.add_argument("--ref-routers-pt", default="")
    pu.add_argument("--rollout-jsonl", required=True)
    pu.add_argument("--out-model", required=True)
    pu.add_argument("--export-stage-delta", default="")
    pu.add_argument("--round", type=int, default=1)
    pu.add_argument("--lora-r", type=int, default=64)
    pu.add_argument("--lora-alpha", type=int, default=128)
    pu.add_argument("--lr", type=float, default=1.3e-5)
    pu.add_argument("--lr-router", type=float, default=1.8e-5)
    pu.add_argument("--beta-kl", type=float, default=0.04)
    pu.add_argument("--grad-accum", type=int, default=8)
    pu.add_argument("--max-samples", type=int, default=460)
    pu.add_argument("--max-seq-len", type=int, default=5632)
    pu.add_argument("--seed", type=int, default=42)

    args = ap.parse_args()
    if args.cmd == "build-mix":
        return cmd_build_mix(args)
    if args.cmd == "sft-cka":
        return cmd_sft_cka(args)
    if args.cmd == "grpo-rollout":
        return cmd_grpo_rollout(args)
    return cmd_grpo_update(args)


if __name__ == "__main__":
    raise SystemExit(main())
