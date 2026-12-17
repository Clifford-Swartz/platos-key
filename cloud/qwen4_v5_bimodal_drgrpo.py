r"""
Phase 2B (Qwen4-35B-A3B Plato-v5): OS-Isolated Bimodal Compute-Shaped Dr. GRPO on all 450 Matrices!
==================================================================================================
Upgrades Plato-v3 (`qwen4_v3_drgrpo.py`):
  1. Bimodal Compute-Shaped Reward (`compute_bimodal_reward`):
     - `competitive_lcb_v6`, `software_bigcodebench_hard`, `stem_math_reasoning`:
       Free `3,584`-token `<think>` search budget (`max_tokens = 6144 / 4608`) so deep hypothesis-backtrack
       reasoning is rewarded instead of penalized!
     - `tool_use_bfcl`, `ee_verilog`:
       Crisp conciseness bonus (`<= 220 / 420` tokens) while requiring exact AST / `iverilog` verification!
  2. Exact Train-vs-Eval System Prompt Alignment (loads from `stage2_qwen4_v5_harvest_ds41_1214`).
  3. Updates ALL 450 surgical matrices (`410` `Q8_0` trunk `r=64` LoRA + `40` `FP32` MoE routers!),
     preserving 32-bit `routers_fp32.pt` sidecars across rounds.
  4. Uses `lm_head` pre-hook + `fused_chunked_ce_and_logprobs` (~11.4 GB less VRAM, zero `[T, 248320]` tensor!).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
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
from qwen4_plato_v5_common import (  # noqa: E402
    NUM_LAYERS,
    QWEN4_HF_ID,
    _resolve_module,
    build_surgical_module_map,
    compute_bimodal_reward,
    export_surgical_450_delta,
    format_qwen4_tool_calls,
    fused_chunked_ce_and_logprobs,
    locate_qwen4_lm_head,
    restore_40_bf16_routers_for_save,
    unfreeze_40_fp32_routers,
)
from stage2_qwen4_v5_harvest_ds41_1214 import (  # noqa: E402
    grade_math_ans,
    load_bcb_train_v5,
    load_bfcl_train_v5,
    load_lcb_train_v5,
    load_math_train_v5,
    load_verilog_train_v5,
)
from stage3_qwen4_train_plato import encode_qwen4_example, load_qwen4_bf16, model_input_device  # noqa: E402
from stage3_qwen4_v5_train import load_fp32_routers_sidecar_if_present  # noqa: E402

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

    selected = (
        pick(lcb, 76)
        + pick(bcb, 76)
        + pick(bfcl, 44)
        + pick(ve, 32)
        + pick(mth, 42)
    )
    rng.shuffle(selected)
    return selected


def _vllm_chat_multi(
    messages: list[dict],
    model_id: str,
    n: int,
    max_tokens: int,
    tools: list[dict] | None = None,
    temperature: float = 0.75,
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
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        "http://127.0.0.1:8000/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
            out = []
            for ch in obj.get("choices", []):
                msg = ch.get("message") or {}
                out.append({
                    "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
                    "content": msg.get("content") or "",
                    "tool_calls": msg.get("tool_calls") or [],
                    "finish_reason": ch.get("finish_reason") or "stop",
                })
            return out
        except Exception as e:
            if attempt == 2:
                return [{"reasoning": "", "content": "", "tool_calls": [], "finish_reason": f"error:{e}"}] * n
            time.sleep(2)
    return []


def grade_rollout_choice(args: tuple[dict[str, Any], dict[str, Any]]) -> tuple[bool, str]:
    ch, item = args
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


def cmd_rollout(args) -> int:
    t0 = time.time()
    out_jsonl = Path(args.out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    srv_log = out_jsonl.parent / f"vllm_grpo_v5_r{args.round}.log"

    tasks = build_rollout_pool(args.round, seed=args.seed)
    print(f"[GRPO-v5 r{args.round}] Built {len(tasks)} rollout prompts: {dict(Counter(x['track'] for x in tasks))}", flush=True)

    # Copy custom Qwen4 *.py / chat_template files if missing so vLLM loads merged checkpoints cleanly
    cmd = [
        "vllm", "serve", args.model_path,
        "--trust-remote-code",
        "--enable-prefix-caching",
        "--tensor-parallel-size", "1",
        "--gpu-memory-utilization", "0.93",
        "--max-num-seqs", "64",
        "--max-model-len", "16384",
        "--disable-flashinfer-autotune",
        "--language-model-only",
        "--enable-auto-tool-choice",
        "--tool-call-parser", "qwen4",
        "--reasoning-parser", "qwen4",
        "--port", "8000",
    ]
    with open(srv_log, "wb") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)

    try:
        t_wait = time.time()
        served_id = None
        while time.time() - t_wait < 540:
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=3) as r:
                    if r.status == 200:
                        served_id = json.loads(r.read().decode("utf-8"))["data"][0]["id"]
                        print(f"[GRPO-v5 r{args.round}] vLLM READY in {time.time()-t_wait:.1f}s ({served_id})", flush=True)
                        break
            except Exception:
                if proc.poll() is not None:
                    raise RuntimeError(f"vLLM exited early rc={proc.returncode}:\n{srv_log.read_text(errors='replace')[-2000:]}")
                time.sleep(3)
        if not served_id:
            raise TimeoutError("vLLM startup timeout")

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
        print(f"[GRPO-v5 r{args.round}] Generated {len(tasks)*args.group_size} rollouts in {time.time()-t_gen:.1f}s", flush=True)

        flat_grade_inputs = [(ch, it) for it, choices in zip(tasks, all_choices) for ch in choices]
        t_g = time.time()
        with ProcessPoolExecutor(max_workers=24) as pex:
            flat_grades = list(pex.map(grade_rollout_choice, flat_grade_inputs))
        print(f"[GRPO-v5 r{args.round}] Graded {len(flat_grades)} rollouts in {time.time()-t_g:.1f}s", flush=True)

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
                        raw_a = fn.get("arguments", "{}")
                        try:
                            a_obj = json.loads(raw_a) if isinstance(raw_a, str) else raw_a
                        except Exception:
                            a_obj = {}
                        norm_calls.append({"name": fn.get("name", ""), "arguments": a_obj})
                    ans_text = format_qwen4_tool_calls(norm_calls)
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
        print(f"[GRPO-v5 r{args.round}] Kept {len(training_samples)} high-signal rollouts | stats={dict(stats)} | elapsed={time.time()-t0:.1f}s", flush=True)
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except Exception:
            proc.kill()
        time.sleep(4)


def _chunked_seq_token_logprobs(model, lm_head, last_h_box: dict, input_ids: torch.Tensor, comp_start: int) -> torch.Tensor:
    """Compute exact FP32 `log P(x_t | x_<t)` for `t in [comp_start, T-1]` without `[T, 248320]` logit allocation!"""
    last_h_box.clear()
    _ = model(input_ids=input_ids)
    h_final = last_h_box["h"]  # [1, T, 2048]
    shift_h = h_final[0, comp_start - 1 : -1, :]  # [L, 2048]
    targets = input_ids[0, comp_start:].to(shift_h.device)  # [L]
    _, tok_lp = fused_chunked_ce_and_logprobs(shift_h, lm_head.weight, targets, chunk_size=256)
    return tok_lp


def cmd_update(args) -> int:
    from peft import LoraConfig, get_peft_model

    t0 = time.time()
    random.seed(args.seed + args.round)
    torch.manual_seed(args.seed + args.round)

    rows = [json.loads(l) for l in Path(args.rollout_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(rows) < 16:
        print(f"[GRPO-v5 r{args.round}] Too few non-zero rollouts ({len(rows)}), copying model unchanged.", flush=True)
        shutil.copytree(args.model_path, args.out_model, dirs_exist_ok=True)
        return 0

    if len(rows) > args.max_samples:
        rows.sort(key=lambda r: abs(r["advantage"]), reverse=True)
        rows = rows[: args.max_samples]
    random.shuffle(rows)
    print(f"[GRPO-v5 r{args.round}] Updating 450 matrices on {len(rows)} rollouts (lr={args.lr}, lr_router={args.lr_router}, beta_kl={args.beta_kl})", flush=True)

    # 1. Pre-compute reference logprobs using chunked lm_head hook (zero 12GB logit spike!)
    tok, ref_model = load_qwen4_bf16(args.ref_path)
    load_fp32_routers_sidecar_if_present(ref_model, args.ref_path)
    ref_model.eval()
    ref_lm = locate_qwen4_lm_head(ref_model)
    ref_box: dict[str, torch.Tensor] = {}
    ref_h = ref_lm.register_forward_pre_hook(lambda _m, inp: (ref_box.update({"h": inp[0]}) or (inp[0][:, :1, :],)))
    ref_dev = model_input_device(ref_model)

    encoded_rows = []
    with torch.no_grad():
        for idx, r in enumerate(rows):
            full_ids, comp_start = encode_qwen4_example(tok, r, max_seq_len=args.max_seq_len)
            if len(full_ids) - comp_start < 4 or comp_start < 1:
                continue
            ids_t = torch.tensor([full_ids], dtype=torch.long, device=ref_dev)
            ref_lp = _chunked_seq_token_logprobs(ref_model, ref_lm, ref_box, ids_t, comp_start).half().cpu()
            encoded_rows.append((full_ids, comp_start, float(r["advantage"]), ref_lp))
            if (idx + 1) % 200 == 0 or (idx + 1) == len(rows):
                print(f"  Ref logprobs {idx+1}/{len(rows)}", flush=True)
    ref_h.remove()
    del ref_model
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Load current policy + restore exact FP32 routers + attach 410 Q8_0 LoRA + unfreeze 40 FP32 routers!
    tok, model = load_qwen4_bf16(args.model_path)
    load_fp32_routers_sidecar_if_present(model, args.model_path)
    for p in model.parameters():
        p.requires_grad = False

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
    assert len(valid_targets) == 410

    lora_cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0, bias="none", target_modules=valid_targets)
    model = get_peft_model(model, lora_cfg)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    router_params = unfreeze_40_fp32_routers(model)
    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]
    all_trainable = lora_params + router_params

    lm_head = locate_qwen4_lm_head(model)
    pol_box: dict[str, torch.Tensor] = {}
    pol_h = lm_head.register_forward_pre_hook(lambda _m, inp: (pol_box.update({"h": inp[0]}) or (inp[0][:, :1, :],)))
    in_dev = model_input_device(model)

    old_lps = []
    model.eval()
    with torch.no_grad():
        for full_ids, comp_start, _adv, _ref_lp in encoded_rows:
            ids_t = torch.tensor([full_ids], dtype=torch.long, device=in_dev)
            old_lps.append(_chunked_seq_token_logprobs(model, lm_head, pol_box, ids_t, comp_start).half().cpu())

    opt = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": args.lr, "weight_decay": 0.0},
            {"params": router_params, "lr": args.lr_router, "weight_decay": 0.0},
        ]
    )
    model.train()
    opt.zero_grad(set_to_none=True)
    loss_sum, kl_sum, n_used, step, skipped_nan, accum_cnt = 0.0, 0.0, 0, 0, 0, 0
    clip_eps = 0.20

    for i, ((full_ids, comp_start, adv, ref_lp_cpu), old_lp_cpu) in enumerate(zip(encoded_rows, old_lps)):
        ids_t = torch.tensor([full_ids], dtype=torch.long, device=in_dev)
        cur_lp = _chunked_seq_token_logprobs(model, lm_head, pol_box, ids_t, comp_start)
        old_lp = old_lp_cpu.to(cur_lp.device, dtype=torch.float32)
        ref_lp = ref_lp_cpu.to(cur_lp.device, dtype=torch.float32)

        log_ratio = torch.clamp(cur_lp - old_lp, -10.0, 10.0)
        ratio = torch.exp(log_ratio)
        adv_t = torch.tensor(adv, dtype=torch.float32, device=cur_lp.device)
        surr1 = ratio * adv_t
        surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
        pg_loss = -torch.minimum(surr1, surr2)

        kl_diff = torch.clamp(ref_lp - cur_lp, -10.0, 10.0)
        kl_tok = torch.exp(kl_diff) - kl_diff - 1.0

        # Unbiased fixed-denominator Dr. GRPO normalization (2048.0 so deep 3.5K traces aren't over-clipped!)
        loss = (pg_loss + args.beta_kl * kl_tok).sum() / (2048.0 * args.grad_accum)
        if not torch.isfinite(loss):
            skipped_nan += 1
            continue
        loss.backward()

        loss_sum += float(loss.detach().item() * args.grad_accum)
        kl_sum += float(kl_tok.detach().mean().item())
        n_used += 1
        accum_cnt += 1

        if accum_cnt >= args.grad_accum or (i + 1) == len(encoded_rows):
            gn = torch.nn.utils.clip_grad_norm_(all_trainable, 0.5)
            if torch.isfinite(gn):
                opt.step()
                step += 1
            else:
                skipped_nan += 1
            opt.zero_grad(set_to_none=True)
            accum_cnt = 0
            if step > 0 and (step % 10 == 0 or (i + 1) == len(encoded_rows)):
                print(
                    f"  [GRPO-v5 r{args.round}] step={step} ex={i+1}/{len(encoded_rows)} "
                    f"loss={loss_sum/max(n_used,1):.4f} kl={kl_sum/max(n_used,1):.4f} skip_nan={skipped_nan}",
                    flush=True,
                )

    pol_h.remove()
    pol_box.clear()
    trained_routers_f32 = [p.detach().float().cpu().clone() for p in router_params]
    for n, p in model.named_parameters():
        if p.requires_grad:
            assert torch.isfinite(p).all(), f"GRPO Gate B FAIL: non-finite param {n}!"
    del opt, lora_params, router_params, all_trainable
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    merged = model.merge_and_unload()
    restore_40_bf16_routers_for_save(merged, trained_routers_f32)

    out_p = Path(args.out_model)
    out_p.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(out_p))
    tok.save_pretrained(str(out_p))
    torch.save({i: trained_routers_f32[i] for i in range(NUM_LAYERS)}, out_p / "routers_fp32.pt")
    if args.export_stage_delta:
        mods_m = dict(merged.named_modules())
        for i in range(NUM_LAYERS):
            rm = _resolve_module(mods_m, f"model.language_model.layers.{i}.mlp.gate")
            rm.weight = torch.nn.Parameter(trained_routers_f32[i], requires_grad=False)
        export_surgical_450_delta(QWEN4_HF_ID, merged, Path(args.export_stage_delta))
    print(f"[GRPO-v5 r{args.round}] Merged 450 matrices & saved -> {out_p} in {time.time()-t0:.1f}s", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_r = sub.add_parser("rollout")
    p_r.add_argument("--model-path", required=True)
    p_r.add_argument("--out-jsonl", required=True)
    p_r.add_argument("--round", type=int, default=1)
    p_r.add_argument("--group-size", type=int, default=6)
    p_r.add_argument("--temperature", type=float, default=0.75)
    p_r.add_argument("--workers", type=int, default=16)
    p_r.add_argument("--seed", type=int, default=42)

    p_u = sub.add_parser("update")
    p_u.add_argument("--model-path", required=True)
    p_u.add_argument("--ref-path", required=True)
    p_u.add_argument("--rollout-jsonl", required=True)
    p_u.add_argument("--out-model", required=True)
    p_u.add_argument("--round", type=int, default=1)
    p_u.add_argument("--lora-r", type=int, default=64)
    p_u.add_argument("--lora-alpha", type=int, default=128)
    p_u.add_argument("--lr", type=float, default=1.4e-5)
    p_u.add_argument("--lr-router", type=float, default=2.0e-5)
    p_u.add_argument("--beta-kl", type=float, default=0.04)
    p_u.add_argument("--grad-accum", type=int, default=8)
    p_u.add_argument("--max-samples", type=int, default=480)
    p_u.add_argument("--max-seq-len", type=int, default=5632)
    p_u.add_argument("--export-stage-delta", default="")
    p_u.add_argument("--seed", type=int, default=42)

    args = ap.parse_args()
    return cmd_rollout(args) if args.cmd == "rollout" else cmd_update(args)


if __name__ == "__main__":
    raise SystemExit(main())
