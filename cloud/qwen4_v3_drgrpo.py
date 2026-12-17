r"""
Phase 2B (Qwen4-35B-A3B Plato v3): OS-Isolated On-Policy Length-Penalized Dr. GRPO
strictly on the 410 pure-Q8_0 surgical trunk matrices (`QSA + GDN + HC + Shared Expert`).

Two OS-isolated subcommands (zero VRAM fragmentation between vLLM & PyTorch!):
  1. `rollout`:
     - Serves `--model-path` via vLLM (`--language-model-only`), generates `G=6` rollouts
       per prompt on a strictly disjoint train batch (LCB + BCB + BFCL + Verilog + MATH).
     - Grades all rollouts deterministically in parallel sandboxes.
     - Computes length-penalized group-centered Dr. GRPO advantages:
         * Pass & concise (tok <= target):  r = 1.0 + 0.35 * (1 - tok / target)
         * Pass & verbose (tok > target):   r = 1.0 - 0.35 * min(1.0, (tok - target) / target)
         * Fail cleanly:                    r = 0.0
         * Truncated (finish == length):    r = -0.50
         * Advantage: A_i = r_i - mean(r_group)  (pure Dr. GRPO: no std-div bias!)
  2. `update`:
     - Loads `--model-path` (policy) + `--ref-path` (Stage 2A reference), computes exact
       per-token log-probabilities for all non-zero-advantage rollouts, applies clipped
       Dr. GRPO surrogate + KL penalty (`beta_kl=0.04`) strictly to the 410 pure-Q8_0
       matrices (`r=64` LoRA merged cleanly into `--out-model` so multi-round cumulative
       updates are effectively full-rank across the dense trunk!).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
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
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qwen4_resolution_meter as M  # noqa: E402
from qwen4_plato_common import build_surgical_module_map  # noqa: E402
from stage2_qwen4_v3_harvest_ds41 import (  # noqa: E402
    format_qwen4_tool_calls,
    grade_math_ans,
    load_bcb_train_v3,
    load_bfcl_train_v3,
    load_lcb_train_v3,
    load_math_train_v3,
    load_verilog_train_v3,
)
from stage3_qwen4_train_plato import load_qwen4_bf16, model_input_device  # noqa: E402

TARGET_TOK_BY_TRACK = {
    "competitive_lcb_v6": 1400,
    "software_bigcodebench_hard": 1000,
    "stem_math_reasoning": 1200,
    "ee_verilog": 500,
    "tool_use_bfcl": 300,
}

MAX_TOK_BY_TRACK = {
    "competitive_lcb_v6": 4096,
    "software_bigcodebench_hard": 4096,
    "stem_math_reasoning": 3072,
    "ee_verilog": 2560,
    "tool_use_bfcl": 1536,
}


def compute_reward(passed: bool, finish_reason: str, comp_tokens: int, track: str) -> float:
    if finish_reason == "length":
        return -0.50
    if not passed:
        return 0.0
    target = float(TARGET_TOK_BY_TRACK.get(track, 1000))
    if comp_tokens <= target:
        return 1.0 + 0.35 * max(0.0, 1.0 - comp_tokens / target)
    return 1.0 - 0.35 * min(1.0, (comp_tokens - target) / target)


def build_rollout_pool(round_idx: int, seed: int = 42) -> list[dict[str, Any]]:
    """Load strictly disjoint train tasks and pick a fresh balanced slice for this GRPO round."""
    rng = random.Random(seed + round_idx * 997)
    lcb = load_lcb_train_v3(eval_n=64, max_tasks=700)
    bcb = load_bcb_train_v3(eval_n=64, max_tasks=900)
    ve = load_verilog_train_v3(eval_n=64)
    bfcl = load_bfcl_train_v3(eval_n=64, max_train=600)
    mth = load_math_train_v3(max_train=550)

    def pick(pool: list[dict], n: int) -> list[dict]:
        p = list(pool)
        rng.shuffle(p)
        return p[: min(n, len(p))]

    # Focus RL budget where accuracy & token efficiency have the biggest payoff
    selected = (
        pick(lcb, 72)
        + pick(bcb, 72)
        + pick(bfcl, 40)
        + pick(ve, 36)
        + pick(mth, 40)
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
            with urllib.request.urlopen(req, timeout=240) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
            out = []
            for ch in obj.get("choices", []):
                msg = ch.get("message") or {}
                reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
                content = msg.get("content") or ""
                tcalls = msg.get("tool_calls") or []
                finish = ch.get("finish_reason") or "stop"
                # Estimate completion tokens accurately per choice
                # (vLLM returns aggregate usage for n>1, so we tokenize precisely in update step)
                out.append({
                    "reasoning": reasoning,
                    "content": content,
                    "tool_calls": tcalls,
                    "finish_reason": finish,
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
    srv_log = out_jsonl.parent / f"vllm_grpo_r{args.round}.log"

    tasks = build_rollout_pool(args.round, seed=args.seed)
    print(f"[GRPO r{args.round}] Built {len(tasks)} rollout prompts: {dict(Counter(x['track'] for x in tasks))}", flush=True)

    cmd = [
        "vllm", "serve", args.model_path,
        "--trust-remote-code",
        "--enable-prefix-caching",
        "--tensor-parallel-size", "1",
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
                        print(f"[GRPO r{args.round}] vLLM READY in {time.time()-t_wait:.1f}s ({served_id})", flush=True)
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
                    max_tokens=MAX_TOK_BY_TRACK.get(it["track"], 3072),
                    tools=it.get("tools"),
                    temperature=args.temperature,
                ),
                tasks,
            ))
        print(f"[GRPO r{args.round}] Generated {len(tasks)*args.group_size} rollouts in {time.time()-t_gen:.1f}s", flush=True)

        flat_grade_inputs = []
        for it, choices in zip(tasks, all_choices):
            for ch in choices:
                flat_grade_inputs.append((ch, it))

        t_g = time.time()
        with ProcessPoolExecutor(max_workers=20) as pex:
            flat_grades = list(pex.map(grade_rollout_choice, flat_grade_inputs))
        print(f"[GRPO r{args.round}] Graded {len(flat_grades)} rollouts in {time.time()-t_g:.1f}s", flush=True)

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

                # Reconstruct exact Qwen4 native assistant message + completion string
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
                comp_toks = len(tok.encode(comp_text, add_special_tokens=False))
                rew = compute_reward(ok, str(ch.get("finish_reason")), comp_toks, tr)
                group_rows.append({
                    "id": it["id"],
                    "track": tr,
                    "messages": it["messages"],
                    "tools": it.get("tools"),
                    "completion_text": comp_text,
                    "passed": bool(ok),
                    "reason": reason,
                    "finish_reason": ch.get("finish_reason"),
                    "comp_tokens": comp_toks,
                    "reward": rew,
                })

            mean_r = float(np.mean([r["reward"] for r in group_rows]))
            # Pure Dr. GRPO advantage: A_i = r_i - mean(r_group) (NO std-div length bias!)
            for r in group_rows:
                adv = r["reward"] - mean_r
                if abs(adv) >= 0.03 and r["comp_tokens"] >= 8:
                    r["advantage"] = round(float(adv), 5)
                    training_samples.append(r)

        out_jsonl.write_text("\n".join(json.dumps(x) for x in training_samples) + "\n", encoding="utf-8")
        print(f"[GRPO r{args.round}] Kept {len(training_samples)} non-zero-advantage rollouts | stats={dict(stats)} | elapsed={time.time()-t0:.1f}s", flush=True)
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except Exception:
            proc.kill()
        time.sleep(4)


def _encode_prompt_comp(tok, row: dict, max_seq_len: int = 4608) -> tuple[list[int], int]:
    from stage3_qwen4_train_plato import encode_qwen4_example
    return encode_qwen4_example(tok, row, max_seq_len=max_seq_len)


def _seq_token_logprobs(model, input_ids: torch.Tensor, comp_start: int) -> torch.Tensor:
    """Return log P(x_t | x_<t) for t in [comp_start, T-1], shape [T - comp_start]."""
    out = model(input_ids=input_ids)
    logits = out.logits[0, comp_start - 1 : -1, :].float()  # [L, V]
    targets = input_ids[0, comp_start:]  # [L]
    logp = F.log_softmax(logits, dim=-1)
    return logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)


def cmd_update(args) -> int:
    from peft import LoraConfig, get_peft_model

    t0 = time.time()
    random.seed(args.seed + args.round)
    torch.manual_seed(args.seed + args.round)

    rows = [json.loads(l) for l in Path(args.rollout_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(rows) < 16:
        print(f"[GRPO r{args.round}] Too few non-zero rollouts ({len(rows)}), copying model unchanged.", flush=True)
        import shutil
        shutil.copytree(args.model_path, args.out_model, dirs_exist_ok=True)
        return 0

    if len(rows) > args.max_samples:
        # Prioritize largest |advantage| rollouts while maintaining diversity
        rows.sort(key=lambda r: abs(r["advantage"]), reverse=True)
        rows = rows[: args.max_samples]
    random.shuffle(rows)
    print(f"[GRPO r{args.round}] Updating on {len(rows)} high-signal rollouts (lr={args.lr}, beta_kl={args.beta_kl})", flush=True)

    # 1. Pre-compute reference logprobs from Stage 2A reference model (freezes memory cleanly before loading policy!)
    tok, ref_model = load_qwen4_bf16(args.ref_path)
    ref_model.eval()
    ref_dev = model_input_device(ref_model)
    encoded_rows = []
    with torch.no_grad():
        for idx, r in enumerate(rows):
            full_ids, comp_start = _encode_prompt_comp(tok, r, max_seq_len=args.max_seq_len)
            if len(full_ids) - comp_start < 4 or comp_start < 1:
                continue
            ids_t = torch.tensor([full_ids], dtype=torch.long, device=ref_dev)
            ref_lp = _seq_token_logprobs(ref_model, ids_t, comp_start).half().cpu()
            encoded_rows.append((full_ids, comp_start, float(r["advantage"]), ref_lp))
            if (idx + 1) % 200 == 0 or (idx + 1) == len(rows):
                print(f"  Ref logprobs {idx+1}/{len(rows)}", flush=True)
    del ref_model
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Load current policy + compute old_logprobs (on-policy baseline for PPO/GRPO clipping)
    tok, model = load_qwen4_bf16(args.model_path)
    for p in model.parameters():
        p.requires_grad = False

    surgical_map = build_surgical_module_map(include_shared_experts=True)
    model_linear_names = {n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    valid_targets = []
    for full_name in sorted(surgical_map.keys()):
        if full_name in model_linear_names:
            valid_targets.append(full_name)
        else:
            alt = full_name[len("model."):] if full_name.startswith("model.") else ("model." + full_name)
            if alt in model_linear_names:
                valid_targets.append(alt)
    assert len(valid_targets) == len(surgical_map), f"Matched {len(valid_targets)}/{len(surgical_map)} targets!"

    lora_cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0, bias="none", target_modules=valid_targets)
    model = get_peft_model(model, lora_cfg)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    in_dev = model_input_device(model)
    # Precompute old_lp before any optimizer steps (identical to initial policy because LoRA B=0)
    old_lps = []
    model.eval()
    with torch.no_grad():
        for full_ids, comp_start, _adv, _ref_lp in encoded_rows:
            ids_t = torch.tensor([full_ids], dtype=torch.long, device=in_dev)
            old_lps.append(_seq_token_logprobs(model, ids_t, comp_start).half().cpu())

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.0)
    model.train()
    opt.zero_grad()
    loss_sum, kl_sum, n_used, step, skipped_nan, accum_cnt = 0.0, 0.0, 0, 0, 0, 0
    clip_eps = 0.20

    for i, ((full_ids, comp_start, adv, ref_lp_cpu), old_lp_cpu) in enumerate(zip(encoded_rows, old_lps)):
        ids_t = torch.tensor([full_ids], dtype=torch.long, device=in_dev)
        cur_lp = _seq_token_logprobs(model, ids_t, comp_start)
        old_lp = old_lp_cpu.to(cur_lp.device, dtype=torch.float32)
        ref_lp = ref_lp_cpu.to(cur_lp.device, dtype=torch.float32)

        log_ratio = torch.clamp(cur_lp - old_lp, -10.0, 10.0)
        ratio = torch.exp(log_ratio)
        adv_t = torch.tensor(adv, dtype=torch.float32, device=cur_lp.device)
        surr1 = ratio * adv_t
        surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
        pg_loss = -torch.minimum(surr1, surr2)

        # Unbiased Schulman k3 KL estimator: exp(ref - cur) - (ref - cur) - 1
        kl_diff = torch.clamp(ref_lp - cur_lp, -10.0, 10.0)
        kl_tok = torch.exp(kl_diff) - kl_diff - 1.0

        # Dr. GRPO: normalize by fixed constant (1024) rather than sequence length to avoid short-negative bias
        loss = (pg_loss + args.beta_kl * kl_tok).sum() / (1024.0 * args.grad_accum)
        if not torch.isfinite(loss):
            skipped_nan += 1
            continue
        loss.backward()

        loss_sum += float(loss.detach().item() * args.grad_accum)
        kl_sum += float(kl_tok.detach().mean().item())
        n_used += 1
        accum_cnt += 1

        if accum_cnt >= args.grad_accum or (i + 1) == len(encoded_rows):
            gn = torch.nn.utils.clip_grad_norm_(trainable_params, 0.5)
            if torch.isfinite(gn):
                opt.step()
                step += 1
            else:
                skipped_nan += 1
                print(f"  [WARN GRPO r{args.round}] Skipped non-finite grad_norm={gn} at ex={i+1}", flush=True)
            opt.zero_grad()
            accum_cnt = 0
            if step > 0 and (step % 10 == 0 or (i + 1) == len(encoded_rows)):
                print(
                    f"  [GRPO r{args.round}] step={step} ex={i+1}/{len(encoded_rows)} "
                    f"loss={loss_sum/max(n_used,1):.4f} kl={kl_sum/max(n_used,1):.4f} skip_nan={skipped_nan}",
                    flush=True,
                )

    for n, p in model.named_parameters():
        if p.requires_grad:
            assert torch.isfinite(p).all(), f"GRPO Gate B FAIL: non-finite param {n}!"

    merged = model.merge_and_unload()
    out_p = Path(args.out_model)
    out_p.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(out_p))
    tok.save_pretrained(str(out_p))
    print(f"[GRPO r{args.round}] Merged & saved -> {out_p} in {time.time()-t0:.1f}s (mean_kl={kl_sum/max(n_used,1):.4f})", flush=True)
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
    p_u.add_argument("--lr", type=float, default=1.5e-5)
    p_u.add_argument("--beta-kl", type=float, default=0.04)
    p_u.add_argument("--grad-accum", type=int, default=8)
    p_u.add_argument("--max-samples", type=int, default=480)
    p_u.add_argument("--max-seq-len", type=int, default=4608)
    p_u.add_argument("--seed", type=int, default=42)

    args = ap.parse_args()
    return cmd_rollout(args) if args.cmd == "rollout" else cmd_update(args)


if __name__ == "__main__":
    raise SystemExit(main())
