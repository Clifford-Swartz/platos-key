"""
Stage 1 — Teacher Hidden-State Harvester (Zero-Waste Forward Hooks + PCA-256 Compression).

Loads ANY HuggingFace Teacher LLM (e.g. Qwen2.5-Coder-32B-Instruct on 1xH100, or
DeepSeek-V4.1-Flash / Inkling-2-Small on multi-GPU), extracts exact line-boundary
residual-stream activations at 5 evenly-spaced semantic layers across verified MBPP
coding problems, compresses them via PCA-256, and writes a compact `harvest.npz` + `samples.jsonl`.

Why line-boundary extraction?
  Every tokenizer shares identical UTF-8 newline boundaries -> works identically for
  same-family AND cross-family teacher/student pairs (e.g. DeepSeek -> Inkling,
  Qwen-32B -> Llama-8B, Gemma-27B -> Qwen-8B)!
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from align_utils import fit_pca_basis, line_end_char_positions, map_chars_to_token_indices


def get_transformer_layers(model: torch.nn.Module) -> list[torch.nn.Module]:
    """Find the main transformer decoder block ModuleList across Qwen/Llama/Gemma/DeepSeek/Inkling."""
    candidates = [
        ("model", "layers"),
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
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


def format_coding_sample(prompt_text: str, test_list: list[str], code: str) -> tuple[str, str]:
    """Build clean consistent prompt + completion text for both harvesting and SFT."""
    tests_hint = "\n".join(test_list[:2])
    prompt = (
        f"Write a clean, bug-free Python solution for the following task.\n"
        f"Task: {prompt_text.strip()}\n"
        f"Example assertions:\n{tests_hint}\n"
        f"Output ONLY valid Python code:\n```python\n"
    )
    completion = code.strip() + "\n```\n"
    return prompt, completion


def verify_code(code: str, tests: list[str], setup_code: str = "") -> bool:
    script = f"{setup_code}\n{code}\n" + "\n".join(tests) + "\nprint('__OK__')\n"
    try:
        r = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=2.5)
        return r.returncode == 0 and "__OK__" in r.stdout
    except Exception:
        return False


def load_verified_mbpp(max_samples: int, verify_tests: bool = True) -> list[dict[str, Any]]:
    """Load MBPP train+validation+prompt splits (100% disjoint from HumanEval!)."""
    ds = load_dataset("google-research-datasets/mbpp", "full")
    rows = []
    for split in ["train", "validation", "prompt"]:
        if split in ds:
            rows.extend(list(ds[split]))
    samples: list[dict[str, Any]] = []
    for r in rows:
        code = (r.get("code") or "").strip()
        text = (r.get("text") or "").strip()
        tests = list(r.get("test_list") or [])
        setup = (r.get("test_setup_code") or "").strip()
        if not code or not text or len(code.splitlines()) < 3:
            continue
        if verify_tests and not verify_code(code, tests, setup):
            continue
        prompt, completion = format_coding_sample(text, tests, code)
        samples.append({
            "task_id": int(r.get("task_id", len(samples))),
            "prompt": prompt,
            "completion": completion,
            "full_text": prompt + completion,
            "code_char_start": len(prompt),
        })
        if len(samples) >= max_samples:
            break
    print(f"Loaded {len(samples)} verified MBPP coding samples (disjoint from HumanEval).")
    return samples


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description="Harvest Teacher PCA-256 line-boundary hidden states")
    ap.add_argument("--teacher", default="Qwen/Qwen2.5-Coder-32B-Instruct")
    ap.add_argument("--out-dir", default="runs/ablation_01")
    ap.add_argument("--max-samples", type=int, default=450)
    ap.add_argument("--max-seq-len", type=int, default=1024)
    ap.add_argument("--pca-dim", type=int, default=256)
    ap.add_argument("--load-in-4bit", action="store_true", help="Use NF4 if teacher exceeds single GPU BF16")
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = load_verified_mbpp(args.max_samples, verify_tests=not args.no_verify)

    print(f"Loading teacher tokenizer & model: {args.teacher}")
    tok = AutoTokenizer.from_pretrained(args.teacher, trust_remote_code=True, use_fast=True)
    if not tok.is_fast:
        raise RuntimeError("Fast tokenizer required for offset_mapping alignment.")

    load_kwargs: dict[str, Any] = {
        "device_map": "auto",
        "trust_remote_code": True,
        "torch_dtype": torch.bfloat16,
    }
    if args.load_in_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(args.teacher, **load_kwargs)
    model.eval()

    layers = get_transformer_layers(model)
    hook_layer_idxs = pick_5_layers(len(layers))
    print(f"Teacher has {len(layers)} layers; hooking 5 semantic layers: {hook_layer_idxs}")

    captured: dict[int, torch.Tensor] = {}
    handles = []
    for li in hook_layer_idxs:
        def make_hook(idx: int):
            def fn(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                captured[idx] = h.detach()
            return fn
        handles.append(layers[li].register_forward_hook(make_hook(li)))

    # Pass 1: Extract raw hidden states at code-line boundaries (collected on CPU FP32)
    raw_by_layer: dict[int, list[np.ndarray]] = {li: [] for li in hook_layer_idxs}
    sample_meta: list[dict[str, Any]] = []
    total_lines = 0

    for s in tqdm(samples, desc="Harvesting teacher line states"):
        full_text = s["full_text"]
        code_start = s["code_char_start"]
        all_line_chars = line_end_char_positions(full_text, min_line_chars=4)
        # Keep lines inside BOTH prompt end (anchor context) and code completion
        line_chars = [c for c in all_line_chars if c >= max(0, code_start - 120)]
        if len(line_chars) < 2:
            continue

        enc = tok(
            full_text,
            return_offsets_mapping=True,
            truncation=True,
            max_length=args.max_seq_len,
            add_special_tokens=True,
        )
        offsets = [tuple(x) for x in enc["offset_mapping"]]
        t_idxs = map_chars_to_token_indices(offsets, line_chars, len(offsets))

        valid_chars: list[int] = []
        valid_toks: list[int] = []
        seen: set[int] = set()
        for ch, ti in zip(line_chars, t_idxs):
            if ti >= 0 and ti not in seen:
                valid_chars.append(ch)
                valid_toks.append(ti)
                seen.add(ti)
        if len(valid_toks) < 2:
            continue

        input_ids = torch.tensor([enc["input_ids"]], dtype=torch.long, device=model.device)
        captured.clear()
        _ = model(input_ids=input_ids, use_cache=False)

        idx_t = torch.tensor(valid_toks, dtype=torch.long)
        for li in hook_layer_idxs:
            h_full = captured[li][0]  # [seq, d]
            h_sel = h_full.index_select(0, idx_t.to(h_full.device)).float().cpu().numpy()
            raw_by_layer[li].append(h_sel)

        sample_meta.append({
            "task_id": s["task_id"],
            "prompt": s["prompt"],
            "completion": s["completion"],
            "full_text": full_text,
            "code_char_start": code_start,
            "line_chars": valid_chars,
            "offset_start": total_lines,
            "offset_end": total_lines + len(valid_chars),
        })
        total_lines += len(valid_chars)

    for h in handles:
        h.remove()

    print(f"Collected {total_lines} aligned line-boundary states across {len(sample_meta)} samples.")

    # Fit PCA-256 per layer and compress into compact FP16 Z_teacher
    save_dict: dict[str, Any] = {
        "teacher_model": np.array(args.teacher),
        "hook_layers": np.array(hook_layer_idxs, dtype=np.int32),
        "total_lines": np.array(total_lines, dtype=np.int32),
    }
    for li in hook_layer_idxs:
        H_mat = np.concatenate(raw_by_layer[li], axis=0)  # [total_lines, d_t]
        # Fit PCA on a deterministic subsample of up to 2048 lines for speed
        sub_idx = np.linspace(0, H_mat.shape[0] - 1, min(2048, H_mat.shape[0])).astype(int)
        mu, P = fit_pca_basis(H_mat[sub_idx], k=args.pca_dim)
        Z = ((H_mat - mu) @ P).astype(np.float16)
        save_dict[f"Z_L{li}"] = Z
        save_dict[f"mu_L{li}"] = mu
        print(f"  Layer {li:>2d}: raw {H_mat.shape} -> compressed PCA {Z.shape} ({Z.nbytes/1e6:.1f} MB)")

    np.savez_compressed(out_dir / "harvest.npz", **save_dict)
    with (out_dir / "samples.jsonl").open("w", encoding="utf-8") as f:
        for m in sample_meta:
            f.write(json.dumps(m) + "\n")

    print(f"\nDONE! Saved compact teacher harvest -> {out_dir / 'harvest.npz'}")


if __name__ == "__main__":
    main()
