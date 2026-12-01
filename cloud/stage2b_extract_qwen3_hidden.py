"""
Stage 2B-2: Pure PyTorch BF16 3-Depth Hidden State Extraction from Qwen/Qwen3-32B
at layers [19, 41, 55] of 64 (~30% / 64% / 86% depth) across ALL combined verified
teacher completions (both Inkling-2-Small's 213 + Qwen3-32B's new passes).

Uses UTF-8 character-span semantic boundary alignment (newlines, sentence ends, JSON
brace/tool boundaries) so Qwen3-32B and Inkling-2-Mini share exact matched anchor
positions across tokenizers (same proven mechanism as our +11.6% p=0.0019 H100 run!).
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

QWEN_ID = "Qwen/Qwen3-32B"
INKLING_ID = "thinkingmachines/Inkling-2-Mini"
WORK_DIR = Path("/workspace/stage3_run")
TEACHER_LAYERS = [19, 41, 55]  # 30% / 64% / 86% of 64 layers -> Pass 1 / Pass 2 / Pass 3
PCA_DIM = 256
MAX_ANCHORS_PER_EX = 28


def canonical_semantic_completion(ink_comp: str) -> str:
    """
    Strip Inkling-only special delimiter tokens into clean readable text that preserves
    all reasoning, tool names, and JSON arguments identically for cross-tokenizer alignment.
    """
    s = ink_comp
    s = s.replace("<|message_model|><|content_thinking|>", "\n[THINK]\n")
    s = s.replace("<|content_invoke_tool_json|>", "\n[TOOL_CALL]\n")
    s = s.replace("<|message_model|><|content_text|>", "\n[ANSWER]\n")
    s = s.replace("<|message_model|>", "\n")
    s = s.replace("<|end_message|>", "\n")
    s = s.replace("<|content_model_end_sampling|>", "")
    return s.strip()


def find_anchor_char_positions(text: str, max_anchors: int = MAX_ANCHORS_PER_EX) -> list[int]:
    """
    Find crisp semantic boundary character positions inside completion text:
    newlines, JSON object/brace endings, tool-call boundaries, and sentence boundaries.
    """
    cands = set()
    for m in re.finditer(r"\n|\.\s+|\}\s*|\,\"|\]", text):
        pos = m.end() - 1
        if 4 <= pos < len(text):
            cands.add(pos)
    cands.add(len(text) - 1)
    pts = sorted(cands)
    if len(pts) <= max_anchors:
        return pts
    # Uniformly subsample preserving start & end
    idxs = np.linspace(0, len(pts) - 1, max_anchors, dtype=int)
    return sorted(set(pts[i] for i in idxs))


def map_char_to_token(offsets: list[tuple[int, int]], char_pos: int) -> int | None:
    """Return last token index whose character span covers or precedes char_pos."""
    best = None
    for tidx, (s, e) in enumerate(offsets):
        if s == 0 and e == 0:
            continue
        if s <= char_pos < e:
            return tidx
        if e <= char_pos:
            best = tidx
    return best


def main():
    t0 = time.time()
    examples = [json.loads(l) for l in (WORK_DIR / "combined_verified_teacher.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"=== Stage 2B-2: Pure PyTorch Qwen3-32B 3-Depth Extraction ({len(examples)} examples, layers={TEACHER_LAYERS}) ===", flush=True)

    q_tok = AutoTokenizer.from_pretrained(QWEN_ID, use_fast=True)
    ink_tok = AutoTokenizer.from_pretrained(INKLING_ID, use_fast=True)

    model = AutoModelForCausalLM.from_pretrained(
        QWEN_ID,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
    )
    model.eval()
    print(f"Loaded Qwen3-32B BF16! VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    # Register standard PyTorch forward hooks on layers [19, 41, 55]
    hook_out: dict[int, torch.Tensor] = {}
    hooks = []
    for l_idx in TEACHER_LAYERS:
        def _make(li: int):
            def _fn(_m, _i, out):
                h = out[0] if isinstance(out, tuple) else out
                hook_out[li] = h.detach()
            return _fn
        hooks.append(model.model.layers[l_idx].register_forward_hook(_make(l_idx)))

    raw_vecs: dict[int, list[torch.Tensor]] = {l: [] for l in TEACHER_LAYERS}
    # Store aligned student token indices for each example so Stage 3 uses EXACT same anchors!
    aligned_meta = []
    total_anchors = 0

    for ex_i, ex in enumerate(examples):
        sem_comp = canonical_semantic_completion(ex["completion"])
        if len(sem_comp) < 8:
            continue

        # Build Qwen3 prompt text + semantic completion
        try:
            q_prompt = q_tok.apply_chat_template(
                ex["messages"],
                tools=ex["tools"] if ex.get("tools") else None,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except Exception:
            q_prompt = "\n".join(m.get("content", "") for m in ex.get("messages", [])) + "\n"

        # Tokenize Qwen3 full text with exact char offsets
        q_full = q_prompt + sem_comp
        q_enc = q_tok(q_full, return_offsets_mapping=True, add_special_tokens=False, truncation=True, max_length=4096)
        q_ids = q_enc["input_ids"]
        q_offs = q_enc["offset_mapping"]
        q_p_len = len(q_prompt)

        # Also map the EXACT same anchor character strings onto Inkling's native completion!
        ink_prompt = ex["prompt"]
        ink_comp = ex["completion"]
        ink_full = ink_prompt + ink_comp
        ink_p_ids = ink_tok(ink_prompt, add_special_tokens=False)["input_ids"]
        ink_c_enc = ink_tok(ink_comp, return_offsets_mapping=True, add_special_tokens=False)
        ink_c_offs = ink_c_enc["offset_mapping"]
        ink_p_ntok = len(ink_p_ids)
        if ink_p_ntok + len(ink_c_enc["input_ids"]) > 3072:
            continue

        # Find semantic anchor substrings inside ink_comp and locate matching char offsets in sem_comp
        # Anchor directly on lines / tool JSON boundaries that appear verbatim in BOTH ink_comp and sem_comp!
        anchor_pairs = []  # list of (q_tok_idx, ink_full_tok_idx)
        # Split ink_comp by special delimiters to find clean text spans present in both!
        raw_spans = [(m.start(), m.end(), m.group(0)) for m in re.finditer(r"[^<>\n]{8,}?(?:\n|\.\s+|\}\s*|$)", ink_comp)]
        # Also include every tool-call JSON block end!
        for m in re.finditer(r"\}\}<\|end_message\|>", ink_comp):
            raw_spans.append((max(0, m.start() - 24), m.start() + 2, ink_comp[max(0, m.start() - 24):m.start() + 2]))

        search_cursor = 0
        used_q = set()
        used_ink = set()
        for sp_s, sp_e, sub in raw_spans:
            needle = sub.strip()
            if len(needle) < 6:
                continue
            # Match last 16 chars (or full needle if shorter) inside sem_comp
            key_str = needle[-20:] if len(needle) > 20 else needle
            pos = sem_comp.find(key_str, search_cursor)
            if pos < 0:
                pos = sem_comp.find(key_str)
            if pos < 0:
                continue
            q_char = q_p_len + pos + len(key_str) - 1
            ink_char = sp_e - 1
            qt = map_char_to_token(q_offs, q_char)
            itok_local = map_char_to_token(ink_c_offs, ink_char)
            if qt is None or itok_local is None:
                continue
            if qt >= len(q_ids):
                continue
            ink_abs = ink_p_ntok + itok_local
            if qt in used_q or ink_abs in used_ink:
                continue
            used_q.add(qt)
            used_ink.add(ink_abs)
            anchor_pairs.append((qt, ink_abs))
            search_cursor = pos + len(key_str)

        # Subsample evenly to MAX_ANCHORS_PER_EX
        if len(anchor_pairs) > MAX_ANCHORS_PER_EX:
            idxs = np.linspace(0, len(anchor_pairs) - 1, MAX_ANCHORS_PER_EX, dtype=int)
            anchor_pairs = [anchor_pairs[i] for i in idxs]
        if len(anchor_pairs) < 2:
            continue

        # Single PyTorch forward pass on Qwen3-32B!
        hook_out.clear()
        inp_t = torch.tensor([q_ids], dtype=torch.long, device="cuda:0")
        with torch.no_grad():
            _ = model(input_ids=inp_t, use_cache=False)

        q_idxs = [p[0] for p in anchor_pairs]
        ink_idxs = [p[1] for p in anchor_pairs]
        q_idx_t = torch.tensor(q_idxs, dtype=torch.long, device="cuda:0")
        for l_idx in TEACHER_LAYERS:
            h = hook_out[l_idx][0, q_idx_t, :].to(torch.float16).cpu()
            raw_vecs[l_idx].append(h)

        start_off = total_anchors
        total_anchors += len(anchor_pairs)
        aligned_meta.append({
            "ex_idx": ex_i,
            "id": ex["id"],
            "source": ex["source"],
            "category": ex["category"],
            "anchor_start": start_off,
            "anchor_end": total_anchors,
            "ink_anchor_tok_idxs": ink_idxs,
        })

        if (ex_i + 1) % 100 == 0 or (ex_i + 1) == len(examples):
            print(f"  Extracted {ex_i+1}/{len(examples)} | aligned_ex={len(aligned_meta)} | total_anchors={total_anchors} ({time.time()-t0:.1f}s)", flush=True)

    for hk in hooks:
        hk.remove()

    # Fit GPU PCA-256 for each of the 3 depths!
    dev = torch.device("cuda:0")
    save_dict: dict[str, np.ndarray] = {"layers": np.array(TEACHER_LAYERS, dtype=np.int64)}
    pca_stats = {}
    for l_idx in TEACHER_LAYERS:
        H = torch.cat(raw_vecs[l_idx], dim=0).to(dev, dtype=torch.float32)  # [N_anc, 5120]
        N, D = H.shape
        mu = H.mean(dim=0, keepdim=True)
        Hc = H - mu
        # Thin SVD / eigendecomposition via covariance
        cov = (Hc.T @ Hc) / max(N - 1, 1)
        evals, evecs = torch.linalg.eigh(cov.double())
        evals = torch.flip(evals, dims=[0]).clamp(min=0.0)
        evecs = torch.flip(evecs, dims=[1])
        r = min(PCA_DIM, D, N - 1)
        U = evecs[:, :r].float()
        Z = (Hc @ U).to(torch.float16).cpu().numpy()
        expl = float((evals[:r].sum() / evals.sum().clamp(min=1e-12)).item())
        save_dict[f"Z_l{l_idx}"] = Z
        save_dict[f"U_l{l_idx}"] = U.cpu().numpy().astype(np.float32)
        save_dict[f"mu_l{l_idx}"] = mu.squeeze(0).cpu().numpy().astype(np.float32)
        save_dict[f"evals_l{l_idx}"] = evals[:512].cpu().numpy().astype(np.float32)
        pca_stats[f"layer_{l_idx}"] = {
            "n_anchors": int(N), "d_teacher": int(D), "pca_dim": int(r),
            "explained_var_pct": round(100.0 * expl, 2),
        }
        print(f"  PCA Layer {l_idx}: N={N}, D={D} -> r={r} ({100*expl:.2f}% variance explained)", flush=True)

    np.savez_compressed(str(WORK_DIR / "teacher_3depth_anchors.npz"), **save_dict)
    (WORK_DIR / "aligned_meta.json").write_text(json.dumps(aligned_meta, indent=2), encoding="utf-8")
    (WORK_DIR / "stage2b_extract_summary.json").write_text(
        json.dumps({"elapsed_s": round(time.time() - t0, 1), "aligned_examples": len(aligned_meta), "total_anchors": total_anchors, "pca": pca_stats}, indent=2),
        encoding="utf-8",
    )
    print(f"STAGE 2B-2 DONE in {time.time()-t0:.1f}s -> teacher_3depth_anchors.npz", flush=True)


if __name__ == "__main__":
    main()
