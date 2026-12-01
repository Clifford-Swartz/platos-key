"""
Coder v2 Stage 3-0: Pure PyTorch BF16 3-Depth Hidden State Extraction from
Qwen/Qwen2.5-Coder-32B-Instruct (64 layers, d=5120) at layers [19, 41, 55] (30%/64%/86% depth)
across ALL 443 hygiene-clean verified coding solves (423 Inkling-2-Small + 20 concise DeepSeek-V4.1).

Uses exact UTF-8 character-span semantic boundary alignment (code lines, sentence ends,
code-fence boundaries) proven in BFCL Stage 2B (CV cos = 0.54) and DeepSeek Stage 2 (CV cos = 0.60).
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

QWEN_ID = "Qwen/Qwen2.5-Coder-32B-Instruct"
INKLING_ID = "thinkingmachines/Inkling-2-Mini"
WORK_DIR = Path("/workspace/coder_v2_stage3")
TEACHER_LAYERS = [19, 41, 55]
PCA_DIM = 256
MAX_ANCHORS_PER_EX = 24
MAX_SEQ_LEN = 3584


def parse_inkling_prompt_messages(ink_prompt: str) -> list[dict]:
    msgs = []
    m_sys = re.search(r"<\|message_system\|><\|content_text\|>(.*?)<\|end_message\|>", ink_prompt, flags=re.DOTALL)
    if m_sys:
        msgs.append({"role": "system", "content": m_sys.group(1).strip()})
    m_usr = re.search(r"<\|message_user\|><\|content_text\|>(.*?)<\|end_message\|>", ink_prompt, flags=re.DOTALL)
    if m_usr:
        msgs.append({"role": "user", "content": m_usr.group(1).strip()})
    if not msgs:
        msgs.append({"role": "user", "content": ink_prompt})
    return msgs


def canonical_semantic_completion(ink_comp: str) -> str:
    s = ink_comp
    s = s.replace("<|message_model|><|content_thinking|>", "\n[THINK]\n")
    s = s.replace("<|message_model|><|content_text|>", "\n[ANSWER]\n")
    s = s.replace("<|message_model|>", "\n")
    s = s.replace("<|end_message|>", "\n")
    s = s.replace("<|content_model_end_sampling|>", "")
    return s.strip()


def map_char_to_token(offsets: list[tuple[int, int]], char_pos: int) -> int | None:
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
    examples = [
        json.loads(l)
        for l in (WORK_DIR / "v2_combined_verified_coding.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    print(f"=== [EXTRACT] Pure PyTorch {QWEN_ID} 3-Depth {TEACHER_LAYERS} ({len(examples)} verified coding solves) ===", flush=True)

    q_tok = AutoTokenizer.from_pretrained(QWEN_ID, use_fast=True)
    ink_tok = AutoTokenizer.from_pretrained(INKLING_ID, use_fast=True)

    model = AutoModelForCausalLM.from_pretrained(
        QWEN_ID,
        dtype=torch.bfloat16,
        device_map="cuda:0",
    )
    model.eval()
    print(f"Loaded {QWEN_ID} BF16! VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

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
    aligned_meta = []
    total_anchors = 0

    for ex_i, ex in enumerate(examples):
        ink_prompt = ex["prompt"]
        ink_comp = ex["completion"]
        if not ink_comp.endswith("<|content_model_end_sampling|>"):
            ink_comp += "<|content_model_end_sampling|>"
        sem_comp = canonical_semantic_completion(ink_comp)
        if len(sem_comp) < 12:
            continue

        msgs = parse_inkling_prompt_messages(ink_prompt)
        q_prompt = q_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        q_full = q_prompt + sem_comp
        q_enc = q_tok(q_full, return_offsets_mapping=True, add_special_tokens=False, truncation=True, max_length=4096)
        q_ids = q_enc["input_ids"]
        q_offs = q_enc["offset_mapping"]
        q_p_len = len(q_prompt)

        ink_p_ids = ink_tok(ink_prompt, add_special_tokens=False)["input_ids"]
        ink_c_enc = ink_tok(ink_comp, return_offsets_mapping=True, add_special_tokens=False)
        ink_c_offs = ink_c_enc["offset_mapping"]
        ink_p_ntok = len(ink_p_ids)
        if ink_p_ntok + len(ink_c_enc["input_ids"]) > MAX_SEQ_LEN:
            continue

        raw_spans = [(m.start(), m.end(), m.group(0)) for m in re.finditer(r"[^<>\n]{8,}?(?:\n|\.\s+|:\s*|$)", ink_comp)]
        search_cursor = 0
        used_q = set()
        used_ink = set()
        anchor_pairs = []
        for _sp_s, sp_e, sub in raw_spans:
            needle = sub.strip()
            if len(needle) < 6:
                continue
            key_str = needle[-22:] if len(needle) > 22 else needle
            pos = sem_comp.find(key_str, search_cursor)
            if pos < 0:
                pos = sem_comp.find(key_str)
            if pos < 0:
                continue
            q_char = q_p_len + pos + len(key_str) - 1
            ink_char = sp_e - 1
            qt = map_char_to_token(q_offs, q_char)
            itok_local = map_char_to_token(ink_c_offs, ink_char)
            if qt is None or itok_local is None or qt >= len(q_ids):
                continue
            ink_abs = ink_p_ntok + itok_local
            if qt in used_q or ink_abs in used_ink:
                continue
            used_q.add(qt)
            used_ink.add(ink_abs)
            anchor_pairs.append((qt, ink_abs))
            search_cursor = pos + len(key_str)

        if len(anchor_pairs) > MAX_ANCHORS_PER_EX:
            idxs = np.linspace(0, len(anchor_pairs) - 1, MAX_ANCHORS_PER_EX, dtype=int)
            anchor_pairs = [anchor_pairs[i] for i in idxs]
        if len(anchor_pairs) < 4:
            continue

        hook_out.clear()
        inp_t = torch.tensor([q_ids], dtype=torch.long, device="cuda:0")
        with torch.no_grad():
            _ = model(input_ids=inp_t, use_cache=False)

        q_idx_t = torch.tensor([p[0] for p in anchor_pairs], dtype=torch.long, device="cuda:0")
        ink_idxs = [p[1] for p in anchor_pairs]
        for l_idx in TEACHER_LAYERS:
            h = hook_out[l_idx][0, q_idx_t, :].to(torch.float16).cpu()
            raw_vecs[l_idx].append(h)

        start_off = total_anchors
        total_anchors += len(anchor_pairs)
        aligned_meta.append({
            "ex_idx": ex_i,
            "id": ex["id"],
            "category": ex["category"],
            "anchor_start": start_off,
            "anchor_end": total_anchors,
            "tok_idxs": ink_idxs,
        })

        if (ex_i + 1) % 100 == 0 or (ex_i + 1) == len(examples):
            print(f"  Extracted {ex_i+1}/{len(examples)} | aligned={len(aligned_meta)} | anchors={total_anchors} ({time.time()-t0:.1f}s)", flush=True)

    for hk in hooks:
        hk.remove()

    dev = torch.device("cuda:0")
    save_dict: dict[str, np.ndarray] = {"layers": np.array(TEACHER_LAYERS, dtype=np.int64)}
    pca_stats = {}
    for l_idx in TEACHER_LAYERS:
        H = torch.cat(raw_vecs[l_idx], dim=0).to(dev, dtype=torch.float32)
        N, D = H.shape
        mu = H.mean(dim=0, keepdim=True)
        Hc = H - mu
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

    np.savez_compressed(str(WORK_DIR / "v2_qwen_coder_3depth_anchors.npz"), **save_dict)
    (WORK_DIR / "v2_qwen_coder_aligned_meta.json").write_text(json.dumps(aligned_meta, indent=2), encoding="utf-8")
    (WORK_DIR / "v2_qwen_coder_extract_summary.json").write_text(
        json.dumps({"teacher": QWEN_ID, "elapsed_s": round(time.time() - t0, 1), "aligned_examples": len(aligned_meta), "total_anchors": total_anchors, "pca": pca_stats}, indent=2),
        encoding="utf-8",
    )
    print(f"EXTRACT DONE in {time.time()-t0:.1f}s -> {total_anchors} anchors across {len(aligned_meta)} examples!", flush=True)


if __name__ == "__main__":
    main()
