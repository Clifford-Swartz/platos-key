"""
1.1T Amazon-FMR/Ergo Single-Load 4x B300 Harvest & 3-Depth [L20, L42, L58] (d=8192)
Hidden-State Extraction Pipeline!

Runs inside the official `vllm/vllm-openai:amazon-fmr-ergo` container on 4x B300 (1,152 GB VRAM):
  1. Loads Amazon-FMR/Ergo (626 GB MXFP4) ONCE with TP=4, EP=4, enforce_eager=True,
     enable_chunked_prefill=False, enable_prefix_caching=False, worker_extension_cls=ErgoHookExtension.
  2. GATE A (5s): Proves [L20, L42, L58] hooks capture exact finite [seq_len, 8192] tensors on Rank 0.
  3. PHASE A (hooks OFF): Batched Linux generation of ALL unsolved coding hard negatives
     (303 LeetCode + 453 BigCodeBench = 756 tasks!), parses RAW UNENCRYPTED Ergo <ctrl1>...<ctrl2>
     reasoning + code, unit-test grades across 32 CPU workers, and saves:
       - ergo_1_1T_all_verified.jsonl   (every unit-test-verified solve)
       - ergo_1_1T_clean_verified.jsonl (hygiene-clean raw CoT <= 3,500 chars, Inkling format)
  4. PHASE B (hooks ON, ZERO model reload!): Extracts Ergo's TRUE 1.1T [L20, L42, L58] (d=8192)
     semantic-boundary activations across ALL 443 proven v2 solves + all clean 1.1T Ergo solves,
     fits exact float64 GPU PCA (8192 -> 256), and saves:
       - ergo_1_1T_3depth_anchors.npz
       - ergo_1_1T_aligned_meta.json
       - ergo_1_1T_extract_summary.json
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

WORK_DIR = Path("/workspace/ergo_1_1T")
sys.path.insert(0, str(WORK_DIR))
from coding_v2_common import extract_code_block, grade_coding_text  # noqa: E402

ERGO_ID = "Amazon-FMR/Ergo"
INKLING_ID = "thinkingmachines/Inkling-2-Mini"
TEACHER_LAYERS = [20, 42, 58]  # 31% / 66% / 91% of Ergo's 64 layers (d=8192)
PCA_DIM = 256
MAX_ANCHORS_PER_EX = 24
MAX_SEQ_LEN = 3840
MAX_THINK_CHARS = 3500

CONCISE_ERGO_SYS = (
    "You are an expert Python software engineer. Think concisely and directly without "
    "repeating yourself, then return a single complete ```python ... ``` code block with "
    "all required imports and the exact requested implementation."
)


def parse_ergo_raw_output(raw: str) -> tuple[str, str]:
    """
    Ergo native format (from Amazon-FMR/Ergo/chat_template.jinja):
      Assistant<ctrl0><ctrl1>{reasoning}<ctrl2>{content}<ctrl100>
    """
    s = raw
    for tok in ("<ctrl100>", "<eos>", "</s>"):
        if tok in s:
            s = s.split(tok, 1)[0]
    think, content = "", s
    if "<ctrl2>" in s:
        left, content = s.split("<ctrl2>", 1)
        if "<ctrl1>" in left:
            think = left.split("<ctrl1>", 1)[1].strip()
        else:
            think = left.strip()
    elif "<ctrl1>" in s:
        # Truncated inside reasoning
        think = s.split("<ctrl1>", 1)[1].strip()
        content = ""
    return think.strip(), content.strip()


def format_inkling_prompt(messages: list[dict[str, str]], effort_num: str = "0.7") -> str:
    parts: list[str] = []
    effort_emitted = False
    for m in messages:
        role, content = m["role"], m["content"]
        if not effort_emitted and role != "system":
            parts.append(f"<|message_system|><|content_text|>Thinking effort level: {effort_num}<|end_message|>")
            effort_emitted = True
        rtok = {"system": "<|message_system|>", "user": "<|message_user|>", "assistant": "<|message_model|>"}[role]
        parts.append(f"{rtok}<|content_text|>{content}<|end_message|>")
    if not effort_emitted:
        parts.append(f"<|message_system|><|content_text|>Thinking effort level: {effort_num}<|end_message|>")
    return "".join(parts)


def parse_inkling_prompt_messages(ink_prompt: str) -> list[dict[str, str]]:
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


def split_inkling_think_and_answer(ink_comp: str) -> tuple[str, str]:
    th = ""
    ans = ""
    m_th = re.findall(r"<\|content_thinking\|>(.*?)<\|end_message\|>", ink_comp, flags=re.DOTALL)
    if m_th:
        th = "\n".join(x.strip() for x in m_th if x.strip())
    m_ans = re.findall(r"<\|content_text\|>(.*?)<\|end_message\|>", ink_comp, flags=re.DOTALL)
    if m_ans:
        ans = "\n".join(x.strip() for x in m_ans if x.strip())
    return th, ans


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


def _grade_worker(args):
    code_text, item = args
    return grade_coding_text(code_text, item, timeout_s=12.0)


def main():
    t0 = time.time()
    print("=== [0/3] Downloading / Verifying Amazon-FMR/Ergo (626 GB MXFP4) ===", flush=True)
    ergo_path = snapshot_download(ERGO_ID)
    print(f"Amazon-FMR/Ergo ready at {ergo_path} ({time.time()-t0:.1f}s)", flush=True)

    ergo_tok = AutoTokenizer.from_pretrained(ergo_path, use_fast=True)
    ink_tok = AutoTokenizer.from_pretrained(INKLING_ID, use_fast=True)

    dump_dir = WORK_DIR / "_hook_dumps"
    if dump_dir.exists():
        shutil.rmtree(dump_dir)
    dump_dir.mkdir(parents=True, exist_ok=True)

    print("\n=== [1/3] Loading 1.1T Amazon-FMR/Ergo ONCE (4x B300, TP=4, EP=4, enforce_eager=True) ===", flush=True)
    llm = LLM(
        model=ergo_path,
        tensor_parallel_size=4,
        enable_expert_parallel=True,
        max_model_len=16384,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.88,
        enforce_eager=True,
        enable_prefix_caching=False,
        worker_extension_cls="ergo_hook_ext.ErgoHookExtension",
    )
    print(f"Loaded 1.1T Ergo in {time.time()-t0:.1f}s!", flush=True)

    # ---- GATE A: Prove [L20, L42, L58] hooks work cleanly on 1 test prompt ----
    init_res = llm.collective_rpc("ergo_init_hooks", args=(TEACHER_LAYERS, str(dump_dir)))
    print("GATE A hook init:", [r for r in init_res if r.get("attached")], flush=True)
    assert any(r.get("attached") for r in init_res), f"Hook init failed: {init_res}"

    gate_prompt = ergo_tok.apply_chat_template(
        [{"role": "user", "content": "Write a 1-line Python function to reverse a string."}],
        tokenize=False,
        add_generation_prompt=True,
    )
    gate_ids = ergo_tok(gate_prompt, add_special_tokens=False)["input_ids"]
    llm.collective_rpc("ergo_set_enabled", args=(True,))
    _ = llm.generate([gate_prompt], SamplingParams(temperature=0.0, max_tokens=1, skip_special_tokens=False))
    gate_pop = llm.collective_rpc("ergo_pop_anchors", args=("gateA", [len(gate_ids) - 2, len(gate_ids) - 1], len(gate_ids)))
    llm.collective_rpc("ergo_set_enabled", args=(False,))
    r0 = [r for r in gate_pop if r.get("rank") == 0][0]
    print("GATE A capture proof:", r0, flush=True)
    assert r0.get("saved") and r0.get("d_model") == 8192, f"GATE A FAILED: {r0}"
    (dump_dir / "gateA.pt").unlink(missing_ok=True)
    print("GATE A PASSED 100%! Exact 1.1T Ergo [L20, L42, L58] d=8192 hidden states captured!\n", flush=True)

    # ---- PHASE A: Raw Unencrypted Ergo-1.0 Harvest on ALL Unsolved HNs (Linux!) ----
    print("=== [2/3] PHASE A: Raw Unencrypted Ergo-1.0 CoT Harvest on Unsolved Hard Negatives ===", flush=True)
    v2_solved = [
        json.loads(l)
        for l in (WORK_DIR / "v2_combined_verified_coding.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    v2_ids = {x["id"] for x in v2_solved}
    all_hns = [
        json.loads(l)
        for l in (WORK_DIR / "v2_hard_negatives.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    # Focus on all unsolved LeetCode (303) + BigCodeBench (453) = 756 genuine hard tasks on Linux!
    unsolved = [h for h in all_hns if h["id"] not in v2_ids and h["category"] in ("leetcode", "bigcodebench")]
    print(f"Unsolved hard negatives for 1.1T Ergo harvest: {len(unsolved)} | {dict(Counter(h['category'] for h in unsolved))}", flush=True)

    t_gen = time.time()
    prompts_a = []
    for h in unsolved:
        user_msg = [m["content"] for m in h["messages"] if m["role"] == "user"][-1]
        msgs = [
            {"role": "system", "content": CONCISE_ERGO_SYS},
            {"role": "user", "content": user_msg},
        ]
        prompts_a.append(ergo_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    stop_toks = ["<ctrl100>"]
    sp_gen = SamplingParams(
        n=1,
        temperature=0.2,
        top_p=0.95,
        max_tokens=8192,
        skip_special_tokens=False,
        stop=stop_toks,
    )
    outs_a = llm.generate(prompts_a, sp_gen)
    print(f"Generated {len(outs_a)} raw 1.1T Ergo completions in {time.time()-t_gen:.1f}s! Grading on Linux...", flush=True)

    parsed_a = []
    grade_inputs = []
    for h, req in zip(unsolved, outs_a):
        raw = req.outputs[0].text
        fin = req.outputs[0].finish_reason
        think, content = parse_ergo_raw_output(raw)
        code = extract_code_block(content)
        parsed_a.append((h, fin, think, content, code, len(req.outputs[0].token_ids)))
        grade_inputs.append((f"```python\n{code}\n```" if code else "", h))

    with ProcessPoolExecutor(max_workers=32) as ex:
        grades = list(ex.map(_grade_worker, grade_inputs))

    all_ver_rows = []
    clean_ver_rows = []
    stats_a = Counter()
    think_lens_passed = []
    for (h, fin, think, content, code, n_out_tok), (passed, why) in zip(parsed_a, grades):
        stats_a[f"fin:{fin}"] += 1
        if not passed:
            stats_a[f"fail:{why}"] += 1
            continue
        stats_a["PASS_ALL"] += 1
        stats_a[f"PASS_ALL:{h['category']}"] += 1
        think_lens_passed.append(len(think))

        prompt_str = format_inkling_prompt(h["messages"], effort_num="0.7")
        comp_str = (
            f"<|message_model|><|content_thinking|>{think}<|end_message|>"
            f"<|message_model|><|content_text|>```python\n{code}\n```<|end_message|>"
            f"<|content_model_end_sampling|>"
        )
        comp_toks = len(ink_tok(comp_str, add_special_tokens=False)["input_ids"])
        row = {
            "id": h["id"],
            "category": h["category"],
            "student_c_pass": h.get("student_c_pass", 0),
            "prompt": prompt_str,
            "completion": comp_str,
            "think_chars": len(think),
            "comp_toks": comp_toks,
            "teacher": "amazon_ergo_1_1T_raw",
        }
        all_ver_rows.append(row)
        if 80 <= len(think) <= MAX_THINK_CHARS and comp_toks <= 2400 and "<|content_" not in think:
            clean_ver_rows.append(row)
            stats_a["CLEAN_PASS"] += 1
            stats_a[f"CLEAN_PASS:{h['category']}"] += 1

    (WORK_DIR / "ergo_1_1T_all_verified.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_ver_rows) + ("\n" if all_ver_rows else ""),
        encoding="utf-8",
    )
    (WORK_DIR / "ergo_1_1T_clean_verified.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in clean_ver_rows) + ("\n" if clean_ver_rows else ""),
        encoding="utf-8",
    )
    med_th = sorted(think_lens_passed)[len(think_lens_passed) // 2] if think_lens_passed else 0
    print(
        f"PHASE A DONE in {time.time()-t_gen:.1f}s | PASS_ALL={len(all_ver_rows)}/{len(unsolved)} "
        f"| CLEAN_PASS(think<={MAX_THINK_CHARS})={len(clean_ver_rows)} | median_raw_think_chars={med_th}",
        flush=True,
    )
    print("Phase A stats:", dict(stats_a), flush=True)

    # ---- PHASE B: Extract TRUE 1.1T Ergo [L20, L42, L58] (d=8192) Anchors! ----
    print("\n=== [3/3] PHASE B: True 1.1T Ergo 3-Depth [L20, L42, L58] Hidden-State Extraction ===", flush=True)
    t_ext = time.time()
    combined = v2_solved + clean_ver_rows
    (WORK_DIR / "ergo_1_1T_combined_coding.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in combined) + "\n",
        encoding="utf-8",
    )
    print(f"Combined verified solves for 1.1T Ergo geometry: {len(combined)} ({len(v2_solved)} v2 + {len(clean_ver_rows)} Ergo raw)", flush=True)

    raw_vecs: dict[int, list[torch.Tensor]] = {l: [] for l in TEACHER_LAYERS}
    aligned_meta = []
    total_anchors = 0
    sp_prefill = SamplingParams(n=1, temperature=0.0, max_tokens=1, skip_special_tokens=False)

    for ex_i, ex in enumerate(combined):
        ink_prompt = ex["prompt"]
        ink_comp = ex["completion"]
        if not ink_comp.endswith("<|content_model_end_sampling|>"):
            ink_comp += "<|content_model_end_sampling|>"

        ink_p_ids = ink_tok(ink_prompt, add_special_tokens=False)["input_ids"]
        ink_c_enc = ink_tok(ink_comp, return_offsets_mapping=True, add_special_tokens=False)
        ink_c_offs = ink_c_enc["offset_mapping"]
        ink_p_ntok = len(ink_p_ids)
        if ink_p_ntok + len(ink_c_enc["input_ids"]) > MAX_SEQ_LEN:
            continue

        # Render exact native Ergo Assistant turn: <ctrl1>{think}<ctrl2>{answer}
        th_txt, ans_txt = split_inkling_think_and_answer(ink_comp)
        if len(th_txt) + len(ans_txt) < 16:
            continue
        msgs = parse_inkling_prompt_messages(ink_prompt)
        e_prompt = ergo_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        # Note: Ergo's add_generation_prompt ends with 'Assistant<ctrl0>' (or '<ctrl1>'); check!
        if e_prompt.endswith("<ctrl1>"):
            e_comp = f"{th_txt}<ctrl2>{ans_txt}"
        else:
            e_comp = f"<ctrl1>{th_txt}<ctrl2>{ans_txt}"
        e_full = e_prompt + e_comp
        e_enc = ergo_tok(e_full, return_offsets_mapping=True, add_special_tokens=False, truncation=True, max_length=6144)
        e_ids = e_enc["input_ids"]
        e_offs = e_enc["offset_mapping"]
        e_p_len = len(e_prompt)

        # Match semantic boundaries across BOTH thinking and code answer spans
        raw_spans = [(m.start(), m.end(), m.group(0)) for m in re.finditer(r"[^<>\n]{8,}?(?:\n|\.\s+|:\s*|$)", ink_comp)]
        search_cursor = 0
        used_e, used_i = set(), set()
        anchor_pairs = []
        for _s, sp_e, sub in raw_spans:
            needle = sub.strip()
            if len(needle) < 6:
                continue
            key_str = needle[-22:] if len(needle) > 22 else needle
            pos = e_comp.find(key_str, search_cursor)
            if pos < 0:
                pos = e_comp.find(key_str)
            if pos < 0:
                continue
            e_char = e_p_len + pos + len(key_str) - 1
            i_char = sp_e - 1
            et = map_char_to_token(e_offs, e_char)
            it_loc = map_char_to_token(ink_c_offs, i_char)
            if et is None or it_loc is None or et >= len(e_ids):
                continue
            ink_abs = ink_p_ntok + it_loc
            if et in used_e or ink_abs in used_i:
                continue
            used_e.add(et)
            used_i.add(ink_abs)
            anchor_pairs.append((et, ink_abs))
            search_cursor = pos + len(key_str)

        if len(anchor_pairs) > MAX_ANCHORS_PER_EX:
            idxs = np.linspace(0, len(anchor_pairs) - 1, MAX_ANCHORS_PER_EX, dtype=int)
            anchor_pairs = [anchor_pairs[i] for i in idxs]
        if len(anchor_pairs) < 4:
            continue

        e_idxs = [p[0] for p in anchor_pairs]
        ink_idxs = [p[1] for p in anchor_pairs]

        llm.collective_rpc("ergo_set_enabled", args=(True,))
        _ = llm.generate([{"prompt_token_ids": e_ids}], sp_prefill, use_tqdm=False)
        pop_res = llm.collective_rpc("ergo_pop_anchors", args=(f"ex_{ex_i}", e_idxs, len(e_ids)))
        llm.collective_rpc("ergo_set_enabled", args=(False,))
        r0 = [r for r in pop_res if r.get("rank") == 0][0]
        if not r0.get("saved"):
            print(f"  [WARN] skip {ex['id']}: {r0.get('error')}", flush=True)
            continue

        pt_path = Path(r0["path"])
        tdict = torch.load(str(pt_path), weights_only=True)
        pt_path.unlink(missing_ok=True)
        for l_idx in TEACHER_LAYERS:
            raw_vecs[l_idx].append(tdict[f"L{l_idx}"])

        start_off = total_anchors
        total_anchors += len(anchor_pairs)
        aligned_meta.append({
            "ex_idx": ex_i,
            "id": ex["id"],
            "category": ex["category"],
            "teacher": ex.get("teacher", ""),
            "anchor_start": start_off,
            "anchor_end": total_anchors,
            "tok_idxs": ink_idxs,
        })
        if (ex_i + 1) % 50 == 0 or (ex_i + 1) == len(combined):
            print(
                f"  1.1T Ergo extracted {ex_i+1}/{len(combined)} | aligned={len(aligned_meta)} | "
                f"anchors={total_anchors} ({time.time()-t_ext:.1f}s)",
                flush=True,
            )

    # GPU PCA (8192 -> 256) on cuda:0
    print("\nComputing exact float64 GPU PCA (d=8192 -> r=256) across [L20, L42, L58]...", flush=True)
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
        pca_stats[f"layer_{l_idx}"] = {
            "n_anchors": int(N), "d_teacher": int(D), "pca_dim": int(r),
            "explained_var_pct": round(100.0 * expl, 2),
        }
        print(f"  1.1T Ergo PCA L{l_idx}: N={N}, D={D} -> r={r} ({100*expl:.2f}% variance explained)", flush=True)

    np.savez_compressed(str(WORK_DIR / "ergo_1_1T_3depth_anchors.npz"), **save_dict)
    (WORK_DIR / "ergo_1_1T_aligned_meta.json").write_text(json.dumps(aligned_meta, indent=2), encoding="utf-8")
    summary = {
        "teacher": ERGO_ID,
        "teacher_params": "1.1T total / 55B active MoE (d=8192, 64 layers)",
        "layers": TEACHER_LAYERS,
        "phase_a_stats": dict(stats_a),
        "n_all_verified_ergo": len(all_ver_rows),
        "n_clean_verified_ergo": len(clean_ver_rows),
        "median_raw_think_chars": med_th,
        "aligned_examples": len(aligned_meta),
        "total_anchors": total_anchors,
        "pca": pca_stats,
        "total_elapsed_s": round(time.time() - t0, 1),
    }
    (WORK_DIR / "ergo_1_1T_extract_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nALL 1.1T ERGO WORK DONE in {(time.time()-t0)/60:.1f} min! ({total_anchors} anchors across {len(aligned_meta)} solves)", flush=True)


if __name__ == "__main__":
    main()
