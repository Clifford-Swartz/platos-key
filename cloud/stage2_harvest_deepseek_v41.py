"""
Stage 2: Harvest unittest-verified BigCodeBench coding solutions + 3-depth [L12, L26, L34]
hidden states from deepseek-ai/DeepSeek-V4.1-Flash-1017 (510.3 GB FP8, 77.0% DeepSWE v1.1!)
in ONE vLLM engine via our Gate-A-verified UniversalPlatoHookExt (cos=0.99994 vs PyTorch!).
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from bfcl_common import render_inkling_prompt
from coding_common import grade_coding_text

TEACHER_ID = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
STUDENT_ID = "thinkingmachines/Inkling-2-Mini"
WORK_DIR = Path("/workspace/coder_stage2")
# DeepSeek-V4.1 runs full-sequence prefill on layers 0..19 (layers 20..39 use 128-token SWA replay!)
HOOK_LAYERS = [6, 13, 19]
PCA_DIM = 256
MAX_ANCHORS_PER_EX = 28


def parse_deepseek_v41_output(raw: str) -> tuple[str, str]:
    """
    DeepSeek-V4.1 prompt ends with '<｜Assistant｜><think>'.
    So raw output is '{reasoning}</think>{final_answer}<｜end▁of▁sentence｜>'.
    """
    cleaned = raw.replace("<｜end▁of▁sentence｜>", "").strip()
    if "</think>" in cleaned:
        think, ans = cleaned.split("</think>", 1)
        think = think.replace("<think>", "").strip()
        return think, ans.strip()
    # If model somehow didn't emit </think>, treat code block if present as answer
    return "", cleaned


def format_inkling_coding_completion(think: str, ans: str) -> str:
    parts = []
    if think:
        parts.append(f"<|message_model|><|content_thinking|>{think}<|end_message|>")
    parts.append(f"<|message_model|><|content_text|>{ans}<|end_message|>")
    parts.append("<|content_model_end_sampling|>")
    return "".join(parts)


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


def _grade_pair(args):
    ans, item = args
    return grade_coding_text(ans, item)


def main():
    t0 = time.time()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "0"
    os.environ["PYTHONPATH"] = f"{WORK_DIR}:{os.environ.get('PYTHONPATH', '')}"
    if str(WORK_DIR) not in sys.path:
        sys.path.insert(0, str(WORK_DIR))

    n_gpus = torch.cuda.device_count()
    print(f"=== [1/4] Stage 2 Harvest: {TEACHER_ID} on {n_gpus}x {torch.cuda.get_device_name(0)} ===", flush=True)

    # Filter strictly to clean BigCodeBench hard negatives (529 real-library Python tasks)
    all_hn = [json.loads(l) for l in (WORK_DIR / "coding_hard_negatives.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    hard_negs = [x for x in all_hn if x.get("category") == "bigcodebench"]
    print(f"Loaded {len(hard_negs)} clean BigCodeBench hard negatives (filtered from {len(all_hn)})", flush=True)

    ds_tok = AutoTokenizer.from_pretrained(TEACHER_ID, use_fast=True)
    ink_tok = AutoTokenizer.from_pretrained(STUDENT_ID, use_fast=True)

    ds_prompts = []
    for it in hard_negs:
        p = ds_tok.apply_chat_template(
            it["messages"],
            tokenize=False,
            add_generation_prompt=True,
            thinking_mode="thinking",
            reasoning_effort="medium",
        )
        ds_prompts.append(p)

    import psutil
    avail_ram_gb = psutil.virtual_memory().available / (1024 ** 3)
    # Each TP rank allocates ~94.4 GiB of Engram tables unless disk_offload=True!
    need_ram_gb = 98.0 * n_gpus + 80.0
    if avail_ram_gb >= need_ram_gb:
        engram_cfg = {"cpu_offload": True, "disk_offload": False}
    else:
        engram_cfg = {"cpu_offload": True, "disk_offload": True}
    print(f"\n=== [2/4] Launching vLLM (TP={n_gpus}, avail_ram={avail_ram_gb:.1f} GiB, need={need_ram_gb:.0f} GiB -> engram_config={engram_cfg}) ===", flush=True)
    llm = LLM(
        model=TEACHER_ID,
        tensor_parallel_size=n_gpus,
        gpu_memory_utilization=0.95,
        max_model_len=6144,
        trust_remote_code=True,
        enforce_eager=True,
        enable_prefix_caching=False,
        engram_config=engram_cfg,
        worker_extension_cls="vllm_universal_hook.UniversalPlatoHookExt",
    )

    print("\n=== [3/4] Phase A: Generating & Verifying DeepSeek-V4.1-Flash-1017 Solutions (k=2) ===", flush=True)
    t_gen = time.time()
    sp_gen = SamplingParams(
        n=2,
        temperature=0.6,
        top_p=0.95,
        max_tokens=3072,
        skip_special_tokens=False,
    )
    outputs = llm.generate(ds_prompts, sp_gen)
    gen_s = time.time() - t_gen
    tot_toks = sum(len(o.token_ids) for req in outputs for o in req.outputs)
    print(f"Phase A generated {len(outputs)*2} samples ({tot_toks} toks) in {gen_s:.1f}s ({tot_toks/max(gen_s,1):.1f} tok/s)", flush=True)

    # Parse & grade all samples in parallel across CPU cores!
    parsed_pairs = []
    flat_grade_inputs = []
    for it, req in zip(hard_negs, outputs):
        s_list = []
        for o in req.outputs:
            think, ans = parse_deepseek_v41_output(o.text)
            s_list.append((o, think, ans))
            flat_grade_inputs.append((ans if o.finish_reason != "length" else "", it))
        parsed_pairs.append(s_list)

    with ProcessPoolExecutor(max_workers=16) as ex:
        flat_grades = list(ex.map(_grade_pair, flat_grade_inputs))

    verified = []
    fail_reasons = Counter()
    mixed_solved, both_fail_solved = 0, 0
    for idx, (it, ds_p, s_list) in enumerate(zip(hard_negs, ds_prompts, parsed_pairs)):
        g0 = flat_grades[2 * idx]
        g1 = flat_grades[2 * idx + 1]
        # Concise-winner selection: if both pass unittest, pick the shorter verified trace!
        passing = []
        if g0[0]:
            passing.append(s_list[0])
        if g1[0]:
            passing.append(s_list[1])
        chosen = min(passing, key=lambda x: len(x[0].token_ids)) if passing else None
        if chosen is not None:
            o, think, ans = chosen
            if it.get("student_c_pass", 0) == 1:
                mixed_solved += 1
            else:
                both_fail_solved += 1
            ink_prompt = render_inkling_prompt(ink_tok, it, "medium")
            ink_comp = format_inkling_coding_completion(think, ans)
            verified.append({
                "id": it["id"],
                "category": it["category"],
                "student_c_pass": it.get("student_c_pass", 0),
                "ds_prompt": ds_p,
                "ds_raw_completion": o.text,
                "think": think,
                "answer": ans,
                "prompt": ink_prompt,
                "completion": ink_comp,
            })
        else:
            fail_reasons[g0[1]] += 1

    print(
        f"\nDEEPSEEK-V4.1-FLASH VERIFIED PASSES ON INKLING HARD NEGATIVES: "
        f"{len(verified)}/{len(hard_negs)} ({100.0*len(verified)/max(len(hard_negs),1):.1f}%) "
        f"[mixed_solved={mixed_solved}, both_fail_solved={both_fail_solved}]",
        flush=True,
    )
    print("Teacher fail reasons:", fail_reasons.most_common(6), flush=True)

    # Save Phase A immediately!
    ver_path = WORK_DIR / "deepseek_verified_coding.jsonl"
    ver_path.write_text("\n".join(json.dumps(x) for x in verified) + "\n", encoding="utf-8")
    print(f"Saved {len(verified)} verified DeepSeek-V4.1 coding solutions -> {ver_path}", flush=True)

    # Phase B: Extract 3-depth [L12, L26, L34] hidden states inside the SAME vLLM engine!
    print(f"\n=== [4/4] Phase B: Extracting DeepSeek-V4.1 3-Depth Hidden States (layers={HOOK_LAYERS}) ===", flush=True)
    t_ext = time.time()
    insp = llm.collective_rpc("plato_inspect_model")
    print("Model inspect (rank 0):", [x for x in insp if isinstance(x, dict) and x.get("rank0")], flush=True)
    inst = llm.collective_rpc("plato_install_wrappers", args=(HOOK_LAYERS,))
    r0_inst = next((x for x in inst if isinstance(x, dict) and x.get("rank0")), {})
    print("Wrapper install (rank 0):", r0_inst, flush=True)

    sp_prefill = SamplingParams(n=1, temperature=0.0, max_tokens=1, skip_special_tokens=False)
    aligned_meta = []
    ok_count = 0
    skip_count = 0
    total_anchors = 0
    first_diag = None

    for ex_i, ex in enumerate(verified):
        ds_p = ex["ds_prompt"]
        ds_comp = ex["ds_raw_completion"].replace("<｜end▁of▁sentence｜>", "")
        ds_full = ds_p + ds_comp

        # Tokenize both DeepSeek-V4.1 and Inkling-2-Mini with exact UTF-8 character offsets!
        ds_enc = ds_tok(ds_full, return_offsets_mapping=True, add_special_tokens=False, truncation=True, max_length=6144)
        ds_ids = ds_enc["input_ids"]
        ds_offs = ds_enc["offset_mapping"]
        ds_p_len = len(ds_p)

        ink_p_ids = ink_tok(ex["prompt"], add_special_tokens=False)["input_ids"]
        ink_c_enc = ink_tok(ex["completion"], return_offsets_mapping=True, add_special_tokens=False)
        ink_c_offs = ink_c_enc["offset_mapping"]
        ink_p_ntok = len(ink_p_ids)
        if ink_p_ntok + len(ink_c_enc["input_ids"]) > 3584:
            skip_count += 1
            continue

        # Find exact matched newline / statement boundaries shared verbatim between ds_comp and ink_comp!
        ink_comp = ex["completion"]
        raw_lines = [(m.start(), m.end(), m.group(0)) for m in re.finditer(r"[^\n<>]{8,}\n", ink_comp)]
        cursor = 0
        used_ds, used_ink = set(), set()
        pairs = []
        for sp_s, sp_e, sub in raw_lines:
            needle = sub.strip()
            if len(needle) < 8:
                continue
            key_str = needle[-24:] if len(needle) > 24 else needle
            pos = ds_comp.find(key_str, cursor)
            if pos < 0:
                pos = ds_comp.find(key_str)
            if pos < 0:
                continue
            ds_char = ds_p_len + pos + len(key_str) - 1
            ink_char = sp_e - 1
            dt = map_char_to_token(ds_offs, ds_char)
            itok_local = map_char_to_token(ink_c_offs, ink_char)
            if dt is None or itok_local is None or dt >= len(ds_ids):
                continue
            ink_abs = ink_p_ntok + itok_local
            if dt in used_ds or ink_abs in used_ink:
                continue
            used_ds.add(dt)
            used_ink.add(ink_abs)
            pairs.append((dt, ink_abs))
            cursor = pos + len(key_str)

        if len(pairs) > MAX_ANCHORS_PER_EX:
            idxs = np.linspace(0, len(pairs) - 1, MAX_ANCHORS_PER_EX, dtype=int)
            pairs = [pairs[i] for i in idxs]
        if len(pairs) < 4:
            skip_count += 1
            continue

        ds_anc = [p[0] for p in pairs]
        ink_anc = [p[1] for p in pairs]

        llm.collective_rpc("plato_start_capture")
        _ = llm.generate(prompts=[{"prompt_token_ids": ds_ids}], sampling_params=sp_prefill, use_tqdm=False)
        fin = llm.collective_rpc("plato_finish_anchors", args=(ex_i, len(ds_ids), ds_anc))
        r0 = next((x for x in fin if isinstance(x, dict) and x.get("rank0")), {})

        if r0.get("ok") and not r0.get("has_nan"):
            ok_count += 1
            start_off = total_anchors
            total_anchors += len(ink_anc)
            aligned_meta.append({
                "ex_idx": ex_i,
                "id": ex["id"],
                "anchor_start": start_off,
                "anchor_end": total_anchors,
                "ink_anchor_tok_idxs": ink_anc,
            })
            if first_diag is None:
                first_diag = r0
                print(f"  [Example 0 VERIFIED!] {r0}", flush=True)
        else:
            skip_count += 1
            if skip_count <= 5:
                print(f"  [WARN ex {ex_i} skipped] {r0}", flush=True)

        if (ex_i + 1) % 50 == 0 or (ex_i + 1) == len(verified):
            print(f"  Extracted {ex_i+1}/{len(verified)} | ok={ok_count} skip={skip_count} anchors={total_anchors} ({time.time()-t_ext:.1f}s)", flush=True)

    pca_out = str(WORK_DIR / "deepseek_3depth_anchors.npz")
    pca_res = llm.collective_rpc("plato_save_pca", args=(pca_out, PCA_DIM))
    r0_pca = next((x for x in pca_res if isinstance(x, dict) and x.get("rank0")), {})
    print("\nPCA SAVE REPORT:", json.dumps(r0_pca, indent=2), flush=True)

    (WORK_DIR / "deepseek_aligned_meta.json").write_text(json.dumps(aligned_meta, indent=2), encoding="utf-8")
    summary = {
        "teacher": TEACHER_ID,
        "n_gpus": n_gpus,
        "gpu": torch.cuda.get_device_name(0),
        "elapsed_s": round(time.time() - t0, 1),
        "phase_a": {
            "hard_negatives_in": len(hard_negs),
            "teacher_verified": len(verified),
            "pass_rate_pct": round(100.0 * len(verified) / max(len(hard_negs), 1), 2),
            "mixed_solved": mixed_solved,
            "both_fail_solved": both_fail_solved,
            "gen_s": round(gen_s, 1),
            "top_fails": fail_reasons.most_common(6),
        },
        "phase_b": {
            "wrapper_info": r0_inst,
            "first_diag": first_diag,
            "ok_examples": ok_count,
            "skipped_examples": skip_count,
            "total_anchors": total_anchors,
            "extract_s": round(time.time() - t_ext, 1),
            "pca": r0_pca,
        },
    }
    (WORK_DIR / "coder_stage2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nCODER STAGE 2 DONE in {summary['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
