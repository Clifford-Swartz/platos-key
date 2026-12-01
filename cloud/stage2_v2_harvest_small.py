"""
Coder v2 Stage 2: Harvest strictly test-verified, native-thinking coding solutions + exact
token-aligned 3-depth [L14, L28, L42] Plato's Key hidden states from thinkingmachines/Inkling-2-Small
(390 GB NVFP4/MXFP8, 48 physical layers, d=4608, bit-identical tokenizer to Inkling-2-Mini!)
in ONE vLLM V1 engine via our Gate-A-verified UniversalPlatoHookExt.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from bfcl_common import render_inkling_prompt
from coding_v2_common import extract_think_text, grade_inkling_coding

TEACHER_ID = "thinkingmachines/Inkling-2-Small"
WORK_DIR = Path("/workspace/coder_v2_stage2")
HOOK_LAYERS = [14, 28, 42]  # Early / Mid / Late of 48 layers -> matched to Mini's Pass 1 / Pass 2 / Pass 3
PCA_DIM = 256
MAX_ANCHORS_PER_EX = 24
MAX_THINK_CHARS = 3500  # Anti-spiral hygiene filter!


def _grade_worker(args):
    raw, item = args
    return grade_inkling_coding(raw, item, timeout_s=12.0)


def pick_completion_anchors(prompt_len: int, comp_len: int, max_k: int = MAX_ANCHORS_PER_EX) -> list[int]:
    """Pick up to max_k evenly spaced token positions spanning the completion (thinking + code)."""
    if comp_len <= 0:
        return []
    start = prompt_len
    end = prompt_len + comp_len - 1
    if comp_len <= max_k:
        return list(range(start, end + 1))
    idxs = np.linspace(start, end, num=max_k, dtype=int).tolist()
    # Deduplicate preserving order
    seen = set()
    out = []
    for i in idxs:
        if i not in seen:
            seen.add(i)
            out.append(int(i))
    return out


def main():
    t0 = time.time()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "0"
    os.environ["PYTHONPATH"] = f"{WORK_DIR}:{os.environ.get('PYTHONPATH', '')}"
    if str(WORK_DIR) not in sys.path:
        sys.path.insert(0, str(WORK_DIR))

    n_gpus = torch.cuda.device_count()
    print(f"=== [1/4] Stage 2 v2 Harvest: {TEACHER_ID} on {n_gpus}x {torch.cuda.get_device_name(0)} ===", flush=True)

    hn_path = WORK_DIR / "v2_hard_negatives.jsonl"
    hard_negs = [json.loads(l) for l in hn_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    cat_counts = Counter(x["category"] for x in hard_negs)
    print(f"Loaded {len(hard_negs)} mined hard negatives: {dict(cat_counts)}", flush=True)

    tok = AutoTokenizer.from_pretrained(TEACHER_ID, use_fast=True)
    prompts = [render_inkling_prompt(tok, it, "medium") for it in hard_negs]

    print(f"\n=== [2/4] Launching vLLM (TP={n_gpus}, enforce_eager=True, enable_prefix_caching=False) ===", flush=True)
    llm = LLM(
        model=TEACHER_ID,
        tensor_parallel_size=n_gpus,
        gpu_memory_utilization=0.92,
        max_model_len=6144,
        trust_remote_code=True,
        enforce_eager=True,
        enable_prefix_caching=False,
        worker_extension_cls="vllm_universal_hook.UniversalPlatoHookExt",
    )

    end_tok_id = tok.convert_tokens_to_ids("<|content_model_end_sampling|>")
    stop_ids = [end_tok_id] if isinstance(end_tok_id, int) and end_tok_id >= 0 else None

    print("\n=== [3/4] Phase A: Generating & Verifying Inkling-2-Small Solutions (k=2, medium) ===", flush=True)
    t_gen = time.time()
    sp_gen = SamplingParams(
        n=2,
        temperature=0.5,
        top_p=0.95,
        max_tokens=3072,
        skip_special_tokens=False,
        stop_token_ids=stop_ids,
    )
    outputs = llm.generate(prompts, sp_gen)
    gen_s = time.time() - t_gen
    tot_toks = sum(len(o.token_ids) for req in outputs for o in req.outputs)
    print(f"Phase A generated {len(outputs)*2} samples ({tot_toks} toks) in {gen_s:.1f}s ({tot_toks/max(gen_s,1):.1f} tok/s)", flush=True)

    flat_inputs = []
    for it, req in zip(hard_negs, outputs):
        for o in req.outputs:
            flat_inputs.append((o.text if o.finish_reason != "length" else "", it))

    with ProcessPoolExecutor(max_workers=16) as ex:
        flat_grades = list(ex.map(_grade_worker, flat_inputs))

    verified = []
    by_cat = defaultdict(lambda: {"n": 0, "passed_raw": 0, "kept_hygiene": 0, "dropped_think_len": 0, "fails": Counter()})
    mixed_solved, both_fail_solved = 0, 0

    for idx, (it, p_str, req) in enumerate(zip(hard_negs, prompts, outputs)):
        cat = it["category"]
        c = by_cat[cat]
        c["n"] += 1
        g0 = flat_grades[2 * idx]
        g1 = flat_grades[2 * idx + 1]
        passing = []
        if g0[0] and req.outputs[0].finish_reason != "length":
            passing.append(req.outputs[0])
        if g1[0] and req.outputs[1].finish_reason != "length":
            passing.append(req.outputs[1])

        if not passing:
            c["fails"][g0[1]] += 1
            continue

        c["passed_raw"] += 1
        # Concise-winner selection: pick the shorter verified trace!
        chosen = min(passing, key=lambda o: len(o.token_ids))
        think_chars = len(extract_think_text(chosen.text))
        if think_chars > MAX_THINK_CHARS:
            c["dropped_think_len"] += 1
            continue

        c["kept_hygiene"] += 1
        if it.get("student_c_pass", 0) == 1:
            mixed_solved += 1
        else:
            both_fail_solved += 1

        comp_text = chosen.text
        if not comp_text.endswith("<|content_model_end_sampling|>"):
            comp_text = comp_text + "<|content_model_end_sampling|>"

        verified.append({
            "id": it["id"],
            "category": cat,
            "student_c_pass": it.get("student_c_pass", 0),
            "prompt": p_str,
            "completion": comp_text,
            "think_chars": think_chars,
            "comp_toks": len(chosen.token_ids),
            "prompt_token_ids": list(req.prompt_token_ids),
            "completion_token_ids": list(chosen.token_ids),
        })

    print(
        f"\nINKLING-2-SMALL VERIFIED & HYGIENE-CLEAN SOLVES: {len(verified)}/{len(hard_negs)} "
        f"({100.0*len(verified)/max(len(hard_negs),1):.1f}%) | mixed={mixed_solved}, both_fail={both_fail_solved}",
        flush=True,
    )
    for cat, st in sorted(by_cat.items()):
        print(
            f"  {cat:16s}: kept={st['kept_hygiene']:3d}/{st['n']:3d} (raw_pass={st['passed_raw']:3d}, "
            f"drop_long_think={st['dropped_think_len']:2d}) | fails={st['fails'].most_common(3)}",
            flush=True,
        )

    # Persist Phase A immediately before Phase B!
    ver_path = WORK_DIR / "v2_small_verified_coding.jsonl"
    ver_path.write_text(
        "\n".join(json.dumps({k: v for k, v in x.items() if not k.endswith("_token_ids")}) for x in verified) + "\n",
        encoding="utf-8",
    )
    print(f"Saved {len(verified)} verified coding completions -> {ver_path}", flush=True)

    print(f"\n=== [4/4] Phase B: Extracting Exact Token-Aligned 3-Depth {HOOK_LAYERS} Plato Anchors ===", flush=True)
    t_ext = time.time()
    insp = llm.collective_rpc("plato_inspect_model")
    r0_insp = next((r for r in insp if isinstance(r, dict) and r.get("rank0")), insp[0])
    print(f"Model inspection: {r0_insp}", flush=True)

    wrap_res = llm.collective_rpc("plato_install_wrappers", args=(HOOK_LAYERS,))
    r0_wrap = next((r for r in wrap_res if isinstance(r, dict) and r.get("rank0")), wrap_res[0])
    print(f"Installed UniversalPlatoHookExt wrappers: {r0_wrap}", flush=True)

    sp_prefill = SamplingParams(n=1, temperature=0.0, max_tokens=1, skip_special_tokens=False)
    aligned_meta = []
    ok_n, skip_n = 0, 0
    first_diag = None

    for ex_idx, ex in enumerate(verified):
        p_ids = tok(ex["prompt"], add_special_tokens=False)["input_ids"]
        c_ids = tok(ex["completion"], add_special_tokens=False)["input_ids"]
        full_ids = p_ids + c_ids
        if len(full_ids) > 5800 or len(c_ids) < 4:
            skip_n += 1
            continue
        anchor_idxs = pick_completion_anchors(len(p_ids), len(c_ids), MAX_ANCHORS_PER_EX)
        if len(anchor_idxs) < 4:
            skip_n += 1
            continue

        llm.collective_rpc("plato_start_capture")
        _ = llm.generate([{"prompt_token_ids": full_ids}], sp_prefill, use_tqdm=False)
        fin_res = llm.collective_rpc("plato_finish_anchors", args=(ex_idx, len(full_ids), anchor_idxs))
        r0_fin = next((r for r in fin_res if isinstance(r, dict) and r.get("rank0")), fin_res[0])
        if first_diag is None:
            first_diag = r0_fin
            print(f"  First example Phase-B diag: {first_diag}", flush=True)
            if not r0_fin.get("ok"):
                print("  WARNING: First Phase-B capture failed — stopping Phase B early!", flush=True)
                break
        if r0_fin.get("ok"):
            ok_n += 1
            aligned_meta.append({
                "id": ex["id"],
                "ex_idx": ex_idx,
                "category": ex["category"],
                "tok_idxs": anchor_idxs,
                "n_anchors": len(anchor_idxs),
            })
        else:
            skip_n += 1

        if (ex_idx + 1) % 100 == 0 or ex_idx + 1 == len(verified):
            print(f"  Phase B progress: {ex_idx+1}/{len(verified)} | ok={ok_n} skip={skip_n} ({time.time()-t_ext:.1f}s)", flush=True)

    pca_out = str(WORK_DIR / "v2_small_3depth_anchors.npz")
    pca_stats = None
    if ok_n >= 20:
        pca_res = llm.collective_rpc("plato_save_pca", args=(pca_out, PCA_DIM))
        pca_stats = next((r for r in pca_res if isinstance(r, dict) and r.get("rank0")), pca_res[0])
        print(f"Saved 3-depth PCA anchors: {pca_stats}", flush=True)

        # Attach exact anchor_start / anchor_end from saved offsets
        npz = np.load(pca_out)
        offs = {int(row[0]): (int(row[1]), int(row[2])) for row in npz["offsets"]}
        for m in aligned_meta:
            s, e = offs[m["ex_idx"]]
            m["anchor_start"] = s
            m["anchor_end"] = e
        (WORK_DIR / "v2_small_aligned_meta.json").write_text(json.dumps(aligned_meta, indent=2), encoding="utf-8")

    think_lens = [x["think_chars"] for x in verified]
    summary = {
        "teacher": TEACHER_ID,
        "n_gpus": n_gpus,
        "gpu": torch.cuda.get_device_name(0),
        "elapsed_s": round(time.time() - t0, 1),
        "phase_a": {
            "hard_negatives_in": len(hard_negs),
            "verified_kept": len(verified),
            "yield_pct": round(100.0 * len(verified) / max(len(hard_negs), 1), 2),
            "mixed_solved": mixed_solved,
            "both_fail_solved": both_fail_solved,
            "gen_s": round(gen_s, 1),
            "think_chars_mean": round(sum(think_lens) / max(len(think_lens), 1), 1),
            "think_chars_max": max(think_lens) if think_lens else 0,
            "by_category": {k: {kk: (dict(vv) if isinstance(vv, Counter) else vv) for kk, vv in v.items()} for k, v in by_cat.items()},
        },
        "phase_b": {
            "wrapper_info": r0_wrap,
            "first_diag": first_diag,
            "ok_examples": ok_n,
            "skipped_examples": skip_n,
            "total_anchors": sum(m["n_anchors"] for m in aligned_meta),
            "extract_s": round(time.time() - t_ext, 1),
            "pca": pca_stats,
        },
    }
    (WORK_DIR / "v2_stage2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== STAGE 2 v2 COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
