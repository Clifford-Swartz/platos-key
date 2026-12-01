"""
Stage 2: Harvest verified Tool-Use completions + 3-depth token-aligned hidden states
from thinkingmachines/Inkling-2-Small (390 GB NVFP4/MXFP8) on 2x B300 / 4x H200 / 8x RTX PRO 6000.

Runs BOTH Phase A (generation) and Phase B (single-prefill layers [14, 28, 42] extraction)
inside the SAME vLLM engine via worker_extension_cls (zero second model load!).
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from bfcl_common import grade_bfcl_output, render_inkling_prompt

TEACHER_ID = "thinkingmachines/Inkling-2-Small"
REASONING_EFFORT = "medium"
WORK_DIR = Path("/workspace/stage2")
HOOK_LAYERS = [14, 28, 42]  # Early / Mid / Late of 48 layers -> matched to Mini's Pass 1 / Pass 2 / Pass 3
PCA_DIM = 256


def main():
    t0 = time.time()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    # Ensure vllm_hook_ext is importable by worker subprocesses
    os.environ["PYTHONPATH"] = f"{WORK_DIR}:{os.environ.get('PYTHONPATH', '')}"
    if str(WORK_DIR) not in sys.path:
        sys.path.insert(0, str(WORK_DIR))

    n_gpus = torch.cuda.device_count()
    print(f"=== [1/4] Stage 2 Harvest: {TEACHER_ID} on {n_gpus}x {torch.cuda.get_device_name(0)} ===", flush=True)

    hn_path = WORK_DIR / "bfcl_hard_negatives.jsonl"
    hard_negs = [json.loads(l) for l in hn_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"Loaded {len(hard_negs)} mined hard-negative BFCL problems", flush=True)

    tok = AutoTokenizer.from_pretrained(TEACHER_ID, use_fast=True)
    prompts = [render_inkling_prompt(tok, it, REASONING_EFFORT) for it in hard_negs]

    print(f"\n=== [2/4] Launching vLLM (TP={n_gpus}, enforce_eager=True, enable_prefix_caching=False) ===", flush=True)
    llm = LLM(
        model=TEACHER_ID,
        tensor_parallel_size=n_gpus,
        gpu_memory_utilization=0.90,
        max_model_len=8192,
        trust_remote_code=True,
        enforce_eager=True,
        enable_prefix_caching=False,
        worker_extension_cls="vllm_hook_ext.PlatoHookExtension",
    )

    end_tok_id = tok.convert_tokens_to_ids("<|content_model_end_sampling|>")
    stop_ids = [end_tok_id] if isinstance(end_tok_id, int) and end_tok_id >= 0 else None

    # Phase A: Generate k=2 completions per hard negative and keep ONLY exact AST/abstention-verified passes!
    print("\n=== [3/4] Phase A: Generating & Verifying Inkling-2-Small Completions (k=2) ===", flush=True)
    t_gen = time.time()
    sp_gen = SamplingParams(
        n=2,
        temperature=0.4,
        top_p=0.95,
        max_tokens=1536,
        skip_special_tokens=False,
        stop_token_ids=stop_ids,
    )
    outputs = llm.generate(prompts, sp_gen)
    gen_s = time.time() - t_gen
    tot_toks = sum(len(o.token_ids) for req in outputs for o in req.outputs)
    print(f"Phase A generated {len(outputs)*2} samples ({tot_toks} toks) in {gen_s:.1f}s ({tot_toks/max(gen_s,1):.1f} tok/s)", flush=True)

    verified = []
    by_cat = defaultdict(lambda: {"n": 0, "teacher_pass": 0, "fails": Counter()})
    for it, p_str, req in zip(hard_negs, prompts, outputs):
        c = by_cat[it["category"]]
        c["n"] += 1
        chosen = None
        fail_r = ""
        for o in req.outputs:
            if o.finish_reason == "length":
                fail_r = "length"
                continue
            ok, reason = grade_bfcl_output(o.text, it)
            if ok:
                chosen = o
                break
            fail_r = reason
        if chosen is not None:
            c["teacher_pass"] += 1
            prompt_ids = list(req.prompt_token_ids)
            comp_ids = list(chosen.token_ids)
            verified.append({
                "id": it["id"],
                "category": it["category"],
                "is_irrelevance": it["is_irrelevance"],
                "student_c_pass": it.get("student_c_pass", 0),
                "prompt": p_str,
                "completion": chosen.text,
                "prompt_token_ids": prompt_ids,
                "completion_token_ids": comp_ids,
            })
        else:
            c["fails"][fail_r] += 1

    print(f"\nTEACHER VERIFIED PASSES ON STUDENT HARD NEGATIVES: {len(verified)}/{len(hard_negs)} ({100.0*len(verified)/max(len(hard_negs),1):.1f}%)", flush=True)
    for cat, st in sorted(by_cat.items()):
        print(f"  {cat:22s}: {st['teacher_pass']:3d}/{st['n']:3d} ({100.0*st['teacher_pass']/max(st['n'],1):5.1f}%) fails={st['fails'].most_common(3)}", flush=True)

    # Save verified completions IMMEDIATELY so Phase A is persisted even before Phase B!
    ver_path = WORK_DIR / "teacher_verified_completions.jsonl"
    ver_path.write_text("\n".join(json.dumps(x) for x in verified) + "\n", encoding="utf-8")
    print(f"Saved {len(verified)} verified teacher completions -> {ver_path}", flush=True)

    # Phase B: Extract token-aligned hidden states at layers [14, 28, 42] inside the SAME vLLM engine!
    print(f"\n=== [4/4] Phase B: Extracting 3-Depth Token Hidden States (layers={HOOK_LAYERS}) ===", flush=True)
    t_ext = time.time()
    hook_info = llm.collective_rpc("plato_install_hooks", args=(HOOK_LAYERS,))
    r0_info = [x for x in hook_info if isinstance(x, dict) and x.get("rank0")]
    print("Hook install (rank 0):", r0_info, flush=True)

    sp_prefill = SamplingParams(n=1, temperature=0.0, max_tokens=1, skip_special_tokens=False)
    ok_count = 0
    fail_count = 0
    first_diag = None
    for idx, ex in enumerate(verified):
        full_ids = ex["prompt_token_ids"] + ex["completion_token_ids"]
        comp_len = len(ex["completion_token_ids"])
        if comp_len < 2 or len(full_ids) > 8000:
            fail_count += 1
            continue
        llm.collective_rpc("plato_start_capture")
        _ = llm.generate(prompts=[{"prompt_token_ids": full_ids}], sampling_params=sp_prefill, use_tqdm=False)
        fin = llm.collective_rpc("plato_finish_example", args=(idx, len(full_ids), comp_len))
        r0 = next((x for x in fin if isinstance(x, dict) and x.get("rank0")), {})
        if r0.get("ok"):
            ok_count += 1
            if first_diag is None:
                first_diag = r0
                print(f"  [Example 0 sanity] {r0}", flush=True)
        else:
            fail_count += 1
            if fail_count <= 5:
                print(f"  [WARN example {idx} skipped] {r0}", flush=True)
        if (idx + 1) % 100 == 0 or (idx + 1) == len(verified):
            print(f"  Extracted {idx+1}/{len(verified)} (ok={ok_count}, skip={fail_count}, elapsed={time.time()-t_ext:.1f}s)", flush=True)

    pca_out = str(WORK_DIR / "teacher_hidden_pca256.npz")
    pca_res = llm.collective_rpc("plato_save_pca", args=(pca_out, PCA_DIM))
    r0_pca = next((x for x in pca_res if isinstance(x, dict) and x.get("rank0")), {})
    print("\nPCA SAVE REPORT:", json.dumps(r0_pca, indent=2), flush=True)

    summary = {
        "teacher": TEACHER_ID,
        "n_gpus": n_gpus,
        "gpu": torch.cuda.get_device_name(0),
        "elapsed_s": round(time.time() - t0, 1),
        "phase_a": {
            "hard_negatives_in": len(hard_negs),
            "teacher_verified": len(verified),
            "pass_rate_pct": round(100.0 * len(verified) / max(len(hard_negs), 1), 2),
            "gen_s": round(gen_s, 1),
            "by_category": {
                k: {"n": v["n"], "teacher_pass": v["teacher_pass"], "rate_pct": round(100.0 * v["teacher_pass"] / max(v["n"], 1), 1)}
                for k, v in sorted(by_cat.items())
            },
        },
        "phase_b": {
            "hook_info": r0_info[0] if r0_info else None,
            "first_diag": first_diag,
            "ok_examples": ok_count,
            "skipped_examples": fail_count,
            "extract_s": round(time.time() - t_ext, 1),
            "pca": r0_pca,
        },
    }
    (WORK_DIR / "stage2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSTAGE 2 DONE in {summary['elapsed_s']}s -> {WORK_DIR / 'stage2_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
