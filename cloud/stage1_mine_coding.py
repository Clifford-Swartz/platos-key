"""
Stage 1 (Hard Real-World Coding on Inkling-2-Mini via vLLM native NVFP4):
  1. Baseline Inkling-2-Mini on 280 strictly held-out coding tasks
     (200 BigCodeBench Python + 40 MultiPL-E Rust + 40 MultiPL-E C++, greedy temp=0.0, max_tokens=4096)
     + 80 BFCL tool-use forgetting-guard anchor!
  2. Mine hard coding failures across the full 1,177-task train pool (k=2, temp=0.6, max_tokens=4096)
     -> coding_hard_negatives.jsonl (prioritizing mixed solvable & clean non-import failures).
  3. Build ~340 Native Self-Replay traces (clean passing Python/Rust/C++ + clean BFCL + general chat).
"""

from __future__ import annotations

import json
import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from bfcl_common import extract_final_text, grade_bfcl_output, load_bfcl_train_eval, render_inkling_prompt
from coding_common import grade_inkling_coding, load_coding_train_eval

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
REASONING_EFFORT = "medium"
MAX_TOKENS = 4096
OUT_DIR = Path("/workspace/coder_stage1")


def _grade_worker(args):
    raw, item = args
    return grade_inkling_coding(raw, item)


def parallel_grade(pairs: list[tuple[str, dict]], workers: int = 8) -> list[tuple[bool, str]]:
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_grade_worker, pairs))


def load_general_chat_prompts(n: int = 120) -> list[dict]:
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
    items = []
    for i, row in enumerate(ds):
        msgs = row.get("messages", [])
        if not msgs or msgs[0].get("role") != "user":
            continue
        u = msgs[0].get("content", "").strip()
        if 30 <= len(u) <= 1200:
            items.append({"id": f"chat_{i}", "messages": [{"role": "user", "content": u}], "tools": None})
        if len(items) >= n:
            break
    return items


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=== [1/5] Loading Tokenizer, Coding Splits (BigCodeBench+Rust+C++), & BFCL Anchor ===", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    train_pool, eval_suite = load_coding_train_eval(seed=42)
    _, bfcl_eval_full = load_bfcl_train_eval(seed=42)
    rng = random.Random(77)
    bfcl_anchor = rng.sample(bfcl_eval_full, 80)
    chat_src = load_general_chat_prompts(120)
    print(f"Coding train={len(train_pool)} eval={len(eval_suite)} | BFCL anchor={len(bfcl_anchor)} | Chat replay={len(chat_src)}", flush=True)

    print("\n=== [2/5] Initializing vLLM (Native Inkling-2-Mini NVFP4, max_tokens=4096) ===", flush=True)
    llm = LLM(
        model=MODEL_ID,
        gpu_memory_utilization=0.90,
        max_model_len=8192,
        trust_remote_code=True,
    )
    end_tok_id = tok.convert_tokens_to_ids("<|content_model_end_sampling|>")
    stop_ids = [end_tok_id] if isinstance(end_tok_id, int) and end_tok_id >= 0 else None

    sp_greedy = SamplingParams(n=1, temperature=0.0, max_tokens=MAX_TOKENS, skip_special_tokens=False, stop_token_ids=stop_ids)
    sp_mine = SamplingParams(n=2, temperature=0.6, top_p=0.95, max_tokens=MAX_TOKENS, skip_special_tokens=False, stop_token_ids=stop_ids)
    sp_chat = SamplingParams(n=1, temperature=0.2, top_p=0.95, max_tokens=1536, skip_special_tokens=False, stop_token_ids=stop_ids)

    print("\n=== [3/5] Running Strictly Held-Out Coding Baseline (280 tasks) + BFCL Anchor (80) ===", flush=True)
    eval_prompts = [render_inkling_prompt(tok, it, REASONING_EFFORT) for it in eval_suite]
    eval_outs = llm.generate(eval_prompts, sp_greedy)
    eval_grades = parallel_grade([(req.outputs[0].text, it) for req, it in zip(eval_outs, eval_suite)])

    eval_by_cat = defaultdict(lambda: {"n": 0, "pass": 0, "fails": Counter(), "trunc": 0})
    eval_records = []
    for it, req, (ok, reason) in zip(eval_suite, eval_outs, eval_grades):
        st = eval_by_cat[it["category"]]
        st["n"] += 1
        if req.outputs[0].finish_reason == "length":
            st["trunc"] += 1
        if ok:
            st["pass"] += 1
        else:
            st["fails"][reason] += 1
        eval_records.append({"id": it["id"], "category": it["category"], "ok": ok, "reason": reason})

    tot_ok = sum(v["pass"] for v in eval_by_cat.values())
    print(f"BASE HELD-OUT CODING (280): {tot_ok}/{len(eval_suite)} = {100.0*tot_ok/len(eval_suite):.2f}%", flush=True)
    for cat, st in sorted(eval_by_cat.items()):
        print(f"  {cat:18s}: {st['pass']:3d}/{st['n']:3d} ({100.0*st['pass']/st['n']:5.1f}%) trunc={st['trunc']} fails={st['fails'].most_common(4)}", flush=True)

    bfcl_prompts = [render_inkling_prompt(tok, it, REASONING_EFFORT) for it in bfcl_anchor]
    bfcl_outs = llm.generate(bfcl_prompts, SamplingParams(n=1, temperature=0.0, max_tokens=1536, skip_special_tokens=False, stop_token_ids=stop_ids))
    bfcl_ok = sum(1 for it, req in zip(bfcl_anchor, bfcl_outs) if grade_bfcl_output(req.outputs[0].text, it)[0])
    print(f"BASE HELD-OUT BFCL ANCHOR (80): {bfcl_ok}/{len(bfcl_anchor)} = {100.0*bfcl_ok/len(bfcl_anchor):.1f}%", flush=True)

    print("\n=== [4/5] Mining Hard Coding Negatives Across Train Pool (1,177 tasks x k=2) ===", flush=True)
    train_prompts = [render_inkling_prompt(tok, it, REASONING_EFFORT) for it in train_pool]
    t_m = time.time()
    train_outs = llm.generate(train_prompts, sp_mine)
    print(f"Generated {len(train_pool)*2} mining samples in {time.time()-t_m:.1f}s. Grading in parallel...", flush=True)

    flat_pairs = []
    for req, it in zip(train_outs, train_pool):
        flat_pairs.append((req.outputs[0].text, it))
        flat_pairs.append((req.outputs[1].text, it))
    flat_grades = parallel_grade(flat_pairs, workers=12)

    hard_negatives = []
    clean_coding_replays = []
    mine_stats = defaultdict(lambda: {"n": 0, "both_pass": 0, "mixed": 0, "both_fail": 0, "import_err_skip": 0})
    for idx, (it, p_str, req) in enumerate(zip(train_pool, train_prompts, train_outs)):
        g0 = flat_grades[2 * idx]
        g1 = flat_grades[2 * idx + 1]
        c_pass = int(g0[0]) + int(g1[0])
        ms = mine_stats[it["category"]]
        ms["n"] += 1
        if c_pass == 2:
            ms["both_pass"] += 1
            if req.outputs[0].finish_reason != "length":
                clean_coding_replays.append({
                    "id": it["id"], "source": "coding_clean_replay", "category": it["category"],
                    "prompt": p_str, "completion": req.outputs[0].text,
                })
        else:
            # Skip tasks that ONLY failed due to missing obscure third-party pip package
            if g0[1] == "import_error" and g1[1] == "import_error":
                ms["import_err_skip"] += 1
                continue
            if c_pass == 1:
                ms["mixed"] += 1
            else:
                ms["both_fail"] += 1
            rec = dict(it)
            rec["prompt"] = p_str
            rec["student_c_pass"] = c_pass
            rec["student_fail_reasons"] = [r for ok, r in (g0, g1) if not ok]
            hard_negatives.append(rec)

    print(f"\nMINED CODING HARD NEGATIVES: {len(hard_negatives)} / {len(train_pool)}", flush=True)
    for cat, ms in sorted(mine_stats.items()):
        print(f"  {cat:18s}: n={ms['n']:3d} both_pass={ms['both_pass']:3d} mixed={ms['mixed']:3d} both_fail={ms['both_fail']:3d} import_skip={ms['import_err_skip']}", flush=True)

    print("\n=== [5/5] Generating General Chat & BFCL Native Self-Replay Traces ===", flush=True)
    chat_prompts = [render_inkling_prompt(tok, it, "low") for it in chat_src]
    chat_outs = llm.generate(chat_prompts, sp_chat)
    chat_replays = [
        {"id": it["id"], "source": "general_chat_replay", "category": "general_chat", "prompt": p_str, "completion": req.outputs[0].text}
        for it, p_str, req in zip(chat_src, chat_prompts, chat_outs)
        if req.outputs[0].finish_reason != "length" and extract_final_text(req.outputs[0].text)
    ]

    # Reuse clean passing BFCL from anchor? No, never train on eval! Use train_pool BFCL (clean passes)
    bfcl_tr, _ = load_bfcl_train_eval(seed=42)
    bfcl_sub = random.Random(99).sample(bfcl_tr, 140)
    bfcl_rep_p = [render_inkling_prompt(tok, it, REASONING_EFFORT) for it in bfcl_sub]
    bfcl_rep_o = llm.generate(bfcl_rep_p, SamplingParams(n=1, temperature=0.2, top_p=0.95, max_tokens=1536, skip_special_tokens=False, stop_token_ids=stop_ids))
    bfcl_replays = [
        {"id": it["id"], "source": "bfcl_clean_replay", "category": "bfcl", "prompt": p_str, "completion": req.outputs[0].text}
        for it, p_str, req in zip(bfcl_sub, bfcl_rep_p, bfcl_rep_o)
        if req.outputs[0].finish_reason != "length" and grade_bfcl_output(req.outputs[0].text, it)[0]
    ]

    random.Random(42).shuffle(clean_coding_replays)
    self_replay = clean_coding_replays[:150] + chat_replays[:100] + bfcl_replays[:100]
    print(f"Built {len(self_replay)} Native Self-Replay traces (coding={min(len(clean_coding_replays),150)}, chat={min(len(chat_replays),100)}, bfcl={min(len(bfcl_replays),100)})", flush=True)

    (OUT_DIR / "coding_hard_negatives.jsonl").write_text("\n".join(json.dumps(x) for x in hard_negatives) + "\n", encoding="utf-8")
    (OUT_DIR / "coding_self_replay.jsonl").write_text("\n".join(json.dumps(x) for x in self_replay) + "\n", encoding="utf-8")
    (OUT_DIR / "coding_eval_baseline.jsonl").write_text("\n".join(json.dumps(x) for x in eval_records) + "\n", encoding="utf-8")

    summary = {
        "model": MODEL_ID,
        "elapsed_s": round(time.time() - t0, 1),
        "heldout_coding": {
            "total": len(eval_suite),
            "passed": tot_ok,
            "acc_pct": round(100.0 * tot_ok / len(eval_suite), 2),
            "by_category": {
                k: {"n": v["n"], "pass": v["pass"], "acc_pct": round(100.0 * v["pass"] / v["n"], 2), "trunc": v["trunc"], "top_fails": v["fails"].most_common(4)}
                for k, v in sorted(eval_by_cat.items())
            },
        },
        "heldout_bfcl_anchor": {"total": len(bfcl_anchor), "passed": bfcl_ok, "acc_pct": round(100.0 * bfcl_ok / len(bfcl_anchor), 2)},
        "mining": {"train_pool_total": len(train_pool), "hard_negatives_total": len(hard_negatives), "by_category": dict(mine_stats)},
        "self_replay": {"total": len(self_replay), "coding": min(len(clean_coding_replays), 150), "chat": min(len(chat_replays), 100), "bfcl": min(len(bfcl_replays), 100)},
    }
    (OUT_DIR / "coder_stage1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nCODER STAGE 1 DONE in {summary['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
