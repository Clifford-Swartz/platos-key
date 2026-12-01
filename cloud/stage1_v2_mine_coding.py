"""
Coder v2 Stage 1: Scaled Multi-Benchmark Held-Out Baselines + Hard-Negative Mining on Inkling-2-Mini.

Held-out eval baselines (ZERO overlap with training):
  - BigCodeBench (200) @ medium_8k & low_4k
  - LeetCodeDataset test (228) @ medium_6k
  - HumanEval+ (164) @ medium_4k
  - BFCL forgetting anchor (80) @ medium_1.5k

Training mining pool (~3,318 executable Python tasks, k=2, T=0.6, medium, max_tokens=3072):
  - BigCodeBench train (940)
  - LeetCodeDataset train (1,000 stratified Medium/Hard/Easy)
  - AceCode-87K filtered (1,000 non-trivial, provably-solvable)
  - MBPP+ (378)
"""

from __future__ import annotations

import json
import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from bfcl_common import grade_bfcl_output, load_bfcl_train_eval, render_inkling_prompt
from coding_v2_common import (
    extract_think_text,
    grade_inkling_coding,
    load_acecode_train,
    load_bigcodebench_splits,
    load_humaneval_plus_eval,
    load_leetcode_splits,
    load_mbpp_plus_train,
)

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
WORK_DIR = Path("/workspace/coder_v2_stage1")
SEED = 42


def _grade_worker(args):
    raw, item = args
    return grade_inkling_coding(raw, item, timeout_s=12.0)


def eval_coding_suite(
    llm: LLM,
    tok,
    items: list[dict],
    effort: str,
    max_tokens: int,
    stop_ids: list[int] | None,
    label: str,
) -> dict:
    t0 = time.time()
    prompts = [render_inkling_prompt(tok, it, effort) for it in items]
    sp = SamplingParams(n=1, temperature=0.0, max_tokens=max_tokens, skip_special_tokens=False, stop_token_ids=stop_ids)
    outs = llm.generate(prompts, sp)
    with ProcessPoolExecutor(max_workers=16) as ex:
        grades = list(ex.map(_grade_worker, [(req.outputs[0].text, it) for req, it in zip(outs, items)]))

    per_id = {}
    fails = Counter()
    trunc = 0
    toks_all, toks_fin = [], []
    fin_pass, fin_tot = 0, 0
    for it, req, (ok, reason) in zip(items, outs, grades):
        o = req.outputs[0]
        nt = len(o.token_ids)
        toks_all.append(nt)
        if o.finish_reason == "length":
            trunc += 1
        else:
            fin_tot += 1
            toks_fin.append(nt)
            if ok:
                fin_pass += 1
        per_id[it["id"]] = bool(ok)
        if not ok:
            fails[reason] += 1

    n_pass = sum(per_id.values())
    n_tot = len(items)
    summary = {
        "total": n_tot,
        "passed": n_pass,
        "acc_pct": round(100.0 * n_pass / max(n_tot, 1), 2),
        "truncated": trunc,
        "finished": fin_tot,
        "finished_acc_pct": round(100.0 * fin_pass / max(fin_tot, 1), 2),
        "mean_toks_all": round(sum(toks_all) / max(len(toks_all), 1), 1),
        "mean_toks_fin": round(sum(toks_fin) / max(len(toks_fin), 1), 1),
        "top_fails": fails.most_common(6),
        "elapsed_s": round(time.time() - t0, 1),
        "per_id": per_id,
    }
    print(
        f"  [BASE | {label:16s}] PASS={n_pass:3d}/{n_tot:3d} ({summary['acc_pct']:5.2f}%) | "
        f"trunc={trunc:2d} | fin_acc={summary['finished_acc_pct']:5.1f}% | "
        f"avg_tok={summary['mean_toks_all']:.0f} (fin={summary['mean_toks_fin']:.0f}) | fails={fails.most_common(3)}",
        flush=True,
    )
    return summary


def main():
    t0 = time.time()
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    print("=== [1/5] Loading Scaled Multi-Benchmark Coding & BFCL Splits ===", flush=True)
    bcb_train, bcb_eval = load_bigcodebench_splits(seed=SEED)
    lc_train, lc_eval = load_leetcode_splits(n_train=1000, seed=SEED)
    he_eval = load_humaneval_plus_eval()
    mbpp_train = load_mbpp_plus_train()
    ace_train = load_acecode_train(n_train=1000, seed=SEED)

    _, bfcl_eval_all = load_bfcl_train_eval(seed=SEED)
    bfcl_anchor = bfcl_eval_all[:80]

    train_pool = bcb_train + lc_train + ace_train + mbpp_train
    print(
        f"Eval suites: BCB={len(bcb_eval)}, LC_test={len(lc_eval)}, HE+={len(he_eval)}, BFCL={len(bfcl_anchor)}",
        flush=True,
    )
    print(
        f"Train pool : BCB={len(bcb_train)}, LC={len(lc_train)}, AceCode={len(ace_train)}, MBPP+={len(mbpp_train)} -> TOTAL={len(train_pool)}",
        flush=True,
    )

    # Verify zero ID overlap between train and eval
    eval_ids = {x["id"] for x in (bcb_eval + lc_eval + he_eval)}
    train_ids = {x["id"] for x in train_pool}
    assert len(eval_ids & train_ids) == 0, f"Overlap found: {eval_ids & train_ids}"

    print("\n=== [2/5] Launching Inkling-2-Mini vLLM ===", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    llm = LLM(
        model=MODEL_ID,
        gpu_memory_utilization=0.92,
        max_model_len=10240,
        trust_remote_code=True,
    )
    end_tok_id = tok.convert_tokens_to_ids("<|content_model_end_sampling|>")
    stop_ids = [end_tok_id] if isinstance(end_tok_id, int) and end_tok_id >= 0 else None

    print("\n=== [3/5] Running Held-Out Baselines (4 Benchmarks) ===", flush=True)
    baselines = {
        "bcb_medium_8k": eval_coding_suite(llm, tok, bcb_eval, "medium", 8192, stop_ids, "bcb_medium_8k"),
        "bcb_low_4k": eval_coding_suite(llm, tok, bcb_eval, "low", 4096, stop_ids, "bcb_low_4k"),
        "leetcode_6k": eval_coding_suite(llm, tok, lc_eval, "medium", 6144, stop_ids, "leetcode_6k"),
        "humaneval_4k": eval_coding_suite(llm, tok, he_eval, "medium", 4096, stop_ids, "humaneval_4k"),
    }

    # BFCL forgetting anchor
    bfcl_prompts = [render_inkling_prompt(tok, it, "medium") for it in bfcl_anchor]
    sp_bfcl = SamplingParams(n=1, temperature=0.0, max_tokens=1536, skip_special_tokens=False, stop_token_ids=stop_ids)
    bfcl_outs = llm.generate(bfcl_prompts, sp_bfcl)
    bfcl_per_id = {}
    for it, req in zip(bfcl_anchor, bfcl_outs):
        ok, _ = grade_bfcl_output(req.outputs[0].text, it)
        bfcl_per_id[it["id"]] = bool(ok)
    bfcl_pass = sum(bfcl_per_id.values())
    baselines["bfcl_anchor"] = {
        "total": len(bfcl_anchor),
        "passed": bfcl_pass,
        "acc_pct": round(100.0 * bfcl_pass / max(len(bfcl_anchor), 1), 2),
        "per_id": bfcl_per_id,
    }
    print(f"  [BASE | bfcl_anchor     ] PASS={bfcl_pass:3d}/{len(bfcl_anchor):3d} ({baselines['bfcl_anchor']['acc_pct']:5.2f}%)", flush=True)

    print(f"\n=== [4/5] Mining {len(train_pool)} Train Tasks (k=2, T=0.6, medium, max_tokens=3072) ===", flush=True)
    t_mine = time.time()
    train_prompts = [render_inkling_prompt(tok, it, "medium") for it in train_pool]
    sp_mine = SamplingParams(n=2, temperature=0.6, top_p=0.95, max_tokens=3072, skip_special_tokens=False, stop_token_ids=stop_ids)
    mine_outs = llm.generate(train_prompts, sp_mine)
    print(f"Generated {len(mine_outs)*2} mining traces in {time.time()-t_mine:.1f}s", flush=True)

    flat_inputs = []
    for it, req in zip(train_pool, mine_outs):
        for o in req.outputs:
            flat_inputs.append((o.text if o.finish_reason != "length" else "", it))

    with ProcessPoolExecutor(max_workers=16) as ex:
        flat_grades = list(ex.map(_grade_worker, flat_inputs))

    hard_negatives = []
    clean_replay_by_cat: dict[str, list[dict]] = defaultdict(list)
    mine_stats = defaultdict(lambda: Counter())

    for idx, (it, p_str, req) in enumerate(zip(train_pool, train_prompts, mine_outs)):
        cat = it["category"]
        g0 = flat_grades[2 * idx]
        g1 = flat_grades[2 * idx + 1]
        c_pass = int(g0[0]) + int(g1[0])
        mine_stats[cat]["total"] += 1

        if c_pass == 2:
            mine_stats[cat]["both_pass"] += 1
            # Keep shorter passing completion with concise native thinking as clean coding self-replay!
            cand = min(req.outputs, key=lambda o: len(o.token_ids))
            think_len = len(extract_think_text(cand.text))
            if cand.finish_reason != "length" and think_len <= 3000:
                clean_replay_by_cat[cat].append({
                    "id": f"replay_{it['id']}",
                    "source": f"coding_clean_replay_{cat}",
                    "category": cat,
                    "prompt": p_str,
                    "completion": cand.text,
                    "think_chars": think_len,
                })
        else:
            # Skip tasks where BOTH attempts failed purely due to missing optional library
            if c_pass == 0 and g0[1] == "import_error" and g1[1] == "import_error":
                mine_stats[cat]["import_err_skip"] += 1
                continue
            mine_stats[cat]["mixed" if c_pass == 1 else "both_fail"] += 1
            rec = dict(it)
            rec["student_c_pass"] = c_pass
            rec["student_fails"] = [g0[1], g1[1]]
            hard_negatives.append(rec)

    print("\n=== [5/5] Saving Hard Negatives, Balanced Self-Replay & Summary ===", flush=True)
    # Assemble balanced native self-replay: up to 300 coding (stratified across cats) + 100 BFCL + 100 chat
    rng = random.Random(SEED)
    coding_replay = []
    quotas = {"bigcodebench": 110, "leetcode": 90, "acecode": 60, "mbpp_plus": 40}
    for cat, q in quotas.items():
        pool_c = clean_replay_by_cat[cat]
        rng.shuffle(pool_c)
        coding_replay.extend(pool_c[:q])

    # Load existing BFCL + chat native self-replay from v1 (already Inkling-2-Mini native outputs!)
    old_replay_path = WORK_DIR / "coding_self_replay.jsonl"
    bfcl_replay, chat_replay = [], []
    if old_replay_path.exists():
        for l in old_replay_path.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            if r.get("source") == "bfcl_clean_replay":
                bfcl_replay.append(r)
            elif r.get("source") == "general_chat_replay":
                chat_replay.append(r)
    rng.shuffle(bfcl_replay)
    rng.shuffle(chat_replay)
    self_replay = coding_replay + bfcl_replay[:100] + chat_replay[:100]

    (WORK_DIR / "v2_hard_negatives.jsonl").write_text(
        "\n".join(json.dumps(x) for x in hard_negatives) + "\n", encoding="utf-8"
    )
    (WORK_DIR / "v2_self_replay.jsonl").write_text(
        "\n".join(json.dumps(x) for x in self_replay) + "\n", encoding="utf-8"
    )

    # Save baseline per-ID records separately so summary stays compact
    (WORK_DIR / "v2_baseline_per_id.json").write_text(
        json.dumps({k: v["per_id"] for k, v in baselines.items()}, indent=2), encoding="utf-8"
    )
    baselines_compact = {k: {kk: vv for kk, vv in v.items() if kk != "per_id"} for k, v in baselines.items()}

    summary = {
        "model": MODEL_ID,
        "elapsed_s": round(time.time() - t0, 1),
        "baselines": baselines_compact,
        "mining": {
            "train_pool_total": len(train_pool),
            "hard_negatives_total": len(hard_negatives),
            "by_category": {k: dict(v) for k, v in mine_stats.items()},
        },
        "self_replay": {
            "total": len(self_replay),
            "coding": len(coding_replay),
            "coding_by_cat": dict(Counter(x["category"] for x in coding_replay)),
            "bfcl": len(bfcl_replay[:100]),
            "chat": len(chat_replay[:100]),
        },
    }
    (WORK_DIR / "v2_stage1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== STAGE 1 v2 COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
