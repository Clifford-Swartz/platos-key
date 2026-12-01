"""
Stage 1 (RunPod 1x RTX PRO 6000 96GB via vLLM native NVFP4):
  1. Baseline Inkling-2-Mini on strictly held-out 420-problem BFCL Eval Suite (greedy temp=0.0)
     + 32-problem VerilogEval forgetting-guard anchor.
  2. Mine exact hard negatives across the full ~2,653-problem BFCL Train Pool (k=2, temp=0.6):
     - Keep every problem where Inkling-2-Mini fails >= 1 of 2 tries -> bfcl_hard_negatives.jsonl
  3. Build ~360 Native Self-Replay traces from Inkling-2-Mini (same vLLM session, $0 extra boot):
     - 160 clean passing BFCL tool-calling traces (c==2, balanced across categories)
     - 140 general chat / technical explanation traces (HuggingFaceH4/ultrachat_200k)
     - 60 clean passing VerilogEval RTL traces (protects EE/coding!)
"""

from __future__ import annotations

import json
import random
import re
import subprocess
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from bfcl_common import (
    extract_final_text,
    grade_bfcl_output,
    load_bfcl_train_eval,
    render_inkling_prompt,
)

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
REASONING_EFFORT = "medium"
OUT_DIR = Path("/workspace/stage1")


def load_verilog_slice(n_eval: int = 32, n_replay: int = 80) -> tuple[list[dict], list[dict]]:
    ve_dir = OUT_DIR / "verilog-eval"
    if not ve_dir.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/NVlabs/verilog-eval.git", str(ve_dir)], check=True)
    ds_dir = ve_dir / "dataset_spec-to-rtl"
    prompts = sorted(ds_dir.glob("*_prompt.txt"))
    all_v = []
    for pf in prompts:
        stem = pf.name.replace("_prompt.txt", "")
        tf = ds_dir / f"{stem}_test.sv"
        rf = ds_dir / f"{stem}_ref.sv"
        if not tf.exists() or not rf.exists():
            continue
        all_v.append({
            "id": stem,
            "messages": [
                {"role": "system", "content": "You are an expert Verilog/SystemVerilog RTL engineer. Output only a single complete ```verilog ... ``` code block defining TopModule with exact port names and widths matching the specification."},
                {"role": "user", "content": pf.read_text(encoding="utf-8").strip()},
            ],
            "tools": None,
            "test_sv": str(tf),
            "ref_sv": str(rf),
        })
    rng = random.Random(123)
    rng.shuffle(all_v)
    return all_v[:n_eval], all_v[n_eval:n_eval + n_replay]


def grade_verilog(raw: str, test_sv: str, ref_sv: str) -> bool:
    txt = extract_final_text(raw)
    m = re.findall(r"```(?:systemverilog|verilog|sv)?\s*\n(.*?)```", txt, flags=re.DOTALL | re.IGNORECASE)
    code = m[-1].strip() if m else txt.strip()
    if "module" not in code:
        return False
    with tempfile.TemporaryDirectory() as td:
        dut_p = Path(td) / "dut.sv"
        sim_p = Path(td) / "sim.vvp"
        dut_p.write_text(code + "\n", encoding="utf-8")
        try:
            c = subprocess.run(["iverilog", "-g2012", "-o", str(sim_p), test_sv, ref_sv, str(dut_p)], capture_output=True, text=True, timeout=10)
            if c.returncode != 0:
                return False
            r = subprocess.run(["vvp", str(sim_p)], capture_output=True, text=True, timeout=10)
            out = (r.stdout or "") + "\n" + (r.stderr or "")
            mm = re.search(r"Mismatches:\s*(\d+)\s+in\s+(\d+)", out)
            return bool(mm and int(mm.group(1)) == 0)
        except Exception:
            return False


def load_general_chat_prompts(n: int = 160) -> list[dict]:
    """Load clean single-turn general prompts from ultrachat_200k for KL self-replay anchor."""
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
    items = []
    for i, row in enumerate(ds):
        msgs = row.get("messages", [])
        if not msgs or msgs[0].get("role") != "user":
            continue
        user_txt = msgs[0].get("content", "").strip()
        if 30 <= len(user_txt) <= 1200:
            items.append({
                "id": f"ultrachat_{i}",
                "category": "general_chat",
                "messages": [{"role": "user", "content": user_txt}],
                "tools": None,
            })
        if len(items) >= n:
            break
    return items


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=== [1/5] Loading Tokenizer, BFCL Splits, Verilog Anchor, & General Replay Prompts ===", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    train_pool, eval_suite = load_bfcl_train_eval(seed=42)
    ve_eval, ve_replay = load_verilog_slice(n_eval=32, n_replay=80)
    chat_replay_src = load_general_chat_prompts(n=160)
    print(
        f"Loaded BFCL train_pool={len(train_pool)} eval_suite={len(eval_suite)} | "
        f"VerilogEval anchor={len(ve_eval)} replay_src={len(ve_replay)} | General chat replay_src={len(chat_replay_src)}",
        flush=True,
    )

    print("\n=== [2/5] Initializing vLLM (Native Inkling-2-Mini NVFP4/MXFP8) ===", flush=True)
    llm = LLM(
        model=MODEL_ID,
        gpu_memory_utilization=0.90,
        max_model_len=8192,
        trust_remote_code=True,
    )
    end_tok_id = tok.convert_tokens_to_ids("<|content_model_end_sampling|>")
    stop_ids = [end_tok_id] if isinstance(end_tok_id, int) and end_tok_id >= 0 else None

    sp_greedy = SamplingParams(
        n=1, temperature=0.0, max_tokens=1536,
        skip_special_tokens=False, stop_token_ids=stop_ids,
    )
    sp_mine = SamplingParams(
        n=2, temperature=0.6, top_p=0.95, max_tokens=1536,
        skip_special_tokens=False, stop_token_ids=stop_ids,
    )
    sp_replay = SamplingParams(
        n=1, temperature=0.2, top_p=0.95, max_tokens=1536,
        skip_special_tokens=False, stop_token_ids=stop_ids,
    )

    print("\n=== [3/5] Running Held-Out Baseline (420 BFCL + 32 VerilogEval) ===", flush=True)
    eval_prompts = [render_inkling_prompt(tok, it, REASONING_EFFORT) for it in eval_suite]
    eval_outs = llm.generate(eval_prompts, sp_greedy)
    eval_by_cat = defaultdict(lambda: {"n": 0, "pass": 0, "fails": Counter()})
    eval_records = []
    for it, req in zip(eval_suite, eval_outs):
        raw = req.outputs[0].text
        ok, reason = grade_bfcl_output(raw, it)
        c = eval_by_cat[it["category"]]
        c["n"] += 1
        if ok:
            c["pass"] += 1
        else:
            c["fails"][reason] += 1
        eval_records.append({"id": it["id"], "category": it["category"], "ok": ok, "reason": reason})

    tot_eval_ok = sum(v["pass"] for v in eval_by_cat.values())
    print(f"BASE HELD-OUT BFCL (greedy): {tot_eval_ok}/{len(eval_suite)} = {100.0*tot_eval_ok/len(eval_suite):.2f}%", flush=True)
    for cat, st in sorted(eval_by_cat.items()):
        print(f"  {cat:22s}: {st['pass']:3d}/{st['n']:3d} ({100.0*st['pass']/st['n']:5.1f}%) top_fails={st['fails'].most_common(3)}", flush=True)

    ve_eval_prompts = [render_inkling_prompt(tok, it, REASONING_EFFORT) for it in ve_eval]
    ve_eval_outs = llm.generate(ve_eval_prompts, sp_greedy)
    ve_eval_ok = sum(1 for it, req in zip(ve_eval, ve_eval_outs) if grade_verilog(req.outputs[0].text, it["test_sv"], it["ref_sv"]))
    print(f"BASE HELD-OUT VERILOG FORGETTING ANCHOR: {ve_eval_ok}/{len(ve_eval)} = {100.0*ve_eval_ok/len(ve_eval):.1f}%", flush=True)

    print("\n=== [4/5] Mining Hard Negatives Across Full BFCL Train Pool (k=2) ===", flush=True)
    train_prompts = [render_inkling_prompt(tok, it, REASONING_EFFORT) for it in train_pool]
    t_m = time.time()
    train_outs = llm.generate(train_prompts, sp_mine)
    print(f"Mined {len(train_pool)} train tasks x 2 samples in {time.time()-t_m:.1f}s", flush=True)

    hard_negatives = []
    clean_bfcl_passes = []
    mine_stats = defaultdict(lambda: {"n": 0, "both_pass": 0, "mixed": 0, "both_fail": 0})
    for it, prompt_str, req in zip(train_pool, train_prompts, train_outs):
        res0 = grade_bfcl_output(req.outputs[0].text, it)
        res1 = grade_bfcl_output(req.outputs[1].text, it)
        c_pass = int(res0[0]) + int(res1[0])
        ms = mine_stats[it["category"]]
        ms["n"] += 1
        if c_pass == 2:
            ms["both_pass"] += 1
            # Eligible as clean BFCL self-replay anchor!
            if req.outputs[0].finish_reason != "length":
                clean_bfcl_passes.append({
                    "id": it["id"],
                    "source": "bfcl_clean_replay",
                    "category": it["category"],
                    "prompt": prompt_str,
                    "completion": req.outputs[0].text,
                })
        else:
            if c_pass == 1:
                ms["mixed"] += 1
            else:
                ms["both_fail"] += 1
            hard_negatives.append({
                "id": it["id"],
                "category": it["category"],
                "is_irrelevance": it["is_irrelevance"],
                "messages": it["messages"],
                "tools": it["tools"],
                "ground_truth": it["ground_truth"],
                "prompt": prompt_str,
                "student_c_pass": c_pass,
                "student_fail_reasons": [r for ok, r in (res0, res1) if not ok],
            })

    print(f"\nMINED HARD NEGATIVES: {len(hard_negatives)} / {len(train_pool)} ({100.0*len(hard_negatives)/len(train_pool):.1f}%)", flush=True)
    for cat, ms in sorted(mine_stats.items()):
        hn_c = ms["mixed"] + ms["both_fail"]
        print(f"  {cat:22s}: total={ms['n']:4d} | both_pass={ms['both_pass']:4d} | mixed(1/2)={ms['mixed']:3d} | both_fail(0/2)={ms['both_fail']:3d} | hard_neg={hn_c}", flush=True)

    print("\n=== [5/5] Generating Native Self-Replay Traces (General Chat + Verilog + Clean BFCL) ===", flush=True)
    chat_prompts = [render_inkling_prompt(tok, it, "low") for it in chat_replay_src]
    chat_outs = llm.generate(chat_prompts, sp_replay)
    chat_replays = []
    for it, p_str, req in zip(chat_replay_src, chat_prompts, chat_outs):
        out = req.outputs[0]
        if out.finish_reason != "length" and extract_final_text(out.text):
            chat_replays.append({
                "id": it["id"],
                "source": "general_chat_replay",
                "category": "general_chat",
                "prompt": p_str,
                "completion": out.text,
            })

    ve_rep_prompts = [render_inkling_prompt(tok, it, REASONING_EFFORT) for it in ve_replay]
    ve_rep_outs = llm.generate(ve_rep_prompts, sp_replay)
    ve_replays = []
    for it, p_str, req in zip(ve_replay, ve_rep_prompts, ve_rep_outs):
        out = req.outputs[0]
        if out.finish_reason != "length" and grade_verilog(out.text, it["test_sv"], it["ref_sv"]):
            ve_replays.append({
                "id": it["id"],
                "source": "verilog_clean_replay",
                "category": "ee_verilog",
                "prompt": p_str,
                "completion": out.text,
            })

    rng = random.Random(42)
    rng.shuffle(clean_bfcl_passes)
    self_replay = clean_bfcl_passes[:160] + chat_replays[:140] + ve_replays[:60]
    print(
        f"Built {len(self_replay)} Native Self-Replay traces "
        f"(bfcl={min(len(clean_bfcl_passes),160)}, chat={min(len(chat_replays),140)}, verilog={min(len(ve_replays),60)})",
        flush=True,
    )

    # Save all artifacts cleanly
    (OUT_DIR / "bfcl_hard_negatives.jsonl").write_text(
        "\n".join(json.dumps(x) for x in hard_negatives) + "\n", encoding="utf-8"
    )
    (OUT_DIR / "self_replay.jsonl").write_text(
        "\n".join(json.dumps(x) for x in self_replay) + "\n", encoding="utf-8"
    )
    (OUT_DIR / "bfcl_eval_baseline.jsonl").write_text(
        "\n".join(json.dumps(x) for x in eval_records) + "\n", encoding="utf-8"
    )

    summary = {
        "model": MODEL_ID,
        "elapsed_s": round(time.time() - t0, 1),
        "heldout_bfcl": {
            "total": len(eval_suite),
            "passed": tot_eval_ok,
            "acc_pct": round(100.0 * tot_eval_ok / len(eval_suite), 2),
            "by_category": {
                k: {"n": v["n"], "pass": v["pass"], "acc_pct": round(100.0 * v["pass"] / v["n"], 2), "top_fails": v["fails"].most_common(4)}
                for k, v in sorted(eval_by_cat.items())
            },
        },
        "heldout_verilog_anchor": {
            "total": len(ve_eval),
            "passed": ve_eval_ok,
            "acc_pct": round(100.0 * ve_eval_ok / len(ve_eval), 2),
        },
        "mining": {
            "train_pool_total": len(train_pool),
            "hard_negatives_total": len(hard_negatives),
            "by_category": dict(mine_stats),
        },
        "self_replay": {
            "total": len(self_replay),
            "bfcl_clean": min(len(clean_bfcl_passes), 160),
            "general_chat": min(len(chat_replays), 140),
            "verilog_clean": min(len(ve_replays), 60),
        },
    }
    (OUT_DIR / "stage1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSTAGE 1 DONE in {summary['elapsed_s']}s -> {OUT_DIR / 'stage1_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
