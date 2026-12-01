"""
Stage 2B-1: Run Qwen/Qwen3-32B (vLLM BF16 on 1x RTX PRO 6000 96GB) on the remaining
hard negatives that Inkling-2-Small missed, grade with exact BFCL AST/abstention rules,
convert verified passes to canonical Inkling-2 native Harmony format, and merge with
the 213 verified Inkling-2-Small completions into combined_verified_teacher.jsonl.
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from bfcl_common import _val_match, render_inkling_prompt

QWEN_ID = "Qwen/Qwen3-32B"
INKLING_ID = "thinkingmachines/Inkling-2-Mini"
WORK_DIR = Path("/workspace/stage3_run")


def parse_qwen3_output(raw: str) -> tuple[str, list[dict], str]:
    """Parse Qwen3 <think>...</think>, <tool_call>{...}</tool_call>, and final text."""
    think = ""
    tm = re.search(r"<think>(.*?)</think>", raw, flags=re.DOTALL)
    if tm:
        think = tm.group(1).strip()
        rest = raw[tm.end():].strip()
    else:
        rest = raw.replace("<think>", "").strip()

    calls = []
    for m in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", rest, flags=re.DOTALL):
        try:
            obj = json.loads(m.strip())
            if isinstance(obj, dict) and "name" in obj:
                args = obj.get("arguments", obj.get("args", {}))
                if isinstance(args, str):
                    args = json.loads(args)
                if isinstance(args, dict):
                    calls.append({"name": str(obj["name"]), "args": args})
        except Exception:
            pass

    text_only = re.sub(r"<tool_call>.*?</tool_call>", "", rest, flags=re.DOTALL).strip()
    return think, calls, text_only


def grade_parsed_calls(calls: list[dict], text_only: str, item: dict) -> tuple[bool, str]:
    if item["is_irrelevance"]:
        if len(calls) > 0:
            return False, f"false_pos:{calls[0]['name']}"
        if len(text_only) < 8:
            return False, "empty_abstention"
        return True, "ok"

    gt = item["ground_truth"]
    if not calls:
        return False, "no_tool_call"
    if len(calls) != len(gt):
        return False, f"count_{len(calls)}_vs_{len(gt)}"

    used = [False] * len(calls)
    for gt_item in gt:
        gt_name, gt_args = next(iter(gt_item.items()))
        matched = False
        for i, c in enumerate(calls):
            if used[i] or c["name"] != gt_name:
                continue
            p_args = c.get("args", {})
            if not isinstance(p_args, dict):
                continue
            ok_args = True
            for k, allowed in gt_args.items():
                if k not in p_args:
                    if "" in allowed or None in allowed:
                        continue
                    ok_args = False
                    break
                if not _val_match(p_args[k], allowed):
                    ok_args = False
                    break
            if ok_args:
                for k in p_args:
                    if k not in gt_args:
                        ok_args = False
                        break
            if ok_args:
                used[i] = True
                matched = True
                break
        if not matched:
            return False, f"mismatch:{gt_name}"
    return True, "ok"


def format_canonical_inkling_completion(think: str, calls: list[dict], text_only: str) -> str:
    """Emit byte-exact Inkling-2 chat_template.jinja assistant output format."""
    parts = []
    if think:
        parts.append(f"<|message_model|><|content_thinking|>{think}<|end_message|>")
    if calls:
        for c in calls:
            fn_name = c["name"]
            args = c.get("args", {})
            # Match chat_template.jinja exact sorted-key compact JSON
            arg_items = []
            for k in sorted(args.keys()):
                arg_items.append(json.dumps(k, ensure_ascii=False) + ":" + json.dumps(args[k], ensure_ascii=False, separators=(",", ":")))
            payload = '{"name":' + json.dumps(fn_name, ensure_ascii=False) + ',"args":{' + ",".join(arg_items) + "}}"
            parts.append(f"<|message_model|>{fn_name}<|content_invoke_tool_json|>{payload}<|end_message|>")
    else:
        parts.append(f"<|message_model|><|content_text|>{text_only}<|end_message|>")
    parts.append("<|content_model_end_sampling|>")
    return "".join(parts)


def main():
    t0 = time.time()
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    hn_rows = [json.loads(l) for l in (WORK_DIR / "bfcl_hard_negatives.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    small_rows = [json.loads(l) for l in (WORK_DIR / "teacher_verified_completions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    small_ids = {r["id"] for r in small_rows}
    remaining = [r for r in hn_rows if r["id"] not in small_ids]

    print(f"=== Stage 2B-1: Qwen3-32B Supplement on {len(remaining)} remaining hard negatives (already have {len(small_rows)} from Inkling-2-Small) ===", flush=True)

    q_tok = AutoTokenizer.from_pretrained(QWEN_ID, use_fast=True)
    ink_tok = AutoTokenizer.from_pretrained(INKLING_ID, use_fast=True)

    q_prompts = []
    for it in remaining:
        try:
            p = q_tok.apply_chat_template(
                it["messages"],
                tools=it["tools"] if it.get("tools") else None,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
        except Exception:
            p = q_tok.apply_chat_template(it["messages"], tokenize=False, add_generation_prompt=True)
        q_prompts.append(p)

    llm = LLM(
        model=QWEN_ID,
        dtype="bfloat16",
        gpu_memory_utilization=0.90,
        max_model_len=8192,
        trust_remote_code=True,
    )
    sp = SamplingParams(n=2, temperature=0.5, top_p=0.95, max_tokens=1536)
    t_gen = time.time()
    outs = llm.generate(q_prompts, sp)
    print(f"Qwen3-32B generated {len(outs)*2} samples in {time.time()-t_gen:.1f}s", flush=True)

    qwen_verified = []
    by_cat = defaultdict(lambda: {"n": 0, "pass": 0, "fails": Counter()})
    for it, req in zip(remaining, outs):
        c = by_cat[it["category"]]
        c["n"] += 1
        chosen = None
        last_r = ""
        for o in req.outputs:
            if o.finish_reason == "length":
                last_r = "length"
                continue
            think, calls, text_only = parse_qwen3_output(o.text)
            ok, reason = grade_parsed_calls(calls, text_only, it)
            if ok:
                chosen = (think, calls, text_only)
                break
            last_r = reason
        if chosen is not None:
            c["pass"] += 1
            think, calls, text_only = chosen
            ink_prompt = render_inkling_prompt(ink_tok, it, "medium")
            ink_comp = format_canonical_inkling_completion(think, calls, text_only)
            qwen_verified.append({
                "id": it["id"],
                "source": "qwen3_32b",
                "category": it["category"],
                "is_irrelevance": it["is_irrelevance"],
                "messages": it["messages"],
                "tools": it["tools"],
                "prompt": ink_prompt,
                "completion": ink_comp,
            })
        else:
            c["fails"][last_r] += 1

    print(f"\nQWEN3-32B NEW VERIFIED PASSES ON REMAINING 554: {len(qwen_verified)}/{len(remaining)} ({100.0*len(qwen_verified)/max(len(remaining),1):.1f}%)", flush=True)
    for cat, st in sorted(by_cat.items()):
        print(f"  {cat:22s}: {st['pass']:3d}/{st['n']:3d} ({100.0*st['pass']/max(st['n'],1):5.1f}%) fails={st['fails'].most_common(3)}", flush=True)

    # Combine with Inkling-2-Small's 213 verified completions (attaching messages/tools metadata from hn_rows)
    hn_map = {r["id"]: r for r in hn_rows}
    combined = []
    for r in small_rows:
        src_it = hn_map.get(r["id"], {})
        comp = r["completion"]
        if not comp.endswith("<|content_model_end_sampling|>"):
            comp = comp + "<|content_model_end_sampling|>"
        combined.append({
            "id": r["id"],
            "source": "inkling_2_small",
            "category": r["category"],
            "is_irrelevance": r["is_irrelevance"],
            "messages": src_it.get("messages", []),
            "tools": src_it.get("tools", []),
            "prompt": r["prompt"],
            "completion": comp,
        })
    combined.extend(qwen_verified)

    out_p = WORK_DIR / "combined_verified_teacher.jsonl"
    out_p.write_text("\n".join(json.dumps(x) for x in combined) + "\n", encoding="utf-8")
    summary = {
        "inkling_small_verified": len(small_rows),
        "qwen3_new_verified": len(qwen_verified),
        "combined_total": len(combined),
        "elapsed_s": round(time.time() - t0, 1),
        "qwen3_by_category": {k: {"n": v["n"], "pass": v["pass"]} for k, v in sorted(by_cat.items())},
    }
    (WORK_DIR / "stage2b_gen_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nCOMBINED VERIFIED HARD NEGATIVES: {len(combined)} ({len(small_rows)} Inkling-2-Small + {len(qwen_verified)} Qwen3-32B) -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
