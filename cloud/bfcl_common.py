"""
Shared deterministic BFCL v3 dataset loader, stratified train/eval splitter,
native Inkling-2 Harmony prompt renderer, and exact AST/abstention grader.
Reused identically across Stage 1 (mining/baseline), Stage 2 (teacher harvest), and Stage 3 (eval).
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

BFCL_REPO = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"

# (filename, category_tag, is_irrelevance, heldout_eval_count)
BFCL_SPLIT_SPECS = [
    ("BFCL_v3_multiple.json", "multiple", False, 60),
    ("BFCL_v3_parallel.json", "parallel", False, 60),
    ("BFCL_v3_parallel_multiple.json", "parallel_multiple", False, 60),
    ("BFCL_v3_live_simple.json", "live_simple", False, 40),
    ("BFCL_v3_live_multiple.json", "live_multiple", False, 120),
    ("BFCL_v3_live_parallel.json", "live_parallel", False, 0),
    ("BFCL_v3_live_parallel_multiple.json", "live_parallel_multiple", False, 0),
    ("BFCL_v3_irrelevance.json", "irrelevance", True, 40),
    ("BFCL_v3_live_irrelevance.json", "live_irrelevance", True, 40),
]


def norm_tool_schema(fn: dict) -> dict:
    """Convert BFCL 'dict'/'float'/'tuple' parameter types into standard JSON Schema."""
    def fix_node(node: Any) -> Any:
        if not isinstance(node, dict):
            return node
        out = dict(node)
        t = out.get("type")
        if t == "dict":
            out["type"] = "object"
        elif t == "float":
            out["type"] = "number"
        elif t == "tuple":
            out["type"] = "array"
        if "properties" in out and isinstance(out["properties"], dict):
            out["properties"] = {k: fix_node(v) for k, v in out["properties"].items()}
        if "items" in out:
            out["items"] = fix_node(out["items"])
        return out

    return {
        "type": "function",
        "function": {
            "name": fn["name"],
            "description": fn.get("description", ""),
            "parameters": fix_node(fn.get("parameters", {"type": "object", "properties": {}})),
        },
    }


def load_bfcl_train_eval(seed: int = 42) -> tuple[list[dict], list[dict]]:
    """
    Returns (train_pool, eval_suite) with deterministic stratified split and guaranteed zero ID overlap.
    eval_suite has exactly 420 problems across multiple, parallel, parallel_multiple, live_simple,
    live_multiple, irrelevance, and live_irrelevance.
    """
    rng = random.Random(seed)
    train_pool: list[dict] = []
    eval_suite: list[dict] = []

    for fname, cat, is_irr, n_eval in BFCL_SPLIT_SPECS:
        qp = hf_hub_download(repo_id=BFCL_REPO, filename=fname, repo_type="dataset")
        qs = [json.loads(l) for l in Path(qp).read_text(encoding="utf-8").splitlines() if l.strip()]

        ans_map: dict[str, Any] = {}
        if not is_irr:
            ap = hf_hub_download(repo_id=BFCL_REPO, filename=f"possible_answer/{fname}", repo_type="dataset")
            for l in Path(ap).read_text(encoding="utf-8").splitlines():
                if l.strip():
                    obj = json.loads(l)
                    ans_map[obj["id"]] = obj["ground_truth"]

        items: list[dict] = []
        for q in qs:
            qid = q["id"]
            if not is_irr and qid not in ans_map:
                continue
            raw_q = q["question"]
            msgs = raw_q[0] if (isinstance(raw_q, list) and raw_q and isinstance(raw_q[0], list)) else raw_q
            if not isinstance(msgs, list) or not msgs:
                continue
            tools = [norm_tool_schema(fn) for fn in q.get("function", [])]
            items.append({
                "id": qid,
                "category": cat,
                "is_irrelevance": is_irr,
                "messages": msgs,
                "tools": tools,
                "ground_truth": [] if is_irr else ans_map[qid],
            })

        # Deterministic shuffle by ID before slicing off held-out eval
        items.sort(key=lambda x: x["id"])
        rng.shuffle(items)
        eval_items = items[:n_eval]
        train_items = items[n_eval:]
        eval_suite.extend(eval_items)
        train_pool.extend(train_items)

    eval_ids = {x["id"] for x in eval_suite}
    train_ids = {x["id"] for x in train_pool}
    assert not (eval_ids & train_ids), "Train/eval ID overlap detected!"
    return train_pool, eval_suite


def extract_final_text(raw: str) -> str:
    blocks = re.findall(r"<\|content_text\|>(.*?)<\|end_message\|>", raw, flags=re.DOTALL)
    if blocks:
        return "\n".join(b.strip() for b in blocks if b.strip())
    if "<|content_text|>" in raw:
        return raw.split("<|content_text|>")[-1].replace("<|content_model_end_sampling|>", "").strip()
    return ""


def extract_tool_calls(raw: str) -> list[dict]:
    blocks = re.findall(r"<\|content_invoke_tool_json\|>(.*?)<\|end_message\|>", raw, flags=re.DOTALL)
    calls = []
    for b in blocks:
        b = b.strip()
        try:
            obj = json.loads(b)
            if isinstance(obj, dict) and "name" in obj:
                calls.append({"name": obj["name"], "args": obj.get("args", {})})
        except Exception:
            pass
    return calls


def _val_match(pred: Any, allowed_list: list[Any]) -> bool:
    for cand in allowed_list:
        if cand == "" and pred is None:
            return True
        if pred == cand:
            return True
        if isinstance(pred, (int, float)) and isinstance(cand, (int, float)) and not isinstance(pred, bool) and not isinstance(cand, bool):
            if abs(float(pred) - float(cand)) <= 1e-4 * max(1.0, abs(float(cand))):
                return True
        if isinstance(pred, str) and isinstance(cand, str):
            if pred.strip().lower() == cand.strip().lower():
                return True
        if isinstance(pred, list) and isinstance(cand, list) and len(pred) == len(cand):
            if all(_val_match(p, [c]) for p, c in zip(pred, cand)):
                return True
        if isinstance(pred, dict) and isinstance(cand, dict) and set(pred.keys()) == set(cand.keys()):
            if all(_val_match(pred[k], [cand[k]]) for k in pred):
                return True
    return False


def grade_bfcl_output(raw: str, item: dict) -> tuple[bool, str]:
    calls = extract_tool_calls(raw)
    if item["is_irrelevance"]:
        if len(calls) > 0:
            return False, f"false_pos_tool_call:{calls[0]['name']}"
        if not extract_final_text(raw):
            return False, "empty_abstention"
        return True, "ok"

    gt = item["ground_truth"]
    if not calls:
        return False, "no_tool_call"
    if len(calls) != len(gt):
        return False, f"call_count_{len(calls)}_vs_{len(gt)}"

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
            return False, f"arg_or_name_mismatch:{gt_name}"
    return True, "ok"


def render_inkling_prompt(tok, item: dict, reasoning_effort: str = "medium") -> str:
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
        "reasoning_effort": reasoning_effort,
    }
    if item.get("tools"):
        kwargs["tools"] = item["tools"]
    return tok.apply_chat_template(item["messages"], **kwargs)
