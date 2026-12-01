"""
3-Domain (4-Track) Resolution Meter for thinkingmachines/Inkling-2-Mini on RunPod:
Measures unbiased pass@1, pass@4, and the unlocked resolution gap (pass@4 - pass@1) across:
  1. Tool Use       : BFCL (parallel_multiple + live_parallel_multiple) via native Inkling tool schema
  2. EE - Verilog   : NVlabs/verilog-eval (spec-to-rtl) graded by real iverilog + vvp simulation
  3. EE - Theory    : SuperGPQA Electrical/Electronic Engineering 10-way questions
  4. Software       : BigCodeBench (v0.1.4) real-library Python graded by subprocess unittest

Saves:
  - /workspace/meter/resolution_meter_report.json
  - /workspace/meter/resolution_meter_details.jsonl
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any

from datasets import load_dataset
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer


MODEL_ID = "thinkingmachines/Inkling-2-Mini"
N_PER_TRACK = 64
K_SAMPLES = 4
MAX_TOKENS = 2048
REASONING_EFFORT = "medium"


def pass_at_k(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def extract_final_text(raw: str) -> str:
    """Extract final <|content_text|>...<|end_message|> from Inkling-2 output (skipping thinking)."""
    blocks = re.findall(r"<\|content_text\|>(.*?)<\|end_message\|>", raw, flags=re.DOTALL)
    if blocks:
        return "\n".join(b.strip() for b in blocks if b.strip())
    # Fallback if truncated before <|end_message|>
    if "<|content_text|>" in raw:
        return raw.split("<|content_text|>")[-1].replace("<|content_model_end_sampling|>", "").strip()
    # If model only emitted thinking and hit max_tokens
    return ""


def extract_tool_calls(raw: str) -> list[dict]:
    """Extract native Inkling-2 <|content_invoke_tool_json|>...<|end_message|> calls."""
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


def extract_code_block(text: str, langs: tuple[str, ...]) -> str:
    if not text:
        return ""
    for lang in langs:
        m = re.findall(rf"```{lang}\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
        if m:
            return m[-1].strip()
    m = re.findall(r"```[a-zA-Z0-9_+-]*\s*\n(.*?)```", text, flags=re.DOTALL)
    if m:
        return m[-1].strip()
    return text.strip()


# ---------------------------------------------------------------------------
# Track 1: Tool Use (BFCL)
# ---------------------------------------------------------------------------
def _bfcl_norm_schema(fn: dict) -> dict:
    """Convert BFCL 'dict'/'float'/'integer' parameter types to standard JSON Schema for chat_template."""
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


def _bfcl_val_match(pred: Any, allowed_list: list[Any]) -> bool:
    for cand in allowed_list:
        if cand == "" and pred is None:
            return True
        if pred == cand:
            return True
        # Numeric tolerance (int vs float)
        if isinstance(pred, (int, float)) and isinstance(cand, (int, float)) and not isinstance(pred, bool) and not isinstance(cand, bool):
            if abs(float(pred) - float(cand)) <= 1e-4 * max(1.0, abs(float(cand))):
                return True
        # Case-insensitive string strip
        if isinstance(pred, str) and isinstance(cand, str):
            if pred.strip().lower() == cand.strip().lower():
                return True
        # List comparison
        if isinstance(pred, list) and isinstance(cand, list) and len(pred) == len(cand):
            if all(_bfcl_val_match(p, [c]) for p, c in zip(pred, cand)):
                return True
    return False


def grade_bfcl(raw: str, ground_truth: list[dict]) -> tuple[bool, str]:
    calls = extract_tool_calls(raw)
    if not calls:
        return False, "no_tool_call"
    if len(calls) != len(ground_truth):
        return False, f"call_count_{len(calls)}_vs_{len(ground_truth)}"

    # Order-independent bipartite greedy matching of predicted calls to ground_truth entries
    used = [False] * len(calls)
    for gt_item in ground_truth:
        gt_name, gt_args = next(iter(gt_item.items()))
        matched = False
        for i, c in enumerate(calls):
            if used[i] or c["name"] != gt_name:
                continue
            p_args = c.get("args", {})
            if not isinstance(p_args, dict):
                continue
            ok_args = True
            # Check all ground-truth args
            for k, allowed in gt_args.items():
                if k not in p_args:
                    # Allowed to omit only if "" or None in allowed
                    if "" in allowed or None in allowed:
                        continue
                    ok_args = False
                    break
                if not _bfcl_val_match(p_args[k], allowed):
                    ok_args = False
                    break
            # Reject unexpected extra args not in gt_args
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


def load_bfcl_tasks(n: int) -> list[dict]:
    repo = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
    tasks = []
    for fname in ["BFCL_v3_parallel_multiple.json", "BFCL_v3_live_parallel_multiple.json"]:
        qp = hf_hub_download(repo_id=repo, filename=fname, repo_type="dataset")
        ap = hf_hub_download(repo_id=repo, filename=f"possible_answer/{fname}", repo_type="dataset")
        qs = [json.loads(l) for l in Path(qp).read_text(encoding="utf-8").splitlines() if l.strip()]
        ans_map = {json.loads(l)["id"]: json.loads(l)["ground_truth"] for l in Path(ap).read_text(encoding="utf-8").splitlines() if l.strip()}
        for q in qs:
            qid = q["id"]
            if qid not in ans_map:
                continue
            msgs = q["question"][0]
            tools = [_bfcl_norm_schema(fn) for fn in q["function"]]
            tasks.append({
                "track": "tool_use_bfcl",
                "id": qid,
                "messages": msgs,
                "tools": tools,
                "ground_truth": ans_map[qid],
            })
            if len(tasks) >= n:
                return tasks
    return tasks


# ---------------------------------------------------------------------------
# Track 2: EE - Verilog / RTL (NVlabs/verilog-eval via iverilog + vvp)
# ---------------------------------------------------------------------------
def load_verilog_tasks(n: int) -> list[dict]:
    ve_dir = Path("/workspace/meter/verilog-eval")
    if not ve_dir.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/NVlabs/verilog-eval.git", str(ve_dir)], check=True)
    ds_dir = ve_dir / "dataset_spec-to-rtl"
    prompts = sorted(ds_dir.glob("*_prompt.txt"))
    tasks = []
    for pf in prompts:
        stem = pf.name.replace("_prompt.txt", "")
        test_f = ds_dir / f"{stem}_test.sv"
        ref_f = ds_dir / f"{stem}_ref.sv"
        if not test_f.exists() or not ref_f.exists():
            continue
        prompt_txt = pf.read_text(encoding="utf-8").strip()
        tasks.append({
            "track": "ee_verilog",
            "id": stem,
            "messages": [
                {"role": "system", "content": "You are an expert Verilog/SystemVerilog RTL engineer. Output only a single complete ```verilog ... ``` code block defining TopModule with exact port names and widths matching the specification."},
                {"role": "user", "content": prompt_txt},
            ],
            "tools": None,
            "test_sv": str(test_f),
            "ref_sv": str(ref_f),
        })
        if len(tasks) >= n:
            break
    return tasks


def grade_verilog(raw: str, test_sv: str, ref_sv: str) -> tuple[bool, str]:
    txt = extract_final_text(raw)
    code = extract_code_block(txt, ("systemverilog", "verilog", "sv"))
    if not code or "module" not in code:
        return False, "no_module"
    with tempfile.TemporaryDirectory() as td:
        dut_p = Path(td) / "dut.sv"
        sim_p = Path(td) / "sim.vvp"
        dut_p.write_text(code + "\n", encoding="utf-8")
        try:
            c = subprocess.run(
                ["iverilog", "-g2012", "-o", str(sim_p), test_sv, ref_sv, str(dut_p)],
                capture_output=True, text=True, timeout=10,
            )
            if c.returncode != 0:
                return False, "compile_error"
            r = subprocess.run(["vvp", str(sim_p)], capture_output=True, text=True, timeout=10)
            out = (r.stdout or "") + "\n" + (r.stderr or "")
            if r.returncode != 0:
                return False, "sim_error"
            m = re.search(r"Mismatches:\s*(\d+)\s+in\s+(\d+)", out)
            if m:
                mm = int(m.group(1))
                return (mm == 0), ("ok" if mm == 0 else f"mismatches_{mm}")
            if "no mismatches" in out.lower() or "passed" in out.lower():
                return True, "ok"
            return False, "sim_unknown"
        except subprocess.TimeoutExpired:
            return False, "timeout"


# ---------------------------------------------------------------------------
# Track 3: EE - Theory & Calculations (SuperGPQA EE subset)
# ---------------------------------------------------------------------------
def load_supergpqa_ee_tasks(n: int) -> list[dict]:
    ds = load_dataset("m-a-p/SuperGPQA", split="train")
    ee_keywords = ("electronic", "electrical", "circuit", "electromagnetic", "signal", "control", "semiconductor", "microelectronic", "communication", "power system")
    hard_first = []
    middle_rest = []
    for row in ds:
        field_str = f"{row.get('field', '')} {row.get('subfield', '')}".lower()
        if any(kw in field_str for kw in ee_keywords):
            opts = row["options"]
            letters = "ABCDEFGHIJ"
            opt_block = "\n".join(f"{letters[i]}. {o}" for i, o in enumerate(opts))
            item = {
                "track": "ee_theory_supergpqa",
                "id": row["uuid"],
                "difficulty": row.get("difficulty", ""),
                "field": f"{row.get('field', '')} / {row.get('subfield', '')}",
                "messages": [
                    {"role": "system", "content": "You are an expert electrical engineer. Solve the problem carefully and end your final answer with `Final Answer: X` where X is a single option letter (A-J)."},
                    {"role": "user", "content": f"{row['question']}\n\nOptions:\n{opt_block}\n\nProvide your final answer as `Final Answer: X`."},
                ],
                "tools": None,
                "answer_letter": str(row["answer_letter"]).strip().upper(),
            }
            if str(row.get("difficulty", "")).lower() == "hard":
                hard_first.append(item)
            else:
                middle_rest.append(item)
    return (hard_first + middle_rest)[:n]


def grade_supergpqa(raw: str, answer_letter: str) -> tuple[bool, str]:
    txt = extract_final_text(raw)
    if not txt:
        return False, "empty_final"
    m = re.search(r"Final Answer\s*[:\-]\s*\**([A-J])\b", txt, flags=re.IGNORECASE)
    if not m:
        m = re.search(r"(?:answer|option)\s+(?:is\s+)?\**\(?([A-J])\)?\**\b", txt[-250:], flags=re.IGNORECASE)
    if not m:
        # Standalone last capital letter A-J
        ms = re.findall(r"\b([A-J])\b", txt[-100:])
        pred = ms[-1] if ms else ""
    else:
        pred = m.group(1).upper()
    if not pred:
        return False, "no_letter"
    return (pred == answer_letter), ("ok" if pred == answer_letter else f"wrong_{pred}_vs_{answer_letter}")


# ---------------------------------------------------------------------------
# Track 4: Software - Real-Library Python (BigCodeBench v0.1.4)
# ---------------------------------------------------------------------------
def load_bigcodebench_tasks(n: int) -> list[dict]:
    # Prefer hard split if available, else v0.1.4
    try:
        ds = load_dataset("bigcode/bigcodebench-hard", split="v0.1.4")
    except Exception:
        ds = load_dataset("bigcode/bigcodebench", split="v0.1.4")
    tasks = []
    for row in ds:
        tasks.append({
            "track": "software_bigcodebench",
            "id": row["task_id"],
            "messages": [
                {"role": "system", "content": "You are an expert Python software engineer. Return a single complete ```python ... ``` code block containing all required imports and the implementation."},
                {"role": "user", "content": row["instruct_prompt"]},
            ],
            "tools": None,
            "test": row["test"],
        })
        if len(tasks) >= n:
            break
    return tasks


def grade_bigcodebench(raw: str, test_code: str) -> tuple[bool, str]:
    txt = extract_final_text(raw)
    code = extract_code_block(txt, ("python", "py"))
    if not code:
        return False, "no_code"
    with tempfile.TemporaryDirectory() as td:
        script_p = Path(td) / "run_test.py"
        harness = f"{code}\n\n{test_code}\n\nif __name__ == '__main__':\n    import unittest\n    unittest.main(verbosity=0)\n"
        script_p.write_text(harness, encoding="utf-8")
        try:
            r = subprocess.run(["python3", str(script_p)], capture_output=True, text=True, timeout=12, cwd=td)
            if r.returncode == 0:
                return True, "ok"
            err = (r.stderr or r.stdout or "")
            if "SyntaxError" in err:
                return False, "syntax_error"
            if "ModuleNotFoundError" in err or "ImportError" in err:
                return False, "import_error"
            return False, "test_fail"
        except subprocess.TimeoutExpired:
            return False, "timeout"


# ---------------------------------------------------------------------------
# Main runner (vLLM native NVFP4!)
# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    out_dir = Path("/workspace/meter")
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"model": MODEL_ID, "n_per_track": N_PER_TRACK, "k_samples": K_SAMPLES, "reasoning_effort": REASONING_EFFORT}

    try:
        print("=== [1/4] Loading Tokenizer & Building 4 Deterministic Eval Tracks ===", flush=True)
        tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)

        all_tasks: list[dict] = []
        loaders = [
            ("tool_use_bfcl", load_bfcl_tasks),
            ("ee_verilog", load_verilog_tasks),
            ("ee_theory_supergpqa", load_supergpqa_ee_tasks),
            ("software_bigcodebench", load_bigcodebench_tasks),
        ]
        for name, fn in loaders:
            t_load = time.time()
            try:
                items = fn(N_PER_TRACK)
                print(f"  Loaded {name:24s}: {len(items)} tasks ({time.time()-t_load:.1f}s)", flush=True)
                all_tasks.extend(items)
            except Exception as e:
                print(f"  FAILED loading {name}: {e}", flush=True)
                traceback.print_exc()

        # Render exact native Inkling-2-Mini prompts via chat_template.jinja
        prompts = []
        for task in all_tasks:
            kwargs = {"tokenize": False, "add_generation_prompt": True, "reasoning_effort": REASONING_EFFORT}
            if task["tools"]:
                kwargs["tools"] = task["tools"]
            p = tok.apply_chat_template(task["messages"], **kwargs)
            prompts.append(p)
        print(f"Prepared {len(prompts)} total prompts x {K_SAMPLES} samples = {len(prompts)*K_SAMPLES} generations", flush=True)

        print("\n=== [2/4] Launching vLLM (Native Inkling-2-Mini NVFP4/MXFP8) ===", flush=True)
        from vllm import LLM, SamplingParams
        llm = LLM(
            model=MODEL_ID,
            gpu_memory_utilization=0.90,
            max_model_len=8192,
            trust_remote_code=True,
        )
        end_tok_id = tok.convert_tokens_to_ids("<|content_model_end_sampling|>")
        stop_ids = [end_tok_id] if isinstance(end_tok_id, int) and end_tok_id >= 0 else None
        sp = SamplingParams(
            n=K_SAMPLES,
            temperature=0.6,
            top_p=0.95,
            max_tokens=MAX_TOKENS,
            skip_special_tokens=False,
            stop_token_ids=stop_ids,
        )

        print("\n=== [3/4] Running Batched Generation ===", flush=True)
        t_gen = time.time()
        outputs = llm.generate(prompts, sp)
        gen_s = time.time() - t_gen
        total_toks = sum(len(o.token_ids) for req in outputs for o in req.outputs)
        print(f"Generated {len(outputs)*K_SAMPLES} samples ({total_toks} tokens) in {gen_s:.1f}s ({total_toks/max(gen_s,1):.1f} tok/s)", flush=True)
        report["gen_stats"] = {"elapsed_s": round(gen_s, 1), "total_tokens": total_toks, "tok_per_s": round(total_toks / max(gen_s, 1), 1)}

        print("\n=== [4/4] Grading All Samples Deterministically ===", flush=True)
        track_stats: dict[str, dict] = {}
        details_path = out_dir / "resolution_meter_details.jsonl"
        with details_path.open("w", encoding="utf-8") as df:
            for task, req_out in zip(all_tasks, outputs):
                tr = task["track"]
                st = track_stats.setdefault(tr, {
                    "n_tasks": 0, "pass1_sum": 0.0, "pass4_sum": 0.0,
                    "all_pass": 0, "all_fail": 0, "mixed_gap_tasks": 0,
                    "fail_reasons": {}, "truncated": 0,
                })
                c_pass = 0
                sample_results = []
                for o in req_out.outputs:
                    raw = o.text
                    if o.finish_reason == "length":
                        st["truncated"] += 1
                    if tr == "tool_use_bfcl":
                        ok, reason = grade_bfcl(raw, task["ground_truth"])
                    elif tr == "ee_verilog":
                        ok, reason = grade_verilog(raw, task["test_sv"], task["ref_sv"])
                    elif tr == "ee_theory_supergpqa":
                        ok, reason = grade_supergpqa(raw, task["answer_letter"])
                    else:
                        ok, reason = grade_bigcodebench(raw, task["test"])
                    if ok:
                        c_pass += 1
                    else:
                        st["fail_reasons"][reason] = st["fail_reasons"].get(reason, 0) + 1
                    sample_results.append({"ok": ok, "reason": reason, "finish": o.finish_reason, "toks": len(o.token_ids)})

                p1 = pass_at_k(K_SAMPLES, c_pass, 1)
                p4 = pass_at_k(K_SAMPLES, c_pass, K_SAMPLES)
                st["n_tasks"] += 1
                st["pass1_sum"] += p1
                st["pass4_sum"] += p4
                if c_pass == K_SAMPLES:
                    st["all_pass"] += 1
                elif c_pass == 0:
                    st["all_fail"] += 1
                else:
                    st["mixed_gap_tasks"] += 1

                df.write(json.dumps({
                    "track": tr, "id": task["id"], "c_pass": c_pass, "k": K_SAMPLES,
                    "pass1": round(p1, 4), "pass4": round(p4, 4), "samples": sample_results,
                }) + "\n")

        summary = {}
        print("\n================= RESOLUTION METER SUMMARY =================", flush=True)
        for tr, st in track_stats.items():
            n_t = max(st["n_tasks"], 1)
            p1 = 100.0 * st["pass1_sum"] / n_t
            p4 = 100.0 * st["pass4_sum"] / n_t
            gap = p4 - p1
            top_reasons = sorted(st["fail_reasons"].items(), key=lambda x: -x[1])[:5]
            summary[tr] = {
                "n_tasks": st["n_tasks"],
                "pass_at_1_pct": round(p1, 2),
                "pass_at_4_pct": round(p4, 2),
                "resolution_gap_pct": round(gap, 2),
                "all_pass": st["all_pass"],
                "mixed_solvable": st["mixed_gap_tasks"],
                "all_fail": st["all_fail"],
                "truncated_samples": st["truncated"],
                "top_fail_reasons": top_reasons,
            }
            print(
                f"  {tr:24s} | n={st['n_tasks']:2d} | pass@1={p1:5.1f}% | pass@4={p4:5.1f}% | GAP=+{gap:4.1f}% | "
                f"all_pass={st['all_pass']} mixed={st['mixed_gap_tasks']} all_fail={st['all_fail']} trunc={st['truncated']}",
                flush=True,
            )
            print(f"    top_fails: {top_reasons}", flush=True)
        report["tracks"] = summary
    except Exception as e:
        tb = traceback.format_exc()
        print("RESOLUTION METER FAILED:\n", tb, flush=True)
        report["error"] = f"{type(e).__name__}: {e}"
        report["trace"] = tb[-3000:]

    report["elapsed_s"] = round(time.time() - t0, 1)
    out_p = out_dir / "resolution_meter_report.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nALL DONE in {report['elapsed_s']}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
