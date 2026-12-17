r"""
Stage 2 (Qwen4-35B-A3B Plato's Key): Single-Load DeepSeek-V4.1-Flash-1017 Harvest +
3-Depth [L6, L13, L19] (d=5120 -> PCA-256) Hidden-State Extraction across the 4
empirically proven Qwen4-35B-A3B Resolution Meter gap tracks:

  1. LiveCodeBench v6 (hard/medium train split [64:360], stdin/stdout graded)
  2. BigCodeBench-Hard (train split [64:148] + extra non-eval BCB, Linux unittest graded)
  3. VerilogEval spec-to-rtl (train split [64:156], iverilog -g2012 + vvp graded)
  4. BFCL Parallel / Multiple (train split disjoint from eval[:64], AST graded)

All train splits are STRICTLY DISJOINT from the 64-task held-out eval slices in
`qwen4_resolution_meter.py`. Uses Gate-A-verified `UniversalPlatoHookExt` inside
ONE vLLM engine (zero reload!) and applies strict anti-spiral CoT hygiene
(`think <= 3500 chars`, concise-winner selection across k=2).
"""

from __future__ import annotations

import base64
import json
import os
import pickle
import re
import subprocess
import sys
import tempfile
import time
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

TEACHER_ID = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
WORK_DIR = Path("/workspace/qwen4_stage2")
HOOK_LAYERS = [6, 13, 19]
PCA_DIM = 256
MAX_ANCHORS_PER_EX = 24
MAX_THINK_CHARS = 3500


def parse_ds41_output(raw: str) -> tuple[str, str]:
    s = raw.replace("<｜end▁of▁sentence｜>", "").strip()
    if "</think>" in s:
        think, ans = s.split("</think>", 1)
        think = think.replace("<think>", "").strip()
        return think, ans.strip()
    return "", s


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


def is_clean_think(think: str) -> bool:
    if len(think) > MAX_THINK_CHARS:
        return False
    low = think.lower()
    if low.count("wait,") >= 5 or low.count("actually, wait") >= 3:
        return False
    return True


# ---------------------------------------------------------------------------
# Strictly Disjoint Train Dataset Loaders (eval = [:64], train = [64:])
# ---------------------------------------------------------------------------
def load_lcb_train(start: int = 64, end: int = 360) -> list[dict[str, Any]]:
    rows = []
    for fn in ("test5.jsonl", "test6.jsonl"):
        try:
            p = hf_hub_download(repo_id="livecodebench/code_generation_lite", filename=fn, repo_type="dataset")
            for ln in Path(p).read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    rows.append(json.loads(ln))
        except Exception:
            pass

    def diff_rank(r):
        d = str(r.get("difficulty", "")).lower()
        return 0 if d == "hard" else (1 if d == "medium" else 2)

    rows.sort(key=diff_rank)
    all_valid = []
    for row in rows:
        tests = []
        raw_pub = row.get("public_test_cases")
        if isinstance(raw_pub, str) and raw_pub.strip():
            try:
                tests.extend(json.loads(raw_pub))
            except Exception:
                pass
        raw_priv = row.get("private_test_cases")
        if isinstance(raw_priv, str) and raw_priv.strip():
            try:
                tests.extend(json.loads(raw_priv))
            except Exception:
                try:
                    dec = pickle.loads(zlib.decompress(base64.b64decode(raw_priv.encode("utf-8"))))
                    if isinstance(dec, str):
                        dec = json.loads(dec)
                    if isinstance(dec, list):
                        tests.extend(dec)
                except Exception:
                    pass
        stdin_tests = [t for t in tests if isinstance(t, dict) and t.get("testtype") == "stdin" and "input" in t and "output" in t]
        if len(stdin_tests) < 2:
            continue
        all_valid.append({
            "track": "competitive_lcb_v6",
            "id": row.get("question_id") or row.get("question_title") or f"lcb_{len(all_valid)}",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a competitive programming grandmaster. Think concisely (under 400 words) "
                        "without repeating yourself, then write a complete, fast Python 3 solution reading from "
                        "standard input and printing to standard output inside a single ```python ... ``` code block."
                    ),
                },
                {"role": "user", "content": row["question_content"]},
            ],
            "stdin_tests": stdin_tests[:12],
        })
    return all_valid[start:end]


def load_bcb_train(eval_n: int = 64) -> list[dict[str, Any]]:
    ds_hard = load_dataset("bigcode/bigcodebench-hard", split="v0.1.4")
    eval_ids = set()
    tasks = []
    for idx, row in enumerate(ds_hard):
        if idx < eval_n:
            eval_ids.add(row["task_id"])
            continue
        tasks.append({
            "track": "software_bigcodebench_hard",
            "id": row["task_id"],
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are an expert Python engineer. Think concisely (under 400 words), then return a single "
                        "complete ```python ... ``` code block implementing the requested function with all required imports."
                    ),
                },
                {"role": "user", "content": row["instruct_prompt"]},
            ],
            "test": row["test"],
        })
    # Add 120 extra non-eval BigCodeBench tasks for richer library coverage
    ds_full = load_dataset("bigcode/bigcodebench", split="v0.1.4")
    extra = 0
    for row in ds_full:
        tid = row["task_id"]
        if tid in eval_ids or any(t["id"] == tid for t in tasks):
            continue
        tasks.append({
            "track": "software_bigcodebench_hard",
            "id": tid,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are an expert Python engineer. Think concisely (under 400 words), then return a single "
                        "complete ```python ... ``` code block implementing the requested function with all required imports."
                    ),
                },
                {"role": "user", "content": row["instruct_prompt"]},
            ],
            "test": row["test"],
        })
        extra += 1
        if extra >= 120:
            break
    return tasks


def load_verilog_train(eval_n: int = 64) -> list[dict[str, Any]]:
    ve_dir = WORK_DIR / "verilog-eval"
    if not ve_dir.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/NVlabs/verilog-eval.git", str(ve_dir)], check=True)
    ds_dir = ve_dir / "dataset_spec-to-rtl"
    all_v = []
    for pf in sorted(ds_dir.glob("*_prompt.txt")):
        stem = pf.name.replace("_prompt.txt", "")
        tf, rf = ds_dir / f"{stem}_test.sv", ds_dir / f"{stem}_ref.sv"
        if not tf.exists() or not rf.exists():
            continue
        all_v.append({
            "track": "ee_verilog",
            "id": stem,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are an expert Verilog/SystemVerilog RTL engineer. Think concisely (under 300 words), "
                        "then output only a single complete ```verilog ... ``` code block defining TopModule with "
                        "exact port names and widths matching the specification."
                    ),
                },
                {"role": "user", "content": pf.read_text(encoding="utf-8").strip()},
            ],
            "test_sv": str(tf),
            "ref_sv": str(rf),
        })
    return all_v[eval_n:]


def _bfcl_norm_schema(fn: dict) -> dict:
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


def load_bfcl_train(eval_n: int = 64, max_train: int = 240) -> list[dict[str, Any]]:
    repo = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
    eval_ids = set()
    train_items = []
    for fname in ["BFCL_v3_parallel_multiple.json", "BFCL_v3_live_parallel_multiple.json", "BFCL_v3_parallel.json"]:
        qp = hf_hub_download(repo_id=repo, filename=fname, repo_type="dataset")
        ap = hf_hub_download(repo_id=repo, filename=f"possible_answer/{fname}", repo_type="dataset")
        qs = [json.loads(l) for l in Path(qp).read_text(encoding="utf-8").splitlines() if l.strip()]
        ans_map = {json.loads(l)["id"]: json.loads(l)["ground_truth"] for l in Path(ap).read_text(encoding="utf-8").splitlines() if l.strip()}
        for q in qs:
            qid = q["id"]
            if qid not in ans_map:
                continue
            if len(eval_ids) < eval_n and fname != "BFCL_v3_parallel.json":
                eval_ids.add(qid)
                continue
            tools = [_bfcl_norm_schema(fn) for fn in q["function"]]
            tools_txt = "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
            msgs = list(q["question"][0])
            sys_prompt = (
                "You are a precise function-calling assistant. Call ALL required functions in parallel if multiple "
                "items or queries are asked. Output function calls strictly as a JSON array inside ```json ... ``` "
                "of objects [{\"name\": \"...\", \"arguments\": {...}}, ...].\n\nAvailable tools:\n" + tools_txt
            )
            full_msgs = [{"role": "system", "content": sys_prompt}] + msgs
            train_items.append({
                "track": "tool_use_bfcl",
                "id": qid,
                "messages": msgs,
                "ds_messages": full_msgs,
                "tools": tools,
                "ground_truth": ans_map[qid],
            })
            if len(train_items) >= max_train:
                return train_items
    return train_items


# ---------------------------------------------------------------------------
# Deterministic Graders
# ---------------------------------------------------------------------------
def _bfcl_val_match(pred: Any, allowed_list: list[Any]) -> bool:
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
            if all(_bfcl_val_match(p, [c]) for p, c in zip(pred, cand)):
                return True
    return False


def parse_bfcl_json_calls(ans: str) -> list[dict]:
    blk = extract_code_block(ans, ("json",))
    for cand in (blk, ans.strip()):
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict) and "name" in obj:
                obj = [obj]
            if isinstance(obj, list):
                out = []
                for x in obj:
                    if isinstance(x, dict) and "name" in x:
                        out.append({"name": x["name"], "arguments": x.get("arguments", x.get("args", {}))})
                if out:
                    return out
        except Exception:
            pass
    return []


def grade_bfcl_ans(ans: str, gt: list[dict]) -> tuple[bool, str, list[dict]]:
    calls = parse_bfcl_json_calls(ans)
    if not calls:
        return False, "no_tool_call", []
    if len(calls) != len(gt):
        return False, f"call_count_{len(calls)}_vs_{len(gt)}", calls
    used = [False] * len(calls)
    for gt_item in gt:
        gt_name, gt_args = next(iter(gt_item.items()))
        matched = False
        for i, c in enumerate(calls):
            if used[i] or c["name"] != gt_name:
                continue
            p_args = c.get("arguments", {})
            if not isinstance(p_args, dict):
                continue
            ok_args = True
            for k, allowed in gt_args.items():
                if k not in p_args:
                    if "" in allowed or None in allowed:
                        continue
                    ok_args = False
                    break
                if not _bfcl_val_match(p_args[k], allowed):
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
            return False, f"mismatch:{gt_name}", calls
    return True, "ok", calls


def format_qwen4_tool_calls(calls: list[dict]) -> str:
    """Exact Qwen4 native <tool_call><function=NAME><parameter=K>V</parameter></function></tool_call> format."""
    parts = []
    for c in calls:
        lines = [f"<tool_call>\n<function={c['name']}>"]
        args = c.get("arguments") or {}
        if isinstance(args, dict):
            for k, v in args.items():
                v_str = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
                lines.append(f"<parameter={k}>\n{v_str}\n</parameter>")
        lines.append("</function>\n</tool_call>")
        parts.append("\n".join(lines))
    return "\n".join(parts)


def grade_item(args: tuple[str, dict[str, Any]]) -> tuple[bool, str, Any]:
    ans, item = args
    tr = item["track"]
    if not ans:
        return False, "empty", None
    if tr == "tool_use_bfcl":
        ok, reason, calls = grade_bfcl_ans(ans, item["ground_truth"])
        return ok, reason, calls
    if tr == "software_bigcodebench_hard":
        code = extract_code_block(ans, ("python", "py"))
        if not code:
            return False, "no_code", None
        script = (
            "import matplotlib\nmatplotlib.use('Agg')\n"
            + code + "\n\n" + item["test"] + "\n\n"
            "import unittest\n"
            "suite = unittest.defaultTestLoader.loadTestsFromModule(__import__('__main__'))\n"
            "res = unittest.TextTestRunner(verbosity=0).run(suite)\n"
            "raise SystemExit(0 if res.wasSuccessful() else 1)\n"
        )
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(script)
            p = tf.name
        try:
            r = subprocess.run([sys.executable, p], capture_output=True, text=True, timeout=15, env={**os.environ, "MPLBACKEND": "Agg"})
            return (r.returncode == 0), ("ok" if r.returncode == 0 else "test_fail"), None
        except subprocess.TimeoutExpired:
            return False, "timeout", None
        finally:
            try:
                os.remove(p)
            except OSError:
                pass
    if tr == "competitive_lcb_v6":
        code = extract_code_block(ans, ("python", "py"))
        if not code:
            return False, "no_code", None
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(code + "\n")
            p = tf.name
        try:
            for t in item["stdin_tests"]:
                try:
                    r = subprocess.run([sys.executable, p], input=str(t["input"]), capture_output=True, text=True, timeout=4.0)
                except subprocess.TimeoutExpired:
                    return False, "timeout", None
                if r.returncode != 0:
                    return False, "runtime_error", None
                got = [ln.rstrip() for ln in (r.stdout or "").strip().splitlines()]
                exp = [ln.rstrip() for ln in str(t["output"]).strip().splitlines()]
                if got != exp:
                    return False, "wrong_answer", None
            return True, "ok", None
        finally:
            try:
                os.remove(p)
            except OSError:
                pass
    if tr == "ee_verilog":
        code = extract_code_block(ans, ("systemverilog", "verilog", "sv"))
        if not code or "module" not in code:
            return False, "no_module", None
        with tempfile.TemporaryDirectory() as td:
            dut_p, sim_p = Path(td) / "dut.sv", Path(td) / "sim.vvp"
            dut_p.write_text(code + "\n", encoding="utf-8")
            try:
                c = subprocess.run(["iverilog", "-g2012", "-o", str(sim_p), item["test_sv"], item["ref_sv"], str(dut_p)], capture_output=True, text=True, timeout=10)
                if c.returncode != 0:
                    return False, "compile_error", None
                r = subprocess.run(["vvp", str(sim_p)], capture_output=True, text=True, timeout=10)
                out = (r.stdout or "") + "\n" + (r.stderr or "")
                m = re.search(r"Mismatches:\s*(\d+)\s+in\s+(\d+)", out)
                if m:
                    return (int(m.group(1)) == 0), ("ok" if int(m.group(1)) == 0 else "mismatch"), None
                return ("no mismatches" in out.lower() or "passed" in out.lower()), "ok", None
            except subprocess.TimeoutExpired:
                return False, "timeout", None
    return False, "unknown_track", None


def main() -> int:
    t0 = time.time()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "0"
    os.environ["PYTHONPATH"] = f"{WORK_DIR}:{os.environ.get('PYTHONPATH', '')}"
    if str(WORK_DIR) not in sys.path:
        sys.path.insert(0, str(WORK_DIR))

    n_gpus = torch.cuda.device_count()
    print(f"=== [1/4] Qwen4 Stage 2 Harvest: {TEACHER_ID} on {n_gpus}x {torch.cuda.get_device_name(0)} ===", flush=True)

    # Pre-flight contract check BEFORE spending 20m loading 510 GB of weights!
    from vllm_universal_hook import UniversalPlatoHookExt
    for req_rpc in ("plato_install_wrappers", "plato_start_capture", "plato_finish_anchors", "plato_save_pca"):
        assert hasattr(UniversalPlatoHookExt, req_rpc), f"Missing hook RPC method: {req_rpc}"
    print("Pre-flight hook contract check PASS (all 4 RPC methods verified).", flush=True)

    tasks: list[dict[str, Any]] = []
    lcb = load_lcb_train(64, 340)
    bcb = load_bcb_train(64)
    ve = load_verilog_train(64)
    bfcl = load_bfcl_train(64, 220)
    tasks.extend(lcb)
    tasks.extend(bcb)
    tasks.extend(ve)
    tasks.extend(bfcl)
    print(f"Loaded strictly disjoint train tasks: LCB={len(lcb)}, BCB={len(bcb)}, Verilog={len(ve)}, BFCL={len(bfcl)} -> TOTAL={len(tasks)}", flush=True)

    ds_tok = AutoTokenizer.from_pretrained(TEACHER_ID, use_fast=True)
    ds_prompts = []
    for it in tasks:
        msgs = it.get("ds_messages", it["messages"])
        p = ds_tok.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            thinking_mode="thinking",
            reasoning_effort="medium",
        )
        ds_prompts.append(p)

    import psutil
    avail_ram_gb = psutil.virtual_memory().available / (1024 ** 3)
    need_ram_gb = 98.0 * n_gpus + 80.0
    engram_cfg = {"cpu_offload": True, "disk_offload": avail_ram_gb < need_ram_gb}
    print(f"\n=== [2/4] Launching vLLM ({TEACHER_ID}, TP={n_gpus}, avail_ram={avail_ram_gb:.1f} GiB -> engram_config={engram_cfg}) ===", flush=True)

    import dataclasses
    from vllm.engine.arg_utils import EngineArgs
    ea_fields = {f.name for f in dataclasses.fields(EngineArgs)}
    llm_kwargs: dict[str, Any] = dict(
        model=TEACHER_ID,
        tensor_parallel_size=n_gpus,
        gpu_memory_utilization=0.92,
        max_model_len=6144,
        trust_remote_code=True,
        enforce_eager=True,
        enable_prefix_caching=False,
        engram_config=engram_cfg,
        worker_extension_cls="vllm_universal_hook.UniversalPlatoHookExt",
    )
    if "disable_flashinfer_autotune" in ea_fields:
        llm_kwargs["disable_flashinfer_autotune"] = True
        print("Enabling disable_flashinfer_autotune=True (saves ~15m startup).", flush=True)
    llm = LLM(**llm_kwargs)

    print(f"\n=== [3/4] Phase A: Generating & Verifying {len(tasks)} tasks x k=2 ===", flush=True)
    t_gen = time.time()
    sp_gen = SamplingParams(n=2, temperature=0.6, top_p=0.95, max_tokens=2800, skip_special_tokens=False)
    outputs = llm.generate(ds_prompts, sp_gen)
    gen_s = time.time() - t_gen
    tot_toks = sum(len(o.token_ids) for req in outputs for o in req.outputs)
    print(f"Phase A generated {len(outputs)*2} samples ({tot_toks:,} toks) in {gen_s:.1f}s ({tot_toks/max(gen_s,1):.1f} tok/s)", flush=True)

    parsed_pairs = []
    flat_inputs = []
    for it, req in zip(tasks, outputs):
        s_list = []
        for o in req.outputs:
            think, ans = parse_ds41_output(o.text)
            s_list.append((o, think, ans))
            flat_inputs.append((ans if o.finish_reason != "length" else "", it))
        parsed_pairs.append(s_list)

    with ProcessPoolExecutor(max_workers=16) as ex:
        flat_grades = list(ex.map(grade_item, flat_inputs))

    verified = []
    stats_by_track: dict[str, Counter] = {}
    for idx, (it, ds_p, s_list) in enumerate(zip(tasks, ds_prompts, parsed_pairs)):
        tr = it["track"]
        st = stats_by_track.setdefault(tr, Counter())
        st["total"] += 1
        g0, g1 = flat_grades[2 * idx], flat_grades[2 * idx + 1]
        passing = []
        for g, s in ((g0, s_list[0]), (g1, s_list[1])):
            if g[0]:
                passing.append((s, g[2]))
        if not passing:
            st[f"fail:{g0[1]}"] += 1
            continue
        st["verified"] += 1
        # Concise-winner selection: prefer hygiene-clean think <= MAX_THINK_CHARS, then shortest token count!
        clean = [p for p in passing if is_clean_think(p[0][1])]
        if not clean:
            st["dropped_long_think"] += 1
            continue
        chosen_s, extra_data = min(clean, key=lambda p: len(p[0][0].token_ids))
        o, think, ans = chosen_s
        st["clean_kept"] += 1

        if tr == "tool_use_bfcl":
            qwen4_ans = format_qwen4_tool_calls(extra_data)
        else:
            qwen4_ans = ans
        qwen4_comp = (f"<think>\n{think}\n</think>\n" if think else "") + qwen4_ans

        verified.append({
            "id": it["id"],
            "track": tr,
            "messages": it["messages"],
            "tools": it.get("tools"),
            "ds_prompt": ds_p,
            "ds_raw_completion": o.text,
            "think": think,
            "answer": qwen4_ans,
            "completion_text": qwen4_comp,
            "think_chars": len(think),
        })

    print("\n=== PHASE A VERIFIED CLEAN SUMMARY ===")
    for tr, st in stats_by_track.items():
        print(f"  {tr:28s}: {dict(st)}", flush=True)
    print(f"TOTAL CLEAN VERIFIED FOR PHASE B: {len(verified)}", flush=True)
    # Checkpoint Phase A verified solves immediately before Phase B!
    (WORK_DIR / "qwen4_ds41_phaseA_verified.jsonl").write_text(
        "\n".join(json.dumps(x) for x in verified) + "\n", encoding="utf-8"
    )

    # Phase B: Extract 3-depth [L6, L13, L19] hidden states inside the SAME vLLM engine!
    print(f"\n=== [4/4] Phase B: Extracting DeepSeek-V4.1 3-Depth Hidden States (layers={HOOK_LAYERS}) ===", flush=True)
    t_ext = time.time()
    inst = llm.collective_rpc("plato_install_wrappers", args=(HOOK_LAYERS,))
    r0_inst = next((x for x in inst if isinstance(x, dict) and x.get("rank0")), {})
    print("Wrapper install (rank 0):", r0_inst, flush=True)

    sp_prefill = SamplingParams(n=1, temperature=0.0, max_tokens=1, skip_special_tokens=False)
    aligned_rows = []
    ok_count = 0
    total_anchors = 0
    first_diag = None

    for ex_i, ex in enumerate(verified):
        ds_p = ex["ds_prompt"]
        ds_comp = ex["ds_raw_completion"].replace("<｜end▁of▁sentence｜>", "")
        ds_full = ds_p + ds_comp

        ds_p_ids = ds_tok(ds_p, add_special_tokens=False)["input_ids"]
        ds_ids = ds_tok(ds_full, add_special_tokens=False, truncation=True, max_length=6144)["input_ids"]
        comp_start = min(len(ds_p_ids), len(ds_ids) - 1)
        comp_len = len(ds_ids) - comp_start
        if comp_len < 8:
            continue

        n_anc = min(MAX_ANCHORS_PER_EX, max(6, comp_len // 16))
        rel_positions = np.linspace(0.05, 0.95, n_anc).tolist()
        ds_positions = sorted({min(len(ds_ids) - 1, comp_start + int(rp * (comp_len - 1))) for rp in rel_positions})
        actual_rels = [round((pos - comp_start) / max(1, comp_len - 1), 5) for pos in ds_positions]

        llm.collective_rpc("plato_start_capture")
        _ = llm.generate([{"prompt_token_ids": ds_ids}], sp_prefill, use_tqdm=False)
        res_list = llm.collective_rpc("plato_finish_anchors", args=(ex_i, len(ds_ids), ds_positions))
        r0 = next((x for x in res_list if isinstance(x, dict) and x.get("rank0")), {})
        if first_diag is None:
            first_diag = r0
            print("First extraction diag:", first_diag, flush=True)
        if not r0.get("ok"):
            continue

        row_out = {
            "id": ex["id"],
            "track": ex["track"],
            "messages": ex["messages"],
            "tools": ex["tools"],
            "completion_text": ex["completion_text"],
            "think_chars": ex["think_chars"],
            "rel_positions": actual_rels,
            "n_anchors": len(ds_positions),
        }
        aligned_rows.append(row_out)
        ok_count += 1
        total_anchors += len(ds_positions)
        if ok_count % 50 == 0 or ex_i + 1 == len(verified):
            print(f"  Phase B extracted {ok_count}/{len(verified)} examples ({total_anchors:,} anchors, {time.time()-t_ext:.1f}s)", flush=True)

    npz_path = str(WORK_DIR / "qwen4_ds41_3depth_anchors.npz")
    pca_res = llm.collective_rpc("plato_save_pca", args=(npz_path, PCA_DIM))
    r0_pca = next((x for x in pca_res if isinstance(x, dict) and x.get("rank0")), {})
    print("PCA summary:", r0_pca, flush=True)

    (WORK_DIR / "qwen4_ds41_verified.jsonl").write_text("\n".join(json.dumps(x) for x in aligned_rows) + "\n", encoding="utf-8")
    (WORK_DIR / "qwen4_ds41_aligned_meta.json").write_text(json.dumps({"teacher": TEACHER_ID, "layers": HOOK_LAYERS, "examples": aligned_rows}, indent=2), encoding="utf-8")
    summary = {
        "teacher": TEACHER_ID,
        "n_gpus": n_gpus,
        "gpu": torch.cuda.get_device_name(0),
        "elapsed_s": round(time.time() - t0, 1),
        "gen_s": round(gen_s, 1),
        "extract_s": round(time.time() - t_ext, 1),
        "stats_by_track": {k: dict(v) for k, v in stats_by_track.items()},
        "aligned_examples": ok_count,
        "total_anchors": total_anchors,
        "pca": r0_pca,
    }
    (WORK_DIR / "qwen4_ds41_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== STAGE 2 COMPLETE ===")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
