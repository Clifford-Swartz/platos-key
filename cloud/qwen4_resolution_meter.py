r"""
5-Track Empirical Resolution Meter for Qwen/Qwen4-35B-A3B on RunPod (vLLM OpenAI API).

Measures exact pass@1, pass@k, Resolution Gap (pass@k - pass@1), truncation rate,
mean tokens, and top failure modes across 5 verifiable domains:
  1. tool_use_bfcl        : 64 BFCL parallel/multiple tasks (k=4, native Qwen4 tool parser)
  2. software_bigcodebench: 64 BigCodeBench-Hard real-library tasks (k=4, Linux unittest)
  3. competitive_lcb_v6   : 64 LiveCodeBench v6 OOD tasks (k=4, real stdin/stdout execution)
  4. ee_verilog           : 64 NVlabs/verilog-eval spec-to-rtl tasks (k=4, iverilog + vvp)
  5. agentic_swe_multiturn: 30 multi-file buggy repos (k=2, live multi-turn tool loop <=10 turns)

Saves:
  - /workspace/qwen4_meter/qwen4_meter_report.json
  - /workspace/qwen4_meter/qwen4_meter_hard_negatives.jsonl
  - /workspace/qwen4_meter/qwen4_meter_self_replay.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

from datasets import load_dataset
from huggingface_hub import hf_hub_download

API_BASE = "http://127.0.0.1:8000/v1"
MODEL_ID = "Qwen/Qwen4-35B-A3B-FP8"
OUT_DIR = Path("/workspace/qwen4_meter")


def pass_at_k(n: int, c: int, k: int) -> float:
    if n < k:
        k = n
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def chat_call(
    messages: list[dict],
    *,
    tools: list[dict] | None = None,
    temperature: float = 0.6,
    max_tokens: int = 4096,
    reasoning_effort: str = "high",
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": MODEL_ID,
        "messages": messages,
        "temperature": temperature,
        "top_p": 0.95 if temperature > 0 else 1.0,
        "max_tokens": max_tokens,
        "reasoning_effort": reasoning_effort,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    req = urllib.request.Request(
        API_BASE + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                data = json.loads(r.read().decode("utf-8"))
            ch = data["choices"][0]
            msg = ch["message"]
            usage = data.get("usage") or {}
            return {
                "content": msg.get("content") or "",
                "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
                "tool_calls": msg.get("tool_calls") or [],
                "finish_reason": ch.get("finish_reason") or "stop",
                "completion_tokens": int(usage.get("completion_tokens") or 0),
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            }
        except Exception as e:
            if attempt == 2:
                return {
                    "content": "",
                    "reasoning": "",
                    "tool_calls": [],
                    "finish_reason": f"api_err:{type(e).__name__}",
                    "completion_tokens": 0,
                    "prompt_tokens": 0,
                }
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError("unreachable")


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
# Track 1: BFCL Parallel / Multiple Tool Use
# ---------------------------------------------------------------------------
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


def grade_bfcl_response(resp: dict, ground_truth: list[dict]) -> tuple[bool, str]:
    raw_tcs = resp.get("tool_calls") or []
    calls = []
    for tc in raw_tcs:
        fn = tc.get("function") or {}
        name = fn.get("name", "")
        raw_args = fn.get("arguments", "{}")
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
        except Exception:
            args = {}
        if name:
            calls.append({"name": name, "args": args})
    if not calls:
        return False, "no_tool_call"
    if len(calls) != len(ground_truth):
        return False, f"call_count_{len(calls)}_vs_{len(ground_truth)}"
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
            return False, f"arg_or_name_mismatch:{gt_name}"
    return True, "ok"


def load_bfcl_tasks(n: int = 64) -> list[dict]:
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
            tasks.append({
                "track": "tool_use_bfcl",
                "id": qid,
                "messages": q["question"][0],
                "tools": [_bfcl_norm_schema(fn) for fn in q["function"]],
                "ground_truth": ans_map[qid],
            })
            if len(tasks) >= n:
                return tasks
    return tasks


# ---------------------------------------------------------------------------
# Track 2: BigCodeBench-Hard (real-library Python)
# ---------------------------------------------------------------------------
def load_bcb_hard_tasks(n: int = 64) -> list[dict]:
    ds = load_dataset("bigcode/bigcodebench-hard", split="v0.1.4")
    tasks = []
    for row in ds:
        tasks.append({
            "track": "software_bigcodebench_hard",
            "id": row["task_id"],
            "messages": [
                {"role": "system", "content": "You are an expert Python engineer. Return a single complete ```python ... ``` code block implementing the requested function with all required imports."},
                {"role": "user", "content": row["instruct_prompt"]},
            ],
            "tools": None,
            "test": row["test"],
        })
        if len(tasks) >= n:
            break
    return tasks


def grade_bcb(args: tuple[str, str]) -> tuple[bool, str]:
    content, test_code = args
    code = extract_code_block(content, ("python", "py"))
    if not code:
        return False, "no_code"
    script = (
        "import matplotlib\nmatplotlib.use('Agg')\n"
        + code + "\n\n" + test_code + "\n\n"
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
        if r.returncode == 0:
            return True, "ok"
        err = (r.stderr or r.stdout or "")
        if "ModuleNotFoundError" in err or "ImportError" in err:
            return False, "import_error"
        if "SyntaxError" in err or "IndentationError" in err:
            return False, "syntax_error"
        return False, "test_fail"
    except subprocess.TimeoutExpired:
        return False, "timeout"
    finally:
        try:
            os.remove(p)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Track 3: LiveCodeBench v6 OOD (competitive stdin/stdout coding)
# ---------------------------------------------------------------------------
def load_lcb_tasks(n: int = 64) -> list[dict]:
    import base64, pickle, zlib
    files = ["test5.jsonl", "test6.jsonl"]
    rows = []
    for fn in files:
        try:
            p = hf_hub_download(repo_id="livecodebench/code_generation_lite", filename=fn, repo_type="dataset")
            for line in Path(p).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rows.append(json.loads(line))
        except Exception:
            pass
    # Prefer hard & medium stdin problems
    def diff_rank(r):
        d = str(r.get("difficulty", "")).lower()
        return 0 if d == "hard" else (1 if d == "medium" else 2)
    rows.sort(key=diff_rank)
    tasks = []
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
        tasks.append({
            "track": "competitive_lcb_v6",
            "id": row.get("question_id") or row.get("question_title") or f"lcb_{len(tasks)}",
            "difficulty": row.get("difficulty", ""),
            "messages": [
                {"role": "system", "content": "You are a competitive programming grandmaster. Write a complete, fast Python 3 solution reading from standard input and printing to standard output inside a single ```python ... ``` code block."},
                {"role": "user", "content": row["question_content"]},
            ],
            "tools": None,
            "stdin_tests": stdin_tests[:12],
        })
        if len(tasks) >= n:
            break
    return tasks


def grade_lcb(args: tuple[str, list[dict]]) -> tuple[bool, str]:
    content, tests = args
    code = extract_code_block(content, ("python", "py"))
    if not code:
        return False, "no_code"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(code + "\n")
        p = tf.name
    try:
        for t in tests:
            try:
                r = subprocess.run([sys.executable, p], input=str(t["input"]), capture_output=True, text=True, timeout=4.0)
            except subprocess.TimeoutExpired:
                return False, "timeout"
            if r.returncode != 0:
                err = r.stderr or ""
                if "SyntaxError" in err:
                    return False, "syntax_error"
                return False, "runtime_error"
            got = [ln.rstrip() for ln in (r.stdout or "").strip().splitlines()]
            exp = [ln.rstrip() for ln in str(t["output"]).strip().splitlines()]
            if got != exp:
                return False, "wrong_answer"
        return True, "ok"
    finally:
        try:
            os.remove(p)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Track 4: VerilogEval (NVlabs/verilog-eval via iverilog + vvp)
# ---------------------------------------------------------------------------
def load_verilog_tasks(n: int = 64) -> list[dict]:
    ve_dir = OUT_DIR / "verilog-eval"
    if not ve_dir.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/NVlabs/verilog-eval.git", str(ve_dir)], check=True)
    ds_dir = ve_dir / "dataset_spec-to-rtl"
    tasks = []
    for pf in sorted(ds_dir.glob("*_prompt.txt")):
        stem = pf.name.replace("_prompt.txt", "")
        tf, rf = ds_dir / f"{stem}_test.sv", ds_dir / f"{stem}_ref.sv"
        if not tf.exists() or not rf.exists():
            continue
        tasks.append({
            "track": "ee_verilog",
            "id": stem,
            "messages": [
                {"role": "system", "content": "You are an expert Verilog/SystemVerilog RTL engineer. Output only a single complete ```verilog ... ``` code block defining TopModule with exact port names and widths matching the specification."},
                {"role": "user", "content": pf.read_text(encoding="utf-8").strip()},
            ],
            "tools": None,
            "test_sv": str(tf),
            "ref_sv": str(rf),
        })
        if len(tasks) >= n:
            break
    return tasks


def grade_verilog(args: tuple[str, str, str]) -> tuple[bool, str]:
    content, test_sv, ref_sv = args
    code = extract_code_block(content, ("systemverilog", "verilog", "sv"))
    if not code or "module" not in code:
        return False, "no_module"
    with tempfile.TemporaryDirectory() as td:
        dut_p, sim_p = Path(td) / "dut.sv", Path(td) / "sim.vvp"
        dut_p.write_text(code + "\n", encoding="utf-8")
        try:
            c = subprocess.run(["iverilog", "-g2012", "-o", str(sim_p), test_sv, ref_sv, str(dut_p)], capture_output=True, text=True, timeout=10)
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
# Track 5: Multi-Turn SWE Agent Debugging (live file + shell tools, <=10 turns)
# ---------------------------------------------------------------------------
SWE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file inside the repository.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Overwrite a file inside the repository with complete updated content.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Run a bash command inside the repository directory (e.g. pytest / python -m unittest).",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
        },
    },
]


def run_one_swe_session(task: dict, sample_idx: int) -> tuple[bool, str, dict]:
    with tempfile.TemporaryDirectory(prefix="q4_swe_") as td:
        repo = Path(td)
        for rel, body in task["files"].items():
            fp = repo / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(body, encoding="utf-8")

        msgs: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are an autonomous software engineer working inside a local repository. "
                    "Use `read_file`, `write_file`, and `run_shell` to inspect the code, run the unit tests, "
                    "fix all bugs, re-run tests to confirm 100% pass, and then give a brief final summary."
                ),
            },
            {"role": "user", "content": task["prompt"] + f"\nFiles in repo: {sorted(task['files'].keys())}"},
        ]
        tot_toks = 0
        turns = 0
        trunc = False
        temp = 0.0 if sample_idx == 0 else 0.7
        for _ in range(10):
            turns += 1
            resp = chat_call(msgs, tools=SWE_TOOLS, temperature=temp, max_tokens=2048, reasoning_effort="high")
            tot_toks += resp["completion_tokens"]
            if resp["finish_reason"] == "length":
                trunc = True
            tcs = resp["tool_calls"]
            asst_msg: dict[str, Any] = {"role": "assistant", "content": resp["content"]}
            if tcs:
                asst_msg["tool_calls"] = tcs
            msgs.append(asst_msg)
            if not tcs:
                break
            for tc in tcs:
                fn = tc.get("function") or {}
                name = fn.get("name", "")
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except Exception:
                    args = {}
                if name == "read_file":
                    p = (repo / str(args.get("path", ""))).resolve()
                    out = p.read_text(encoding="utf-8")[:12000] if p.is_file() and str(p).startswith(str(repo.resolve())) else "ERROR: file not found"
                elif name == "write_file":
                    p = (repo / str(args.get("path", ""))).resolve()
                    if str(p).startswith(str(repo.resolve())):
                        p.parent.mkdir(parents=True, exist_ok=True)
                        p.write_text(str(args.get("content", "")), encoding="utf-8")
                        out = f"Wrote {args.get('path')} ({len(str(args.get('content', '')))} bytes)"
                    else:
                        out = "ERROR: path outside repo"
                elif name == "run_shell":
                    try:
                        pr = subprocess.run(["bash", "-lc", str(args.get("command", ""))], cwd=str(repo), capture_output=True, text=True, timeout=15)
                        out = f"[exit_code={pr.returncode}]\n{(pr.stdout + pr.stderr)[:6000]}"
                    except subprocess.TimeoutExpired:
                        out = "[exit_code=124]\nTIMEOUT"
                else:
                    out = f"ERROR: unknown tool {name}"
                msgs.append({"role": "tool", "tool_call_id": tc.get("id", f"call_{turns}"), "name": name, "content": out})

        # Independent ground-truth verification using original test files (prevent cheating by deleting tests!)
        for rel, body in task["files"].items():
            if Path(rel).name.startswith("test_"):
                (repo / rel).write_text(body, encoding="utf-8")
        try:
            ver = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "."], cwd=str(repo), capture_output=True, text=True, timeout=15)
            ok = ver.returncode == 0
            reason = "ok" if ok else ("max_turns" if turns >= 10 else "tests_failed")
        except subprocess.TimeoutExpired:
            ok, reason = False, "timeout"
        return ok, reason, {"turns": turns, "tokens": tot_toks, "truncated": trunc, "messages": msgs}


def eval_single_turn_track(
    track_name: str,
    tasks: list[dict],
    k: int,
    max_tokens: int,
    grader_kind: str,
    workers: int = 16,
) -> tuple[dict, list[dict], list[dict]]:
    t0 = time.time()
    jobs = [(ti, si, tasks[ti]) for ti in range(len(tasks)) for si in range(k)]
    print(f"\n[{track_name}] Running {len(tasks)} tasks x k={k} = {len(jobs)} calls (workers={workers})...", flush=True)

    def _call(job):
        ti, si, item = job
        temp = 0.0 if si == 0 else 0.7
        resp = chat_call(item["messages"], tools=item.get("tools"), temperature=temp, max_tokens=max_tokens, reasoning_effort="high")
        return ti, si, resp

    resps: list[list[dict | None]] = [[None] * k for _ in range(len(tasks))]
    done_cnt = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for ti, si, resp in ex.map(_call, jobs):
            resps[ti][si] = resp
            done_cnt += 1
            if done_cnt % 64 == 0 or done_cnt == len(jobs):
                print(f"  [{track_name}] {done_cnt}/{len(jobs)} generated ({time.time()-t0:.1f}s)", flush=True)

    # Grade all completions
    flat_items = [(ti, si, tasks[ti], resps[ti][si]) for ti in range(len(tasks)) for si in range(k)]
    grades: dict[tuple[int, int], tuple[bool, str]] = {}
    if grader_kind == "bfcl":
        for ti, si, item, resp in flat_items:
            grades[(ti, si)] = grade_bfcl_response(resp, item["ground_truth"])
    else:
        with ProcessPoolExecutor(max_workers=8) as pex:
            if grader_kind == "bcb":
                g_out = list(pex.map(grade_bcb, [(r["content"], it["test"]) for _, _, it, r in flat_items]))
            elif grader_kind == "lcb":
                g_out = list(pex.map(grade_lcb, [(r["content"], it["stdin_tests"]) for _, _, it, r in flat_items]))
            elif grader_kind == "verilog":
                g_out = list(pex.map(grade_verilog, [(r["content"], it["test_sv"], it["ref_sv"]) for _, _, it, r in flat_items]))
            else:
                raise ValueError(grader_kind)
        for (ti, si, _, _), g in zip(flat_items, g_out):
            grades[(ti, si)] = g

    p1_sum, pk_sum = 0.0, 0.0
    all_pass, mixed, all_fail, trunc_cnt = 0, 0, 0, 0
    toks_all = []
    fails = Counter()
    hard_negs = []
    self_replay = []

    for ti, item in enumerate(tasks):
        c = 0
        for si in range(k):
            ok, reason = grades[(ti, si)]
            r = resps[ti][si]
            toks_all.append(r["completion_tokens"])
            if r["finish_reason"] == "length":
                trunc_cnt += 1
            if ok:
                c += 1
            else:
                fails[reason] += 1
        p1_sum += pass_at_k(k, c, 1)
        pk_sum += pass_at_k(k, c, k)
        if c == k:
            all_pass += 1
            r0 = resps[ti][0]
            if len(r0["reasoning"]) <= 3500:
                self_replay.append({
                    "track": track_name, "id": item["id"], "messages": item["messages"],
                    "tools": item.get("tools"), "content": r0["content"], "reasoning": r0["reasoning"],
                    "tool_calls": r0["tool_calls"],
                })
        elif c == 0:
            all_fail += 1
            hard_negs.append({
                "track": track_name, "id": item["id"], "kind": "all_fail",
                "messages": item["messages"], "tools": item.get("tools"),
                "fail_reasons": [grades[(ti, si)][1] for si in range(k)],
            })
        else:
            mixed += 1
            hard_negs.append({
                "track": track_name, "id": item["id"], "kind": "mixed_solvable",
                "c_of_k": f"{c}/{k}", "messages": item["messages"], "tools": item.get("tools"),
                "fail_reasons": [grades[(ti, si)][1] for si in range(k) if not grades[(ti, si)][0]],
            })

    n = max(1, len(tasks))
    p1 = 100.0 * p1_sum / n
    pk = 100.0 * pk_sum / n
    summary = {
        "n_tasks": len(tasks),
        "k": k,
        "pass_at_1_pct": round(p1, 2),
        f"pass_at_{k}_pct": round(pk, 2),
        "resolution_gap_pct": round(pk - p1, 2),
        "all_pass": all_pass,
        "mixed_solvable": mixed,
        "all_fail": all_fail,
        "truncated_samples": trunc_cnt,
        "mean_tokens": round(sum(toks_all) / max(1, len(toks_all)), 1),
        "top_fails": fails.most_common(6),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"[{track_name}] DONE: pass@1={summary['pass_at_1_pct']}% | pass@{k}={summary[f'pass_at_{k}_pct']}% | gap=+{summary['resolution_gap_pct']}% | mixed={mixed} all_fail={all_fail} trunc={trunc_cnt}", flush=True)
    return summary, hard_negs, self_replay


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-track", type=int, default=64)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--swe-k", type=int, default=2)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    report: dict[str, Any] = {"model": MODEL_ID, "k": args.k, "tracks": {}}
    all_hn: list[dict] = []
    all_sr: list[dict] = []

    # 1. BFCL
    bfcl_tasks = load_bfcl_tasks(args.n_per_track)
    s, hn, sr = eval_single_turn_track("tool_use_bfcl", bfcl_tasks, args.k, 2048, "bfcl", args.workers)
    report["tracks"]["tool_use_bfcl"] = s
    all_hn.extend(hn)
    all_sr.extend(sr)

    # 2. BigCodeBench-Hard
    bcb_tasks = load_bcb_hard_tasks(args.n_per_track)
    s, hn, sr = eval_single_turn_track("software_bigcodebench_hard", bcb_tasks, args.k, 4096, "bcb", args.workers)
    report["tracks"]["software_bigcodebench_hard"] = s
    all_hn.extend(hn)
    all_sr.extend(sr)

    # 3. LiveCodeBench v6
    lcb_tasks = load_lcb_tasks(args.n_per_track)
    s, hn, sr = eval_single_turn_track("competitive_lcb_v6", lcb_tasks, args.k, 4096, "lcb", args.workers)
    report["tracks"]["competitive_lcb_v6"] = s
    all_hn.extend(hn)
    all_sr.extend(sr)

    # 4. VerilogEval
    ve_tasks = load_verilog_tasks(args.n_per_track)
    s, hn, sr = eval_single_turn_track("ee_verilog", ve_tasks, args.k, 3072, "verilog", args.workers)
    report["tracks"]["ee_verilog"] = s
    all_hn.extend(hn)
    all_sr.extend(sr)

    # 5. Multi-Turn SWE Debugging (30 repos x k=2)
    sys.path.insert(0, str(OUT_DIR))
    try:
        from qwen4_swe_tasks import build_swe_tasks_batch2
        swe_tasks = build_swe_tasks_batch2()
        t_swe = time.time()
        print(f"\n[agentic_swe_multiturn] Running {len(swe_tasks)} multi-file repos x k={args.swe_k}...", flush=True)
        swe_jobs = [(ti, si, swe_tasks[ti]) for ti in range(len(swe_tasks)) for si in range(args.swe_k)]
        swe_res: dict[tuple[int, int], tuple[bool, str, dict]] = {}
        with ThreadPoolExecutor(max_workers=10) as ex:
            for (ti, si, _), out in zip(swe_jobs, ex.map(lambda j: run_one_swe_session(j[2], j[1]), swe_jobs)):
                swe_res[(ti, si)] = out
        p1_s, pk_s, ap_s, mx_s, af_s, tr_s = 0.0, 0.0, 0, 0, 0, 0
        turns_l, toks_l = [], []
        fails_s = Counter()
        for ti, item in enumerate(swe_tasks):
            c = 0
            for si in range(args.swe_k):
                ok, reason, meta = swe_res[(ti, si)]
                turns_l.append(meta["turns"])
                toks_l.append(meta["tokens"])
                if meta["truncated"]:
                    tr_s += 1
                if ok:
                    c += 1
                else:
                    fails_s[reason] += 1
            p1_s += pass_at_k(args.swe_k, c, 1)
            pk_s += pass_at_k(args.swe_k, c, args.swe_k)
            if c == args.swe_k:
                ap_s += 1
            elif c == 0:
                af_s += 1
                all_hn.append({"track": "agentic_swe_multiturn", "id": item["id"], "kind": "all_fail", "prompt": item["prompt"]})
            else:
                mx_s += 1
                all_hn.append({"track": "agentic_swe_multiturn", "id": item["id"], "kind": "mixed_solvable", "prompt": item["prompt"]})
        ns = max(1, len(swe_tasks))
        p1v, pkv = 100.0 * p1_s / ns, 100.0 * pk_s / ns
        report["tracks"]["agentic_swe_multiturn"] = {
            "n_tasks": len(swe_tasks), "k": args.swe_k,
            "pass_at_1_pct": round(p1v, 2), f"pass_at_{args.swe_k}_pct": round(pkv, 2),
            "resolution_gap_pct": round(pkv - p1v, 2),
            "all_pass": ap_s, "mixed_solvable": mx_s, "all_fail": af_s,
            "truncated_samples": tr_s,
            "mean_turns": round(sum(turns_l) / max(1, len(turns_l)), 2),
            "mean_tokens": round(sum(toks_l) / max(1, len(toks_l)), 1),
            "top_fails": fails_s.most_common(6),
            "elapsed_s": round(time.time() - t_swe, 1),
        }
        print(f"[agentic_swe_multiturn] DONE: pass@1={p1v:.2f}% | pass@{args.swe_k}={pkv:.2f}% | gap=+{pkv-p1v:.2f}% | mixed={mx_s} all_fail={af_s}", flush=True)
    except Exception as e:
        report["tracks"]["agentic_swe_multiturn"] = {"error": str(e)}

    report["total_elapsed_s"] = round(time.time() - t_start, 1)
    report["n_hard_negatives"] = len(all_hn)
    report["n_clean_self_replay"] = len(all_sr)
    (OUT_DIR / "qwen4_meter_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (OUT_DIR / "qwen4_meter_hard_negatives.jsonl").write_text("\n".join(json.dumps(x) for x in all_hn) + "\n", encoding="utf-8")
    (OUT_DIR / "qwen4_meter_self_replay.jsonl").write_text("\n".join(json.dumps(x) for x in all_sr) + "\n", encoding="utf-8")

    print("\n================ QWEN4-35B-A3B 5-TRACK RESOLUTION METER ================")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
