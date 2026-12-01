"""
Coder v2 Scaled Multi-Benchmark Loader & Deterministic Execution Graders.

Held-Out Eval Suites (STRICTLY ZERO OVERLAP WITH TRAINING):
  1. bigcodebench_eval : 200 tasks from bigcode/bigcodebench v0.1.4 (EXACT seed=42 split as v1!)
  2. leetcode_eval     : 228 tasks from newfacade/LeetCodeDataset official 'test' split (date-split newer!)
  3. humaneval_plus    : 164 tasks from evalplus/humanevalplus 'test' split (80x augmented unit tests!)
  4. bfcl_anchor       :  80 tasks from bfcl_common (forgetting anchor)

Training Mining Pool (~2,500+ executable Python tasks, zero overlap with eval):
  1. bigcodebench_train: 940 tasks (reuses our 529 already-mined hard negatives + 377 Mini clean solves!)
  2. leetcode_train    : 1,000 tasks stratified across Hard/Medium/Easy from newfacade/LeetCodeDataset 'train'
  3. acecode_train     : 1,000 non-trivial, provably-solvable tasks from TIGER-Lab/AceCode-87K
  4. mbpp_plus_train   : 378 tasks from evalplus/mbppplus 'test'
"""

from __future__ import annotations

import base64
import json
import os
import pickle
import random
import re
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path
from typing import Any

from datasets import load_dataset
from huggingface_hub import hf_hub_download


SYSTEM_PYTHON = (
    "You are an expert Python software engineer. Return a single complete ```python ... ``` "
    "code block with all required imports and the exact requested implementation. Be concise and accurate."
)


def extract_final_text(raw: str) -> str:
    """Extract final <|content_text|>...<|end_message|> from Inkling-2 output."""
    blocks = re.findall(r"<\|content_text\|>(.*?)<\|end_message\|>", raw, flags=re.DOTALL)
    if blocks:
        return "\n".join(b.strip() for b in blocks if b.strip())
    if "<|content_text|>" in raw:
        return raw.split("<|content_text|>")[-1].replace("<|content_model_end_sampling|>", "").strip()
    return ""


def extract_think_text(raw: str) -> str:
    blocks = re.findall(r"<\|content_thinking\|>(.*?)<\|end_message\|>", raw, flags=re.DOTALL)
    return "\n".join(b.strip() for b in blocks if b.strip())


def extract_code_block(text: str) -> str:
    if not text:
        return ""
    m = re.findall(r"```python\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m[-1].strip()
    m = re.findall(r"```py\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m[-1].strip()
    m = re.findall(r"```[a-zA-Z0-9_+-]*\s*\n(.*?)```", text, flags=re.DOTALL)
    if m:
        return m[-1].strip()
    return text.strip()


def _run_python_script(script: str, timeout_s: float = 12.0) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "test_run.py"
        p.write_text(script, encoding="utf-8")
        env = os.environ.copy()
        env["MPLBACKEND"] = "Agg"
        env["PYTHONHASHSEED"] = "0"
        env["TOKENIZERS_PARALLELISM"] = "false"
        try:
            res = subprocess.run(
                [sys.executable, str(p)],
                cwd=td,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            if res.returncode == 0:
                return True, "ok"
            err = (res.stderr or res.stdout or "").strip()
            if "SyntaxError" in err or "IndentationError" in err:
                return False, "syntax_error"
            if "ModuleNotFoundError" in err or "ImportError" in err:
                return False, "import_error"
            return False, "test_fail"
        except subprocess.TimeoutExpired:
            return False, "timeout"
        except Exception as e:
            return False, f"exec_err:{type(e).__name__}"


def build_test_script(code: str, item: dict[str, Any]) -> str:
    cat = item["category"]
    if cat == "bigcodebench":
        return (
            "import matplotlib\nmatplotlib.use('Agg')\n"
            f"{code}\n\n"
            f"{item['test']}\n\n"
            "if __name__ == '__main__':\n"
            "    import unittest\n"
            "    unittest.main(verbosity=0)\n"
        )
    if cat == "humaneval_plus":
        return (
            f"{code}\n\n"
            f"{item['test']}\n\n"
            f"check({item['entry_point']})\n"
        )
    if cat == "mbpp_plus":
        imps = "\n".join(item.get("test_imports") or [])
        return (
            f"{imps}\n"
            f"{code}\n\n"
            f"{item['test']}\n"
        )
    if cat == "leetcode":
        preamble = item.get("preamble") or ""
        return (
            f"{preamble}\n\n"
            f"{code}\n\n"
            f"{item['test']}\n\n"
            f"check({item['entry_point']})\n"
        )
    if cat == "acecode":
        tests = "\n".join(item["test_cases"])
        return f"{code}\n\n{tests}\n"
    raise ValueError(f"Unknown coding category: {cat}")


def grade_coding_text(final_text: str, item: dict[str, Any], timeout_s: float = 12.0) -> tuple[bool, str]:
    code = extract_code_block(final_text)
    if not code:
        return False, "no_code"
    script = build_test_script(code, item)
    return _run_python_script(script, timeout_s=timeout_s)


def grade_inkling_coding(raw: str, item: dict[str, Any], timeout_s: float = 12.0) -> tuple[bool, str]:
    final_text = extract_final_text(raw)
    if not final_text:
        return False, "empty_or_truncated"
    return grade_coding_text(final_text, item, timeout_s=timeout_s)


def load_bigcodebench_splits(seed: int = 42) -> tuple[list[dict], list[dict]]:
    """EXACT same seed=42 split as v1 (200 eval / 940 train)."""
    rng = random.Random(seed)
    ds = load_dataset("bigcode/bigcodebench", split="v0.1.4")
    items = []
    for row in ds:
        items.append({
            "id": f"bcb_{row['task_id']}",
            "category": "bigcodebench",
            "messages": [
                {"role": "system", "content": SYSTEM_PYTHON},
                {"role": "user", "content": row["instruct_prompt"]},
            ],
            "test": row["test"],
            "entry_point": row["entry_point"],
        })
    items.sort(key=lambda x: x["id"])
    rng.shuffle(items)
    return items[200:], items[:200]


def load_humaneval_plus_eval() -> list[dict]:
    ds = load_dataset("evalplus/humanevalplus", split="test")
    items = []
    for row in ds:
        user_msg = (
            "Complete the following Python function cleanly and accurately. "
            "Include all required imports and the complete function definition in a single ```python ... ``` code block:\n\n"
            f"```python\n{row['prompt']}\n```"
        )
        items.append({
            "id": f"hep_{row['task_id']}",
            "category": "humaneval_plus",
            "messages": [
                {"role": "system", "content": SYSTEM_PYTHON},
                {"role": "user", "content": user_msg},
            ],
            "test": row["test"],
            "entry_point": row["entry_point"],
        })
    return items


def load_mbpp_plus_train() -> list[dict]:
    ds = load_dataset("evalplus/mbppplus", split="test")
    items = []
    for row in ds:
        ex_assert = (row.get("test_list") or [""])[0]
        user_msg = (
            f"{row['prompt']}\n\n"
            f"Your implementation must match this example test:\n```python\n{ex_assert}\n```\n"
            "Return a single complete ```python ... ``` code block."
        )
        items.append({
            "id": f"mbpp_{row['task_id']}",
            "category": "mbpp_plus",
            "messages": [
                {"role": "system", "content": SYSTEM_PYTHON},
                {"role": "user", "content": user_msg},
            ],
            "test": row["test"],
            "test_imports": list(row.get("test_imports") or []),
        })
    return items


def _make_leetcode_item(row: dict[str, Any], split_tag: str) -> dict[str, Any]:
    starter = (row.get("starter_code") or "").strip()
    desc = (row.get("problem_description") or "").strip()
    user_msg = (
        f"{desc}\n\n"
        f"Implement the solution starting from this exact template (keep class/method signature exact, include any needed standard library imports):\n"
        f"```python\n{starter}\n```"
    )
    return {
        "id": f"lc_{split_tag}_{row['task_id']}",
        "category": "leetcode",
        "difficulty": row.get("difficulty", "Unknown"),
        "messages": [
            {"role": "system", "content": SYSTEM_PYTHON},
            {"role": "user", "content": user_msg},
        ],
        "preamble": row.get("prompt") or "",
        "test": row["test"],
        "entry_point": row["entry_point"],
    }


def load_leetcode_splits(n_train: int = 1000, seed: int = 42) -> tuple[list[dict], list[dict]]:
    """
    Official train (2,641) / test (228) splits with zero overlap.
    Train subsamples n_train stratified across Medium (55%), Hard (30%), Easy (15%) for max coding lift!
    """
    ds_tr = load_dataset("newfacade/LeetCodeDataset", split="train")
    ds_te = load_dataset("newfacade/LeetCodeDataset", split="test")

    eval_items = [_make_leetcode_item(r, "test") for r in ds_te]
    eval_ids = {r["task_id"] for r in ds_te}

    by_diff: dict[str, list[dict]] = {"Easy": [], "Medium": [], "Hard": []}
    for r in ds_tr:
        if r["task_id"] in eval_ids:
            continue
        d = r.get("difficulty", "Medium")
        by_diff.setdefault(d, []).append(_make_leetcode_item(r, "train"))

    rng = random.Random(seed)
    for k in by_diff:
        by_diff[k].sort(key=lambda x: x["id"])
        rng.shuffle(by_diff[k])

    n_med = min(len(by_diff["Medium"]), int(n_train * 0.55))
    n_hard = min(len(by_diff["Hard"]), int(n_train * 0.30))
    n_easy = min(len(by_diff["Easy"]), n_train - n_med - n_hard)
    train_items = by_diff["Medium"][:n_med] + by_diff["Hard"][:n_hard] + by_diff["Easy"][:n_easy]
    rng.shuffle(train_items)
    return train_items, eval_items


def load_acecode_train(n_train: int = 1000, seed: int = 42) -> list[dict]:
    """
    Stream/filter TIGER-Lab/AceCode-87K to non-trivial, provably-solvable Python engineering tasks:
      - >= 8 executable assert test cases
      - at least one inference achieved pass_rate == 1.0 (proves tests are valid & solvable!)
      - mean pass_rate in [0.10, 0.72] (filters out trivial one-liners and impossible/broken specs!)
      - concise prompt (<= 2,200 chars)
    """
    ds = load_dataset("TIGER-Lab/AceCode-87K", split="train", streaming=True)
    candidates = []
    seen_q = set()
    for row in ds:
        tcs = row.get("test_cases") or []
        infs = row.get("inferences") or []
        q = (row.get("question") or "").strip()
        if len(tcs) < 8 or not infs or len(q) < 40 or len(q) > 2200:
            continue
        q_key = q[:160].lower()
        if q_key in seen_q:
            continue
        rates = [float(x.get("pass_rate", 0.0)) for x in infs if x.get("pass_rate") is not None]
        if not rates:
            continue
        max_r = max(rates)
        mean_r = sum(rates) / len(rates)
        if max_r < 0.999 or not (0.10 <= mean_r <= 0.72):
            continue
        # Ensure first test case is a clean single-line assert for signature clarity
        tc0 = str(tcs[0]).strip()
        if not tc0.startswith("assert ") or len(tc0) > 260:
            continue
        seen_q.add(q_key)
        user_msg = (
            f"{q}\n\n"
            f"Your implementation must pass tests like:\n```python\n{tc0}\n```\n"
            "Return a single complete ```python ... ``` code block."
        )
        candidates.append({
            "id": f"ace_{row['id']}",
            "category": "acecode",
            "source": row.get("source", "acecode"),
            "messages": [
                {"role": "system", "content": SYSTEM_PYTHON},
                {"role": "user", "content": user_msg},
            ],
            "test_cases": [str(t) for t in tcs[:15]],
        })
        if len(candidates) >= n_train * 3:
            break

    rng = random.Random(seed)
    candidates.sort(key=lambda x: x["id"])
    rng.shuffle(candidates)
    return candidates[:n_train]


def load_livecodebench_ood_eval(n_eval: int = 150, seed: int = 42) -> list[dict]:
    """
    100% Out-of-Distribution (OOD) 2025 competitive coding benchmark from livecodebench/code_generation_lite
    (test6.jsonl, stdin-based AtCoder/Codeforces problems; ZERO stdin competitive coding in training!).
    """
    fp = hf_hub_download(
        repo_id="livecodebench/code_generation_lite",
        filename="test6.jsonl",
        repo_type="dataset",
    )
    rows = []
    with open(fp, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if (r.get("starter_code") or "").strip():
                continue  # keep pure stdin competitive coding for clean OOD separation
            try:
                pub = json.loads(r["public_test_cases"])
            except Exception:
                continue
            if not pub or pub[0].get("testtype") != "stdin":
                continue
            priv_raw = r.get("private_test_cases") or "[]"
            try:
                priv = json.loads(priv_raw)
            except Exception:
                try:
                    priv = json.loads(pickle.loads(zlib.decompress(base64.b64decode(priv_raw.encode("utf-8")))))
                except Exception:
                    priv = []
            # Cap to pub + first 12 private tests (keeps execution fast & deterministic while thorough!)
            tests = (pub + [t for t in priv if t.get("testtype") == "stdin"])[:15]
            if len(tests) < 2:
                continue
            q_text = (r.get("question_content") or "").strip()
            user_msg = (
                f"{q_text}\n\n"
                "Write a complete standalone Python 3 program that reads from standard input (stdin) "
                "and writes the exact answer to standard output (stdout). "
                "Return a single ```python ... ``` code block."
            )
            rows.append({
                "id": f"lcb6_{r['question_id']}",
                "category": "livecodebench_ood",
                "difficulty": r.get("difficulty", "unknown"),
                "platform": r.get("platform", "unknown"),
                "messages": [
                    {"role": "system", "content": SYSTEM_PYTHON},
                    {"role": "user", "content": user_msg},
                ],
                "stdin_tests": [{"input": str(t["input"]), "output": str(t["output"])} for t in tests],
            })
    rng = random.Random(seed)
    rows.sort(key=lambda x: x["id"])
    rng.shuffle(rows)
    return rows[:n_eval]


def grade_livecodebench_inkling(raw: str, item: dict[str, Any], timeout_s: float = 4.0) -> tuple[bool, str]:
    final_text = extract_final_text(raw)
    if not final_text:
        return False, "empty_or_truncated"
    code = extract_code_block(final_text)
    if not code:
        return False, "no_code"
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "sol.py"
        p.write_text(code + "\n", encoding="utf-8")
        # Quick syntax compile check
        chk = subprocess.run([sys.executable, "-m", "py_compile", str(p)], capture_output=True, text=True)
        if chk.returncode != 0:
            return False, "syntax_error"
        for tc in item["stdin_tests"]:
            try:
                res = subprocess.run(
                    [sys.executable, str(p)],
                    input=tc["input"],
                    cwd=td,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
            except subprocess.TimeoutExpired:
                return False, "timeout"
            if res.returncode != 0:
                return False, "runtime_error"
            got_lines = [ln.strip() for ln in res.stdout.strip().splitlines() if ln.strip()]
            exp_lines = [ln.strip() for ln in tc["output"].strip().splitlines() if ln.strip()]
            if got_lines != exp_lines:
                return False, "wrong_answer"
        return True, "ok"


def load_verilog_ood_eval(ve_dir: Path = Path("/workspace/verilog-eval")) -> list[dict]:
    """100% Out-of-Distribution EE/Hardware RTL benchmark (NVlabs/verilog-eval, 156 tasks)."""
    if not ve_dir.exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/NVlabs/verilog-eval.git", str(ve_dir)],
            check=True,
        )
    ds_dir = ve_dir / "dataset_spec-to-rtl"
    tasks = []
    for pf in sorted(ds_dir.glob("*_prompt.txt")):
        stem = pf.name.replace("_prompt.txt", "")
        test_f = ds_dir / f"{stem}_test.sv"
        ref_f = ds_dir / f"{stem}_ref.sv"
        if not test_f.exists() or not ref_f.exists():
            continue
        tasks.append({
            "id": f"ve_{stem}",
            "category": "verilog_ood",
            "messages": [
                {
                    "role": "system",
                    "content": "You are an expert Verilog/SystemVerilog RTL engineer. Output only a single complete ```verilog ... ``` code block defining TopModule with exact port names and widths matching the specification.",
                },
                {"role": "user", "content": pf.read_text(encoding="utf-8").strip()},
            ],
            "test_sv": str(test_f),
            "ref_sv": str(ref_f),
        })
    return tasks


def grade_verilog_inkling(raw: str, item: dict[str, Any], timeout_s: float = 10.0) -> tuple[bool, str]:
    txt = extract_final_text(raw)
    if not txt:
        return False, "empty_or_truncated"
    code = ""
    for lang in ("systemverilog", "verilog", "sv"):
        m = re.findall(rf"```{lang}\s*\n(.*?)```", txt, flags=re.DOTALL | re.IGNORECASE)
        if m:
            code = m[-1].strip()
            break
    if not code:
        m = re.findall(r"```[a-zA-Z0-9_+-]*\s*\n(.*?)```", txt, flags=re.DOTALL)
        code = m[-1].strip() if m else txt.strip()
    if not code or "module" not in code:
        return False, "no_module"
    with tempfile.TemporaryDirectory() as td:
        dut_p = Path(td) / "dut.sv"
        sim_p = Path(td) / "sim.vvp"
        dut_p.write_text(code + "\n", encoding="utf-8")
        try:
            c = subprocess.run(
                ["iverilog", "-g2012", "-o", str(sim_p), item["test_sv"], item["ref_sv"], str(dut_p)],
                capture_output=True, text=True, timeout=timeout_s,
            )
            if c.returncode != 0:
                return False, "compile_error"
            r = subprocess.run(["vvp", str(sim_p)], capture_output=True, text=True, timeout=timeout_s)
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

