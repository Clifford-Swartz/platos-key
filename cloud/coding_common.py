"""
Shared deterministic coding benchmark loader & compiler/test-verified graders:
  1. BigCodeBench v0.1.4 (1,140 real-library Python engineering tasks -> 200 eval / 940 train)
  2. MultiPL-E Rust (humaneval-rs, ~156 tasks -> 40 eval / ~116 train, verified by rustc!)
  3. MultiPL-E C++ (humaneval-cpp, ~161 tasks -> 40 eval / ~121 train, verified by g++!)
Reused identically across Stage 1 (mining/baseline), Stage 2 (DeepSeek-V4.1 harvest), and Stage 3 (eval).
"""

from __future__ import annotations

import random
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from datasets import load_dataset


def extract_final_text(raw: str) -> str:
    """Extract final <|content_text|>...<|end_message|> from Inkling-2 output."""
    blocks = re.findall(r"<\|content_text\|>(.*?)<\|end_message\|>", raw, flags=re.DOTALL)
    if blocks:
        return "\n".join(b.strip() for b in blocks if b.strip())
    if "<|content_text|>" in raw:
        return raw.split("<|content_text|>")[-1].replace("<|content_model_end_sampling|>", "").strip()
    return ""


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


def load_coding_train_eval(seed: int = 42) -> tuple[list[dict], list[dict]]:
    """
    Deterministic stratified split across BigCodeBench (Python), MultiPL-E Rust, and MultiPL-E C++.
    Returns (train_pool, eval_suite) with zero ID overlap.
    """
    rng = random.Random(seed)
    train_pool: list[dict] = []
    eval_suite: list[dict] = []

    # 1. BigCodeBench v0.1.4 (1,140 tasks -> 200 eval / 940 train)
    ds_bcb = load_dataset("bigcode/bigcodebench", split="v0.1.4")
    bcb_items = []
    for row in ds_bcb:
        bcb_items.append({
            "id": f"bcb_{row['task_id']}",
            "lang": "python",
            "category": "bigcodebench",
            "messages": [
                {
                    "role": "system",
                    "content": "You are an expert Python software engineer. Return a single complete ```python ... ``` code block with all required imports and the exact requested function implementation. Be concise and accurate.",
                },
                {"role": "user", "content": row["instruct_prompt"]},
            ],
            "test": row["test"],
            "entry_point": row["entry_point"],
        })
    bcb_items.sort(key=lambda x: x["id"])
    rng.shuffle(bcb_items)
    eval_suite.extend(bcb_items[:200])
    train_pool.extend(bcb_items[200:])

    # 2. MultiPL-E Rust (humaneval-rs -> 40 eval / rest train)
    ds_rs = load_dataset("nuprl/MultiPL-E", "humaneval-rs", split="test")
    rs_items = []
    for row in ds_rs:
        rs_items.append({
            "id": f"rs_{row['name']}",
            "lang": "rust",
            "category": "multipl_rust",
            "messages": [
                {
                    "role": "system",
                    "content": "You are an expert Rust systems engineer. Complete the provided Rust function cleanly and output the COMPLETE function (including its signature and any needed `use` imports) inside a single ```rust ... ``` code block. Do not include a `fn main()`.",
                },
                {
                    "role": "user",
                    "content": f"Complete the following Rust code:\n\n```rust\n{row['prompt']}\n```",
                },
            ],
            "prompt_stub": row["prompt"],
            "tests": row["tests"],
        })
    rs_items.sort(key=lambda x: x["id"])
    rng.shuffle(rs_items)
    eval_suite.extend(rs_items[:40])
    train_pool.extend(rs_items[40:])

    # 3. MultiPL-E C++ (humaneval-cpp -> 40 eval / rest train)
    ds_cpp = load_dataset("nuprl/MultiPL-E", "humaneval-cpp", split="test")
    cpp_items = []
    for row in ds_cpp:
        cpp_items.append({
            "id": f"cpp_{row['name']}",
            "lang": "cpp",
            "category": "multipl_cpp",
            "messages": [
                {
                    "role": "system",
                    "content": "You are an expert C++ systems engineer. Complete the provided C++ function cleanly and output the COMPLETE code (including required `#include` headers and exact function signature) inside a single ```cpp ... ``` code block. Do not include a `main()` function.",
                },
                {
                    "role": "user",
                    "content": f"Complete the following C++ code:\n\n```cpp\n{row['prompt']}\n```",
                },
            ],
            "prompt_stub": row["prompt"],
            "tests": row["tests"],
        })
    cpp_items.sort(key=lambda x: x["id"])
    rng.shuffle(cpp_items)
    eval_suite.extend(cpp_items[:40])
    train_pool.extend(cpp_items[40:])

    e_ids = {x["id"] for x in eval_suite}
    t_ids = {x["id"] for x in train_pool}
    assert not (e_ids & t_ids), "Train/eval ID overlap!"
    return train_pool, eval_suite


def grade_python_bcb(code: str, test_code: str) -> tuple[bool, str]:
    if not code:
        return False, "no_code"
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "test_run.py"
        harness = f"{code}\n\n{test_code}\n\nif __name__ == '__main__':\n    import unittest\n    unittest.main(verbosity=0)\n"
        p.write_text(harness, encoding="utf-8")
        try:
            r = subprocess.run(["python3", str(p)], capture_output=True, text=True, timeout=15, cwd=td)
            if r.returncode == 0:
                return True, "ok"
            err = r.stderr or r.stdout or ""
            if "SyntaxError" in err or "IndentationError" in err:
                return False, "syntax_error"
            if "ModuleNotFoundError" in err or "ImportError" in err:
                return False, "import_error"
            return False, "test_fail"
        except subprocess.TimeoutExpired:
            return False, "timeout"


def grade_rust(code: str, prompt_stub: str, tests: str) -> tuple[bool, str]:
    if not code:
        return False, "no_code"
    # Strip any accidental fn main() from model output
    cleaned = re.sub(r"fn\s+main\s*\(\s*\)\s*\{.*$", "", code, flags=re.DOTALL).strip()
    # If model only returned body without fn signature, prepend prompt_stub
    if "fn " not in cleaned:
        src = f"{prompt_stub}\n{cleaned}\n{tests}\n"
    else:
        src = f"{cleaned}\n\n{tests}\n"
    with tempfile.TemporaryDirectory() as td:
        rs_p = Path(td) / "sol.rs"
        bin_p = Path(td) / "sol_bin"
        rs_p.write_text(src, encoding="utf-8")
        try:
            c = subprocess.run(["rustc", "--edition", "2021", str(rs_p), "-o", str(bin_p)], capture_output=True, text=True, timeout=20)
            if c.returncode != 0:
                return False, "compile_error"
            r = subprocess.run([str(bin_p)], capture_output=True, text=True, timeout=10)
            return (r.returncode == 0), ("ok" if r.returncode == 0 else "test_fail")
        except subprocess.TimeoutExpired:
            return False, "timeout"


def grade_cpp(code: str, prompt_stub: str, tests: str) -> tuple[bool, str]:
    if not code:
        return False, "no_code"
    cleaned = re.sub(r"int\s+main\s*\([^)]*\)\s*\{.*$", "", code, flags=re.DOTALL).strip()
    # Ensure standard includes from prompt_stub are present
    header_lines = [l for l in prompt_stub.splitlines() if l.strip().startswith(("#include", "using "))]
    prefix = "\n".join(header_lines)
    if "#include" not in cleaned:
        src = f"{prefix}\n{cleaned}\n\n{tests}\n"
    else:
        src = f"{cleaned}\n\n{tests}\n"
    with tempfile.TemporaryDirectory() as td:
        cpp_p = Path(td) / "sol.cpp"
        bin_p = Path(td) / "sol_bin"
        cpp_p.write_text(src, encoding="utf-8")
        try:
            c = subprocess.run(["g++", "-std=c++17", "-O1", str(cpp_p), "-o", str(bin_p)], capture_output=True, text=True, timeout=20)
            if c.returncode != 0:
                return False, "compile_error"
            r = subprocess.run([str(bin_p)], capture_output=True, text=True, timeout=10)
            return (r.returncode == 0), ("ok" if r.returncode == 0 else "test_fail")
        except subprocess.TimeoutExpired:
            return False, "timeout"


def grade_coding_text(final_text: str, item: dict) -> tuple[bool, str]:
    lang = item["lang"]
    if lang == "python":
        code = extract_code_block(final_text, ("python", "py"))
        return grade_python_bcb(code, item["test"])
    elif lang == "rust":
        code = extract_code_block(final_text, ("rust", "rs"))
        return grade_rust(code, item["prompt_stub"], item["tests"])
    elif lang == "cpp":
        code = extract_code_block(final_text, ("cpp", "c++", "cc", "cxx"))
        return grade_cpp(code, item["prompt_stub"], item["tests"])
    raise ValueError(f"Unknown lang: {lang}")


def grade_inkling_coding(raw: str, item: dict) -> tuple[bool, str]:
    txt = extract_final_text(raw)
    if not txt:
        return False, "empty_or_truncated"
    return grade_coding_text(txt, item)
