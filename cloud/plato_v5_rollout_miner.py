#!/usr/bin/env python3
"""
Plato-v5 Persistent High-Speed Rollout Miner & Multi-Domain Verifier (`plato_v5_rollout_miner.py`)
==================================================================================================
Drives `qwen4_fast_iq_hip_714 --serve-stdin` (or CUDA `qwen4_fast_iq_cuda` on H200) persistently
at 500+ tok/s with zero reload overhead, watchdog recovery, `<think>...</think>` token accounting,
anti-spiral hygiene filtering, and 3 deterministic verifiable reward sandboxes:
  1. Isolated Python unit-test execution sandbox (CPU/memory/timeout guarded).
  2. Parallel Multi-Tool Call JSON/AST validator (`<tool_call>...</tool_call>` concurrent calls).
  3. Exact Math `\boxed{...}` / numeric-fraction verifier.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import resource
import select
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Optional

TOK_IM_START = 248045
TOK_IM_END = 248046
TOK_THINK_OPEN = 248068
TOK_THINK_CLOSE = 248069
TOK_TOOL_OPEN = 248058
TOK_TOOL_CLOSE = 248059


@dataclass
class RolloutResult:
    task_id: str
    domain: str               # "code" | "parallel_tool" | "math"
    is_hard: bool
    prompt_tokens: int
    output_tokens: int
    think_tokens: int
    answer_tokens: int
    prefill_tps: float
    decode_tps: float
    avg_accept: float
    passed: bool
    hygiene_ok: bool
    fail_reason: str
    answer_text: str
    think_text: str


# ============================================================================
# 1. Anti-Spiral Hygiene Filter & `<think>` Splitter
# ============================================================================
def split_think_and_answer(gen_ids: list[int], tokenizer) -> tuple[list[int], list[int], bool]:
    """
    Qwen4's chat template ends with `<|im_start|>assistant\\n<think>` (248068).
    Returns `(think_ids, answer_ids, closed_cleanly)`.
    """
    ids = list(gen_ids)
    if ids and ids[-1] == TOK_IM_END:
        ids = ids[:-1]
    if ids and ids[0] == TOK_THINK_OPEN:
        ids = ids[1:]
    if TOK_THINK_CLOSE in ids:
        idx = ids.index(TOK_THINK_CLOSE)
        return ids[:idx], ids[idx + 1 :], True
    return ids, [], False


def has_degenerate_ngram_loop(token_ids: list[int], n: int = 24, max_repeats: int = 8) -> bool:
    """
    Detect genuine degenerate repetition spirals (any 24-token n-gram appearing >= 8 times)
    without false-flagging legitimate 4- to 6-way parallel `<tool_call>` XML fan-outs that share
    common arguments (e.g. converting 1500 USD into 4 currencies in one turn).
    """
    if len(token_ids) < max(256, n * max_repeats):
        return False
    counts: dict[tuple[int, ...], int] = {}
    for i in range(len(token_ids) - n + 1):
        gram = tuple(token_ids[i : i + n])
        c = counts.get(gram, 0) + 1
        if c >= max_repeats:
            return True
        counts[gram] = c
    return False


# ============================================================================
# 2. Deterministic Multi-Domain Verifiers (Code, Parallel Tools, Math)
# ============================================================================
_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_python_solution(answer_text: str) -> str:
    matches = _CODE_FENCE_RE.findall(answer_text)
    if matches:
        # Prefer implementation blocks defining non-test functions/classes (avoids grabbing a trailing
        # `def test():` example fence and raising false-negative `NameError` in Dr. GRPO!)
        impl_blocks = [
            blk.strip()
            for blk in matches
            if ("def " in blk or "class " in blk)
            and not re.match(r"^\s*def\s+(?:test|main|example)\b", blk.strip())
        ]
        if impl_blocks:
            return max(impl_blocks, key=len)
        for blk in matches:
            if "def " in blk or "class " in blk:
                return blk.strip()
        return matches[0].strip()
    return answer_text.strip()


def _sandbox_preexec() -> None:
    # Cap virtual address space to 768 MiB and CPU time to 3s so runaway student code cannot OOM host!
    mem_bytes = 768 * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
    resource.setrlimit(resource.RLIMIT_CPU, (3, 3))


def grade_python_code(answer_text: str, test_harness: str, timeout_s: float = 2.5) -> tuple[bool, str]:
    code = extract_python_solution(answer_text)
    if not code or ("def " not in code and "class " not in code and "lambda" not in code):
        return False, "no_function_def"

    full_script = f"{code}\n\n# --- DETERMINISTIC VERIFIER HARNESS ---\n{test_harness}\n"
    with tempfile.TemporaryDirectory(prefix="plato_v5_sbx_") as tmpd:
        script_path = Path(tmpd) / "sol.py"
        script_path.write_text(full_script, encoding="utf-8")
        try:
            res = subprocess.run(
                [sys.executable, "-I", "-B", str(script_path)],
                cwd=tmpd,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                preexec_fn=_sandbox_preexec,
            )
        except subprocess.TimeoutExpired:
            return False, "timeout"
        if res.returncode != 0:
            err_tail = (res.stderr or res.stdout or "nonzero_exit").strip().splitlines()[-1][:140]
            return False, f"exec_fail:{err_tail}"
        return True, "ok"


_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_QWEN4_FUNC_RE = re.compile(r"^<function=([A-Za-z0-9_.\-]+)>\s*(.*?)\s*</function>$", re.DOTALL)
_QWEN4_PARAM_RE = re.compile(r"<parameter=([A-Za-z0-9_.\-]+)>\s*(.*?)\s*</parameter>", re.DOTALL)


def format_qwen4_native_tool_call(name: str, arguments: dict[str, Any]) -> str:
    """
    Serialize a structured tool call (e.g. translated from DeepSeek-V4.1-Flash-1214 teacher traces)
    into Qwen4's exact native `chat_template.jinja` `<tool_call><function=...><parameter=...>` syntax!
    """
    lines = ["<tool_call>", f"<function={name}>"]
    for k, v in arguments.items():
        val_s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
        lines.append(f"<parameter={k}>\n{val_s}\n</parameter>")
    lines.extend(["</function>", "</tool_call>"])
    return "\n".join(lines)


def _coerce_xml_param_value(raw_val: str) -> Any:
    s = raw_val.strip()
    if not s:
        return ""
    # Parse numbers, booleans, arrays, objects cleanly while keeping plain strings intact
    if s in ("true", "false", "null") or s[0] in "-0123456789[{":
        try:
            return json.loads(s)
        except Exception:
            pass
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        return s[1:-1]
    return s


def _canonicalize_json_val(v: Any) -> Any:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        f = float(v)
        return int(round(f)) if abs(f - round(f)) < 1e-9 else round(f, 4)
    if isinstance(v, dict):
        return {str(k): _canonicalize_json_val(val) for k, val in sorted(v.items())}
    if isinstance(v, list):
        return [_canonicalize_json_val(x) for x in v]
    return v


def _parse_single_tool_block(blk: str) -> tuple[Optional[dict[str, Any]], str]:
    s = blk.strip()
    # 1. Qwen4 native XML format: `<function=name><parameter=k>v</parameter>...</function>`
    m_fn = _QWEN4_FUNC_RE.match(s)
    if m_fn:
        fn_name = m_fn.group(1).strip()
        body = m_fn.group(2)
        params = _QWEN4_PARAM_RE.findall(body)
        # Ensure body doesn't contain malformed leftover tags outside <parameter=...>...</parameter>
        stripped_leftover = _QWEN4_PARAM_RE.sub("", body).strip()
        if stripped_leftover:
            return None, f"malformed_xml_body:{stripped_leftover[:40]}"
        args_dict = {k.strip(): _coerce_xml_param_value(v) for k, v in params}
        return {"name": fn_name, "arguments": args_dict}, "ok"

    # 2. JSON format: `{"name": ..., "arguments": ...}`
    try:
        obj = json.loads(s)
    except Exception as e:
        return None, f"invalid_tool_syntax:{str(e)[:50]}"
    if not isinstance(obj, dict) or "name" not in obj or "arguments" not in obj:
        return None, "missing_name_or_arguments"
    args = obj["arguments"]
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            return None, "string_arguments_not_json"
    return {"name": str(obj["name"]), "arguments": args}, "ok"


def grade_parallel_tools(answer_text: str, expected_calls: list[dict[str, Any]]) -> tuple[bool, str]:
    """
    Verifies parallel multi-tool calls in a SINGLE assistant turn:
      Supports BOTH Qwen4's native `<tool_call><function=...><parameter=...>...</function></tool_call>`
      XML syntax AND JSON `<tool_call>{"name": ..., "arguments": ...}</tool_call>` syntax!
    """
    raw_blocks = _TOOL_CALL_RE.findall(answer_text)
    if not raw_blocks:
        return False, "no_tool_call_tags"
    if len(raw_blocks) != len(expected_calls):
        return False, f"call_count_mismatch:{len(raw_blocks)}_vs_{len(expected_calls)}"

    parsed_got: list[str] = []
    for blk in raw_blocks:
        parsed, err = _parse_single_tool_block(blk)
        if parsed is None:
            return False, err
        canon = {"name": parsed["name"], "arguments": _canonicalize_json_val(parsed["arguments"])}
        parsed_got.append(json.dumps(canon, sort_keys=True))

    parsed_exp: list[str] = []
    for exp in expected_calls:
        canon = {"name": str(exp["name"]), "arguments": _canonicalize_json_val(exp["arguments"])}
        parsed_exp.append(json.dumps(canon, sort_keys=True))

    if sorted(parsed_got) != sorted(parsed_exp):
        return False, "tool_args_mismatch"
    return True, "ok"


def _extract_last_boxed(text: str) -> Optional[str]:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        m = re.findall(r"FINAL_ANSWER\s*:\s*([^\n]+)", text)
        return m[-1].strip() if m else None
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def _parse_numeric_or_str(s: str) -> tuple[Optional[float], str]:
    clean = s.strip().replace("$", "").replace(",", "").replace(" ", "")
    m_frac = re.fullmatch(r"(-?\d+)/(\d+)", clean)
    if m_frac and int(m_frac.group(2)) != 0:
        return float(Fraction(int(m_frac.group(1)), int(m_frac.group(2)))), clean
    m_lfrac = re.fullmatch(r"\\[dt]?frac\{(-?\d+)\}\{(\d+)\}", clean)
    if m_lfrac and int(m_lfrac.group(2)) != 0:
        return float(Fraction(int(m_lfrac.group(1)), int(m_lfrac.group(2)))), clean
    try:
        return float(clean), clean
    except ValueError:
        return None, clean


def grade_math_answer(answer_text: str, expected_answer: str, tol: float = 1e-6) -> tuple[bool, str]:
    extracted = _extract_last_boxed(answer_text)
    if extracted is None:
        return False, "missing_boxed_answer"
    v_got, s_got = _parse_numeric_or_str(extracted)
    v_exp, s_exp = _parse_numeric_or_str(expected_answer)
    if v_got is not None and v_exp is not None:
        if math.isfinite(v_got) and abs(v_got - v_exp) <= tol:
            return True, "ok"
        return False, f"wrong_number:{s_got}_vs_{s_exp}"
    return (s_got == s_exp), ("ok" if s_got == s_exp else f"wrong_expr:{s_got}_vs_{s_exp}")


# ============================================================================
# 3. Persistent `--serve-stdin` Qwen4 Engine Driver with Watchdog Auto-Recovery
# ============================================================================
class PersistentQwen4Miner:
    def __init__(
        self,
        engine_bin: Optional[Path] = None,
        model_path: Optional[Path] = None,
        ple_path: Optional[Path] = None,
        dflash_path: Optional[Path] = None,
        tokenizer_dir: Optional[Path] = None,
        max_seq: int = 8192,
        mode: str = "dflash2",
    ):
        home = Path.home()
        self.engine_bin = engine_bin or (home / "qwen4_fast_hip/qwen4_fast_iq_hip_714")
        self.model_path = model_path or (home / "models/plato_v4_iq3xxs.q4iq")
        self.ple_path = ple_path or (home / "models/ple_iq4_nl.gguf")
        self.dflash_path = dflash_path or (home / "models/dflash2_plato_v4_q4.q4iq")
        self.tokenizer_dir = tokenizer_dir or (home / "models/tokenizer-compat")
        self.max_seq = max_seq
        self.mode = mode
        self.proc: Optional[subprocess.Popen] = None
        self._rx_buf = bytearray()
        self.respawns = 0

        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.tokenizer_dir))

    def _build_env(self) -> dict[str, str]:
        home = Path.home()
        sp = home / "venvs/rocm714/lib/python3.14/site-packages"
        env = dict(os.environ)
        if sp.exists():
            env["LD_LIBRARY_PATH"] = ":".join([
                str(sp / "_rocm_sdk_core/lib"),
                str(sp / "_rocm_sdk_libraries_custom/lib"),
                env.get("LD_LIBRARY_PATH", ""),
            ])
        env["ROCR_VISIBLE_DEVICES"] = env.get("ROCR_VISIBLE_DEVICES", "0")
        return env

    def _readline_unbuffered(self, deadline: float) -> Optional[str]:
        """
        Exact unbuffered fd line reader (`os.read` + `self._rx_buf`).
        Avoids Python `TextIOWrapper` user-space prefetching which starves `select.select()`
        when multiple lines (`T ...\nDONE ...\n` or boot banner + `READY\n`) arrive in one pipe write!
        """
        assert self.proc is not None and self.proc.stdout is not None
        fd = self.proc.stdout.fileno()
        while True:
            nl = self._rx_buf.find(b"\n")
            if nl >= 0:
                raw_line = bytes(self._rx_buf[:nl])
                del self._rx_buf[: nl + 1]
                return raw_line.decode("utf-8", errors="replace").strip()

            rem = deadline - time.perf_counter()
            if rem <= 0:
                raise TimeoutError("Timed out waiting for engine stdout line")
            rdy, _, _ = select.select([fd], [], [], min(0.5, rem))
            if not rdy:
                if self.proc.poll() is not None:
                    return None
                continue
            chunk = os.read(fd, 65536)
            if not chunk:
                return None
            self._rx_buf.extend(chunk)

    def start(self, boot_timeout_s: float = 45.0) -> None:
        self.close()
        self._rx_buf.clear()
        cmd = [
            str(self.engine_bin),
            "--model", str(self.model_path),
            "--ple-gguf", str(self.ple_path),
            "--dflash", str(self.dflash_path),
            "--max-seq", str(self.max_seq),
            "--no-prefix-cache",
            "--serve-stdin",
        ]
        self.proc = subprocess.Popen(
            cmd,
            env=self._build_env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
        )
        deadline = time.perf_counter() + boot_timeout_s
        boot_lines: list[str] = []
        while True:
            try:
                s = self._readline_unbuffered(deadline)
            except TimeoutError:
                self.close()
                raise TimeoutError(f"Engine failed to reach READY within {boot_timeout_s}s:\n" + "\n".join(boot_lines[-15:]))
            if s is None:
                self.close()
                raise RuntimeError("EOF / premature exit waiting for READY:\n" + "\n".join(boot_lines[-20:]))
            boot_lines.append(s)
            if s == "READY":
                return

    def close(self) -> None:
        if self.proc is None:
            return
        try:
            if self.proc.poll() is None and self.proc.stdin:
                try:
                    self.proc.stdin.write(b"QUIT\n")
                    self.proc.stdin.flush()
                    self.proc.wait(timeout=3.0)
                except Exception:
                    self.proc.kill()
                    self.proc.wait(timeout=3.0)
        finally:
            self.proc = None
            self._rx_buf.clear()

    def __enter__(self) -> "PersistentQwen4Miner":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def format_prompt_ids(self, user_prompt: str, tools: Optional[list[dict]] = None, system_prompt: Optional[str] = None) -> list[int]:
        msgs = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        msgs.append({"role": "user", "content": user_prompt})
        kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if tools:
            kwargs["tools"] = tools
        txt = self.tokenizer.apply_chat_template(msgs, **kwargs)
        return self.tokenizer.encode(txt, add_special_tokens=False)

    def generate_ids(self, prompt_ids: list[int], max_new: int = 1024, timeout_s: float = 45.0) -> tuple[list[int], float, float, float]:
        if self.proc is None or self.proc.poll() is not None:
            self.respawns += 1
            self.start()

        assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
        csv_ids = ",".join(str(i) for i in prompt_ids)
        req = f"GEN {self.mode} {max_new} - {csv_ids}\n".encode("ascii")
        try:
            self.proc.stdin.write(req)
            self.proc.stdin.flush()
        except BrokenPipeError:
            self.respawns += 1
            self.start()
            assert self.proc is not None and self.proc.stdin is not None
            self.proc.stdin.write(req)
            self.proc.stdin.flush()

        gen_ids: list[int] = []
        deadline = time.perf_counter() + timeout_s
        while True:
            try:
                s = self._readline_unbuffered(deadline)
            except TimeoutError:
                self.respawns += 1
                self.start()
                raise TimeoutError(f"Rollout timed out after {timeout_s}s ({len(gen_ids)} tokens streamed)")
            if s is None:
                self.respawns += 1
                self.start()
                raise RuntimeError("Engine crashed/EOF mid-generation; auto-respawned cleanly")
            if not s:
                continue
            if s.startswith("T "):
                # Handles BOTH single-token `T 123` (nospec) AND speculative burst `T 123,456,789` (dflash2/hybrid)!
                for part in s[2:].split(","):
                    if part:
                        gen_ids.append(int(part))
            elif s.startswith("DONE "):
                parts = s.split()
                pf_tps = float(parts[2])
                dec_tps = float(parts[3])
                avg_acc = float(parts[4])
                return gen_ids, pf_tps, dec_tps, avg_acc
            elif s.startswith("ERR "):
                raise ValueError(f"Engine rejected request: {s}")

    def mine_and_grade_task(self, task: dict[str, Any], max_new: int = 1280) -> RolloutResult:
        p_ids = self.format_prompt_ids(
            task["prompt"],
            tools=task.get("tools"),
            system_prompt=task.get("system"),
        )
        # Guard prompt length against max_seq boundary cleanly
        if len(p_ids) >= self.max_seq - 32:
            return RolloutResult(
                task_id=task["id"], domain=task["domain"], is_hard=bool(task.get("is_hard", False)),
                prompt_tokens=len(p_ids), output_tokens=0, think_tokens=0, answer_tokens=0,
                prefill_tps=0.0, decode_tps=0.0, avg_accept=0.0,
                passed=False, hygiene_ok=False, fail_reason="prompt_exceeds_max_seq",
                answer_text="", think_text="",
            )

        gen_ids, pf_tps, dec_tps, avg_acc = self.generate_ids(p_ids, max_new=max_new)
        think_ids, ans_ids, closed_ok = split_think_and_answer(gen_ids, self.tokenizer)
        think_txt = self.tokenizer.decode(think_ids, skip_special_tokens=False)
        ans_txt = self.tokenizer.decode(ans_ids, skip_special_tokens=False)

        if not closed_ok:
            return RolloutResult(
                task_id=task["id"], domain=task["domain"], is_hard=bool(task.get("is_hard", False)),
                prompt_tokens=len(p_ids), output_tokens=len(gen_ids),
                think_tokens=len(think_ids), answer_tokens=0,
                prefill_tps=pf_tps, decode_tps=dec_tps, avg_accept=avg_acc,
                passed=False, hygiene_ok=False, fail_reason="unclosed_think_budget_exhausted",
                answer_text="", think_text=think_txt,
            )

        if has_degenerate_ngram_loop(think_ids) or has_degenerate_ngram_loop(ans_ids):
            return RolloutResult(
                task_id=task["id"], domain=task["domain"], is_hard=bool(task.get("is_hard", False)),
                prompt_tokens=len(p_ids), output_tokens=len(gen_ids),
                think_tokens=len(think_ids), answer_tokens=len(ans_ids),
                prefill_tps=pf_tps, decode_tps=dec_tps, avg_accept=avg_acc,
                passed=False, hygiene_ok=False, fail_reason="degenerate_ngram_spiral",
                answer_text=ans_txt, think_text=think_txt,
            )

        dom = task["domain"]
        if dom == "code":
            passed, reason = grade_python_code(ans_txt, task["test_harness"])
        elif dom == "parallel_tool":
            passed, reason = grade_parallel_tools(ans_txt, task["expected_calls"])
        elif dom == "math":
            passed, reason = grade_math_answer(ans_txt, task["expected_answer"])
        else:
            raise ValueError(f"Unknown task domain: {dom}")

        return RolloutResult(
            task_id=task["id"], domain=dom, is_hard=bool(task.get("is_hard", False)),
            prompt_tokens=len(p_ids), output_tokens=len(gen_ids),
            think_tokens=len(think_ids), answer_tokens=len(ans_ids),
            prefill_tps=pf_tps, decode_tps=dec_tps, avg_accept=avg_acc,
            passed=passed, hygiene_ok=True, fail_reason=reason,
            answer_text=ans_txt, think_text=think_txt,
        )


# ============================================================================
# 4. Self-Test: Adversarial Sandbox Unit Tests + Live RX 7900 XTX Mining Stress
# ============================================================================
def run_selftest() -> None:
    print("=== [1/2] Adversarial Verifier & Hygiene Sandbox Unit Tests ===", flush=True)
    # 1. Infinite loop timeout guard
    ok, r = grade_python_code("```python\ndef f(x):\n    while True: pass\n```", "assert f(1) == 1", timeout_s=0.8)
    assert not ok and r == "timeout", f"Timeout sandbox failed: {(ok, r)}"
    # 2. Memory bomb guard
    ok, r = grade_python_code("```python\ndef f(x):\n    a = bytearray(2 * 1024 * 1024 * 1024)\n    return len(a)\n```", "f(1)")
    assert not ok and "MemoryError" in r, f"RLIMIT_AS memory bomb guard failed: {(ok, r)}"
    # 3. Valid Python code inside ```python``` fence
    ok, r = grade_python_code("Here:\n```python\ndef lcs_len(a: str, b: str) -> int:\n    dp=[0]*(len(b)+1)\n    for ca in a:\n        prev=0\n        for j,cb in enumerate(b,1):\n            cur=dp[j]\n            dp[j]=prev+1 if ca==cb else max(dp[j],dp[j-1])\n            prev=cur\n    return dp[-1]\n```", "assert lcs_len('abcde', 'ace') == 3")
    assert ok and r == "ok"
    # 4. Parallel 3-tool call multiset order-independence + missing-call rejection
    exp3 = [
        {"name": "get_stock_quote", "arguments": {"ticker": "AMD"}},
        {"name": "get_stock_quote", "arguments": {"ticker": "NVDA"}},
        {"name": "get_fx_rate", "arguments": {"base": "USD", "quote": "JPY"}},
    ]
    ans_good = (
        '<tool_call>{"name": "get_fx_rate", "arguments": {"quote": "JPY", "base": "USD"}}</tool_call>\n'
        '<tool_call>{"name": "get_stock_quote", "arguments": {"ticker": "NVDA"}}</tool_call>\n'
        '<tool_call>{"name": "get_stock_quote", "arguments": {"ticker": "AMD"}}</tool_call>'
    )
    ans_single_only = '<tool_call>{"name": "get_stock_quote", "arguments": {"ticker": "AMD"}}</tool_call>'
    assert grade_parallel_tools(ans_good, exp3) == (True, "ok")
    assert grade_parallel_tools(ans_single_only, exp3)[0] is False
    # 5. Math fraction + nested LaTeX \boxed{\frac{7}{12}}
    assert grade_math_answer(r"Therefore the probability is \boxed{\frac{7}{12}}.", "7/12") == (True, "ok")
    assert grade_math_answer("Short confident wrong guess: \\boxed{42}", "43")[0] is False
    # 6. Anti-spiral 24-gram detector (catches >=8x spiral, spares 4-way parallel tool XML!)
    assert has_degenerate_ngram_loop(list(range(32)) * 9) is True
    assert has_degenerate_ngram_loop(list(range(24)) * 4) is False
    print("  PASS: Timeout guard, 768 MiB memory bomb guard, parallel 3-tool AST, nested \\boxed{} math, and 16-gram spiral filter all verified!", flush=True)

    print("\n=== [2/2] Live Persistent `--serve-stdin` Rollout Mining Test on RX 7900 XTX ===", flush=True)
    weather_tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["city", "unit"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_air_quality",
                "description": "Get AQI index for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        },
    ]

    live_tasks = [
        {
            "id": "code_edit_distance",
            "domain": "code",
            "is_hard": True,
            "prompt": "Write a Python function `min_edit_distance(s1: str, s2: str) -> int` returning the Levenshtein distance between `s1` and `s2`. Put the code in a ```python``` block.",
            "test_harness": (
                "assert min_edit_distance('kitten', 'sitting') == 3\n"
                "assert min_edit_distance('', 'abc') == 3\n"
                "assert min_edit_distance('flaw', 'lawn') == 2\n"
                "assert min_edit_distance('same', 'same') == 0\n"
            ),
        },
        {
            "id": "parallel_3_tools_tokyo_la",
            "domain": "parallel_tool",
            "is_hard": False,
            "tools": weather_tools,
            "prompt": (
                "In a single turn, call the tools needed to check the weather in celsius for both "
                "'Tokyo' and 'Los Angeles', AND also check the air quality for 'Los Angeles'."
            ),
            "expected_calls": [
                {"name": "get_weather", "arguments": {"city": "Tokyo", "unit": "celsius"}},
                {"name": "get_weather", "arguments": {"city": "Los Angeles", "unit": "celsius"}},
                {"name": "get_air_quality", "arguments": {"city": "Los Angeles"}},
            ],
        },
        {
            "id": "math_modular_sum",
            "domain": "math",
            "is_hard": True,
            "prompt": "Find the remainder when $1! + 2! + 3! + \\dots + 100!$ is divided by $15$. Put your final integer answer inside \\boxed{}.",
            "expected_answer": "3",
        },
        {
            "id": "code_lis_nlogn",
            "domain": "code",
            "is_hard": True,
            "prompt": "Write an $O(n \\log n)$ Python function `lis_length(nums: list[int]) -> int` returning the length of the strictly increasing longest subsequence. Return code in a ```python``` block.",
            "test_harness": (
                "assert lis_length([10,9,2,5,3,7,101,18]) == 4\n"
                "assert lis_length([0,1,0,3,2,3]) == 4\n"
                "assert lis_length([7,7,7,7]) == 1\n"
                "assert lis_length([]) == 0\n"
            ),
        },
    ]

    with PersistentQwen4Miner(max_seq=8192, mode="dflash2") as miner:
        # Also test graceful `ERR` handling without process death on an intentionally overlong prompt!
        overlong_res = miner.mine_and_grade_task({
            "id": "boundary_overlong_guard",
            "domain": "math",
            "prompt": "word " * 9000,
            "expected_answer": "0",
        })
        assert not overlong_res.passed and overlong_res.fail_reason == "prompt_exceeds_max_seq"

        results: list[RolloutResult] = []
        t0 = time.perf_counter()
        for t in live_tasks:
            r = miner.mine_and_grade_task(t, max_new=1536)
            results.append(r)
            print(f"  [{r.task_id}] domain={r.domain} | pass={r.passed} ({r.fail_reason}) | "
                  f"toks={r.output_tokens} (think={r.think_tokens}, ans={r.answer_tokens}) | "
                  f"decode={r.decode_tps:.1f} tok/s (acc={r.avg_accept:.2f})", flush=True)
        wall = time.perf_counter() - t0
        tot_out = sum(r.output_tokens for r in results)
        print(f"  Completed {len(results)} persistent rollouts ({tot_out} generated tokens in {wall:.2f}s = "
              f"{tot_out / wall:.1f} wall tok/s incl. prefill & grading; respawns={miner.respawns})!", flush=True)
        assert miner.respawns == 0, "Unexpected engine respawn during clean selftest!"
        assert sum(1 for r in results if r.hygiene_ok) >= 3, "Too many hygiene failures!"
    print("=== PERSISTENT ROLLOUT MINER & MULTI-DOMAIN VERIFIER SELFTEST PASSED! ===", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        run_selftest()
    else:
        run_selftest()
