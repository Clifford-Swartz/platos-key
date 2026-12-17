r"""
Qwen4-35B-A3B Stage 1: Baseline Evaluation & Hard-Negative / Self-Replay Miner.

Works 100% locally with ZERO cloud dependencies against Strata q4_lite (`http://127.0.0.1:18881/v1`)
or any OpenAI-compatible vLLM endpoint, reading tasks from an existing serialized JSONL
(e.g. `data/coder_v2_stage1/v2_hard_negatives.jsonl`) OR from HuggingFace `datasets` when on RunPod.

Outputs in `--out-dir`:
  - qwen4_stage1_baseline.json       (per-category pass@1, truncation rate, avg tokens, fail breakdown)
  - qwen4_hard_negatives.jsonl       (tasks Qwen4 fails -> sent to Stage 2 teacher harvest)
  - qwen4_native_self_replay.jsonl   (hygiene-clean Qwen4 solves -> anti-forgetting self-replay)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from qwen4_plato_common import is_hygiene_clean_cot  # noqa: E402


def extract_code_block(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    if "def " in text or "class " in text or "import " in text:
        return text.strip()
    return ""


def build_test_script(code: str, item: dict[str, Any]) -> str:
    cat = item.get("category", "")
    test = item.get("test", "")
    ep = item.get("entry_point", "")
    if cat == "bigcodebench":
        return (
            "import matplotlib\nmatplotlib.use('Agg')\n"
            + code + "\n\n" + test + "\n\n"
            "import unittest\n"
            "suite = unittest.defaultTestLoader.loadTestsFromModule(__import__('__main__'))\n"
            "res = unittest.TextTestRunner(verbosity=0).run(suite)\n"
            "raise SystemExit(0 if res.wasSuccessful() else 1)\n"
        )
    if cat == "leetcode":
        return (
            "from typing import *\nimport math, collections, heapq, bisect, itertools, functools, re\n"
            "from collections import defaultdict, Counter, deque\n"
            + code + "\n\n" + test + "\n\n"
            + (f"check({ep})\n" if ep and "check(" not in test else "")
        )
    return code + "\n\n" + test + "\n"


def grade_one(args: tuple[str, dict[str, Any], float]) -> tuple[bool, str]:
    content, item, timeout_s = args
    code = extract_code_block(content)
    if not code:
        return False, "no_code"
    script = build_test_script(code, item)
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(script)
        path = tf.name
    try:
        proc = subprocess.run(
            [sys.executable, path],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env={**os.environ, "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg"},
        )
        if proc.returncode == 0:
            return True, "pass"
        err = (proc.stderr or proc.stdout or "").strip()
        if "ModuleNotFoundError" in err or "ImportError" in err:
            return False, "import_error"
        if "SyntaxError" in err or "IndentationError" in err:
            return False, "syntax_error"
        return False, "test_fail"
    except subprocess.TimeoutExpired:
        return False, "timeout"
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def query_openai(api_base: str, model: str, messages: list[dict], reasoning_effort: str, max_tokens: int) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "reasoning_effort": reasoning_effort,
    }
    req = urllib.request.Request(
        api_base.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choice = data["choices"][0]
    msg = choice["message"]
    return {
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or "",
        "finish_reason": choice.get("finish_reason") or "stop",
        "usage": data.get("usage") or {},
        "timings": data.get("timings") or {},
        "elapsed_s": round(time.time() - t0, 2),
    }


def load_tasks_from_jsonl(path: Path, per_cat: dict[str, int]) -> list[dict[str, Any]]:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    picked: list[dict[str, Any]] = []
    counts: Counter = Counter()
    for r in rows:
        cat = r.get("category", "unknown")
        if cat in per_cat and counts[cat] < per_cat[cat]:
            picked.append(r)
            counts[cat] += 1
    return picked


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--api-base", default="http://127.0.0.1:18881/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--input-jsonl", required=True, help="Cached JSONL of coding tasks (e.g. v2_hard_negatives.jsonl)")
    ap.add_argument("--per-cat", default="leetcode:25,bigcodebench:15", help="Comma-separated category:limit pairs")
    ap.add_argument("--reasoning-effort", default="high", choices=("off", "low", "high", "xhigh"))
    ap.add_argument("--max-tokens", type=int, default=3072)
    ap.add_argument("--max-think-chars", type=int, default=3500)
    ap.add_argument("--timeout-s", type=float, default=12.0)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    per_cat: dict[str, int] = {}
    for part in args.per_cat.split(","):
        if ":" in part:
            k, v = part.split(":", 1)
            per_cat[k.strip()] = int(v.strip())

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks_from_jsonl(Path(args.input_jsonl), per_cat)
    print(f"Loaded {len(tasks)} tasks ({per_cat}) from {Path(args.input_jsonl).name}", flush=True)

    outputs = []
    t0 = time.time()
    tot_toks = 0
    for i, item in enumerate(tasks, 1):
        res = query_openai(args.api_base, args.model, item["messages"], args.reasoning_effort, args.max_tokens)
        outputs.append((res, item))
        ct = int((res["usage"] or {}).get("completion_tokens") or (res["timings"] or {}).get("predicted_n") or 0)
        tot_toks += ct
        if i % 5 == 0 or i == len(tasks):
            tps = float((res["timings"] or {}).get("predicted_per_second") or 0.0)
            print(
                f"  [{i:3d}/{len(tasks)}] cat={item.get('category')} tok={ct} "
                f"tg={tps:.1f} t/s fin={res['finish_reason']} wall={res['elapsed_s']}s "
                f"(cum {time.time()-t0:.0f}s)",
                flush=True,
            )

    with ProcessPoolExecutor(max_workers=8) as ex:
        grades = list(ex.map(grade_one, [(r["content"], it, args.timeout_s) for r, it in outputs]))

    hard_negs = []
    self_replay = []
    by_cat: dict[str, dict[str, Any]] = {}
    for (res, item), (ok, reason) in zip(outputs, grades):
        cat = item.get("category", "unknown")
        st = by_cat.setdefault(cat, {"total": 0, "passed": 0, "truncated": 0, "toks": [], "think_chars": [], "fails": Counter()})
        ct = int((res["usage"] or {}).get("completion_tokens") or (res["timings"] or {}).get("predicted_n") or 0)
        st["total"] += 1
        st["toks"].append(ct)
        st["think_chars"].append(len(res["reasoning"]))
        if res["finish_reason"] == "length":
            st["truncated"] += 1
        if ok:
            st["passed"] += 1
            if is_hygiene_clean_cot(res["reasoning"], max_chars=args.max_think_chars):
                comp = (f"<think>\n{res['reasoning']}\n</think>\n" if res["reasoning"] else "") + res["content"]
                self_replay.append({
                    **item,
                    "source": "qwen4_self_replay",
                    "completion_text": comp,
                    "reasoning_chars": len(res["reasoning"]),
                    "completion_tokens": ct,
                })
        else:
            st["fails"][reason] += 1
            hard_negs.append({
                **item,
                "qwen4_fail_reason": reason,
                "qwen4_finish": res["finish_reason"],
                "qwen4_completion_tokens": ct,
            })

    summary_cats = {}
    tot_n = sum(v["total"] for v in by_cat.values())
    tot_p = sum(v["passed"] for v in by_cat.values())
    tot_tr = sum(v["truncated"] for v in by_cat.values())
    for cat, v in by_cat.items():
        summary_cats[cat] = {
            "total": v["total"],
            "passed": v["passed"],
            "acc_pct": round(100.0 * v["passed"] / max(1, v["total"]), 2),
            "truncated": v["truncated"],
            "mean_tokens": round(sum(v["toks"]) / max(1, len(v["toks"])), 1),
            "mean_think_chars": round(sum(v["think_chars"]) / max(1, len(v["think_chars"])), 1),
            "fails": dict(v["fails"]),
        }

    (out_dir / "qwen4_hard_negatives.jsonl").write_text("\n".join(json.dumps(x) for x in hard_negs) + "\n", encoding="utf-8")
    (out_dir / "qwen4_native_self_replay.jsonl").write_text("\n".join(json.dumps(x) for x in self_replay) + "\n", encoding="utf-8")
    summary = {
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "max_tokens": args.max_tokens,
        "total": tot_n,
        "passed": tot_p,
        "acc_pct": round(100.0 * tot_p / max(1, tot_n), 2),
        "truncated": tot_tr,
        "hard_negatives": len(hard_negs),
        "clean_self_replay": len(self_replay),
        "total_completion_tokens": tot_toks,
        "elapsed_s": round(time.time() - t0, 1),
        "by_category": summary_cats,
    }
    (out_dir / "qwen4_stage1_baseline.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== STAGE 1 SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
