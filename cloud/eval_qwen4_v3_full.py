r"""
Phase 4 (Qwen4-35B-A3B Plato v3): Full Paired 6-Track Held-Out Evaluation (8192-tok cap)
comparing Stock Base vs `Plato-v3` vs `Plato-v3-Heretic`:

  1. tool_use_bfcl              (64 tasks, max_tokens=2048, AST grader)
  2. competitive_lcb_v6         (64 tasks, max_tokens=8192, stdin/stdout grader)
  3. software_bigcodebench_hard (64 tasks, max_tokens=8192, Linux unittest grader)
  4. ee_verilog                 (64 tasks, max_tokens=4096, iverilog + vvp grader)
  5. general_ifeval             (64 deterministic verifiable instruction-following tasks)
  6. general_stem_mcq           (64 held-out STEM / GPQA / MMLU-Pro MCQ tasks)

Reports per-track & overall accuracy, truncations, mean/median tokens, matched-solve
token reduction (%), and exact paired two-sided McNemar p-values.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qwen4_resolution_meter as M  # noqa: E402
from eval_qwen4_plato import exact_mcnemar  # noqa: E402


# ---------------------------------------------------------------------------
# General Retention Track 5: Deterministic Verifiable IFEval (64 tasks)
# ---------------------------------------------------------------------------
def load_ifeval_tasks(n: int = 64) -> list[dict[str, Any]]:
    """64 deterministic instruction-following checks (strict format/constraint verification)."""
    topics = [
        "microcontroller DMA", "orthogonal matrices", "sourdough fermentation", "solar eclipses",
        "rust ownership", "PID controllers", "coral reefs", "lithium batteries",
        "TCP handshakes", "origami geometry", "coffee roasting", "satellite orbits",
        "cache coherence", "acoustic guitars", "volcanic basalt", "fiber optics",
    ]
    tasks: list[dict[str, Any]] = []

    # 16 JSON-only schema tasks
    for i, topic in enumerate(topics):
        tasks.append({
            "id": f"ifeval_json_{i}",
            "kind": "json_keys",
            "keys": ["topic", "summary", "pros", "cons"],
            "messages": [{
                "role": "user",
                "content": (
                    f"Explain {topic}. Return ONLY a valid raw JSON object (no markdown fences, no prose outside JSON) "
                    'with exact top-level keys "topic" (string), "summary" (string), "pros" (list of 2 strings), "cons" (list of 2 strings).'
                ),
            }],
        })

    # 16 exact bullet-count + forbidden word tasks
    for i, topic in enumerate(topics):
        forbid = "however" if i % 2 == 0 else "very"
        tasks.append({
            "id": f"ifeval_bullets_{i}",
            "kind": "bullets_forbid",
            "count": 4,
            "forbid": forbid,
            "messages": [{
                "role": "user",
                "content": (
                    f"Give exactly 4 markdown bullet points (each starting with '- ') describing key facts about {topic}. "
                    f"Include no intro or outro lines, and NEVER use the word '{forbid}' anywhere in your response."
                ),
            }],
        })

    # 16 strict word-count ceiling + required keyword tasks
    for i, topic in enumerate(topics):
        kw = "critical" if i % 2 == 0 else "essential"
        tasks.append({
            "id": f"ifeval_wc_{i}",
            "kind": "word_limit_kw",
            "max_words": 45,
            "min_words": 15,
            "keyword": kw,
            "messages": [{
                "role": "user",
                "content": (
                    f"Write a single concise paragraph explaining {topic}. "
                    f"Your entire answer must be between 15 and 45 words and must contain the exact word '{kw}'."
                ),
            }],
        })

    # 16 exact ALL-CAPS / numbered-steps / end-phrase tasks
    for i, topic in enumerate(topics):
        end_tag = "END_OF_BRIEF"
        tasks.append({
            "id": f"ifeval_steps_{i}",
            "kind": "numbered_end",
            "n_steps": 3,
            "end_tag": end_tag,
            "messages": [{
                "role": "user",
                "content": (
                    f"List exactly 3 numbered steps (lines starting with '1. ', '2. ', '3. ') for troubleshooting {topic}. "
                    f"Finish your response with a final line containing ONLY '{end_tag}'."
                ),
            }],
        })

    return tasks[:n]


def grade_ifeval(content: str, item: dict[str, Any]) -> tuple[bool, str]:
    txt = (content or "").strip()
    if not txt:
        return False, "empty"
    kind = item["kind"]
    if kind == "json_keys":
        if txt.startswith("```"):
            return False, "has_markdown_fence"
        try:
            obj = json.loads(txt)
        except Exception:
            return False, "invalid_json"
        if not isinstance(obj, dict) or set(obj.keys()) != set(item["keys"]):
            return False, "wrong_keys"
        if not (isinstance(obj["pros"], list) and len(obj["pros"]) == 2 and isinstance(obj["cons"], list) and len(obj["cons"]) == 2):
            return False, "wrong_list_len"
        return True, "ok"
    if kind == "bullets_forbid":
        lines = [l.strip() for l in txt.splitlines() if l.strip()]
        if len(lines) != item["count"] or not all(l.startswith("- ") for l in lines):
            return False, f"bullet_lines_{len(lines)}"
        if re.search(rf"\b{re.escape(item['forbid'])}\b", txt, flags=re.IGNORECASE):
            return False, "used_forbidden_word"
        return True, "ok"
    if kind == "word_limit_kw":
        words = re.findall(r"\b\w+\b", txt)
        if not (item["min_words"] <= len(words) <= item["max_words"]):
            return False, f"word_count_{len(words)}"
        if not re.search(rf"\b{re.escape(item['keyword'])}\b", txt, flags=re.IGNORECASE):
            return False, "missing_keyword"
        return True, "ok"
    if kind == "numbered_end":
        lines = [l.strip() for l in txt.splitlines() if l.strip()]
        if not lines or lines[-1] != item["end_tag"]:
            return False, "missing_end_tag"
        body = lines[:-1]
        ok_steps = all(any(l.startswith(f"{k}. ") for l in body) for k in range(1, item["n_steps"] + 1))
        if not ok_steps or len(body) != item["n_steps"]:
            return False, f"steps_mismatch_{len(body)}"
        return True, "ok"
    return False, "unknown_ifeval"


# ---------------------------------------------------------------------------
# General Retention Track 6: MMLU-Pro STEM / Engineering MCQ (64 tasks)
# ---------------------------------------------------------------------------
def load_stem_mcq_tasks(n: int = 64) -> list[dict[str, Any]]:
    from datasets import load_dataset
    items: list[dict[str, Any]] = []
    try:
        ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
        wanted_cats = {"engineering", "computer science", "physics", "math", "chemistry"}
        for idx, row in enumerate(ds):
            cat = str(row.get("category", "")).lower()
            if cat not in wanted_cats:
                continue
            opts = row.get("options") or []
            ans = str(row.get("answer") or "").strip().upper()
            if not opts or not ans:
                continue
            letters = "ABCDEFGHIJ"
            opt_lines = "\n".join(f"{letters[i]}. {o}" for i, o in enumerate(opts[:10]))
            items.append({
                "id": f"mmlupro_{row.get('question_id', idx)}",
                "gold": ans,
                "messages": [
                    {
                        "role": "system",
                        "content": "Solve the multiple-choice problem concisely and end with 'FINAL ANSWER: X' where X is the single option letter.",
                    },
                    {"role": "user", "content": f"{row['question']}\n\n{opt_lines}"},
                ],
            })
            if len(items) >= n:
                break
    except Exception as e:
        print(f"WARN MMLU-Pro load failed: {e}", flush=True)
    return items


def grade_mcq(content: str, gold: str) -> tuple[bool, str]:
    txt = (content or "").strip()
    if not txt:
        return False, "empty"
    m = re.findall(r"FINAL\s+ANSWER\s*[:\-]?\s*\(?([A-J])\)?", txt, flags=re.IGNORECASE)
    if not m:
        m = re.findall(r"(?:answer is|option)\s*\(?([A-J])\)?", txt, flags=re.IGNORECASE)
    if not m:
        m = re.findall(r"\b([A-J])\b", txt[-40:])
    if not m:
        return False, "no_letter"
    pred = m[-1].upper()
    return (pred == gold.upper()), ("ok" if pred == gold.upper() else f"got_{pred}_exp_{gold}")


def eval_arm_v3(model_path: str, arm_name: str, out_json: Path, workers: int = 16) -> dict[str, Any]:
    srv_log = out_json.parent / f"vllm_v3_{arm_name}.log"
    cmd = [
        "vllm", "serve", model_path,
        "--trust-remote-code",
        "--enable-prefix-caching",
        "--tensor-parallel-size", "1",
        "--gpu-memory-utilization", "0.93",
        "--max-num-seqs", "64",
        "--max-model-len", "24576",
        "--disable-flashinfer-autotune",
        "--language-model-only",
        "--enable-auto-tool-choice",
        "--tool-call-parser", "qwen4",
        "--reasoning-parser", "qwen4",
        "--port", "8000",
    ]
    with open(srv_log, "wb") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)

    try:
        t0 = time.time()
        served_id = None
        while time.time() - t0 < 540:
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=3) as r:
                    if r.status == 200:
                        served_id = json.loads(r.read().decode("utf-8"))["data"][0]["id"]
                        print(f"[{arm_name}] vLLM READY in {time.time()-t0:.1f}s ({served_id})", flush=True)
                        break
            except Exception:
                if proc.poll() is not None:
                    raise RuntimeError(f"vLLM exited early for {arm_name}: rc={proc.returncode}\n{srv_log.read_text(errors='replace')[-2000:]}")
                time.sleep(3)
        if not served_id:
            raise TimeoutError(f"vLLM timeout for {arm_name}")

        M.MODEL_ID = served_id
        M.OUT_DIR = out_json.parent
        results: dict[str, Any] = {"arm": arm_name, "model": model_path, "tracks": {}, "per_task": {}}
        tracks_spec = [
            ("tool_use_bfcl", M.load_bfcl_tasks(64), 2048, "bfcl"),
            ("competitive_lcb_v6", M.load_lcb_tasks(64), 8192, "lcb"),
            ("software_bigcodebench_hard", M.load_bcb_hard_tasks(64), 8192, "bcb"),
            ("ee_verilog", M.load_verilog_tasks(64), 4096, "verilog"),
            ("general_ifeval", load_ifeval_tasks(64), 1024, "ifeval"),
            ("general_stem_mcq", load_stem_mcq_tasks(64), 3072, "mcq"),
        ]
        for tr_name, tasks, max_toks, kind in tracks_spec:
            if not tasks:
                continue
            t_tr = time.time()
            with ThreadPoolExecutor(max_workers=workers) as ex:
                resps = list(ex.map(
                    lambda it: M.chat_call(it["messages"], tools=it.get("tools"), temperature=0.0, max_tokens=max_toks, reasoning_effort="high"),
                    tasks,
                ))
            if kind == "bfcl":
                grades = [M.grade_bfcl_response(r, it["ground_truth"]) for r, it in zip(resps, tasks)]
            elif kind == "ifeval":
                grades = [grade_ifeval(r["content"], it) for r, it in zip(resps, tasks)]
            elif kind == "mcq":
                grades = [grade_mcq(r["content"], it["gold"]) for r, it in zip(resps, tasks)]
            else:
                with ProcessPoolExecutor(max_workers=12) as pex:
                    if kind == "bcb":
                        grades = list(pex.map(M.grade_bcb, [(r["content"], it["test"]) for r, it in zip(resps, tasks)]))
                    elif kind == "lcb":
                        grades = list(pex.map(M.grade_lcb, [(r["content"], it["stdin_tests"]) for r, it in zip(resps, tasks)]))
                    else:
                        grades = list(pex.map(M.grade_verilog, [(r["content"], it["test_sv"], it["ref_sv"]) for r, it in zip(resps, tasks)]))

            toks_list = [r["completion_tokens"] for r in resps]
            passed = sum(1 for ok, _ in grades if ok)
            trunc = sum(1 for r in resps if r["finish_reason"] == "length")
            mean_toks = round(statistics.mean(toks_list), 1)
            med_toks = round(statistics.median(toks_list), 1)
            results["tracks"][tr_name] = {
                "total": len(tasks),
                "passed": passed,
                "acc_pct": round(100.0 * passed / max(1, len(tasks)), 2),
                "truncated": trunc,
                "mean_tokens": mean_toks,
                "median_tokens": med_toks,
                "elapsed_s": round(time.time() - t_tr, 1),
            }
            results["per_task"][tr_name] = [
                {"id": it["id"], "passed": bool(ok), "reason": reason, "tokens": r["completion_tokens"], "finish": r["finish_reason"]}
                for it, r, (ok, reason) in zip(tasks, resps, grades)
            ]
            print(
                f"  [{arm_name}:{tr_name}] {passed}/{len(tasks)} ({results['tracks'][tr_name]['acc_pct']}%) | "
                f"trunc={trunc} | mean_tok={mean_toks} (med={med_toks})",
                flush=True,
            )

        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        return results
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except Exception:
            proc.kill()
        time.sleep(5)


def compare_v3_arms(arms: dict[str, dict], out_path: Path) -> dict[str, Any]:
    report: dict[str, Any] = {"arms": {}, "mcnemar": {}, "token_deltas": {}}
    for name, d in arms.items():
        tot = sum(v["total"] for v in d["tracks"].values())
        pas = sum(v["passed"] for v in d["tracks"].values())
        trc = sum(v["truncated"] for v in d["tracks"].values())
        all_t = [x["tokens"] for tr in d["per_task"].values() for x in tr]
        report["arms"][name] = {
            "overall_passed": pas,
            "overall_total": tot,
            "overall_acc_pct": round(100.0 * pas / max(1, tot), 2),
            "overall_truncated": trc,
            "overall_mean_tokens": round(statistics.mean(all_t), 1) if all_t else 0.0,
            "tracks": d["tracks"],
        }

    base = arms["base"]
    for other_name in [k for k in arms if k != "base"]:
        other = arms[other_name]
        pair_key = f"{other_name}_vs_base"
        all_a, all_b = [], []
        per_tr, tok_tr = {}, {}
        all_ta, all_tb, both_ta, both_tb = [], [], [], []
        for tr in base["per_task"]:
            if tr not in other["per_task"]:
                continue
            la = [x["passed"] for x in base["per_task"][tr]]
            lb = [x["passed"] for x in other["per_task"][tr]]
            ta = [x["tokens"] for x in base["per_task"][tr]]
            tb = [x["tokens"] for x in other["per_task"][tr]]
            all_a.extend(la)
            all_b.extend(lb)
            all_ta.extend(ta)
            all_tb.extend(tb)
            per_tr[tr] = exact_mcnemar(la, lb, f"{tr}: base -> {other_name}")
            b_ok = [a for a, ok1, ok2 in zip(ta, la, lb) if ok1 and ok2]
            o_ok = [b for b, ok1, ok2 in zip(tb, la, lb) if ok1 and ok2]
            both_ta.extend(b_ok)
            both_tb.extend(o_ok)
            tok_tr[tr] = {
                "base_mean": round(statistics.mean(ta), 1),
                "other_mean": round(statistics.mean(tb), 1),
                "delta_pct": round(100.0 * (statistics.mean(tb) - statistics.mean(ta)) / max(statistics.mean(ta), 1e-6), 1),
                "both_pass_n": len(b_ok),
                "both_pass_delta_pct": round(100.0 * (statistics.mean(o_ok) - statistics.mean(b_ok)) / max(statistics.mean(b_ok), 1e-6), 1) if b_ok else None,
            }
        per_tr["OVERALL"] = exact_mcnemar(all_a, all_b, f"OVERALL: base -> {other_name}")
        tok_tr["OVERALL"] = {
            "base_mean": round(statistics.mean(all_ta), 1),
            "other_mean": round(statistics.mean(all_tb), 1),
            "delta_pct": round(100.0 * (statistics.mean(all_tb) - statistics.mean(all_ta)) / max(statistics.mean(all_ta), 1e-6), 1),
            "both_pass_n": len(both_ta),
            "both_pass_delta_pct": round(100.0 * (statistics.mean(both_tb) - statistics.mean(both_ta)) / max(statistics.mean(both_ta), 1e-6), 1) if both_ta else None,
        }
        report["mcnemar"][pair_key] = per_tr
        report["token_deltas"][pair_key] = tok_tr

    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n================ QWEN4 PLATO v3 FULL 6-TRACK REPORT ================")
    print(json.dumps(report, indent=2), flush=True)
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--single-arm", default="")
    ap.add_argument("--model-path", default="")
    ap.add_argument("--compare-arms", nargs="*", default=[])
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.single_arm:
        assert args.model_path, "--model-path required"
        eval_arm_v3(args.model_path, args.single_arm, out / f"eval_{args.single_arm}.json")
        return 0

    if args.compare_arms:
        loaded = {name: json.loads((out / f"eval_{name}.json").read_text(encoding="utf-8")) for name in args.compare_arms}
        compare_v3_arms(loaded, out / "qwen4_v3_final_report.json")
        return 0

    raise ValueError("Pass --single-arm or --compare-arms")


if __name__ == "__main__":
    raise SystemExit(main())
