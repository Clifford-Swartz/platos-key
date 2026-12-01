"""
Stage 3 — Held-Out 164-Problem HumanEval Executable A/B Evaluator + McNemar Significance Test.

Compares:
  - Arm 0: Base Student (unmodified)
  - Arm A: Plain LoRA SFT (lambda = 0.0)
  - Arm B: Plato's Key Manifold LoRA (lambda > 0.0)

Uses greedy decoding on all 164 HumanEval problems (100% disjoint from MBPP train set),
executes each candidate in an isolated subprocess with strict 3s timeout, and prints a
paired head-to-head comparison table (Arm B wins vs Arm A wins + exact McNemar p-value).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from peft import PeftModel
from scipy.stats import binomtest
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


def extract_code_body(raw: str, entry_point: str, prompt: str) -> str:
    """Robustly extract runnable Python code whether model outputs fenced block or raw continuation."""
    m = re.search(r"```(?:python)?\s*\n(.*?)```", raw, flags=re.DOTALL | re.IGNORECASE)
    body = m.group(1) if m else (raw.split("```")[0] if "```" in raw else raw)
    # If model wrote the full function definition including `def <entry_point>`, use it directly;
    # otherwise append it as the body continuation of HumanEval's `prompt`.
    if re.search(rf"^\s*def\s+{re.escape(entry_point)}\b", body, flags=re.MULTILINE):
        return body
    return prompt + body


def run_humaneval_test(code: str, test_code: str, entry_point: str) -> tuple[bool, str]:
    script = f"{code}\n\n{test_code}\n\ncheck({entry_point})\nprint('__HE_PASS__')\n"
    try:
        r = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=3.0)
        if r.returncode == 0 and "__HE_PASS__" in r.stdout:
            return True, "PASS"
        lines = (r.stderr or r.stdout).strip().splitlines()
        return False, lines[-1][:120] if lines else f"rc={r.returncode}"
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"


@torch.no_grad()
def eval_model_on_humaneval(
    student_id: str,
    adapter_dir: Path | None,
    label: str,
    problems: list[dict[str, Any]],
    batch_size: int = 8,
    max_new_tokens: int = 384,
) -> dict[str, Any]:
    print(f"\n=== Evaluating [{label}] on {len(problems)} HumanEval problems ===")
    tok = AutoTokenizer.from_pretrained(student_id, trust_remote_code=True, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        student_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    if adapter_dir is not None:
        model = PeftModel.from_pretrained(model, str(adapter_dir))
        model = model.merge_and_unload()
    model.eval()

    prompts = [
        (
            "Complete the following Python function cleanly and accurately. "
            "Output ONLY valid Python code:\n```python\n" + p["prompt"]
        )
        for p in problems
    ]

    t0 = time.time()
    generations: list[str] = []
    for i in tqdm(range(0, len(prompts), batch_size), desc=f"Gen {label}"):
        batch_p = prompts[i : i + batch_size]
        enc = tok(batch_p, return_tensors="pt", padding=True, truncation=True, max_length=768).to(model.device)
        prompt_len = enc["input_ids"].shape[1]
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
        )
        for row in out:
            gen_txt = tok.decode(row[prompt_len:], skip_special_tokens=True)
            generations.append(gen_txt)

    del model
    torch.cuda.empty_cache()

    passed_map: dict[str, bool] = {}
    errors: dict[str, str] = {}
    n_pass = 0
    for p, raw in zip(problems, generations):
        tid = p["task_id"]
        code = extract_code_body(raw, p["entry_point"], p["prompt"])
        ok, msg = run_humaneval_test(code, p["test"], p["entry_point"])
        passed_map[tid] = ok
        if ok:
            n_pass += 1
        else:
            errors[tid] = msg

    elapsed = round(time.time() - t0, 1)
    pct = 100.0 * n_pass / max(1, len(problems))
    print(f"  => [{label}] HumanEval pass@1: {n_pass}/{len(problems)} ({pct:.2f}%) in {elapsed}s")
    return {
        "label": label,
        "passed": n_pass,
        "total": len(problems),
        "pass_at_1": round(pct, 2),
        "elapsed_s": elapsed,
        "by_task": passed_map,
        "sample_errors": dict(list(errors.items())[:10]),
    }


def main():
    ap = argparse.ArgumentParser(description="Evaluate Base vs SFT vs Plato LoRA on 164 HumanEval tasks")
    ap.add_argument("--student", default="Qwen/Qwen3-8B")
    ap.add_argument("--run-dir", default="runs/ablation_01")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-problems", type=int, default=164)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    summary = json.loads((run_dir / "train_summary.json").read_text(encoding="utf-8"))
    ds = load_dataset("openai/openai_humaneval", split="test")
    problems = list(ds)[: args.max_problems]

    results = []
    # Arm 0: unmodified base student
    results.append(
        eval_model_on_humaneval(args.student, None, "arm0_base", problems, batch_size=args.batch_size)
    )
    # Every trained arm from Stage 2
    for arm in summary["arms"]:
        results.append(
            eval_model_on_humaneval(
                args.student,
                Path(arm["adapter_dir"]),
                arm["arm"],
                problems,
                batch_size=args.batch_size,
            )
        )

    print("\n================ FINAL HUMANEVAL ABLATION TABLE ================")
    print(f"  Teacher: {summary['teacher']}")
    print(f"  Student: {summary['student']}")
    for r in results:
        print(f"  {r['label']:<24s} : {r['passed']:>3d}/{r['total']} ({r['pass_at_1']:5.2f}%)")

    # Paired McNemar comparison vs Arm A (Plain SFT)
    arm_a = next((r for r in results if r["label"] == "armA_sft"), None)
    mcnemar = {}
    if arm_a:
        for r in results:
            if not r["label"].startswith("armB_"):
                continue
            b_wins = sum(1 for k in arm_a["by_task"] if r["by_task"][k] and not arm_a["by_task"][k])
            a_wins = sum(1 for k in arm_a["by_task"] if arm_a["by_task"][k] and not r["by_task"][k])
            n_disc = b_wins + a_wins
            pval = float(binomtest(b_wins, n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
            mcnemar[r["label"]] = {"plato_only_pass": b_wins, "sft_only_pass": a_wins, "mcnemar_p": round(pval, 4)}
            print(
                f"\n  Paired {r['label']} vs armA_sft: "
                f"Plato-only PASS = {b_wins}, SFT-only PASS = {a_wins} (exact McNemar p = {pval:.4f})"
            )

    report = {"summary": summary, "eval": results, "mcnemar_vs_sft": mcnemar}
    out_p = run_dir / "eval_report.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full evaluation report -> {out_p}")


if __name__ == "__main__":
    main()
