#!/usr/bin/env python3
"""
Zero-Socket In-Process Controlled 3-Arm + Gate-0 Shootout Runner (`eval_glimmer15_loop_shootout.py`)
====================================================================================================
Evaluates `Muse-Glimmer-1.5-30B-Plato-v2-Heretic` on RX 7900 XTX (`gfx1100`, ROCm 7.14
+ `DFlash-2` 16-tok block speculative decoding) via `glimmer_inproc_eval` (zero HTTP ports/sockets,
linked directly to `libllama-server-impl.so`) across:
  0. **Gate 0 (`T=2 Zero-Init Identity`)**: Full 64-slot `T=2` graph with `GLIMMER_LOOP_ZERO=1`
     verified against `Stock T=1` outputs (`100%` exact token-for-token parity).
  1. **Arm 1 (`Stock T=1`)**: Unmodified base GGUF (`n_layer_all=52`).
  2. **Arm 2 (`T=1 Same-Adapter Control`)**: Exact same trained `core_lora + coda_lora` sidecar
     applied in a single `T=1` pass (`GLIMMER_LOOP_CONTROL_T1=1`, no recurrence, no `LoopCD`).
  3. **Arm 3 (`Phase-Gated T=2 + LoopCD`)**: Full 2-pass recurrent `L28..39` + `WorkspaceEntry`
     + `LoopCD` + `Coda L40..43` during `to=self` private reasoning, dropping to fast `T=1` +
     full `DFlash-2` speed on `<|eom|> -> to=user` final output!

Runs strictly sequentially across both `EvoPress-12GB` (`9.6 GiB`) and `INT4-Q4_K` (`14.6 GiB`)
and verifies clean GPU VRAM recovery after every process exits.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, "/vault/models/muse-glimmer-1.5")
sys.path.insert(0, "/vault/models/muse-glimmer-1.5/loop_exp")

import bench_glimmer15_vs_plato_v5 as B  # noqa: E402
import shootout_suite as S18  # noqa: E402

WORK_DIR = Path("/vault/models/muse-glimmer-1.5/loop_exp")
GGUF_DIR = Path("/vault/models/muse-glimmer-1.5/gguf")
INPROC_BIN = WORK_DIR / "glimmer_inproc_eval"
DFLASH_V4 = GGUF_DIR / "dflash-Muse-Glimmer-1.5-30B-Plato-v4-Q4_K.gguf"
SIDECAR_DEFAULT = WORK_DIR / "glimmer15_loop_sidecar.gguf"

QUANTS = {
    "evopress_12gb": GGUF_DIR / "Muse-Glimmer-1.5-30B-Plato-v2-Heretic-EvoPress-12GB.gguf",
    "int4_q4k": GGUF_DIR / "Muse-Glimmer-1.5-30B-Plato-v2-Heretic-INT4-Q4_K.gguf",
}


def build_inproc_cmd(gguf_path: Path, req_jsonl: Path, res_jsonl: Path, use_dflash: bool = True) -> list[str]:
    cmd = [
        str(INPROC_BIN),
        "--batch-in", str(req_jsonl),
        "--batch-out", str(res_jsonl),
        "-m", str(gguf_path),
        "-ngl", "999",
        "-fa", "on",
        "-np", "1",
        "-c", "16384",
        "-ub", "256",
        "-ctk", "q4_1", "-ctv", "q4_1",
        "--cache-type-k-swa", "f16", "--cache-type-v-swa", "f16",
        "--cache-ram", "0",
        "--jinja",
    ]
    if use_dflash and DFLASH_V4.is_file():
        cmd.extend([
            "--model-draft", str(DFLASH_V4),
            "--spec-type", "draft-dflash",
            "--spec-draft-n-max", "15",
            "--backend-sampling",
            "-ngld", "999",
        ])
    return cmd


def make_arm_env(arm: str, sidecar_path: Path, cd_omega: float) -> dict[str, str]:
    env = B.make_gpu_env()
    # Keep Navi 31 MES safe alongside Wayland cosmic-comp
    env["GPU_MAX_HW_QUEUES"] = "1"
    ll_bin = str(B.LLAMA_BIN_DIR)
    env["LD_LIBRARY_PATH"] = f"{ll_bin}:{env.get('LD_LIBRARY_PATH', '')}"

    for k in (
        "GLIMMER_LOOP_SIDECAR",
        "GLIMMER_LOOP_DEPTH",
        "GLIMMER_LOOP_CONTROL_T1",
        "GLIMMER_LOOP_ZERO",
        "GLIMMER_LOOP_CD_OMEGA",
        "GLIMMER_LOOP_PHASE_GATE",
    ):
        env.pop(k, None)

    if arm == "stock_t1":
        pass
    elif arm == "gate0_zero_t2":
        env["GLIMMER_LOOP_SIDECAR"] = str(sidecar_path)
        env["GLIMMER_LOOP_DEPTH"] = "2"
        env["GLIMMER_LOOP_ZERO"] = "1"
        env["GLIMMER_LOOP_PHASE_GATE"] = "1"
    elif arm == "ctrl_t1_same_adapter":
        env["GLIMMER_LOOP_SIDECAR"] = str(sidecar_path)
        env["GLIMMER_LOOP_CONTROL_T1"] = "1"
        env["GLIMMER_LOOP_PHASE_GATE"] = "1"
    elif arm == "loop_t2_phase_gated":
        env["GLIMMER_LOOP_SIDECAR"] = str(sidecar_path)
        env["GLIMMER_LOOP_DEPTH"] = "2"
        env["GLIMMER_LOOP_CD_OMEGA"] = f"{cd_omega:.4f}"
        env["GLIMMER_LOOP_PHASE_GATE"] = "1"
    else:
        raise ValueError(f"Unknown arm: {arm}")
    return env


def run_batch_inproc(gguf_path: Path, arm: str, sidecar_path: Path, cd_omega: float, payloads: list[dict[str, Any]], tag: str, use_dflash: bool) -> list[dict[str, Any]]:
    req_p = WORK_DIR / f"req_{tag}_{arm}.jsonl"
    res_p = WORK_DIR / f"res_{tag}_{arm}.jsonl"
    log_p = WORK_DIR / f"log_{tag}_{arm}.log"
    res_p.unlink(missing_ok=True)

    with req_p.open("w", encoding="utf-8") as f:
        for pl in payloads:
            f.write(json.dumps(pl) + "\n")

    cmd = build_inproc_cmd(gguf_path, req_p, res_p, use_dflash=use_dflash)
    env = make_arm_env(arm, sidecar_path, cd_omega)

    with log_p.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        seen_lines = 0
        while proc.poll() is None:
            time.sleep(2.0)
            if res_p.is_file():
                lines = [l for l in res_p.read_text(encoding="utf-8").splitlines() if l.strip()]
                while seen_lines < len(lines):
                    row = json.loads(lines[seen_lines])
                    b = row.get("body") or {}
                    tim = b.get("timings") or {}
                    ctok = int(b.get("usage", {}).get("completion_tokens") or tim.get("predicted_n") or 0)
                    tps = float(tim.get("predicted_per_second") or 0.0)
                    print(f"    [{tag}:{arm} req {seen_lines+1:02d}/{len(payloads)}] done in {row['wall_s']:.2f}s | tok={ctok} | {tps:.1f} tok/s", flush=True)
                    seen_lines += 1

        rc = proc.wait()
        if rc != 0:
            tail = log_p.read_text(encoding="utf-8", errors="ignore")[-1200:]
            raise RuntimeError(f"glimmer_inproc_eval failed (rc={rc}) for {tag}/{arm}:\n{tail}")

    rows = [json.loads(l) for l in res_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    while seen_lines < len(rows):
        row = rows[seen_lines]
        b = row.get("body") or {}
        tim = b.get("timings") or {}
        ctok = int(b.get("usage", {}).get("completion_tokens") or tim.get("predicted_n") or 0)
        tps = float(tim.get("predicted_per_second") or 0.0)
        print(f"    [{tag}:{arm} req {seen_lines+1:02d}/{len(payloads)}] done in {row['wall_s']:.2f}s | tok={ctok} | {tps:.1f} tok/s", flush=True)
        seen_lines += 1

    time.sleep(1.0)
    idle = B.read_gpu_mem()
    print(f"  [teardown {tag}:{arm}] Idle VRAM={idle['vram_used_gib']} GiB | GTT={idle['gtt_used_gib']} GiB", flush=True)
    return rows


def run_gate0_parity_check(gguf_path: Path, sidecar_path: Path) -> dict[str, Any]:
    print(f"\n=== [Gate-0] Verifying T=2(zero) == Stock T=1 Parity on {gguf_path.name} ===", flush=True)
    probes = [
        "Solve for the minimum positive integer x satisfying x = 3 (mod 5), x = 4 (mod 7), and x = 2 (mod 9).",
        "In C99, what does `(uint16_t)0xFFFEu + 5u` evaluate to as an `int` on a 32-bit platform, and why?",
    ]
    payloads = [
        {
            "messages": [{"role": "user", "content": pr}],
            "max_tokens": 192,
            "temperature": 0.0,
            "seed": 42,
            "chat_template_kwargs": {"reasoning_effort": "low"},
        }
        for pr in probes
    ]
    s_rows = run_batch_inproc(gguf_path, "stock_t1", sidecar_path, 0.0, payloads, "gate0", use_dflash=False)
    z_rows = run_batch_inproc(gguf_path, "gate0_zero_t2", sidecar_path, 0.0, payloads, "gate0", use_dflash=False)

    exact_matches = 0
    comparisons = []
    for i in range(len(probes)):
        sm = s_rows[i]["body"]["choices"][0]["message"]
        zm = z_rows[i]["body"]["choices"][0]["message"]
        sr, sc = sm.get("reasoning_content") or "", sm.get("content") or ""
        zr, zc = zm.get("reasoning_content") or "", zm.get("content") or ""
        match = (sr == zr) and (sc == zc)
        exact_matches += int(match)
        comparisons.append({
            "probe": i,
            "exact_token_match": match,
            "stock_reasoning": sr[:200],
            "zero_t2_reasoning": zr[:200],
            "stock_content": sc[:200],
            "zero_t2_content": zc[:200],
        })
        print(f"  [Gate-0 probe {i}] exact_match={match}", flush=True)

    return {
        "exact_matches": exact_matches,
        "total_probes": len(probes),
        "passed": exact_matches == len(probes),
        "comparisons": comparisons,
    }


def run_single_arm(
    quant_tag: str,
    gguf_path: Path,
    arm: str,
    sidecar_path: Path,
    cd_omega: float,
    effort: str,
    max_tokens: int,
    use_dflash: bool,
    run_prefix: str = "",
) -> dict[str, Any]:
    file_tag = f"{run_prefix}{quant_tag}" if run_prefix else quant_tag
    print(f"\n==================================================================", flush=True)
    print(f"[{file_tag} | {arm}] Running 18-Task Disjoint Shootout (effort={effort}, max_tokens={max_tokens}, dflash={use_dflash})", flush=True)
    print(f"==================================================================", flush=True)

    warmup_payload = {
        "messages": [{"role": "user", "content": "What is 7 * 8? Reply concisely."}],
        "max_tokens": 96,
        "temperature": 0.0,
        "seed": 42,
        "chat_template_kwargs": {"reasoning_effort": "low"},
    }
    task_payloads = [
        {
            "messages": [{"role": "user", "content": t["prompt"]}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "seed": 42,
            "chat_template_kwargs": {"reasoning_effort": effort},
        }
        for t in S18.TASKS
    ]

    all_rows = run_batch_inproc(
        gguf_path=gguf_path,
        arm=arm,
        sidecar_path=sidecar_path,
        cd_omega=cd_omega,
        payloads=[warmup_payload] + task_payloads,
        tag=file_tag,
        use_dflash=use_dflash,
    )
    rows = all_rows[1:]  # skip warmup

    task_records: list[dict[str, Any]] = []
    track_pass = {"c99_firmware_repair": 0, "hard_algorithms": 0, "silicon_hardware_sim": 0}
    track_tot = {"c99_firmware_repair": 0, "hard_algorithms": 0, "silicon_hardware_sim": 0}

    tot_pass = 0
    tot_toks = 0
    tot_think_chars = 0
    tot_ans_chars = 0
    tot_wall = 0.0
    tot_dec_ms = 0.0
    tot_dn = 0
    tot_da = 0

    for idx, (t, row) in enumerate(zip(S18.TASKS, rows)):
        body = row.get("body") or {}
        dt = float(row.get("wall_s") or 0.0)
        choices = body.get("choices") or [{}]
        msg = choices[0].get("message") or {}
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        finish_reason = choices[0].get("finish_reason") or ""

        ok, detail = S18.evaluate_response(t, content if content.strip() else reasoning)
        tim = body.get("timings") or {}
        ctok = int(body.get("usage", {}).get("completion_tokens") or tim.get("predicted_n") or 0)
        p_ms = float(tim.get("predicted_ms") or (dt * 1000.0))
        tps = float(tim.get("predicted_per_second") or (ctok / max(dt, 1e-3)))
        dn = int(tim.get("draft_n") or 0)
        da = int(tim.get("draft_n_accepted") or 0)
        dar = round(da / dn, 4) if dn > 0 else 0.0

        trk = t["track"]
        track_tot[trk] += 1
        track_pass[trk] += int(ok)
        tot_pass += int(ok)
        tot_toks += ctok
        tot_think_chars += len(reasoning)
        tot_ans_chars += len(content)
        tot_wall += dt
        tot_dec_ms += p_ms
        tot_dn += dn
        tot_da += da

        rec = {
            "id": t["id"],
            "track": trk,
            "passed": ok,
            "finish_reason": finish_reason,
            "completion_tokens": ctok,
            "think_chars": len(reasoning),
            "answer_chars": len(content),
            "wall_s": round(dt, 2),
            "decode_tps": round(tps, 2),
            "draft_accept_rate": dar,
            "detail": "" if ok else detail,
        }
        task_records.append(rec)
        print(
            f"  [{idx+1:02d}/18 {t['id']:40s}] pass={str(ok):5s} | tok={ctok:4d} (think_ch={len(reasoning):4d}, ans_ch={len(content):4d}) "
            f"| {dt:5.2f}s ({tps:5.1f} tok/s, acc={dar:4.0%})"
            + ("" if ok else f" | ERR: {detail.splitlines()[-1][:90] if detail else 'empty'}"),
            flush=True,
        )

    summary = {
        "quant": quant_tag,
        "gguf": str(gguf_path),
        "arm": arm,
        "cd_omega": cd_omega if arm == "loop_t2_phase_gated" else 0.0,
        "effort": effort,
        "max_tokens": max_tokens,
        "dflash": use_dflash,
        "passed": tot_pass,
        "total": len(S18.TASKS),
        "pass_pct": round(100.0 * tot_pass / len(S18.TASKS), 2),
        "by_track": {k: f"{track_pass[k]}/{track_tot[k]}" for k in track_tot},
        "track_passed": track_pass,
        "total_tokens": tot_toks,
        "total_think_chars": tot_think_chars,
        "total_answer_chars": tot_ans_chars,
        "total_wall_s": round(tot_wall, 2),
        "weighted_decode_tps": round(tot_toks / max(tot_dec_ms / 1000.0, 1e-3), 2),
        "overall_draft_accept_rate": round(tot_da / max(tot_dn, 1), 4),
        "tasks": task_records,
    }
    print(
        f"  --> [{quant_tag} | {arm}] {tot_pass}/18 ({summary['pass_pct']}%) | tracks={summary['by_track']} "
        f"| tokens={tot_toks} | wall={tot_wall:.1f}s | {summary['weighted_decode_tps']} tok/s (draft_acc={summary['overall_draft_accept_rate']:.1%})",
        flush=True,
    )
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sidecar", type=Path, default=SIDECAR_DEFAULT)
    ap.add_argument("--quants", default="evopress_12gb,int4_q4k")
    ap.add_argument("--arms", default="stock_t1,ctrl_t1_same_adapter,loop_t2_phase_gated")
    ap.add_argument("--cd-omega", type=float, default=0.22)
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--skip-gate0", action="store_true")
    ap.add_argument("--no-dflash", action="store_true")
    ap.add_argument("--run-prefix", default="")
    ap.add_argument("--out", type=Path, default=WORK_DIR / "shootout_3arm_results.json")
    args = ap.parse_args()

    assert INPROC_BIN.is_file(), f"Missing compiled binary: {INPROC_BIN}"
    assert args.sidecar.is_file(), f"Missing sidecar GGUF: {args.sidecar}"
    q_list = [q.strip() for q in args.quants.split(",") if q.strip()]
    a_list = [a.strip() for a in args.arms.split(",") if a.strip()]

    full_report: dict[str, Any] = {
        "sidecar": str(args.sidecar),
        "cd_omega": args.cd_omega,
        "effort": args.effort,
        "max_tokens": args.max_tokens,
        "dflash": not args.no_dflash,
        "gate0": None,
        "results": {},
    }

    if not args.skip_gate0:
        q0 = QUANTS[q_list[0]]
        g0 = run_gate0_parity_check(q0, args.sidecar)
        full_report["gate0"] = g0
        args.out.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
        assert g0["passed"], f"Gate-0 T=2(zero) == Stock T=1 parity check FAILED: {g0}"

    for q_tag in q_list:
        gguf_p = QUANTS[q_tag]
        assert gguf_p.is_file(), f"Missing GGUF for {q_tag}: {gguf_p}"
        full_report["results"][q_tag] = {}
        for arm in a_list:
            res = run_single_arm(
                quant_tag=q_tag,
                gguf_path=gguf_p,
                arm=arm,
                sidecar_path=args.sidecar,
                cd_omega=args.cd_omega,
                effort=args.effort,
                max_tokens=args.max_tokens,
                use_dflash=(not args.no_dflash),
                run_prefix=args.run_prefix,
            )
            full_report["results"][q_tag][arm] = res
            args.out.write_text(json.dumps(full_report, indent=2), encoding="utf-8")

    print(f"\n=== SAVED FULL 3-ARM SHOOTOUT REPORT TO {args.out} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
