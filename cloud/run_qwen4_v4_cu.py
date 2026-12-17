r"""
RunPod 1x NVIDIA B300 Launcher for `Qwen4-35B-A3B-Plato-v4` Computer-Use Skill Pack:
  0. Merge verified `plato_v3_clean_delta.safetensors` onto `Qwen/Qwen4-35B-A3B`
  1. Baseline Held-Out GUI Grounding Eval (`ScreenSpot_v2` 300 + `ScreenSpot-Pro` 200) on `Plato-v3 Clean`
  2. Stage 1 Multimodal SFT (`ShowUI-desktop` + `WaveUI-25k` + JAC Set-of-Mark Tooling + `Plato-v3` Replay)
  3. Stage 2 BBox-Verifiable VLM `Dr. GRPO` (2 outer rounds, G=6, deterministic bbox + center + conciseness reward)
  4. Export `plato_v4_clean_delta.safetensors` (strictly 410 pure-Q8_0 trunk matrices)
  5. 3-Pass Clean DIY Heretic v2 -> `plato_v4_heretic_delta.safetensors`
  6. Held-Out GUI Grounding Eval on `Plato-v4 Clean` & `Plato-v4 Heretic`
  7. Full 6-Track 8192-Cap Retention Eval (`BFCL`, `IFEval`, `BCB`, `LCB`, `MMLU-Pro`, `Verilog`)

ALWAYS terminates pod in `finally:`.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

from run_qwen4_v3_full_pipeline import rest_v2_create_pod, ssh_base, wait_ssh_alive
from runpod_launcher import cmd_terminate, cmd_wait_ssh

CLOUD_DIR = Path(__file__).resolve().parent
V3_FINAL_DIR = CLOUD_DIR / "data" / "qwen4_v3_final"
V3_STAGE2_DIR = CLOUD_DIR / "data" / "qwen4_v3_stage2"
OUT_DIR = CLOUD_DIR / "data" / "qwen4_v4_cu"
SSH_KEY = Path.home() / ".ssh" / "muse_runpod"


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    req_files = [
        V3_FINAL_DIR / "plato_v3_clean_delta.safetensors",
        V3_FINAL_DIR / "eval_base.json",
        V3_FINAL_DIR / "eval_plato_v3.json",
        V3_STAGE2_DIR / "qwen4_v3_ds41_verified.jsonl",
    ]
    for rf in req_files:
        assert rf.is_file(), f"Missing required file: {rf}"

    pod_id = None
    t0 = time.time()
    try:
        for gpu_id in ("NVIDIA B300 SXM6 AC", "NVIDIA B300 SXM6 PC", "NVIDIA H200"):
            try:
                pod_id = rest_v2_create_pod(gpu_id, vol_gb=480)
                break
            except Exception as e:
                print(f"  Skip {gpu_id}: {e}", flush=True)
        if not pod_id:
            raise RuntimeError("No B300 or H200 available")

        ip, port = cmd_wait_ssh(pod_id, timeout_s=360)
        wait_ssh_alive(ip, port, timeout_s=360)
        subprocess.run(ssh_base(ip, port) + ["mkdir -p /workspace/cu_v4 /workspace/hf_cache"], check=True)

        remote_script = r"""set -euo pipefail
export HF_HOME=/workspace/hf_cache
export HF_XET_HIGH_PERFORMANCE=1
cd /workspace/cu_v4
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
df -h /workspace

pip install -q --ignore-installed blinker peft scipy datasets hf_xet optuna pillow \
  pandas matplotlib seaborn scikit-learn statsmodels sympy networkx \
  beautifulsoup4 lxml openpyxl flask faker nltk 2>&1 | tail -n 10
python3 -c "import transformers; from transformers.models.auto.configuration_auto import CONFIG_MAPPING; print('transformers:', transformers.__version__, 'qwen4_moe:', 'qwen4_moe' in CONFIG_MAPPING); assert 'qwen4_moe' in CONFIG_MAPPING"

echo "=== [0/7] Merge Plato-v3 Clean onto Qwen4-35B-A3B ==="
python3 train_qwen4_v4_cu.py merge-v3 \
  --base-model Qwen/Qwen4-35B-A3B \
  --v3-delta /workspace/cu_v4/plato_v3_clean_delta.safetensors \
  --out-model /workspace/cu_v4/model_plato_v3_clean

echo "=== [1/7] Baseline Held-Out GUI Grounding Eval (Plato-v3 Clean) ==="
python3 eval_qwen4_cu.py \
  --model-path /workspace/cu_v4/model_plato_v3_clean \
  --arm-name plato_v3_clean \
  --out-json /workspace/cu_v4/cu_eval_plato_v3.json \
  --n-ssv2 300 --n-sspro 200 --workers 16

echo "=== [2/7] Stage 1 Multimodal CU SFT + SoM + Plato-v3 Replay (410 pure-Q8_0) ==="
python3 train_qwen4_v4_cu.py sft \
  --model-path /workspace/cu_v4/model_plato_v3_clean \
  --out-model /workspace/cu_v4/model_cu_sft \
  --replay-jsonl /workspace/cu_v4/qwen4_v3_ds41_verified.jsonl \
  --n-showui 650 --n-waveui 550 --n-som 200 --n-replay 250 \
  --lora-r 64 --lora-alpha 64 --lr 1.2e-5 --grad-accum 8

rm -rf /workspace/cu_v4/model_plato_v3_clean

echo "=== [3/7] Stage 2 BBox-Verifiable VLM Dr. GRPO (Round 1) ==="
python3 train_qwen4_v4_cu.py rollout \
  --model-path /workspace/cu_v4/model_cu_sft \
  --out-jsonl /workspace/cu_v4/grpo_cu_r1.jsonl \
  --round 1 --n-showui 130 --n-waveui 130 --group-size 6 --temperature 0.75 --workers 16

python3 train_qwen4_v4_cu.py update \
  --model-path /workspace/cu_v4/model_cu_sft \
  --ref-path /workspace/cu_v4/model_cu_sft \
  --rollout-jsonl /workspace/cu_v4/grpo_cu_r1.jsonl \
  --out-model /workspace/cu_v4/model_cu_grpo_r1 \
  --round 1 --lora-r 64 --lora-alpha 64 --lr 1.0e-5 --beta-kl 0.04 --grad-accum 8 --max-samples 480

echo "=== [3B/7] Stage 2 BBox-Verifiable VLM Dr. GRPO (Round 2) ==="
python3 train_qwen4_v4_cu.py rollout \
  --model-path /workspace/cu_v4/model_cu_grpo_r1 \
  --out-jsonl /workspace/cu_v4/grpo_cu_r2.jsonl \
  --round 2 --n-showui 130 --n-waveui 130 --group-size 6 --temperature 0.75 --workers 16

python3 train_qwen4_v4_cu.py update \
  --model-path /workspace/cu_v4/model_cu_grpo_r1 \
  --ref-path /workspace/cu_v4/model_cu_sft \
  --rollout-jsonl /workspace/cu_v4/grpo_cu_r2.jsonl \
  --out-model /workspace/cu_v4/model_plato_v4_clean \
  --round 2 --lora-r 64 --lora-alpha 64 --lr 8.0e-6 --beta-kl 0.04 --grad-accum 8 --max-samples 480

rm -rf /workspace/cu_v4/model_cu_sft /workspace/cu_v4/model_cu_grpo_r1 /workspace/cu_v4/rollout_imgs_r*

echo "=== [4/7] Export Surgical 410-Matrix Delta (Plato-v4 Clean) ==="
python3 train_qwen4_v4_cu.py export-delta \
  --base-model Qwen/Qwen4-35B-A3B \
  --tuned-model /workspace/cu_v4/model_plato_v4_clean \
  --out-delta /workspace/cu_v4/plato_v4_clean_delta.safetensors

echo "=== [5/7] Held-Out GUI Grounding Eval (Plato-v4 Clean) ==="
python3 eval_qwen4_cu.py \
  --model-path /workspace/cu_v4/model_plato_v4_clean \
  --arm-name plato_v4_clean \
  --out-json /workspace/cu_v4/cu_eval_plato_v4_clean.json \
  --n-ssv2 300 --n-sspro 200 --workers 16

echo "=== [5B/7] 6-Track 8192-Cap Retention Eval (Plato-v4 Clean) ==="
python3 eval_qwen4_v3_full.py \
  --single-arm plato_v4_clean \
  --model-path /workspace/cu_v4/model_plato_v4_clean \
  --out-dir /workspace/cu_v4

rm -rf /workspace/cu_v4/model_plato_v4_clean

echo "=== [6/7] 3-Pass Clean DIY Heretic v2 on Plato-v4 Clean ==="
python3 diy_heretic_qwen4_v2.py \
  --base-model Qwen/Qwen4-35B-A3B \
  --clean-delta /workspace/cu_v4/plato_v4_clean_delta.safetensors \
  --out-model /workspace/cu_v4/model_plato_v4_heretic \
  --out-delta /workspace/cu_v4/plato_v4_heretic_delta.safetensors \
  --out-report /workspace/cu_v4/heretic_v4_report.json \
  --max-passes 3 --trials-per-pass 35 --target-refusal 0.06

python3 -c "from pathlib import Path; from train_qwen4_v4_cu import copy_processor_files; copy_processor_files('Qwen/Qwen4-35B-A3B', Path('/workspace/cu_v4/model_plato_v4_heretic'))"

echo "=== [7/7] Final Held-Out GUI Grounding + 6-Track Retention Eval (Plato-v4 Heretic) ==="
python3 eval_qwen4_cu.py \
  --model-path /workspace/cu_v4/model_plato_v4_heretic \
  --arm-name plato_v4_heretic \
  --out-json /workspace/cu_v4/cu_eval_plato_v4_heretic.json \
  --n-ssv2 300 --n-sspro 200 --workers 16

python3 eval_qwen4_v3_full.py \
  --single-arm plato_v4_heretic \
  --model-path /workspace/cu_v4/model_plato_v4_heretic \
  --out-dir /workspace/cu_v4

python3 eval_qwen4_v3_full.py \
  --compare-arms base plato_v3 plato_v4_clean plato_v4_heretic \
  --out-dir /workspace/cu_v4

ls -lh /workspace/cu_v4/*.safetensors /workspace/cu_v4/*.json
"""
        job_p = CLOUD_DIR / "_qwen4_v4_cu_job.sh"
        job_p.write_bytes(remote_script.replace("\r\n", "\n").encode("utf-8"))

        subprocess.run([
            "scp", "-i", str(SSH_KEY), "-P", str(port),
            "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            str(CLOUD_DIR / "qwen4_plato_common.py"),
            str(CLOUD_DIR / "qwen4_resolution_meter.py"),
            str(CLOUD_DIR / "stage3_qwen4_train_plato.py"),
            str(CLOUD_DIR / "eval_qwen4_plato.py"),
            str(CLOUD_DIR / "diy_heretic_qwen4.py"),
            str(CLOUD_DIR / "diy_heretic_qwen4_v2.py"),
            str(CLOUD_DIR / "eval_qwen4_v3_full.py"),
            str(CLOUD_DIR / "eval_qwen4_cu.py"),
            str(CLOUD_DIR / "train_qwen4_v4_cu.py"),
            str(V3_FINAL_DIR / "plato_v3_clean_delta.safetensors"),
            str(V3_FINAL_DIR / "eval_base.json"),
            str(V3_FINAL_DIR / "eval_plato_v3.json"),
            str(V3_STAGE2_DIR / "qwen4_v3_ds41_verified.jsonl"),
            str(job_p),
            f"root@{ip}:/workspace/cu_v4/",
        ], check=True)

        proc = subprocess.Popen(
            ssh_base(ip, port) + ["bash /workspace/cu_v4/_qwen4_v4_cu_job.sh"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        assert proc.stdout is not None
        with (OUT_DIR / "plato_v4_cu.log").open("w", encoding="utf-8") as lf:
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                lf.write(line)
                lf.flush()
        rc = proc.wait()
        print(f"\nPlato v4 CU finished rc={rc} in {(time.time()-t0)/60:.1f}m", flush=True)

        for fname in [
            "plato_v4_clean_delta.safetensors",
            "plato_v4_heretic_delta.safetensors",
            "cu_eval_plato_v3.json",
            "cu_eval_plato_v4_clean.json",
            "cu_eval_plato_v4_heretic.json",
            "heretic_v4_report.json",
            "eval_plato_v4_clean.json",
            "eval_plato_v4_heretic.json",
            "qwen4_v3_final_report.json",
        ]:
            subprocess.run([
                "scp", "-i", str(SSH_KEY), "-P", str(port),
                "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                f"root@{ip}:/workspace/cu_v4/{fname}",
                str(OUT_DIR / fname),
            ], check=False)
        return rc
    finally:
        if pod_id:
            try:
                cmd_terminate(pod_id)
            except Exception as e:
                print(f"WARN terminate {pod_id}: {e}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
