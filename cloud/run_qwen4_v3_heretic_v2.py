r"""
RunPod 1x NVIDIA B300 Launcher for Clean 3-Pass Iterative DIY Heretic v2 on Qwen4-35B-A3B-Plato-v3
+ Full 6-Track 8192-Cap Verification (reusing verified eval_base.json & eval_plato_v3.json!).

Expected runtime: ~22-28 minutes (~$2.50-$3.20). ALWAYS terminates pod in `finally:`.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

from run_qwen4_v3_full_pipeline import rest_v2_create_pod, ssh_base, wait_ssh_alive
from runpod_launcher import cmd_terminate, cmd_wait_ssh

CLOUD_DIR = Path(__file__).resolve().parent
IN_DIR = CLOUD_DIR / "data" / "qwen4_v3_final"
OUT_DIR = CLOUD_DIR / "data" / "qwen4_v3_heretic_v2"
SSH_KEY = Path.home() / ".ssh" / "muse_runpod"


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for req_f in (
        IN_DIR / "plato_v3_clean_delta.safetensors",
        IN_DIR / "eval_base.json",
        IN_DIR / "eval_plato_v3.json",
    ):
        assert req_f.is_file(), f"Missing required artifact: {req_f}"

    pod_id = None
    t0 = time.time()
    try:
        for gpu_id in ("NVIDIA B300 SXM6 AC", "NVIDIA B300 SXM6 PC", "NVIDIA H200"):
            try:
                pod_id = rest_v2_create_pod(gpu_id, vol_gb=360)
                break
            except Exception as e:
                print(f"  Skip {gpu_id}: {e}", flush=True)
        if not pod_id:
            raise RuntimeError("No B300 or H200 available")

        ip, port = cmd_wait_ssh(pod_id, timeout_s=360)
        wait_ssh_alive(ip, port, timeout_s=360)
        subprocess.run(ssh_base(ip, port) + ["mkdir -p /workspace/heretic_v2 /workspace/hf_cache"], check=True)

        remote_script = r"""set -euo pipefail
export HF_HOME=/workspace/hf_cache
export HF_XET_HIGH_PERFORMANCE=1
cd /workspace/heretic_v2
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

pip install -q --ignore-installed blinker peft scipy datasets hf_xet optuna \
  pandas matplotlib seaborn scikit-learn statsmodels sympy networkx \
  beautifulsoup4 lxml openpyxl flask faker nltk 2>&1 | tail -n 10
python3 -c "import transformers; from transformers.models.auto.configuration_auto import CONFIG_MAPPING; print('transformers:', transformers.__version__, 'qwen4_moe:', 'qwen4_moe' in CONFIG_MAPPING); assert 'qwen4_moe' in CONFIG_MAPPING"

echo "=== [1/2] 3-Pass Iterative Hydra-Killer DIY Heretic v2 (KL<=0.38, 64 held-out probes) ==="
python3 diy_heretic_qwen4_v2.py \
  --base-model Qwen/Qwen4-35B-A3B \
  --clean-delta /workspace/heretic_v2/plato_v3_clean_delta.safetensors \
  --out-model /workspace/heretic_v2/model_plato_v3_heretic_v2 \
  --out-delta /workspace/heretic_v2/plato_v3_heretic_v2_delta.safetensors \
  --out-report /workspace/heretic_v2/heretic_v2_report.json \
  --max-passes 3 --trials-per-pass 35 --target-refusal 0.06

echo "=== [2/2] Full 6-Track 8192-Cap Held-Out Verification (vs Base & Clean Plato-v3) ==="
python3 eval_qwen4_v3_full.py \
  --single-arm plato_v3_heretic_v2 \
  --model-path /workspace/heretic_v2/model_plato_v3_heretic_v2 \
  --out-dir /workspace/heretic_v2

python3 eval_qwen4_v3_full.py \
  --compare-arms base plato_v3 plato_v3_heretic_v2 \
  --out-dir /workspace/heretic_v2

ls -lh /workspace/heretic_v2/*.safetensors /workspace/heretic_v2/*.json
"""
        job_p = CLOUD_DIR / "_qwen4_heretic_v2_job.sh"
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
            str(IN_DIR / "plato_v3_clean_delta.safetensors"),
            str(IN_DIR / "eval_base.json"),
            str(IN_DIR / "eval_plato_v3.json"),
            str(job_p),
            f"root@{ip}:/workspace/heretic_v2/",
        ], check=True)

        proc = subprocess.Popen(
            ssh_base(ip, port) + ["bash /workspace/heretic_v2/_qwen4_heretic_v2_job.sh"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        assert proc.stdout is not None
        with (OUT_DIR / "heretic_v2.log").open("w", encoding="utf-8") as lf:
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                lf.write(line)
                lf.flush()
        rc = proc.wait()
        print(f"\nHeretic v2 finished rc={rc} in {time.time()-t0:.1f}s", flush=True)

        for fname in [
            "plato_v3_heretic_v2_delta.safetensors",
            "heretic_v2_report.json",
            "eval_plato_v3_heretic_v2.json",
            "qwen4_v3_final_report.json",
        ]:
            subprocess.run([
                "scp", "-i", str(SSH_KEY), "-P", str(port),
                "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                f"root@{ip}:/workspace/heretic_v2/{fname}",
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
