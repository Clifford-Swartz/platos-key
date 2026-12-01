"""
Runs the ~$0.60 Inkling-2-Mini & Big-Boi preflight on 1x RTX PRO 6000 Blackwell 96GB (or 1x H100 80GB),
downloads preflight_report.json, and ALWAYS auto-terminates the pod in finally:.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

from runpod_launcher import cmd_launch, cmd_terminate, cmd_wait_ssh

CLOUD_DIR = Path(__file__).resolve().parent
RESULTS_DIR = CLOUD_DIR / "results"
SSH_KEY = Path.home() / ".ssh" / "muse_runpod"


def ssh_base(ip: str, port: int) -> list[str]:
    return [
        "ssh", "-i", str(SSH_KEY), "-p", str(port),
        "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ServerAliveInterval=30", "-o", "ConnectTimeout=15",
        f"root@{ip}",
    ]


def wait_ssh_alive(ip: str, port: int):
    t0 = time.time()
    while time.time() - t0 < 180:
        r = subprocess.run(ssh_base(ip, port) + ["echo ALIVE"], capture_output=True, text=True)
        if r.returncode == 0 and "ALIVE" in r.stdout:
            return
        time.sleep(5)
    raise TimeoutError("SSH never came alive")


def main():
    pod_id = None
    t0 = time.time()
    try:
        # Prefer cheapest 80GB+ Blackwell/Hopper card
        candidates = [
            ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "COMMUNITY"),
            ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "ALL"),
            ("NVIDIA H100 PCIe", "ALL"),
            ("NVIDIA H100 80GB HBM3", "ALL"),
        ]
        for gpu_id, cloud in candidates:
            try:
                pod_id = cmd_launch(
                    gpu_id=gpu_id,
                    name="platos-preflight",
                    cloud_type=cloud,
                    disk_gb=50,
                    vol_gb=120,
                    image="runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04",
                )
                break
            except Exception as e:
                print(f"  Skip {gpu_id} ({cloud}): {e}", flush=True)
        if not pod_id:
            raise RuntimeError("No 80GB+ GPU available")

        ip, port = cmd_wait_ssh(pod_id, timeout_s=300)
        wait_ssh_alive(ip, port)

        subprocess.run(ssh_base(ip, port) + ["mkdir -p /workspace/preflight"], check=True)
        script = """set -euo pipefail
export HF_HOME=/workspace/hf_cache
export HF_XET_HIGH_PERFORMANCE=1
mkdir -p /workspace/hf_cache /workspace/preflight
cd /workspace/preflight
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

TORCH_VER=$(python3 -c "import torch; print(torch.__version__.split('+')[0])")
echo "Container torch==$TORCH_VER"
pip install -q --upgrade "git+https://github.com/huggingface/transformers.git" peft accelerate safetensors hf_xet --constraint <(echo "torch==$TORCH_VER") || \
  pip install -q --upgrade transformers peft accelerate safetensors --constraint <(echo "torch==$TORCH_VER")

python3 test_inkling_dequant_lora.py
"""
        job_p = CLOUD_DIR / "_preflight_job.sh"
        job_p.write_bytes(script.replace("\r\n", "\n").encode("utf-8"))

        subprocess.run([
            "scp", "-i", str(SSH_KEY), "-P", str(port),
            "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            str(CLOUD_DIR / "test_inkling_dequant_lora.py"), str(job_p),
            f"root@{ip}:/workspace/preflight/",
        ], check=True)

        proc = subprocess.Popen(
            ssh_base(ip, port) + ["bash /workspace/preflight/_preflight_job.sh"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        assert proc.stdout is not None
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        with (RESULTS_DIR / "inkling_dequant.log").open("w", encoding="utf-8") as lf:
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                lf.write(line)
                lf.flush()
        proc.wait()

        subprocess.run([
            "scp", "-i", str(SSH_KEY), "-P", str(port),
            "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            f"root@{ip}:/workspace/preflight/inkling_test_report.json",
            str(RESULTS_DIR / "inkling_test_report.json"),
        ], check=False)
    finally:
        if pod_id:
            print(f"\nAuto-terminating preflight pod {pod_id} after {(time.time()-t0)/60:.1f} min...", flush=True)
            try:
                cmd_terminate(pod_id)
            except Exception as e:
                print(f"Terminate warning: {e}", flush=True)


if __name__ == "__main__":
    main()
