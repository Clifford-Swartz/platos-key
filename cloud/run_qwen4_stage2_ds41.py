r"""
RunPod Launcher for Qwen4-35B-A3B Stage 2: DeepSeek-V4.1-Flash-1017 4-Track Harvest +
3-Depth [L6, L13, L19] Hidden-State Extraction.

Prefers 2x NVIDIA B300 SXM6 AC (576 GB VRAM, High stock) / 2x B200 / 4x RTX PRO 6000,
downloads `qwen4_ds41_3depth_anchors.npz`, `qwen4_ds41_verified.jsonl`,
`qwen4_ds41_aligned_meta.json`, and `qwen4_ds41_summary.json` into
`cloud/data/qwen4_stage2/`, and ALWAYS terminates the pod in `finally:`.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

from runpod_launcher import cmd_launch, cmd_terminate, cmd_wait_ssh

CLOUD_DIR = Path(__file__).resolve().parent
OUT_DIR = CLOUD_DIR / "data" / "qwen4_stage2"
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
    while time.time() - t0 < 240:
        r = subprocess.run(ssh_base(ip, port) + ["echo ALIVE"], capture_output=True, text=True)
        if r.returncode == 0 and "ALIVE" in r.stdout:
            return
        time.sleep(5)
    raise TimeoutError("SSH never came alive")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pod_id = None
    t0 = time.time()
    try:
        # DeepSeek-V4.1-Flash-1017 = 307 GB GPU weights + 203 GB Engram.
        # 2x B300 (576 GB VRAM, High stock) or 2x B200 (360 GB) or 4x RTX PRO 6000 (384 GB) fit cleanly!
        candidates = [
            ("NVIDIA B300 SXM6 AC", 2, "ALL", 16, 128),                              # 576 GB, $13.88/hr, High stock
            ("NVIDIA B200", 2, "ALL", 16, 128),                                      # 360 GB, $11.96-$17.98/hr
            ("NVIDIA RTX PRO 6000 Blackwell Server Edition", 4, "ALL", 16, 128),     # 384 GB, High stock
            ("NVIDIA H200", 4, "ALL", 16, 128),                                      # 564 GB
        ]
        for gpu_id, cnt, cloud, vcpu, ram in candidates:
            try:
                pod_id = cmd_launch(
                    gpu_id=gpu_id,
                    name="platos-qwen4-ds41-s2",
                    cloud_type=cloud,
                    disk_gb=50,
                    vol_gb=600,
                    image="runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04",
                    gpu_count=cnt,
                    min_vcpu=vcpu,
                    min_ram_gb=ram,
                )
                break
            except Exception as e:
                print(f"  Skip {cnt}x {gpu_id} ({cloud}): {str(e)[:140]}", flush=True)
        if not pod_id:
            raise RuntimeError("No >=360GB Blackwell/Hopper multi-GPU pod available")

        ip, port = cmd_wait_ssh(pod_id, timeout_s=360)
        wait_ssh_alive(ip, port)

        subprocess.run(ssh_base(ip, port) + ["mkdir -p /workspace/qwen4_stage2 /workspace/hf_cache"], check=True)
        script = r"""set -euo pipefail
export HF_HOME=/workspace/hf_cache
export HF_XET_HIGH_PERFORMANCE=1
export VLLM_USE_BREAKABLE_CUDAGRAPH=0
export PYTHONPATH=/workspace/qwen4_stage2:${PYTHONPATH:-}
mkdir -p /workspace/hf_cache /workspace/qwen4_stage2
cd /workspace/qwen4_stage2
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
free -h

apt-get update -qq && apt-get install -y -qq iverilog git libsndfile1 libgl1 >/dev/null
echo "Installing CUDA 12.9 nvcc + libraries-dev..."
apt-get install -y -qq cuda-nvcc-12-9 cuda-cudart-dev-12-9 libcublas-dev-12-9 cuda-libraries-dev-12-9 >/dev/null
export CUDA_HOME=/usr/local/cuda-12.9
export PATH=/usr/local/cuda-12.9/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-12.9/lib64:${LD_LIBRARY_PATH:-}
ln -sfn /usr/local/cuda-12.9 /usr/local/cuda
nvcc --version | head -n 4

pip install -q --upgrade uv
uv pip install --system -q --upgrade --prerelease=allow --index-strategy unsafe-best-match vllm --extra-index-url https://wheels.vllm.ai/nightly || \
  uv pip install --system -q --upgrade vllm
vllm download-kernels || true
uv pip install --system -q --upgrade datasets huggingface_hub hf_xet safetensors \
  numpy scipy pandas matplotlib seaborn scikit-learn statsmodels sympy networkx \
  requests beautifulsoup4 lxml pillow opencv-python-headless openpyxl xlrd xlsxwriter \
  flask django fastapi sqlalchemy cryptography pycryptodome pyjwt faker nltk \
  chardet pytz python-dateutil psutil tabulate xmltodict pyyaml toml regex \
  soundfile joblib

python3 stage2_qwen4_harvest_ds41.py
"""
        job_p = CLOUD_DIR / "_qwen4_stage2_job.sh"
        job_p.write_bytes(script.replace("\r\n", "\n").encode("utf-8"))

        subprocess.run([
            "scp", "-i", str(SSH_KEY), "-P", str(port),
            "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            str(CLOUD_DIR / "vllm_universal_hook.py"),
            str(CLOUD_DIR / "stage2_qwen4_harvest_ds41.py"),
            str(job_p),
            f"root@{ip}:/workspace/qwen4_stage2/",
        ], check=True)

        proc = subprocess.Popen(
            ssh_base(ip, port) + ["bash /workspace/qwen4_stage2/_qwen4_stage2_job.sh"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        assert proc.stdout is not None
        with (OUT_DIR / "qwen4_stage2.log").open("w", encoding="utf-8") as lf:
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                lf.write(line)
                lf.flush()
        rc = proc.wait()
        print(f"\nStage 2 finished rc={rc} in {time.time()-t0:.1f}s", flush=True)

        for fname in [
            "qwen4_ds41_3depth_anchors.npz",
            "qwen4_ds41_verified.jsonl",
            "qwen4_ds41_phaseA_verified.jsonl",
            "qwen4_ds41_aligned_meta.json",
            "qwen4_ds41_summary.json",
        ]:
            subprocess.run([
                "scp", "-i", str(SSH_KEY), "-P", str(port),
                "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                f"root@{ip}:/workspace/qwen4_stage2/{fname}",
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
