"""
Coder v2 Stage 2 RunPod Launcher:
  - Launches 2x B300 (576GB) / 4x H200 (564GB) / 8x RTX PRO 6000 (768GB) / 4x B200 (720GB)
  - Runs thinkingmachines/Inkling-2-Small on all mined hard negatives -> verified native solves
    + exact token-aligned 3-depth [L14, L28, L42] Plato's Key anchors
  - Downloads results to data/coder_v2_stage2/ and ALWAYS auto-terminates pod in finally:.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

from runpod_launcher import cmd_launch, cmd_terminate, cmd_wait_ssh

CLOUD_DIR = Path(__file__).resolve().parent
S1_DIR = CLOUD_DIR / "data" / "coder_v2_stage1"
OUT_DIR = CLOUD_DIR / "data" / "coder_v2_stage2"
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


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    hn_file = S1_DIR / "v2_hard_negatives.jsonl"
    assert hn_file.is_file(), f"Missing {hn_file}"

    pod_id = None
    t0 = time.time()
    try:
        # 390 GB NVFP4/MXFP8 Inkling-2-Small needs >= 480 GB VRAM (no CPU Engram tables!)
        candidates = [
            ("NVIDIA H200", 4, "ALL", 600),
            ("NVIDIA RTX PRO 6000 Blackwell Server Edition", 8, "COMMUNITY", 600),
            ("NVIDIA RTX PRO 6000 Blackwell Server Edition", 8, "ALL", 600),
            ("NVIDIA B200", 4, "ALL", 600),
            ("NVIDIA B300 SXM6 AC", 2, "ALL", 600),
        ]
        for gpu_id, count, cloud, vol_gb in candidates:
            try:
                pod_id = cmd_launch(
                    gpu_id=gpu_id,
                    name="platos-coder-v2-s2",
                    cloud_type=cloud,
                    disk_gb=80,
                    vol_gb=vol_gb,
                    image="runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04",
                    gpu_count=count,
                    min_vcpu=24,
                    min_ram_gb=128,
                )
                break
            except Exception as e:
                print(f"  Skip {count}x {gpu_id} ({cloud}): {str(e)[:120]}", flush=True)
        if not pod_id:
            raise RuntimeError("No >=480GB multi-GPU node available for Inkling-2-Small")

        ip, port = cmd_wait_ssh(pod_id, timeout_s=360)
        wait_ssh_alive(ip, port)

        subprocess.run(ssh_base(ip, port) + ["mkdir -p /workspace/coder_v2_stage2"], check=True)
        script = """set -euo pipefail
export HF_HOME=/workspace/hf_cache
export HF_XET_HIGH_PERFORMANCE=1
export VLLM_USE_BREAKABLE_CUDAGRAPH=0
mkdir -p /workspace/hf_cache /workspace/coder_v2_stage2
cd /workspace/coder_v2_stage2
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

apt-get update -qq && apt-get install -y -qq libsndfile1 libgl1 >/dev/null

# Blackwell B300 (sm_103a) / B200 (sm_100a) require nvcc >= 12.9 (13.0 preferred for sm_103a) for Inkling2 TRT-LLM MoE JIT!
if apt-cache show cuda-nvcc-13-0 >/dev/null 2>&1; then
  CUDA_VER=13-0; CUDA_DIR=/usr/local/cuda-13.0
else
  CUDA_VER=12-9; CUDA_DIR=/usr/local/cuda-12.9
fi
echo "Installing CUDA ${CUDA_VER} nvcc + dev headers..."
apt-get install -y -qq cuda-nvcc-${CUDA_VER} cuda-cudart-dev-${CUDA_VER} libcublas-dev-${CUDA_VER} cuda-libraries-dev-${CUDA_VER} >/dev/null
export CUDA_HOME=${CUDA_DIR}
export PATH=${CUDA_DIR}/bin:$PATH
export LD_LIBRARY_PATH=${CUDA_DIR}/lib64:${LD_LIBRARY_PATH:-}
ln -sfn ${CUDA_DIR} /usr/local/cuda
nvcc --version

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

python3 stage2_v2_harvest_small.py
"""
        job_p = CLOUD_DIR / "_coder_v2_s2_job.sh"
        job_p.write_bytes(script.replace("\r\n", "\n").encode("utf-8"))

        subprocess.run([
            "scp", "-i", str(SSH_KEY), "-P", str(port),
            "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            str(CLOUD_DIR / "bfcl_common.py"),
            str(CLOUD_DIR / "coding_v2_common.py"),
            str(CLOUD_DIR / "vllm_universal_hook.py"),
            str(CLOUD_DIR / "stage2_v2_harvest_small.py"),
            str(hn_file),
            str(job_p),
            f"root@{ip}:/workspace/coder_v2_stage2/",
        ], check=True)

        proc = subprocess.Popen(
            ssh_base(ip, port) + ["bash /workspace/coder_v2_stage2/_coder_v2_s2_job.sh"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        assert proc.stdout is not None
        with (OUT_DIR / "coder_v2_stage2.log").open("w", encoding="utf-8") as lf:
            for line in proc.stdout:
                lf.write(line)
                lf.flush()
                sys.stdout.write(line)
                sys.stdout.flush()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"Stage 2 v2 failed with rc={rc}")

        for fname in [
            "v2_stage2_summary.json",
            "v2_small_verified_coding.jsonl",
            "v2_small_aligned_meta.json",
            "v2_small_3depth_anchors.npz",
        ]:
            subprocess.run([
                "scp", "-i", str(SSH_KEY), "-P", str(port),
                "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                f"root@{ip}:/workspace/coder_v2_stage2/{fname}",
                str(OUT_DIR / fname),
            ], check=True)
        print(f"\nDownloaded Stage 2 v2 artifacts -> {OUT_DIR}", flush=True)
    finally:
        if pod_id:
            print(f"\nAuto-terminating Stage 2 v2 pod {pod_id} after {(time.time()-t0)/60:.1f} min...", flush=True)
            cmd_terminate(pod_id)


if __name__ == "__main__":
    main()
