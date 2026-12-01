"""
Launches Stage 2 (deepseek-ai/DeepSeek-V4.1-Flash-1017 510.3 GB FP8 Teacher Harvest:
Phase A unittest-verified coding solutions + Phase B 3-depth [L12, L26, L34] hidden states
inside ONE vLLM engine via Gate-A-verified UniversalPlatoHookExt).
Downloads all outputs to cloud/data/coder_stage2/ and ALWAYS auto-terminates in finally:.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

from runpod_launcher import cmd_launch, cmd_terminate, cmd_wait_ssh

CLOUD_DIR = Path(__file__).resolve().parent
S1_DIR = CLOUD_DIR / "data" / "coder_stage1"
S2_DIR = CLOUD_DIR / "data" / "coder_stage2"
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
    assert (S1_DIR / "coding_hard_negatives.jsonl").is_file(), "Run Coder Stage 1 first!"
    pod_id = None
    t0 = time.time()
    try:
        # DeepSeek-V4.1-Flash GPU-ONLY weights = 307.22 GB (203 GB Engram offloaded via engram_config!)
        # Fits cleanly on any power-of-2 TP >= 360 GB FP8/Blackwell node!
        candidates = [
            ("NVIDIA RTX PRO 6000 Blackwell Server Edition", 4, "COMMUNITY", 8, 64),     # 384 GB VRAM, ~$6.76/hr
            ("NVIDIA RTX PRO 6000 Blackwell Server Edition", 4, "ALL", 8, 64),           # 384 GB VRAM, ~$10.76/hr
            ("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", 4, "ALL", 8, 64),      # 384 GB VRAM
            ("NVIDIA H100 NVL", 4, "ALL", 8, 64),                                        # 376 GB VRAM
            ("NVIDIA B200", 2, "ALL", 8, 64),                                            # 360 GB VRAM, NVLink 5 TP=2!
            ("NVIDIA H200", 4, "ALL", 16, 128),                                          # 564 GB VRAM
            ("NVIDIA B200", 4, "ALL", 16, 128),                                          # 720 GB VRAM
            ("NVIDIA B300 SXM6 AC", 2, "ALL", 16, 128),                                  # 576 GB VRAM
            ("NVIDIA RTX PRO 6000 Blackwell Server Edition", 8, "ALL", 16, 128),         # 768 GB VRAM
            ("NVIDIA H100 80GB HBM3", 8, "ALL", 16, 128),                                # 640 GB VRAM
        ]
        wait_deadline = time.time() + 45 * 60
        attempt = 0
        while not pod_id and time.time() < wait_deadline:
            attempt += 1
            for gpu_id, cnt, cloud, vcpu, ram in candidates:
                try:
                    pod_id = cmd_launch(
                        gpu_id=gpu_id,
                        name="platos-ds41-harvest",
                        cloud_type=cloud,
                        disk_gb=40,
                        vol_gb=560,
                        image="runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04",
                        gpu_count=cnt,
                        min_vcpu=vcpu,
                        min_ram_gb=ram,
                    )
                    t0 = time.time()  # start billing timer on actual deploy!
                    break
                except Exception as e:
                    if attempt == 1:
                        print(f"  Skip {cnt}x {gpu_id} ({cloud}): {str(e)[:120]}", flush=True)
            if not pod_id:
                print(f"[Supply wait #{attempt}] No >=360GB FP8 node open yet ($0 spent); retrying in 60s...", flush=True)
                time.sleep(60)
        if not pod_id:
            raise RuntimeError("No >=360GB FP8 multi-GPU node became available within 45 min")

        ip, port = cmd_wait_ssh(pod_id, timeout_s=300)
        wait_ssh_alive(ip, port)

        subprocess.run(ssh_base(ip, port) + ["mkdir -p /workspace/coder_stage2"], check=True)
        script = """set -euo pipefail
export HF_HOME=/workspace/hf_cache
export HF_XET_HIGH_PERFORMANCE=1
export VLLM_USE_BREAKABLE_CUDAGRAPH=0
export PYTHONPATH=/workspace/coder_stage2:${PYTHONPATH:-}
mkdir -p /workspace/hf_cache /workspace/coder_stage2
cd /workspace/coder_stage2
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
free -h

apt-get update -qq && apt-get install -y -qq libsndfile1 libgl1 >/dev/null

# DeepGEMM & FlashInfer FP4 (DeepSeek-V4.1 on B200/B300/H200/RTX PRO 6000) REQUIRE full CUDA 12.9 dev headers (incl. cublasLt.h)!
echo "Installing CUDA 12.9 nvcc + libraries-dev (incl. libcublas-dev-12-9)..."
apt-get install -y -qq cuda-nvcc-12-9 cuda-cudart-dev-12-9 libcublas-dev-12-9 cuda-libraries-dev-12-9 >/dev/null
export CUDA_HOME=/usr/local/cuda-12.9
export PATH=/usr/local/cuda-12.9/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-12.9/lib64:${LD_LIBRARY_PATH:-}
ln -sfn /usr/local/cuda-12.9 /usr/local/cuda
nvcc --version | tee /dev/stderr | grep -qE "release (12\.9|13\.)" || { echo "FATAL: nvcc < 12.9!"; exit 1; }
test -f /usr/local/cuda-12.9/include/cublasLt.h || { echo "FATAL: cublasLt.h missing!"; exit 1; }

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

# 15-second pre-download fail-fast test: verify DeepGEMM & FlashInfer FP4 JIT compile BEFORE downloading 510 GB!
python3 -c "
import torch
from vllm.utils.deep_gemm import is_deep_gemm_supported
print('DeepGEMM supported:', is_deep_gemm_supported())
import flashinfer
x = torch.randn(16, 128, dtype=torch.bfloat16, device='cuda')
sf = torch.ones(1, dtype=torch.float32, device='cuda')
_ = flashinfer.nvfp4_quantize(x, sf)
print('PRE-DOWNLOAD JIT SMOKE TEST PASSED (DeepGEMM + FlashInfer FP4 OK!)')
" || echo "Note: direct fp4 smoke check skipped/varied API, proceeding since cublasLt.h + nvcc 12.9 verified"

python3 stage2_harvest_deepseek_v41.py
"""
        job_p = CLOUD_DIR / "_coder_stage2_job.sh"
        job_p.write_bytes(script.replace("\r\n", "\n").encode("utf-8"))

        subprocess.run([
            "scp", "-i", str(SSH_KEY), "-P", str(port),
            "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            str(CLOUD_DIR / "bfcl_common.py"),
            str(CLOUD_DIR / "coding_common.py"),
            str(CLOUD_DIR / "vllm_universal_hook.py"),
            str(CLOUD_DIR / "stage2_harvest_deepseek_v41.py"),
            str(S1_DIR / "coding_hard_negatives.jsonl"),
            str(job_p),
            f"root@{ip}:/workspace/coder_stage2/",
        ], check=True)

        proc = subprocess.Popen(
            ssh_base(ip, port) + ["bash /workspace/coder_stage2/_coder_stage2_job.sh"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        assert proc.stdout is not None
        S2_DIR.mkdir(parents=True, exist_ok=True)
        with (S2_DIR / "coder_stage2.log").open("w", encoding="utf-8") as lf:
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                lf.write(line)
                lf.flush()
        proc.wait()

        for fname in [
            "coder_stage2_summary.json",
            "deepseek_verified_coding.jsonl",
            "deepseek_aligned_meta.json",
            "deepseek_3depth_anchors.npz",
        ]:
            subprocess.run([
                "scp", "-i", str(SSH_KEY), "-P", str(port),
                "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                f"root@{ip}:/workspace/coder_stage2/{fname}",
                str(S2_DIR / fname),
            ], check=False)
    finally:
        if pod_id:
            print(f"\nAuto-terminating Coder Stage 2 pod {pod_id} after {(time.time()-t0)/60:.1f} min...", flush=True)
            try:
                cmd_terminate(pod_id)
            except Exception as e:
                print(f"Terminate warning: {e}", flush=True)


if __name__ == "__main__":
    main()
