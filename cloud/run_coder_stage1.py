"""
Runs Gate A (Universal vLLM Hidden-State Extractor Proof + DeepSeek-V4.1 source inspection)
followed immediately by Stage 1 Coding Hard-Negative Mining (BigCodeBench + Rust + C++ + Self-Replay)
on ONE 1x RTX PRO 6000 Blackwell 96GB pod (~$1.00-$1.20), downloads everything to cloud/data/coder_stage1/,
and ALWAYS auto-terminates in finally:.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

from runpod_launcher import cmd_launch, cmd_terminate, cmd_wait_ssh

CLOUD_DIR = Path(__file__).resolve().parent
DATA_DIR = CLOUD_DIR / "data" / "coder_stage1"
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
        candidates = [
            ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "COMMUNITY"),
            ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "ALL"),
            ("NVIDIA H100 80GB HBM3", "ALL"),
            ("NVIDIA H200", "ALL"),
        ]
        for gpu_id, cloud in candidates:
            try:
                pod_id = cmd_launch(
                    gpu_id=gpu_id,
                    name="platos-coder-s1",
                    cloud_type=cloud,
                    disk_gb=70,
                    vol_gb=150,
                    image="runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04",
                    gpu_count=1,
                    min_vcpu=12,
                    min_ram_gb=64,
                )
                break
            except Exception as e:
                print(f"  Skip {gpu_id} ({cloud}): {e}", flush=True)
        if not pod_id:
            raise RuntimeError("No 80GB+ GPU available")

        ip, port = cmd_wait_ssh(pod_id, timeout_s=300)
        wait_ssh_alive(ip, port)

        subprocess.run(ssh_base(ip, port) + ["mkdir -p /workspace/coder_stage1"], check=True)
        script = """set -euo pipefail
export HF_HOME=/workspace/hf_cache
export HF_XET_HIGH_PERFORMANCE=1
export PYTHONPATH=/workspace/coder_stage1:${PYTHONPATH:-}
mkdir -p /workspace/hf_cache /workspace/coder_stage1
cd /workspace/coder_stage1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Install Rust (rustc) + C++ (g++) + system libs for BigCodeBench!
apt-get update -qq && apt-get install -y -qq g++ rustc cargo libsndfile1 libgl1 >/dev/null
rustc --version && g++ --version | head -n 1

pip install -q --upgrade uv
uv pip install --system -q --upgrade --prerelease=allow --index-strategy unsafe-best-match vllm --extra-index-url https://wheels.vllm.ai/nightly || \
  uv pip install --system -q --upgrade vllm
# Rich BigCodeBench Python ecosystem so real library tests pass cleanly!
uv pip install --system -q --upgrade datasets huggingface_hub hf_xet safetensors accelerate \
  numpy scipy pandas matplotlib seaborn scikit-learn statsmodels sympy networkx \
  requests beautifulsoup4 lxml pillow opencv-python-headless openpyxl xlrd xlsxwriter \
  flask django fastapi sqlalchemy cryptography pycryptodome pyjwt faker nltk \
  chardet pytz python-dateutil psutil tabulate xmltodict pyyaml toml regex \
  soundfile joblib

# Gate A first: prove UniversalPlatoHookExt matches PyTorch (cos > 0.995) + inspect DeepSeek-V4.1 source
python3 gateA_prove_vllm_hook.py

# Stage 1: Baseline + Hard Coding Mine + Self-Replay on Inkling-2-Mini
python3 stage1_mine_coding.py
"""
        job_p = CLOUD_DIR / "_coder_stage1_job.sh"
        job_p.write_bytes(script.replace("\r\n", "\n").encode("utf-8"))

        subprocess.run([
            "scp", "-i", str(SSH_KEY), "-P", str(port),
            "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            str(CLOUD_DIR / "bfcl_common.py"),
            str(CLOUD_DIR / "coding_common.py"),
            str(CLOUD_DIR / "vllm_universal_hook.py"),
            str(CLOUD_DIR / "gateA_prove_vllm_hook.py"),
            str(CLOUD_DIR / "stage1_mine_coding.py"),
            str(job_p),
            f"root@{ip}:/workspace/coder_stage1/",
        ], check=True)

        proc = subprocess.Popen(
            ssh_base(ip, port) + ["bash /workspace/coder_stage1/_coder_stage1_job.sh"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        assert proc.stdout is not None
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with (DATA_DIR / "coder_stage1.log").open("w", encoding="utf-8") as lf:
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                lf.write(line)
                lf.flush()
        proc.wait()

        for fname in [
            "gateA_vllm_hook_report.json",
            "coder_stage1_summary.json",
            "coding_hard_negatives.jsonl",
            "coding_self_replay.jsonl",
            "coding_eval_baseline.jsonl",
        ]:
            subprocess.run([
                "scp", "-i", str(SSH_KEY), "-P", str(port),
                "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                f"root@{ip}:/workspace/coder_stage1/{fname}",
                str(DATA_DIR / fname),
            ], check=False)
    finally:
        if pod_id:
            print(f"\nAuto-terminating Coder Stage 1 pod {pod_id} after {(time.time()-t0)/60:.1f} min...", flush=True)
            try:
                cmd_terminate(pod_id)
            except Exception as e:
                print(f"Terminate warning: {e}", flush=True)


if __name__ == "__main__":
    main()
