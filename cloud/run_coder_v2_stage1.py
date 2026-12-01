"""
Coder v2 Stage 1 RunPod Launcher:
  - Launches 1x RTX PRO 6000 / H100 / H200
  - Runs held-out baselines (BigCodeBench 200 medium_8k & low_4k, LeetCode 228, HumanEval+ 164, BFCL 80)
  - Mines 3,318 verifiable Python tasks -> v2_hard_negatives.jsonl + v2_self_replay.jsonl
  - Downloads results to data/coder_v2_stage1/ and ALWAYS auto-terminates pod in finally:.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

from runpod_launcher import cmd_launch, cmd_terminate, cmd_wait_ssh

CLOUD_DIR = Path(__file__).resolve().parent
OUT_DIR = CLOUD_DIR / "data" / "coder_v2_stage1"
V1_REPLAY = CLOUD_DIR / "data" / "coder_stage1" / "coding_self_replay.jsonl"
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
    assert V1_REPLAY.is_file(), f"Missing {V1_REPLAY}"
    pod_id = None
    t0 = time.time()
    try:
        candidates = [
            ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "COMMUNITY"),
            ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "ALL"),
            ("NVIDIA H100 PCIe", "ALL"),
            ("NVIDIA H100 80GB HBM3", "ALL"),
            ("NVIDIA H200", "ALL"),
        ]
        for gpu_id, cloud in candidates:
            try:
                pod_id = cmd_launch(
                    gpu_id=gpu_id,
                    name="platos-coder-v2-s1",
                    cloud_type=cloud,
                    disk_gb=60,
                    vol_gb=120,
                    image="runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04",
                    gpu_count=1,
                    min_vcpu=16,
                    min_ram_gb=64,
                )
                break
            except Exception as e:
                print(f"  Skip {gpu_id} ({cloud}): {str(e)[:120]}", flush=True)
        if not pod_id:
            raise RuntimeError("No 80GB+ GPU available")

        ip, port = cmd_wait_ssh(pod_id, timeout_s=300)
        wait_ssh_alive(ip, port)

        subprocess.run(ssh_base(ip, port) + ["mkdir -p /workspace/coder_v2_stage1"], check=True)
        script = """set -euo pipefail
export HF_HOME=/workspace/hf_cache
export HF_XET_HIGH_PERFORMANCE=1
mkdir -p /workspace/hf_cache /workspace/coder_v2_stage1
cd /workspace/coder_v2_stage1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

apt-get update -qq && apt-get install -y -qq libsndfile1 libgl1 >/dev/null

pip install -q --upgrade uv
uv pip install --system -q --upgrade --prerelease=allow --index-strategy unsafe-best-match vllm --extra-index-url https://wheels.vllm.ai/nightly || \
  uv pip install --system -q --upgrade vllm
uv pip install --system -q --upgrade datasets huggingface_hub hf_xet safetensors \
  numpy scipy pandas matplotlib seaborn scikit-learn statsmodels sympy networkx \
  requests beautifulsoup4 lxml pillow opencv-python-headless openpyxl xlrd xlsxwriter \
  flask django fastapi sqlalchemy cryptography pycryptodome pyjwt faker nltk \
  chardet pytz python-dateutil psutil tabulate xmltodict pyyaml toml regex \
  soundfile joblib

python3 stage1_v2_mine_coding.py
"""
        job_p = CLOUD_DIR / "_coder_v2_s1_job.sh"
        job_p.write_bytes(script.replace("\r\n", "\n").encode("utf-8"))

        subprocess.run([
            "scp", "-i", str(SSH_KEY), "-P", str(port),
            "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            str(CLOUD_DIR / "bfcl_common.py"),
            str(CLOUD_DIR / "coding_v2_common.py"),
            str(CLOUD_DIR / "stage1_v2_mine_coding.py"),
            str(V1_REPLAY),
            str(job_p),
            f"root@{ip}:/workspace/coder_v2_stage1/",
        ], check=True)

        proc = subprocess.Popen(
            ssh_base(ip, port) + ["bash /workspace/coder_v2_stage1/_coder_v2_s1_job.sh"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        assert proc.stdout is not None
        with (OUT_DIR / "coder_v2_stage1.log").open("w", encoding="utf-8") as lf:
            for line in proc.stdout:
                lf.write(line)
                lf.flush()
                sys.stdout.write(line)
                sys.stdout.flush()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"Stage 1 v2 failed with rc={rc}")

        for fname in [
            "v2_stage1_summary.json",
            "v2_baseline_per_id.json",
            "v2_hard_negatives.jsonl",
            "v2_self_replay.jsonl",
        ]:
            subprocess.run([
                "scp", "-i", str(SSH_KEY), "-P", str(port),
                "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                f"root@{ip}:/workspace/coder_v2_stage1/{fname}",
                str(OUT_DIR / fname),
            ], check=True)
        print(f"\nDownloaded Stage 1 v2 artifacts -> {OUT_DIR}", flush=True)
    finally:
        if pod_id:
            print(f"\nAuto-terminating Stage 1 v2 pod {pod_id} after {(time.time()-t0)/60:.1f} min...", flush=True)
            cmd_terminate(pod_id)


if __name__ == "__main__":
    main()
