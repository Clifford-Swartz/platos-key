"""
Coder v2 Stage 3 RunPod Launcher:
  - Launches 1x H200 (141GB) / RTX PRO 6000 (96GB) / H100 (80GB)
  - Aligns 3-Pass Procrustes keys (Inkling-2-Small [14,28,42] -> Mini Pass 1/2/3)
  - Trains r=32, alpha=64, 2 epochs armA_sft vs armB_plato3pass (OS-isolated subprocesses)
  - Evaluates arm0_base, armA_sft, armB_plato3pass across all 5 held-out conditions (592 coding + 80 BFCL)
  - Downloads adapters + reports to data/coder_v2_stage3/ and ALWAYS auto-terminates in finally:.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

from runpod_launcher import cmd_launch, cmd_terminate, cmd_wait_ssh

CLOUD_DIR = Path(__file__).resolve().parent
S1_DIR = CLOUD_DIR / "data" / "coder_v2_stage1"
S2_DIR = CLOUD_DIR / "data" / "coder_v2_stage2"
OUT_DIR = CLOUD_DIR / "data" / "coder_v2_stage3"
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
    req_files = [
        S1_DIR / "v2_self_replay.jsonl",
        S2_DIR / "v2_combined_verified_coding.jsonl",
    ]
    for f in req_files:
        assert f.is_file(), f"Missing prerequisite: {f}"

    pod_id = None
    t0 = time.time()
    try:
        candidates = [
            ("NVIDIA H200", "ALL"),
            ("NVIDIA H100 NVL", "ALL"),
            ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "COMMUNITY"),
            ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "ALL"),
            ("NVIDIA H100 80GB HBM3", "ALL"),
        ]
        for gpu_id, cloud in candidates:
            try:
                pod_id = cmd_launch(
                    gpu_id=gpu_id,
                    name="platos-coder-v2-s3",
                    cloud_type=cloud,
                    disk_gb=80,
                    vol_gb=220,
                    image="runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04",
                    gpu_count=1,
                    min_vcpu=16,
                    min_ram_gb=80,
                )
                break
            except Exception as e:
                print(f"  Skip {gpu_id} ({cloud}): {str(e)[:120]}", flush=True)
        if not pod_id:
            raise RuntimeError("No 80GB+ GPU available for Stage 3 v2")

        ip, port = cmd_wait_ssh(pod_id, timeout_s=300)
        wait_ssh_alive(ip, port)

        subprocess.run(ssh_base(ip, port) + ["mkdir -p /workspace/coder_v2_stage3"], check=True)
        script = """set -euo pipefail
export HF_HOME=/workspace/hf_cache
export HF_XET_HIGH_PERFORMANCE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p /workspace/hf_cache /workspace/coder_v2_stage3
cd /workspace/coder_v2_stage3
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

apt-get update -qq && apt-get install -y -qq libsndfile1 libgl1 iverilog git >/dev/null

pip install -q --upgrade uv
uv pip install --system -q --upgrade --prerelease=allow --index-strategy unsafe-best-match vllm --extra-index-url https://wheels.vllm.ai/nightly || \
  uv pip install --system -q --upgrade vllm
uv pip install --system -q --upgrade peft datasets huggingface_hub hf_xet safetensors \
  numpy scipy pandas matplotlib seaborn scikit-learn statsmodels sympy networkx \
  requests beautifulsoup4 lxml pillow opencv-python-headless openpyxl xlrd xlsxwriter \
  flask django fastapi sqlalchemy cryptography pycryptodome pyjwt faker nltk \
  chardet pytz python-dateutil psutil tabulate xmltodict pyyaml toml regex \
  soundfile joblib

python3 stage3_v2_extract_qwen_coder.py
rm -rf /workspace/hf_cache/hub/models--Qwen--*
python3 stage3_v2_train_coder.py align
python3 stage3_v2_train_coder.py train armA_sft 0.0
python3 stage3_v2_train_coder.py train armB_plato3pass 0.15

tar -czf v2_coder_adapters.tar.gz adapters

python3 stage3_v2_eval_coder.py eval arm0_base
python3 stage3_v2_eval_coder.py eval armA_sft
python3 stage3_v2_eval_coder.py eval armB_plato3pass
python3 stage3_v2_eval_coder.py aggregate
"""
        job_p = CLOUD_DIR / "_coder_v2_s3_job.sh"
        job_p.write_bytes(script.replace("\r\n", "\n").encode("utf-8"))

        subprocess.run([
            "scp", "-i", str(SSH_KEY), "-P", str(port),
            "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            str(CLOUD_DIR / "bfcl_common.py"),
            str(CLOUD_DIR / "coding_v2_common.py"),
            str(CLOUD_DIR / "stage3_v2_extract_qwen_coder.py"),
            str(CLOUD_DIR / "stage3_v2_train_coder.py"),
            str(CLOUD_DIR / "stage3_v2_eval_coder.py"),
            str(S1_DIR / "v2_self_replay.jsonl"),
            str(S2_DIR / "v2_combined_verified_coding.jsonl"),
            str(job_p),
            f"root@{ip}:/workspace/coder_v2_stage3/",
        ], check=True)

        proc = subprocess.Popen(
            ssh_base(ip, port) + ["bash /workspace/coder_v2_stage3/_coder_v2_s3_job.sh"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        assert proc.stdout is not None
        with (OUT_DIR / "coder_v2_stage3.log").open("w", encoding="utf-8") as lf:
            for line in proc.stdout:
                lf.write(line)
                lf.flush()
                sys.stdout.write(line)
                sys.stdout.flush()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"Stage 3 v2 failed with rc={rc}")

        for fname in [
            "v2_qwen_coder_extract_summary.json",
            "v2_alignment_report.json",
            "v2_train_report.json",
            "v2_final_ablation_report.json",
            "v2_plato_3pass_keys.npz",
            "v2_coder_adapters.tar.gz",
            "eval_arm0_base.json",
            "eval_armA_sft.json",
            "eval_armB_plato3pass.json",
        ]:
            subprocess.run([
                "scp", "-i", str(SSH_KEY), "-P", str(port),
                "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                f"root@{ip}:/workspace/coder_v2_stage3/{fname}",
                str(OUT_DIR / fname),
            ], check=True)
        print(f"\nDownloaded Stage 3 v2 artifacts -> {OUT_DIR}", flush=True)
    finally:
        if pod_id:
            print(f"\nAuto-terminating Stage 3 v2 pod {pod_id} after {(time.time()-t0)/60:.1f} min...", flush=True)
            cmd_terminate(pod_id)


if __name__ == "__main__":
    main()
