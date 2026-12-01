"""
Automated End-to-End RunPod Orchestrator for Plato's Key Controlled Coding Ablation.
1. Deploys 1x NVIDIA H100 80GB HBM3 ($2.69/hr)
2. Uploads platos-key/cloud scripts via SCP (~/.ssh/muse_runpod)
3. Runs Stage 1 (Harvest Qwen2.5-Coder-32B) -> Stage 2 (Arm A SFT vs Arm B Plato LoRA on Llama-3.1-8B) -> Stage 3 (164 HumanEval + McNemar)
4. Downloads eval_report.json, train_summary.json, and run.log to ./results/
5. ALWAYS terminates the pod in finally: (zero leftover billing!)
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

from runpod_launcher import cmd_launch, cmd_terminate, cmd_wait_ssh

CLOUD_DIR = Path(__file__).resolve().parent
RESULTS_DIR = CLOUD_DIR / "results"
SSH_KEY = Path.home() / ".ssh" / "muse_runpod"

TEACHER = os.environ.get("TEACHER", "Qwen/Qwen2.5-Coder-32B-Instruct")
STUDENT = os.environ.get("STUDENT", "NousResearch/Hermes-3-Llama-3.1-8B")
GPU_ID = os.environ.get("GPU_ID", "NVIDIA H100 80GB HBM3")
MAX_SAMPLES = os.environ.get("MAX_SAMPLES", "400")
LAMBDAS = os.environ.get("LAMBDAS", "0.0,0.15,0.35")
EPOCHS = os.environ.get("EPOCHS", "2")


def ssh_base(ip: str, port: int) -> list[str]:
    return [
        "ssh",
        "-i", str(SSH_KEY),
        "-p", str(port),
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ServerAliveInterval=30",
        "-o", "ConnectTimeout=15",
        f"root@{ip}",
    ]


def wait_ssh_connectable(ip: str, port: int, timeout_s: int = 180):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        r = subprocess.run(
            ssh_base(ip, port) + ["echo SSH_ALIVE"],
            capture_output=True,
            text=True,
        )
        if r.returncode == 0 and "SSH_ALIVE" in r.stdout:
            print(f"SSH handshake confirmed on {ip}:{port}!", flush=True)
            return
        time.sleep(5)
    raise TimeoutError("SSH port opened but sshd never responded")


def upload_files(ip: str, port: int):
    subprocess.run(ssh_base(ip, port) + ["mkdir -p /workspace/platos_key"], check=True)
    files = [
        "requirements.txt",
        "align_utils.py",
        "1_harvest_teacher.py",
        "2_train_ablation.py",
        "3_eval_humaneval.py",
    ]
    scp_cmd = [
        "scp",
        "-i", str(SSH_KEY),
        "-P", str(port),
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
    ] + [str(CLOUD_DIR / f) for f in files] + [f"root@{ip}:/workspace/platos_key/"]
    subprocess.run(scp_cmd, check=True)
    print(f"Uploaded {len(files)} scripts to /workspace/platos_key/", flush=True)


def run_remote(ip: str, port: int):
    remote_script = f"""
set -euo pipefail
export HF_HOME=/workspace/hf_cache
export HF_XET_HIGH_PERFORMANCE=1
export TOKENIZERS_PARALLELISM=false
mkdir -p /workspace/hf_cache /workspace/platos_key/runs/ablation_01
cd /workspace/platos_key

echo "=== GPU INFO ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

echo "=== INSTALLING DEPS (preserving preinstalled torch/cuda) ==="
TORCH_VER=$(python3 -c "import torch; print(torch.__version__.split('+')[0])")
echo "Pinned container torch==$TORCH_VER"
pip install -q -r requirements.txt --constraint <(echo "torch==$TORCH_VER")

echo "=== PREFLIGHT IMPORT CHECK ==="
python3 -c "import torch, transformers, peft, datasets; from transformers import Qwen2ForCausalLM, LlamaForCausalLM; print('PREFLIGHT OK:', torch.__version__, transformers.__version__, 'cuda:', torch.cuda.is_available())"

echo ""
echo "=== STAGE 1/3: HARVEST TEACHER ({TEACHER}) ==="
python3 1_harvest_teacher.py \
  --teacher "{TEACHER}" \
  --out-dir runs/ablation_01 \
  --max-samples {MAX_SAMPLES}

echo ""
echo "=== STAGE 2/3: PLATO PROCRUSTES + ARM A vs ARM B ({STUDENT}) ==="
python3 2_train_ablation.py \
  --student "{STUDENT}" \
  --run-dir runs/ablation_01 \
  --lambdas "{LAMBDAS}" \
  --epochs {EPOCHS}

echo ""
echo "=== STAGE 3/3: 164-PROBLEM HUMANEVAL A/B EVAL ==="
python3 3_eval_humaneval.py \
  --student "{STUDENT}" \
  --run-dir runs/ablation_01 \
  --batch-size 16

echo "=== REMOTE ABLATION COMPLETE ==="
"""
    job_local = CLOUD_DIR / "_remote_job.sh"
    job_local.write_bytes(remote_script.replace("\r\n", "\n").encode("utf-8"))
    scp_job = [
        "scp",
        "-i", str(SSH_KEY),
        "-P", str(port),
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        str(job_local),
        f"root@{ip}:/workspace/platos_key/job.sh",
    ]
    subprocess.run(scp_job, check=True)

    cmd = ssh_base(ip, port) + ["bash /workspace/platos_key/job.sh"]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert proc.stdout is not None

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = RESULTS_DIR / "remote_ablation.log"
    with log_path.open("w", encoding="utf-8") as lf:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
            lf.flush()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Remote ablation exited with code {rc}")


def download_results(ip: str, port: int):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for fname in ["train_summary.json", "eval_report.json"]:
        scp_cmd = [
            "scp",
            "-i", str(SSH_KEY),
            "-P", str(port),
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            f"root@{ip}:/workspace/platos_key/runs/ablation_01/{fname}",
            str(RESULTS_DIR / fname),
        ]
        r = subprocess.run(scp_cmd, capture_output=True, text=True)
        if r.returncode == 0:
            print(f"Downloaded -> {RESULTS_DIR / fname}", flush=True)
        else:
            print(f"Warning: could not download {fname}: {r.stderr.strip()}", flush=True)


def main():
    pod_id = None
    t_start = time.time()
    try:
        print(f"Deploying 1x {GPU_ID} on RunPod (Teacher={TEACHER} -> Student={STUDENT})...", flush=True)
        try:
            pod_id = cmd_launch(
                gpu_id=GPU_ID,
                name="platos-key-ablation",
                cloud_type="COMMUNITY",
                disk_gb=60,
                vol_gb=180,
                image="runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04",
            )
        except Exception:
            pod_id = cmd_launch(
                gpu_id=GPU_ID,
                name="platos-key-ablation",
                cloud_type="ALL",
                disk_gb=60,
                vol_gb=180,
                image="runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04",
            )
        ip, port = cmd_wait_ssh(pod_id, timeout_s=300)
        wait_ssh_connectable(ip, port, timeout_s=180)
        upload_files(ip, port)
        run_remote(ip, port)
        download_results(ip, port)
    finally:
        if pod_id:
            print(f"\nAuto-terminating RunPod pod {pod_id} after {(time.time()-t_start)/60:.1f} min...", flush=True)
            try:
                cmd_terminate(pod_id)
            except Exception as e:
                print(f"WARNING: terminate failed for {pod_id}: {e}", flush=True)


if __name__ == "__main__":
    main()
