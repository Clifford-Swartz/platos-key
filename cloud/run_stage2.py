"""
Launches Stage 2 (thinkingmachines/Inkling-2-Small 390 GB Teacher Harvest: Phase A verified
completions + Phase B 3-depth token-aligned hidden states in ONE vLLM engine) on the cheapest
available 550GB+ RunPod node (2x B300 576GB / 4x H200 564GB / 8x RTX PRO 6000 768GB / 4x B200 720GB),
downloads all outputs to cloud/data/bfcl_stage2/, and ALWAYS auto-terminates in finally:.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

from runpod_launcher import cmd_launch, cmd_terminate, cmd_wait_ssh

CLOUD_DIR = Path(__file__).resolve().parent
STAGE1_DIR = CLOUD_DIR / "data" / "bfcl_stage1"
STAGE2_DIR = CLOUD_DIR / "data" / "bfcl_stage2"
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
    assert (STAGE1_DIR / "bfcl_hard_negatives.jsonl").is_file(), "Run Stage 1 first!"
    pod_id = None
    t0 = time.time()
    try:
        # Ordered by proven cuda12.8.1 + vLLM Inkling-2 NVFP4 compatibility & VRAM >= 560 GB
        candidates = [
            ("NVIDIA RTX PRO 6000 Blackwell Server Edition", 8, "ALL", 32, 256),  # 768 GB, proven sm_120 + cuda12.8.1!
            ("NVIDIA H200", 4, "ALL", 32, 256),                                   # 564 GB, sm_90a Hopper
            ("NVIDIA B200", 4, "ALL", 32, 256),                                   # 720 GB, sm_100a Blackwell
        ]
        for gpu_id, cnt, cloud, vcpu, ram in candidates:
            try:
                pod_id = cmd_launch(
                    gpu_id=gpu_id,
                    name="platos-stage2-small",
                    cloud_type=cloud,
                    disk_gb=80,
                    vol_gb=550,
                    image="runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04",
                    gpu_count=cnt,
                    min_vcpu=vcpu,
                    min_ram_gb=ram,
                )
                break
            except Exception as e:
                print(f"  Skip {cnt}x {gpu_id} ({cloud}): {e}", flush=True)
        if not pod_id:
            raise RuntimeError("No 560GB+ multi-GPU node available right now")

        ip, port = cmd_wait_ssh(pod_id, timeout_s=360)
        wait_ssh_alive(ip, port)

        subprocess.run(ssh_base(ip, port) + ["mkdir -p /workspace/stage2"], check=True)
        script = """set -euo pipefail
export HF_HOME=/workspace/hf_cache
export HF_XET_HIGH_PERFORMANCE=1
export PYTHONPATH=/workspace/stage2:${PYTHONPATH:-}
mkdir -p /workspace/hf_cache /workspace/stage2
cd /workspace/stage2
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

pip install -q --upgrade uv
uv pip install --system -q --upgrade --prerelease=allow --index-strategy unsafe-best-match vllm --extra-index-url https://wheels.vllm.ai/nightly || \
  uv pip install --system -q --upgrade vllm
uv pip install --system -q --upgrade huggingface_hub hf_xet safetensors

python3 stage2_harvest_small.py
"""
        job_p = CLOUD_DIR / "_stage2_job.sh"
        job_p.write_bytes(script.replace("\r\n", "\n").encode("utf-8"))

        subprocess.run([
            "scp", "-i", str(SSH_KEY), "-P", str(port),
            "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            str(CLOUD_DIR / "bfcl_common.py"),
            str(CLOUD_DIR / "vllm_hook_ext.py"),
            str(CLOUD_DIR / "stage2_harvest_small.py"),
            str(STAGE1_DIR / "bfcl_hard_negatives.jsonl"),
            str(job_p),
            f"root@{ip}:/workspace/stage2/",
        ], check=True)

        proc = subprocess.Popen(
            ssh_base(ip, port) + ["bash /workspace/stage2/_stage2_job.sh"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        assert proc.stdout is not None
        STAGE2_DIR.mkdir(parents=True, exist_ok=True)
        with (STAGE2_DIR / "stage2.log").open("w", encoding="utf-8") as lf:
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                lf.write(line)
                lf.flush()
        proc.wait()

        for fname in [
            "stage2_summary.json",
            "teacher_verified_completions.jsonl",
            "teacher_hidden_pca256.npz",
        ]:
            subprocess.run([
                "scp", "-i", str(SSH_KEY), "-P", str(port),
                "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                f"root@{ip}:/workspace/stage2/{fname}",
                str(STAGE2_DIR / fname),
            ], check=False)
    finally:
        if pod_id:
            print(f"\nAuto-terminating Stage 2 pod {pod_id} after {(time.time()-t0)/60:.1f} min...", flush=True)
            try:
                cmd_terminate(pod_id)
            except Exception as e:
                print(f"Terminate warning: {e}", flush=True)


if __name__ == "__main__":
    main()
