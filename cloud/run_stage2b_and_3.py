"""
Single-Pod Orchestrator for Stage 2B (Qwen3-32B supplement + 3-depth PyTorch hidden extraction)
+ Stage 3 (3-Pass Plato's Key LoRA vs Plain LoRA SFT on Inkling-2-Mini + Held-Out 420-BFCL & 32-Verilog Eval)
on 1x RTX PRO 6000 Blackwell 96GB (~$2-$3 total).
Downloads all reports, 3-pass Procrustes keys, combined dataset, and compact LoRA adapters (~80 MB each),
and ALWAYS auto-terminates the pod in finally:.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

from runpod_launcher import cmd_launch, cmd_terminate, cmd_wait_ssh

CLOUD_DIR = Path(__file__).resolve().parent
S1_DIR = CLOUD_DIR / "data" / "bfcl_stage1"
S2_DIR = CLOUD_DIR / "data" / "bfcl_stage2"
S3_DIR = CLOUD_DIR / "data" / "bfcl_stage3"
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
    assert (S1_DIR / "bfcl_hard_negatives.jsonl").is_file()
    assert (S1_DIR / "self_replay.jsonl").is_file()
    assert (S1_DIR / "bfcl_eval_baseline.jsonl").is_file()
    assert (S2_DIR / "teacher_verified_completions.jsonl").is_file()

    pod_id = None
    t0 = time.time()
    try:
        candidates = [
            ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "COMMUNITY"),
            ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "ALL"),
            ("NVIDIA H200", "ALL"),
        ]
        for gpu_id, cloud in candidates:
            try:
                pod_id = cmd_launch(
                    gpu_id=gpu_id,
                    name="platos-stage3-bfcl",
                    cloud_type=cloud,
                    disk_gb=80,
                    vol_gb=250,
                    image="runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04",
                    gpu_count=1,
                    min_vcpu=12,
                    min_ram_gb=96,
                )
                break
            except Exception as e:
                print(f"  Skip {gpu_id} ({cloud}): {e}", flush=True)
        if not pod_id:
            raise RuntimeError("No 96GB+ single GPU available")

        ip, port = cmd_wait_ssh(pod_id, timeout_s=300)
        wait_ssh_alive(ip, port)

        subprocess.run(ssh_base(ip, port) + ["mkdir -p /workspace/stage3_run"], check=True)
        script = """set -euo pipefail
export HF_HOME=/workspace/hf_cache
export HF_XET_HIGH_PERFORMANCE=1
mkdir -p /workspace/hf_cache /workspace/stage3_run
cd /workspace/stage3_run
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

apt-get update -qq && apt-get install -y -qq iverilog >/dev/null

# Install vLLM nightly (for Inkling2 + Qwen3 inference) + training deps
pip install -q --upgrade uv
uv pip install --system -q --upgrade --prerelease=allow --index-strategy unsafe-best-match vllm --extra-index-url https://wheels.vllm.ai/nightly || \
  uv pip install --system -q --upgrade vllm
uv pip install --system -q --upgrade peft accelerate safetensors hf_xet datasets
python3 -c "import transformers; from transformers import AutoConfig; c = AutoConfig.from_pretrained('thinkingmachines/Inkling-2-Mini'); print('transformers OK:', transformers.__version__, type(c).__name__)" || \
  uv pip install --system -q --upgrade "git+https://github.com/huggingface/transformers.git"

# Clean OS-isolated subprocesses guarantee 100% VRAM release between every single step!
python3 stage2b_extract_qwen3_hidden.py
rm -rf /workspace/hf_cache/hub/models--Qwen--Qwen3-32B || true
python3 stage3_train_plato_inkling.py align
python3 stage3_train_plato_inkling.py train armA_sft 0.0
python3 stage3_train_plato_inkling.py train armB_plato3pass 0.15
python3 stage3_eval_arms.py armA_sft
python3 stage3_eval_arms.py armB_plato3pass
python3 stage3_eval_arms.py ALL

tar -czf /workspace/stage3_run/adapters.tar.gz -C /workspace/stage3_run adapters
"""
        job_p = CLOUD_DIR / "_stage3_job.sh"
        job_p.write_bytes(script.replace("\r\n", "\n").encode("utf-8"))

        subprocess.run([
            "scp", "-i", str(SSH_KEY), "-P", str(port),
            "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            str(CLOUD_DIR / "bfcl_common.py"),
            str(CLOUD_DIR / "stage2b_extract_qwen3_hidden.py"),
            str(CLOUD_DIR / "stage3_train_plato_inkling.py"),
            str(CLOUD_DIR / "stage3_eval_arms.py"),
            str(S3_DIR / "combined_verified_teacher.jsonl"),
            str(S1_DIR / "self_replay.jsonl"),
            str(S1_DIR / "bfcl_eval_baseline.jsonl"),
            str(S1_DIR / "stage1_summary.json"),
            str(job_p),
            f"root@{ip}:/workspace/stage3_run/",
        ], check=True)

        proc = subprocess.Popen(
            ssh_base(ip, port) + ["bash /workspace/stage3_run/_stage3_job.sh"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        assert proc.stdout is not None
        S3_DIR.mkdir(parents=True, exist_ok=True)
        with (S3_DIR / "stage3.log").open("w", encoding="utf-8") as lf:
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                lf.write(line)
                lf.flush()
        proc.wait()

        for fname in [
            "stage2b_gen_summary.json",
            "stage2b_extract_summary.json",
            "combined_verified_teacher.jsonl",
            "alignment_report.json",
            "plato_3pass_keys.npz",
            "stage3_train_report.json",
            "eval_armA_sft.json",
            "eval_armB_plato3pass.json",
            "final_ablation_report.json",
            "adapters.tar.gz",
        ]:
            subprocess.run([
                "scp", "-i", str(SSH_KEY), "-P", str(port),
                "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                f"root@{ip}:/workspace/stage3_run/{fname}",
                str(S3_DIR / fname),
            ], check=False)
    finally:
        if pod_id:
            print(f"\nAuto-terminating Stage 3 pod {pod_id} after {(time.time()-t0)/60:.1f} min...", flush=True)
            try:
                cmd_terminate(pod_id)
            except Exception as e:
                print(f"Terminate warning: {e}", flush=True)


if __name__ == "__main__":
    main()
