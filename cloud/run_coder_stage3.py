"""
Launches Stage 3 (DeepSeek-V4.1-Flash-1017 -> Inkling-2-Mini Coder Distillation:
3-Pass Procrustes alignment + Plain SFT r=64 vs 3-Pass Plato r=64 + 200 BigCodeBench & 80 BFCL eval)
on 1x RTX PRO 6000 96GB (~55 min ≈ $2.50), downloads reports + keys + compact r=64 LoRA adapters,
and ALWAYS auto-terminates in finally:.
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
S3_DIR = CLOUD_DIR / "data" / "coder_stage3"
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
    assert (S2_DIR / "deepseek_verified_coding.jsonl").is_file()
    assert (S2_DIR / "deepseek_3depth_anchors.npz").is_file()
    assert (S2_DIR / "deepseek_aligned_meta.json").is_file()
    assert (S1_DIR / "coding_self_replay.jsonl").is_file()

    pod_id = None
    t0 = time.time()
    try:
        candidates = [
            ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "COMMUNITY"),
            ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "ALL"),
            ("NVIDIA H200", "ALL"),
            ("NVIDIA H100 NVL", "ALL"),
            ("NVIDIA B200", "ALL"),
        ]
        for gpu_id, cloud in candidates:
            try:
                pod_id = cmd_launch(
                    gpu_id=gpu_id,
                    name="platos-coder-s3",
                    cloud_type=cloud,
                    disk_gb=70,
                    vol_gb=180,
                    image="runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04",
                    gpu_count=1,
                    min_vcpu=12,
                    min_ram_gb=64,
                )
                break
            except Exception as e:
                print(f"  Skip {gpu_id} ({cloud}): {str(e)[:120]}", flush=True)
        if not pod_id:
            raise RuntimeError("No 96GB+ single GPU available right now")

        ip, port = cmd_wait_ssh(pod_id, timeout_s=300)
        wait_ssh_alive(ip, port)

        subprocess.run(ssh_base(ip, port) + ["mkdir -p /workspace/coder_stage3"], check=True)
        script = """set -euo pipefail
export HF_HOME=/workspace/hf_cache
export HF_XET_HIGH_PERFORMANCE=1
mkdir -p /workspace/hf_cache /workspace/coder_stage3
cd /workspace/coder_stage3
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

apt-get update -qq && apt-get install -y -qq libsndfile1 libgl1 >/dev/null

pip install -q --upgrade uv
uv pip install --system -q --upgrade --prerelease=allow --index-strategy unsafe-best-match vllm --extra-index-url https://wheels.vllm.ai/nightly || \
  uv pip install --system -q --upgrade vllm
uv pip install --system -q --upgrade peft accelerate safetensors hf_xet datasets \
  numpy scipy pandas matplotlib seaborn scikit-learn statsmodels sympy networkx \
  requests beautifulsoup4 lxml pillow opencv-python-headless openpyxl xlrd xlsxwriter \
  flask django fastapi sqlalchemy cryptography pycryptodome pyjwt faker nltk \
  chardet pytz python-dateutil psutil tabulate xmltodict pyyaml toml regex \
  soundfile joblib

python3 -c "import transformers; from transformers import AutoConfig; c = AutoConfig.from_pretrained('thinkingmachines/Inkling-2-Mini'); print('transformers OK:', transformers.__version__, type(c).__name__)" || \
  uv pip install --system -q --upgrade "git+https://github.com/huggingface/transformers.git"

# OS-isolated subprocesses guarantee 0 dangling VRAM between align, train, and eval!
python3 stage3_train_coder.py align
python3 stage3_train_coder.py train armA_sft 0.0
python3 stage3_train_coder.py train armB_plato3pass 0.15
python3 stage3_eval_coder.py armA_sft
python3 stage3_eval_coder.py armB_plato3pass
python3 stage3_eval_coder.py ALL

tar -czf /workspace/coder_stage3/coder_adapters.tar.gz -C /workspace/coder_stage3 adapters
"""
        job_p = CLOUD_DIR / "_coder_stage3_job.sh"
        job_p.write_bytes(script.replace("\r\n", "\n").encode("utf-8"))

        subprocess.run([
            "scp", "-i", str(SSH_KEY), "-P", str(port),
            "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            str(CLOUD_DIR / "bfcl_common.py"),
            str(CLOUD_DIR / "coding_common.py"),
            str(CLOUD_DIR / "stage3_train_coder.py"),
            str(CLOUD_DIR / "stage3_eval_coder.py"),
            str(S2_DIR / "deepseek_verified_coding.jsonl"),
            str(S2_DIR / "deepseek_aligned_meta.json"),
            str(S2_DIR / "deepseek_3depth_anchors.npz"),
            str(S1_DIR / "coding_self_replay.jsonl"),
            str(S1_DIR / "coding_eval_baseline.jsonl"),
            str(S1_DIR / "coder_stage1_summary.json"),
            str(job_p),
            f"root@{ip}:/workspace/coder_stage3/",
        ], check=True)

        proc = subprocess.Popen(
            ssh_base(ip, port) + ["bash /workspace/coder_stage3/_coder_stage3_job.sh"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        assert proc.stdout is not None
        S3_DIR.mkdir(parents=True, exist_ok=True)
        with (S3_DIR / "coder_stage3.log").open("w", encoding="utf-8") as lf:
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                lf.write(line)
                lf.flush()
        proc.wait()

        for fname in [
            "alignment_report.json",
            "deepseek_plato_3pass_keys.npz",
            "coder_stage3_train_report.json",
            "eval_armA_sft.json",
            "eval_armB_plato3pass.json",
            "final_coder_ablation_report.json",
            "coder_adapters.tar.gz",
        ]:
            subprocess.run([
                "scp", "-i", str(SSH_KEY), "-P", str(port),
                "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                f"root@{ip}:/workspace/coder_stage3/{fname}",
                str(S3_DIR / fname),
            ], check=False)
    finally:
        if pod_id:
            print(f"\nAuto-terminating Coder Stage 3 pod {pod_id} after {(time.time()-t0)/60:.1f} min...", flush=True)
            try:
                cmd_terminate(pod_id)
            except Exception as e:
                print(f"Terminate warning: {e}", flush=True)


if __name__ == "__main__":
    main()
