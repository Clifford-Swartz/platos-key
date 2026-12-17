r"""
1x NVIDIA H200 (141 GB VRAM, $3.59/hr) RunPod REST API v2 Launcher for the
5-Track Qwen4-35B-A3B Empirical Resolution Meter.

Uses the official `vllm/vllm-openai:qwen4` container, serves `Qwen/Qwen4-35B-A3B-FP8`
with native Qwen4 tool & reasoning parsers + MTP=3, runs all 5 deterministic tracks
(BFCL, BigCodeBench-Hard, LiveCodeBench v6, VerilogEval, Multi-Turn SWE Agent),
downloads `qwen4_meter_report.json` + hard negatives + self-replay, and ALWAYS
auto-terminates the pod in `finally:`.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from runpod_launcher import cmd_terminate, cmd_wait_ssh, find_ssh_pubkey, get_api_key

CLOUD_DIR = Path(__file__).resolve().parent
OUT_DIR = CLOUD_DIR / "data" / "qwen4_meter"
SSH_KEY = Path.home() / ".ssh" / "muse_runpod"


def rest_v2_create_pod(gpu_id: str, vol_gb: int = 160) -> str:
    key = get_api_key()
    pub = find_ssh_pubkey()
    assert pub, "No SSH public key found in ~/.ssh/"

    boot_cmd = (
        "apt-get update -qq && apt-get install -y -qq openssh-server iverilog git curl >/dev/null && "
        "mkdir -p /root/.ssh /run/sshd && "
        "echo \"$PUBLIC_KEY\" > /root/.ssh/authorized_keys && "
        "chmod 700 /root/.ssh && chmod 600 /root/.ssh/authorized_keys && "
        "sed -i 's/#PermitRootLogin.*/PermitRootLogin prohibit-password/' /etc/ssh/sshd_config && "
        "/usr/sbin/sshd -D"
    )
    payload = {
        "name": "platos-qwen4-meter-h200",
        "image": "vllm/vllm-openai:qwen4",
        "gpu": {"id": gpu_id, "count": 1},
        "disk": 60,
        "mounts": {"persistent": {"size": vol_gb, "path": "/workspace"}},
        "ports": ["22/tcp"],
        "env": {
            "PUBLIC_KEY": pub,
            "HF_HOME": "/workspace/hf_cache",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "VLLM_USE_RUST_FRONTEND": "1",
        },
        "entrypoint": ["/bin/bash", "-c"],
        "cmd": [boot_cmd],
    }
    req = urllib.request.Request(
        "https://api.runpod.io/v2/pods",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "User-Agent": "PlatosKey/2.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            resp = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"REST v2 POST /pods failed HTTP {e.code}: {body}")

    pod_id = resp.get("id") or (resp.get("pod") or {}).get("id")
    assert pod_id, f"Unexpected create response: {resp}"
    print(f"DEPLOYED QWEN4 METER POD: {pod_id} | 1x {gpu_id} | image=vllm/vllm-openai:qwen4", flush=True)
    return str(pod_id)


def ssh_base(ip: str, port: int) -> list[str]:
    return [
        "ssh", "-i", str(SSH_KEY), "-p", str(port),
        "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ServerAliveInterval=30", "-o", "ConnectTimeout=15",
        f"root@{ip}",
    ]


def wait_ssh_alive(ip: str, port: int, timeout_s: int = 360):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        r = subprocess.run(ssh_base(ip, port) + ["echo ALIVE"], capture_output=True, text=True)
        if r.returncode == 0 and "ALIVE" in r.stdout:
            return
        time.sleep(5)
    raise TimeoutError("SSH never came alive on Qwen4 meter pod")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pod_id = None
    t0 = time.time()
    try:
        candidates = [
            "NVIDIA H200",
            "NVIDIA B300 SXM6 AC",
            "NVIDIA RTX PRO 6000 Blackwell Server Edition",
        ]
        for gpu_id in candidates:
            try:
                pod_id = rest_v2_create_pod(gpu_id)
                break
            except Exception as e:
                print(f"  Skip {gpu_id}: {e}", flush=True)
        if not pod_id:
            raise RuntimeError("No H200/B300/PRO6000 available")

        ip, port = cmd_wait_ssh(pod_id, timeout_s=360)
        wait_ssh_alive(ip, port, timeout_s=360)

        subprocess.run(ssh_base(ip, port) + ["mkdir -p /workspace/qwen4_meter /workspace/hf_cache"], check=True)

        remote_script = r"""set -euo pipefail
export HF_HOME=/workspace/hf_cache
export HF_XET_HIGH_PERFORMANCE=1
export VLLM_USE_RUST_FRONTEND=1
cd /workspace/qwen4_meter
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Eval deps for BigCodeBench-Hard, LiveCodeBench, BFCL
pip install -q --upgrade datasets huggingface_hub hf_xet scipy numpy pandas matplotlib sympy scikit-learn requests beautifulsoup4 lxml pillow openpyxl 2>&1 | tail -n 10

# Start official Qwen4 vLLM server in background (FP8 = 39.7GB VRAM + 20.5GB RAM, BF16 KV on H200, native tool/reasoning + MTP=3)
vllm serve Qwen/Qwen4-35B-A3B-FP8 \
  --trust-remote-code \
  --enable-prefix-caching \
  --tensor-parallel-size 1 \
  --max-model-len 32768 \
  --disable-flashinfer-autotune \
  --language-model-only \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}' \
  --port 8000 \
  > /workspace/qwen4_meter/vllm_server.log 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT

echo "Waiting for vLLM Qwen4-35B-A3B-FP8 on :8000..."
for i in $(seq 1 180); do
  if curl -sf http://127.0.0.1:8000/v1/models >/dev/null 2>&1; then
    echo "vLLM READY after $((i*3))s!"
    break
  fi
  if ! kill -0 $VLLM_PID 2>/dev/null; then
    echo "vLLM EXITED EARLY! Tail of vllm_server.log:"
    tail -n 80 /workspace/qwen4_meter/vllm_server.log
    exit 1
  fi
  sleep 3
done

if ! curl -sf http://127.0.0.1:8000/v1/models >/dev/null 2>&1; then
  echo "Timed out waiting for vLLM! Tail of vllm_server.log:"
  tail -n 80 /workspace/qwen4_meter/vllm_server.log
  exit 1
fi

python3 /workspace/qwen4_meter/qwen4_resolution_meter.py --n-per-track 64 --k 4 --swe-k 2 --workers 16
"""
        job_p = CLOUD_DIR / "_qwen4_meter_job.sh"
        job_p.write_bytes(remote_script.replace("\r\n", "\n").encode("utf-8"))

        # Note: extract build_swe_tasks_batch2 into a tiny standalone helper so it has zero OpenRouter/tokenizers imports
        subprocess.run([
            "scp", "-i", str(SSH_KEY), "-P", str(port),
            "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            str(CLOUD_DIR / "qwen4_resolution_meter.py"),
            str(CLOUD_DIR / "qwen4_swe_tasks.py"),
            str(job_p),
            f"root@{ip}:/workspace/qwen4_meter/",
        ], check=True)

        proc = subprocess.Popen(
            ssh_base(ip, port) + ["bash /workspace/qwen4_meter/_qwen4_meter_job.sh"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        assert proc.stdout is not None
        with (OUT_DIR / "qwen4_meter.log").open("w", encoding="utf-8") as lf:
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                lf.write(line)
                lf.flush()
        rc = proc.wait()
        print(f"\nRemote meter finished rc={rc} in {time.time()-t0:.1f}s", flush=True)

        for fname in ["qwen4_meter_report.json", "qwen4_meter_hard_negatives.jsonl", "qwen4_meter_self_replay.jsonl", "vllm_server.log"]:
            subprocess.run([
                "scp", "-i", str(SSH_KEY), "-P", str(port),
                "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                f"root@{ip}:/workspace/qwen4_meter/{fname}",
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
