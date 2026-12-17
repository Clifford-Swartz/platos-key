r"""
Reboot-Proof RunPod Launcher for Qwen4-35B-A3B Plato-v5 Phase 1:
Bimodal `deepseek-ai/DeepSeek-V4.1-Flash-1214` Harvest + 3-Depth [L6, L13, L19] PCA-512 Extraction
on `2x NVIDIA B300 SXM6` (550+ GiB VRAM).

Reboot-Proof & Leak-Proof Architecture:
  1. Reattaches automatically if `active_pod.json` points to a still-running Phase 1 pod on RunPod!
  2. Launches the remote job detached under `nohup ... </dev/null &` so a local PC reboot or SSH drop
     NEVER interrupts or kills the remote `2x B300` harvest!
  3. Installs a remote 20-minute post-completion dead-man self-destruct on the pod itself (via `/root/.rp_info`
     `chmod 600`), so even if the local PC stays powered off after completion, the pod terminates itself
     within 20 minutes of finishing/failing — while normal local pickup terminates it the instant `scp` completes!
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

from runpod_launcher import cmd_launch, cmd_terminate, cmd_wait_ssh, get_api_key, get_pod_ssh, gql

CLOUD_DIR = Path(__file__).resolve().parent
OUT_DIR = CLOUD_DIR / "data" / "qwen4_v5_stage2"
STATE_FILE = OUT_DIR / "active_pod.json"
SSH_KEY = Path.home() / ".ssh" / "muse_runpod"
HF_TOKEN_PATH = Path.home() / ".cache" / "huggingface" / "token"


def ssh_base(ip: str, port: int) -> list[str]:
    return [
        "ssh", "-i", str(SSH_KEY), "-p", str(port),
        "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ServerAliveInterval=20", "-o", "ConnectTimeout=15",
        f"root@{ip}",
    ]


def wait_ssh_alive(ip: str, port: int) -> None:
    t0 = time.time()
    while time.time() - t0 < 300:
        r = subprocess.run(ssh_base(ip, port) + ["echo ALIVE"], capture_output=True, text=True)
        if r.returncode == 0 and "ALIVE" in r.stdout:
            return
        time.sleep(5)
    raise TimeoutError("SSH never came alive on Phase 1 pod")


def pod_is_alive(pod_id: str) -> bool:
    try:
        d = gql("query($id: String!) { pod(input: { podId: $id }) { id desiredStatus } }", {"id": pod_id})
        p = d.get("pod")
        return bool(p and p.get("desiredStatus") == "RUNNING")
    except Exception:
        return False


def ensure_pod_and_job() -> tuple[str, str, int]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if STATE_FILE.is_file():
        st = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        pid = st.get("pod_id", "")
        if pid and pod_is_alive(pid):
            info = get_pod_ssh(pid)
            if info:
                ip, port = info
                wait_ssh_alive(ip, port)
                print(f"REATTACHED TO RUNNING PHASE 1 POD: {pid} (root@{ip}:{port})", flush=True)
                return pid, ip, port

    candidates = [
        ("NVIDIA B300 SXM6 AC", 2, "ALL", 16, 128),
        ("NVIDIA B300 SXM6 PC", 2, "ALL", 16, 128),
        ("NVIDIA H200", 4, "ALL", 16, 128),
    ]
    pod_id = None
    for gpu_id, cnt, cloud, vcpu, ram in candidates:
        try:
            pod_id = cmd_launch(
                gpu_id=gpu_id,
                name="platos-qwen4-v5-p1-ds1214",
                cloud_type=cloud,
                disk_gb=60,
                vol_gb=650,
                image="runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04",
                gpu_count=cnt,
                min_vcpu=vcpu,
                min_ram_gb=ram,
            )
            break
        except Exception as e:
            print(f"  Skip {cnt}x {gpu_id} ({cloud}): {str(e)[:140]}", flush=True)
    if not pod_id:
        raise RuntimeError("No >=560GB Blackwell/Hopper multi-GPU pod available")

    ip, port = cmd_wait_ssh(pod_id, timeout_s=420)
    wait_ssh_alive(ip, port)
    STATE_FILE.write_text(json.dumps({"pod_id": pod_id, "ip": ip, "port": port}, indent=2), encoding="utf-8")

    subprocess.run(ssh_base(ip, port) + ["mkdir -p /workspace/qwen4_v5_stage2 /workspace/hf_cache"], check=True)
    if HF_TOKEN_PATH.is_file():
        hf_tok = HF_TOKEN_PATH.read_text(encoding="utf-8").strip()
        if hf_tok:
            subprocess.run(ssh_base(ip, port) + ["umask 077 && cat > /root/.hf_token"], input=hf_tok, text=True, check=True)

    rp_info = json.dumps({"pod_id": pod_id, "api_key": get_api_key()})
    subprocess.run(ssh_base(ip, port) + ["umask 077 && cat > /root/.rp_info.json"], input=rp_info, text=True, check=True)

    script = r"""#!/usr/bin/env bash
set -uo pipefail
cd /workspace/qwen4_v5_stage2

# Post-completion dead-man self-destruct (20 min grace window for local SCP pickup, then self-terminates!)
deadman_cleanup() {
  rc=$?
  echo "$rc" > /workspace/qwen4_v5_stage2/JOB_EXIT_CODE
  echo "=== REMOTE JOB FINISHED WITH RC=$rc (20-min SCP pickup window before self-terminate) ==="
  (
    sleep 1200
    python3 - <<'PY'
import json, urllib.request
from pathlib import Path
p = Path("/root/.rp_info.json")
if p.is_file():
    info = json.loads(p.read_text())
    q = {"query": "mutation($input: PodTerminateInput!) { podTerminate(input: $input) }", "variables": {"input": {"podId": info["pod_id"]}}}
    req = urllib.request.Request(
        f"https://api.runpod.io/graphql?api_key={info['api_key']}",
        data=json.dumps(q).encode(),
        headers={"Content-Type": "application/json", "User-Agent": "plato-v5-deadman/1.0"},
    )
    urllib.request.urlopen(req, timeout=20).read()
PY
  ) >/dev/null 2>&1 &
}
trap deadman_cleanup EXIT

export HF_HOME=/workspace/hf_cache
export HF_XET_HIGH_PERFORMANCE=1
if [ -f /root/.hf_token ]; then
  export HF_TOKEN="$(cat /root/.hf_token)"
fi
export VLLM_USE_BREAKABLE_CUDAGRAPH=0
export PYTHONPATH=/workspace/qwen4_v5_stage2:${PYTHONPATH:-}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
free -h

apt-get update -qq && apt-get install -y -qq iverilog git libsndfile1 libgl1 >/dev/null
apt-get install -y -qq cuda-nvcc-12-9 cuda-cudart-dev-12-9 libcublas-dev-12-9 cuda-libraries-dev-12-9 >/dev/null || true
if [ -d /usr/local/cuda-12.9 ]; then
  export CUDA_HOME=/usr/local/cuda-12.9
  export PATH=/usr/local/cuda-12.9/bin:$PATH
  export LD_LIBRARY_PATH=/usr/local/cuda-12.9/lib64:${LD_LIBRARY_PATH:-}
  ln -sfn /usr/local/cuda-12.9 /usr/local/cuda
fi

pip install -q --upgrade uv
uv pip install --system -q --upgrade --prerelease=allow --index-strategy unsafe-best-match vllm --extra-index-url https://wheels.vllm.ai/nightly || \
  uv pip install --system -q --upgrade vllm
vllm download-kernels || true
uv pip install --system -q --upgrade datasets huggingface_hub hf_xet safetensors \
  numpy scipy pandas matplotlib seaborn scikit-learn statsmodels sympy antlr4-python3-runtime networkx \
  requests beautifulsoup4 lxml pillow opencv-python-headless openpyxl xlrd xlsxwriter \
  flask django fastapi sqlalchemy cryptography pycryptodome pyjwt faker nltk \
  chardet pytz python-dateutil psutil tabulate xmltodict pyyaml toml regex \
  soundfile joblib

python3 -u stage2_qwen4_v5_harvest_ds41_1214.py
"""
    job_p = CLOUD_DIR / "_qwen4_v5_p1_job.sh"
    job_p.write_bytes(script.replace("\r\n", "\n").encode("utf-8"))

    subprocess.run([
        "scp", "-i", str(SSH_KEY), "-P", str(port),
        "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
        str(CLOUD_DIR / "vllm_universal_hook.py"),
        str(CLOUD_DIR / "stage2_qwen4_v5_harvest_ds41_1214.py"),
        str(job_p),
        f"root@{ip}:/workspace/qwen4_v5_stage2/",
    ], check=True)

    # Launch detached via nohup so SSH drops or local reboots NEVER kill the remote job!
    subprocess.run(
        ssh_base(ip, port) + [
            "rm -f /workspace/qwen4_v5_stage2/JOB_EXIT_CODE && "
            "nohup bash /workspace/qwen4_v5_stage2/_qwen4_v5_p1_job.sh "
            "> /workspace/qwen4_v5_stage2/remote_p1.log 2>&1 </dev/null & "
            "sleep 1 && pgrep -af _qwen4_v5_p1_job.sh"
        ],
        check=True,
    )
    print(f"Detached nohup Phase 1 job started on pod {pod_id}!", flush=True)
    return pod_id, ip, port


def monitor_and_collect(pod_id: str, ip: str, port: int) -> int:
    t0 = time.time()
    log_file = OUT_DIR / "qwen4_v5_p1.log"
    seen_lines = 0
    while True:
        r = subprocess.run(
            ssh_base(ip, port) + [
                "cat /workspace/qwen4_v5_stage2/JOB_EXIT_CODE 2>/dev/null || echo RUNNING; "
                "echo '---LOG---'; "
                "wc -l < /workspace/qwen4_v5_stage2/remote_p1.log 2>/dev/null || echo 0; "
                "tail -n 20 /workspace/qwen4_v5_stage2/remote_p1.log 2>/dev/null || true"
            ],
            capture_output=True,
            text=True,
        )
        if r.returncode == 0 and "---LOG---" in r.stdout:
            status_s, rest = r.stdout.split("---LOG---\n", 1)
            status_s = status_s.strip()
            lines = rest.splitlines()
            total_ln = int(lines[0].strip()) if lines and lines[0].strip().isdigit() else 0
            tail_txt = "\n".join(lines[1:])
            if total_ln != seen_lines:
                seen_lines = total_ln
                print(f"[{time.strftime('%H:%M:%S')}] remote_p1.log lines={total_ln} | status={status_s}", flush=True)
                for tl in tail_txt.splitlines()[-4:]:
                    print("  ", tl[:150], flush=True)

            if status_s != "RUNNING" and status_s.lstrip("-").isdigit():
                rc = int(status_s)
                # Pull full remote log + all artifacts, THEN terminate pod immediately!
                subprocess.run([
                    "scp", "-i", str(SSH_KEY), "-P", str(port),
                    "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                    f"root@{ip}:/workspace/qwen4_v5_stage2/remote_p1.log",
                    str(log_file),
                ], check=False)
                for fname in [
                    "qwen4_v5_ds41_1214_3depth_anchors.npz",
                    "qwen4_v5_ds41_1214_verified.jsonl",
                    "qwen4_v5_phaseA_verified.jsonl",
                    "qwen4_v5_ds41_1214_aligned_meta.json",
                    "qwen4_v5_ds41_1214_summary.json",
                ]:
                    subprocess.run([
                        "scp", "-i", str(SSH_KEY), "-P", str(port),
                        "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                        f"root@{ip}:/workspace/qwen4_v5_stage2/{fname}",
                        str(OUT_DIR / fname),
                    ], check=False)

                print(f"\nPhase 1 finished rc={rc} in {time.time()-t0:.1f}s — terminating pod {pod_id} now!", flush=True)
                try:
                    cmd_terminate(pod_id)
                finally:
                    if STATE_FILE.exists():
                        STATE_FILE.unlink()
                return rc
        else:
            if not pod_is_alive(pod_id):
                raise RuntimeError(f"Pod {pod_id} stopped unexpectedly on RunPod!")
        time.sleep(20)


def main() -> int:
    pod_id, ip, port = ensure_pod_and_job()
    return monitor_and_collect(pod_id, ip, port)


if __name__ == "__main__":
    raise SystemExit(main())
