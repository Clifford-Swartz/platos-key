r"""
Fast 10-minute Paired Held-Out Eval Launcher on 1x B300 (~$1.15):
Uses our ALREADY-TRAINED `qwen4_plato_adapters.tar.gz` and ALREADY-COMPUTED `eval_base.json`
to merge + evaluate `armA_sft` and `armB_plato3depth` on the 256 held-out tasks (4 tracks x 64)
and compute exact paired McNemar p-values (`Base vs SFT vs Plato`). Always terminates pod in `finally:`.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from runpod_launcher import cmd_terminate, cmd_wait_ssh, find_ssh_pubkey, get_api_key

CLOUD_DIR = Path(__file__).resolve().parent
OUT_DIR = CLOUD_DIR / "data" / "qwen4_stage3"
SSH_KEY = Path.home() / ".ssh" / "muse_runpod"


def rest_v2_create_pod(gpu_id: str, vol_gb: int = 380) -> str:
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
        "name": "platos-qwen4-eval",
        "image": "vllm/vllm-openai:qwen4",
        "gpu": {"id": gpu_id, "count": 1},
        "disk": 60,
        "mounts": {"persistent": {"size": vol_gb, "path": "/workspace"}},
        "ports": ["22/tcp"],
        "env": {
            "PUBLIC_KEY": pub,
            "HF_HOME": "/workspace/hf_cache",
            "HF_XET_HIGH_PERFORMANCE": "1",
        },
        "entrypoint": ["/bin/bash", "-c"],
        "cmd": [boot_cmd],
    }
    req = urllib.request.Request(
        "https://api.runpod.io/v2/pods",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "PlatosKey/2.0"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        resp = json.loads(r.read().decode("utf-8"))
    pod_id = resp.get("id") or (resp.get("pod") or {}).get("id")
    assert pod_id, f"Unexpected create response: {resp}"
    print(f"DEPLOYED QWEN4 EVAL POD: {pod_id} | 1x {gpu_id} | image=vllm/vllm-openai:qwen4", flush=True)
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
    raise TimeoutError("SSH never came alive on Eval pod")


def main() -> int:
    assert (OUT_DIR / "qwen4_plato_adapters.tar.gz").is_file(), "Missing qwen4_plato_adapters.tar.gz"
    assert (OUT_DIR / "eval_base.json").is_file(), "Missing eval_base.json"

    pod_id = None
    t0 = time.time()
    try:
        for gpu_id in ("NVIDIA B300 SXM6 AC", "NVIDIA H200"):
            try:
                pod_id = rest_v2_create_pod(gpu_id)
                break
            except Exception as e:
                print(f"  Skip {gpu_id}: {e}", flush=True)
        if not pod_id:
            raise RuntimeError("No B300 or H200 available")

        ip, port = cmd_wait_ssh(pod_id, timeout_s=360)
        wait_ssh_alive(ip, port, timeout_s=360)
        subprocess.run(ssh_base(ip, port) + ["mkdir -p /workspace/qwen4_eval/eval /workspace/hf_cache"], check=True)

        remote_script = r"""set -euo pipefail
export HF_HOME=/workspace/hf_cache
export HF_XET_HIGH_PERFORMANCE=1
cd /workspace/qwen4_eval
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

pip install -q --ignore-installed blinker peft scipy datasets hf_xet \
  pandas matplotlib seaborn scikit-learn statsmodels sympy networkx \
  beautifulsoup4 lxml openpyxl flask faker nltk 2>&1 | tail -n 8

tar -xzf qwen4_plato_adapters.tar.gz
cp eval_base.json /workspace/qwen4_eval/eval/eval_base.json

for ARM in armA_sft armB_plato3depth; do
  python3 - "$ARM" <<'PY'
import shutil, sys, torch
from pathlib import Path
from peft import PeftModel
sys.path.insert(0, "/workspace/qwen4_eval")
from stage3_qwen4_train_plato import load_qwen4_bf16

arm = sys.argv[1]
base_id = "Qwen/Qwen4-35B-A3B"
out_m = Path(f"/workspace/qwen4_eval/merged_{arm}")
print(f"Merging {arm} -> {out_m}...", flush=True)
tok, m = load_qwen4_bf16(base_id, device_map="cpu")
pm = PeftModel.from_pretrained(m, f"/workspace/qwen4_eval/adapters/{arm}")
merged = pm.merge_and_unload()
merged.save_pretrained(str(out_m), safe_serialization=True)
tok.save_pretrained(str(out_m))
# Copy any auxiliary HF files directly from local cache snapshots (no network/completeness check!)
snap_root = Path("/workspace/hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots")
if snap_root.is_dir():
    snaps = sorted(snap_root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
    if snaps:
        for f in snaps[0].iterdir():
            if f.is_file() and f.suffix in (".json", ".jinja", ".py", ".tiktoken", ".txt", ".model") and not f.name.startswith("model.safetensors"):
                dst = out_m / f.name
                if not dst.exists():
                    shutil.copy2(f, dst)
print(f"Merged {arm} saved cleanly.", flush=True)
PY
  python3 eval_qwen4_plato.py \
    --single-arm "$ARM" \
    --model-path "/workspace/qwen4_eval/merged_${ARM}" \
    --out-dir /workspace/qwen4_eval/eval
  rm -rf "/workspace/qwen4_eval/merged_${ARM}"
done

python3 eval_qwen4_plato.py \
  --compare-only \
  --out-dir /workspace/qwen4_eval/eval
"""
        job_p = CLOUD_DIR / "_qwen4_eval_job.sh"
        job_p.write_bytes(remote_script.replace("\r\n", "\n").encode("utf-8"))

        uploads = [
            CLOUD_DIR / "qwen4_plato_common.py",
            CLOUD_DIR / "stage3_qwen4_train_plato.py",
            CLOUD_DIR / "qwen4_resolution_meter.py",
            CLOUD_DIR / "eval_qwen4_plato.py",
            OUT_DIR / "qwen4_plato_adapters.tar.gz",
            OUT_DIR / "eval_base.json",
            job_p,
        ]
        subprocess.run([
            "scp", "-i", str(SSH_KEY), "-P", str(port),
            "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            *[str(u) for u in uploads],
            f"root@{ip}:/workspace/qwen4_eval/",
        ], check=True)

        proc = subprocess.Popen(
            ssh_base(ip, port) + ["bash /workspace/qwen4_eval/_qwen4_eval_job.sh"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        assert proc.stdout is not None
        with (OUT_DIR / "qwen4_eval_only.log").open("w", encoding="utf-8") as lf:
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                lf.write(line)
                lf.flush()
        rc = proc.wait()
        print(f"\nEval-only finished rc={rc} in {time.time()-t0:.1f}s", flush=True)

        for remote_rel, local_name in [
            ("eval/qwen4_plato_final_ablation_report.json", "qwen4_plato_final_ablation_report.json"),
            ("eval/eval_armA_sft.json", "eval_armA_sft.json"),
            ("eval/eval_armB_plato3depth.json", "eval_armB_plato3depth.json"),
        ]:
            subprocess.run([
                "scp", "-i", str(SSH_KEY), "-P", str(port),
                "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                f"root@{ip}:/workspace/qwen4_eval/{remote_rel}",
                str(OUT_DIR / local_name),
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
