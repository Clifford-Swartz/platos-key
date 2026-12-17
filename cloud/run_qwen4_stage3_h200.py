r"""
RunPod 1x B300 (288 GB) / 1x H200 (141 GB) Launcher for Qwen4-35B-A3B Stage 3:
  1. Loads native BF16 `Qwen/Qwen4-35B-A3B` inside `vllm/vllm-openai:qwen4` container
  2. Fits 3-depth Orthogonal Procrustes keys mapping DeepSeek-V4.1 [L6,L13,L19] -> Qwen4 QSA [L11,L23,L35]
  3. Builds balanced training mix: 100% clean DeepSeek-V4.1 verified solves + 35% Qwen4 clean self-replay
  4. Trains TWO strictly controlled surgical BF16 LoRA arms strictly on the 410 pure-Q8_0 matrices:
       - armA_sft          (lambda = 0.0)
       - armB_plato3depth  (lambda = 0.15)
  5. Merges each adapter into BF16 copies and runs paired 4-track held-out evaluation (256 tasks x 3 arms)
     with exact McNemar p-values
  6. Downloads adapters (.tar.gz), alignment report, keys, and final ablation report -> cloud/data/qwen4_stage3/
  7. ALWAYS terminates the pod in `finally:`.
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
S2_DIR = CLOUD_DIR / "data" / "qwen4_stage2"
V1_DIR = CLOUD_DIR / "data" / "qwen4_stage3"
OUT_DIR = CLOUD_DIR / "data" / "qwen4_stage3_v2"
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
        "name": "platos-qwen4-stage3",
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
    print(f"DEPLOYED QWEN4 STAGE 3 POD: {pod_id} | 1x {gpu_id} | image=vllm/vllm-openai:qwen4", flush=True)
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
    raise TimeoutError("SSH never came alive on Stage 3 pod")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for req_f in (S2_DIR / "qwen4_ds41_3depth_anchors.npz", S2_DIR / "qwen4_ds41_aligned_meta.json", S2_DIR / "qwen4_ds41_verified.jsonl"):
        assert req_f.is_file(), f"Missing Stage 2 artifact: {req_f}"

    pod_id = None
    t0 = time.time()
    try:
        # 1x B300 (288 GB VRAM, $6.94/hr, High stock) holds 110 GB BF16 Qwen4 + LoRA + grads + PLE cleanly on GPU!
        # Fallback to 1x H200 (141 GB VRAM, $3.59/hr, High stock).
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
        subprocess.run(ssh_base(ip, port) + ["mkdir -p /workspace/qwen4_stage3 /workspace/hf_cache"], check=True)

        remote_script = r"""set -euo pipefail
export HF_HOME=/workspace/hf_cache
export HF_XET_HIGH_PERFORMANCE=1
cd /workspace/qwen4_stage3
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

pip install -q --ignore-installed blinker peft scipy datasets hf_xet \
  pandas matplotlib seaborn scikit-learn statsmodels sympy networkx \
  beautifulsoup4 lxml openpyxl flask faker nltk 2>&1 | tail -n 10

# Build balanced, strictly disjoint Stage 3 v2 training jsonl (all from [64:], ZERO eval overlap!)
# Balance all 4 tracks evenly (~25% each): 78 LCB + 54x2 BCB + 59x2 Verilog + 110 BFCL = 414 rows!
python3 - <<'PY'
import json, sys, numpy as np
from collections import Counter
from pathlib import Path

wd = Path("/workspace/qwen4_stage3")
sys.path.insert(0, str(wd))
from qwen4_plato_common import sorted_teacher_npz_keys

npz = np.load(wd / "qwen4_ds41_3depth_anchors.npz")
tkeys = sorted_teacher_npz_keys(list(npz.files))
print("Resolved teacher depth keys in exact ascending order:", tkeys, flush=True)
ds_rows = [json.loads(l) for l in (wd / "qwen4_ds41_verified.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

cursor = 0
by_track: dict[str, list[dict]] = {}
for r in ds_rows:
    n_anc = int(r["n_anchors"])
    targets = [npz[tk][cursor:cursor + n_anc].tolist() for tk in tkeys]
    cursor += n_anc
    r["teacher_pca_targets"] = targets
    by_track.setdefault(r["track"], []).append(r)

assert cursor == npz[tkeys[0]].shape[0], f"Anchor cursor mismatch: {cursor} vs {npz[tkeys[0]].shape[0]}"

train_rows = []
train_rows.extend(by_track.get("competitive_lcb_v6", []))
train_rows.extend(by_track.get("software_bigcodebench_hard", []) * 2)
train_rows.extend(by_track.get("ee_verilog", []) * 2)
train_rows.extend(by_track.get("tool_use_bfcl", [])[:110])

(wd / "stage3_train_mix.jsonl").write_text("\n".join(json.dumps(x) for x in train_rows) + "\n", encoding="utf-8")
print("Built balanced strictly-disjoint stage3_train_mix.jsonl:", dict(Counter(x["track"] for x in train_rows)), "TOTAL=", len(train_rows))
PY

# 1. Fit 3-depth Procrustes keys (DeepSeek [L6,L13,L19] -> Qwen4 QSA [L11,L23,L35]) with clean native tokenization!
python3 stage3_qwen4_train_plato.py align \
  --teacher-npz /workspace/qwen4_stage3/qwen4_ds41_3depth_anchors.npz \
  --meta-json /workspace/qwen4_stage3/qwen4_ds41_aligned_meta.json \
  --out-dir /workspace/qwen4_stage3

# 2. Train controlled armA_sft (lam=0.0) & armB_plato3depth (lam=0.25) on 410 pure-Q8_0 targets
python3 stage3_qwen4_train_plato.py train \
  --arm armA_sft --lam 0.0 \
  --train-jsonl /workspace/qwen4_stage3/stage3_train_mix.jsonl \
  --out-dir /workspace/qwen4_stage3/adapters

python3 stage3_qwen4_train_plato.py train \
  --arm armB_plato3depth --lam 0.25 \
  --train-jsonl /workspace/qwen4_stage3/stage3_train_mix.jsonl \
  --keys-npz /workspace/qwen4_stage3/qwen4_plato_3depth_keys.npz \
  --out-dir /workspace/qwen4_stage3/adapters

tar -czf /workspace/qwen4_stage3/qwen4_plato_adapters.tar.gz -C /workspace/qwen4_stage3 adapters

# 3. Reuse already-computed eval_base.json, merge+eval armA_sft & armB_plato3depth sequentially!
mkdir -p /workspace/qwen4_stage3/eval
cp /workspace/qwen4_stage3/eval_base.json /workspace/qwen4_stage3/eval/eval_base.json

for ARM in armA_sft armB_plato3depth; do
  python3 - "$ARM" <<'PY'
import shutil, sys, torch
from pathlib import Path
from peft import PeftModel
sys.path.insert(0, "/workspace/qwen4_stage3")
from stage3_qwen4_train_plato import load_qwen4_bf16

arm = sys.argv[1]
base_id = "Qwen/Qwen4-35B-A3B"
out_m = Path(f"/workspace/qwen4_stage3/merged_{arm}")
print(f"Merging {arm} -> {out_m}...", flush=True)
tok, m = load_qwen4_bf16(base_id, device_map="cpu")
pm = PeftModel.from_pretrained(m, f"/workspace/qwen4_stage3/adapters/{arm}")
merged = pm.merge_and_unload()
merged.save_pretrained(str(out_m), safe_serialization=True)
tok.save_pretrained(str(out_m))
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
    --model-path "/workspace/qwen4_stage3/merged_${ARM}" \
    --out-dir /workspace/qwen4_stage3/eval
  rm -rf "/workspace/qwen4_stage3/merged_${ARM}"
done

python3 eval_qwen4_plato.py \
  --compare-only \
  --out-dir /workspace/qwen4_stage3/eval
"""
        job_p = CLOUD_DIR / "_qwen4_stage3_job.sh"
        job_p.write_bytes(remote_script.replace("\r\n", "\n").encode("utf-8"))

        uploads = [
            CLOUD_DIR / "qwen4_plato_common.py",
            CLOUD_DIR / "stage3_qwen4_train_plato.py",
            CLOUD_DIR / "qwen4_resolution_meter.py",
            CLOUD_DIR / "eval_qwen4_plato.py",
            S2_DIR / "qwen4_ds41_3depth_anchors.npz",
            S2_DIR / "qwen4_ds41_aligned_meta.json",
            S2_DIR / "qwen4_ds41_verified.jsonl",
            V1_DIR / "eval_base.json",
            job_p,
        ]

        subprocess.run([
            "scp", "-i", str(SSH_KEY), "-P", str(port),
            "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            *[str(u) for u in uploads],
            f"root@{ip}:/workspace/qwen4_stage3/",
        ], check=True)

        proc = subprocess.Popen(
            ssh_base(ip, port) + ["bash /workspace/qwen4_stage3/_qwen4_stage3_job.sh"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        assert proc.stdout is not None
        with (OUT_DIR / "qwen4_stage3.log").open("w", encoding="utf-8") as lf:
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                lf.write(line)
                lf.flush()
        rc = proc.wait()
        print(f"\nStage 3 finished rc={rc} in {time.time()-t0:.1f}s", flush=True)

        for remote_rel, local_name in [
            ("qwen4_plato_adapters.tar.gz", "qwen4_plato_adapters.tar.gz"),
            ("qwen4_plato_3depth_keys.npz", "qwen4_plato_3depth_keys.npz"),
            ("qwen4_alignment_report.json", "qwen4_alignment_report.json"),
            ("eval/qwen4_plato_final_ablation_report.json", "qwen4_plato_final_ablation_report.json"),
            ("eval/eval_base.json", "eval_base.json"),
            ("eval/eval_armA_sft.json", "eval_armA_sft.json"),
            ("eval/eval_armB_plato3depth.json", "eval_armB_plato3depth.json"),
        ]:
            subprocess.run([
                "scp", "-i", str(SSH_KEY), "-P", str(port),
                "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                f"root@{ip}:/workspace/qwen4_stage3/{remote_rel}",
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
