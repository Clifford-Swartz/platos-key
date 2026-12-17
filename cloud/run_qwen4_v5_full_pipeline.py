r"""
Reboot-Proof Unified RunPod Single-GPU (`1x NVIDIA H200` 141 GB @ $3.59/hr or `1x NVIDIA B300`)
Launcher for Qwen4-35B-A3B `Plato-v5` Phases 2A -> 2B -> 3 -> 4!

Reboot-Proof & Leak-Proof Architecture:
  1. Reattaches automatically if `active_pod.json` points to a running Phase 2 pod on RunPod!
  2. Launches Phases 2-4 detached under `nohup ... </dev/null &` so any local PC reboot or SSH drop
     NEVER interrupts or aborts training!
  3. Installs a remote 20-minute post-completion dead-man self-destruct on the pod itself so it can
     never leak overnight if the local machine is offline, while normal local pickup terminates it
     immediately upon `scp` completion!
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from runpod_launcher import cmd_terminate, cmd_wait_ssh, find_ssh_pubkey, get_api_key, get_pod_ssh, gql

CLOUD_DIR = Path(__file__).resolve().parent
P1_DIR = CLOUD_DIR / "data" / "qwen4_v5_stage2"
V4_DIR = CLOUD_DIR / "data" / "qwen4_v4_cu"
V3_DIR = CLOUD_DIR / "data" / "qwen4_v3_final"
OUT_DIR = CLOUD_DIR / "data" / "qwen4_v5_final"
STATE_FILE = OUT_DIR / "active_pod.json"
SSH_KEY = Path.home() / ".ssh" / "muse_runpod"
HF_TOKEN_PATH = Path.home() / ".cache" / "huggingface" / "token"


US_NA_DCS = ["US-CA-2", "US-TX-4", "US-CO-1", "US-GA-2", "US-NC-1", "US-PA-1", "CA-MTL-4"]


def rest_v2_create_pod(
    gpu_id: str,
    cloud: str = "COMMUNITY",
    dc_ids: list[str] | None = None,
    vol_gb: int = 480,
) -> str:
    key = get_api_key()
    pub = find_ssh_pubkey()
    assert pub, "No SSH public key found in ~/.ssh/"

    boot_cmd = (
        "apt-get update -qq && apt-get install -y -qq openssh-server iverilog git curl >/dev/null && "
        "mkdir -p /root/.ssh /run/sshd /workspace && "
        "echo \"$PUBLIC_KEY\" > /root/.ssh/authorized_keys && "
        "chmod 700 /root/.ssh && chmod 600 /root/.ssh/authorized_keys && "
        "sed -i 's/#PermitRootLogin.*/PermitRootLogin prohibit-password/' /etc/ssh/sshd_config && "
        "/usr/sbin/sshd -D"
    )
    payload: dict = {
        "name": "platos-qwen4-v5-full",
        "image": "vllm/vllm-openai:qwen4",
        "cloud": cloud,
        "gpu": {"id": gpu_id, "count": 1},
        "disk": vol_gb if cloud == "COMMUNITY" else 60,
        "ports": ["22/tcp"],
        "env": {
            "PUBLIC_KEY": pub,
            "HF_HOME": "/workspace/hf_cache",
            "HF_XET_HIGH_PERFORMANCE": "1",
        },
        "entrypoint": ["/bin/bash", "-c"],
        "cmd": [boot_cmd],
    }
    if cloud != "COMMUNITY":
        payload["mounts"] = {"persistent": {"size": vol_gb, "path": "/workspace"}}
    if dc_ids:
        payload["dataCenterIds"] = dc_ids
    req = urllib.request.Request(
        "https://api.runpod.io/v2/pods",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "PlatosKey/5.0"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        resp = json.loads(r.read().decode("utf-8"))
    pod_id = resp.get("id") or (resp.get("pod") or {}).get("id")
    assert pod_id, f"Unexpected create response: {resp}"
    print(f"DEPLOYED QWEN4 v5 FULL POD: {pod_id} | 1x {gpu_id} ({cloud}, dcs={dc_ids or 'auto'}) | image=vllm/vllm-openai:qwen4", flush=True)
    return str(pod_id)


def ssh_base(ip: str, port: int) -> list[str]:
    return [
        "ssh", "-i", str(SSH_KEY), "-p", str(port),
        "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ServerAliveInterval=20", "-o", "ConnectTimeout=15",
        f"root@{ip}",
    ]


def wait_ssh_alive(ip: str, port: int, timeout_s: int = 360) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        r = subprocess.run(ssh_base(ip, port) + ["echo ALIVE"], capture_output=True, text=True)
        if r.returncode == 0 and "ALIVE" in r.stdout:
            return
        time.sleep(5)
    raise TimeoutError("SSH never came alive on v5 full pod")


def pod_is_alive(pod_id: str) -> bool:
    try:
        d = gql("query($id: String!) { pod(input: { podId: $id }) { id desiredStatus } }", {"id": pod_id})
        p = d.get("pod")
        return bool(p and p.get("desiredStatus") == "RUNNING")
    except Exception:
        return False


def ensure_pod_and_job() -> tuple[str, str, int]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pod_id = None
    ip, port = "", 0
    if STATE_FILE.is_file():
        st = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        pid = st.get("pod_id", "")
        if pid and pod_is_alive(pid):
            info = get_pod_ssh(pid)
            if info:
                ip, port = info
                wait_ssh_alive(ip, port)
                chk = subprocess.run(
                    ssh_base(ip, port) + ["pgrep -f '[_]qwen4_v5_full_job.sh' >/dev/null || test -f /workspace/qwen4_v5/JOB_EXIT_CODE"],
                    capture_output=True,
                )
                if chk.returncode == 0:
                    print(f"REATTACHED TO ACTIVE PHASE 2-4 JOB ON POD: {pid} (root@{ip}:{port})", flush=True)
                    return pid, ip, port
                print(f"REUSING LIVE POD {pid} (root@{ip}:{port}) TO START DETACHED JOB...", flush=True)
                pod_id = pid

    for req_f in (
        P1_DIR / "qwen4_v5_ds41_1214_3depth_anchors.npz",
        P1_DIR / "qwen4_v5_ds41_1214_verified.jsonl",
        V4_DIR / "plato_v4_clean_delta.safetensors",
        V3_DIR / "eval_base.json",
        V4_DIR / "eval_plato_v4_clean.json",
    ):
        assert req_f.is_file(), f"Missing prerequisite artifact: {req_f}"

    shutil.copy2(V3_DIR / "eval_base.json", OUT_DIR / "eval_base.json")
    shutil.copy2(V4_DIR / "eval_plato_v4_clean.json", OUT_DIR / "eval_plato_v4_clean.json")

    if not pod_id:
        placement_candidates = [
            ("NVIDIA B300 SXM6 AC", "SECURE", None, 480),
            ("NVIDIA B300 SXM6 PC", "SECURE", None, 480),
            ("NVIDIA B200", "SECURE", ["US-CA-2", "US-NC-2", "US-TX-6"], 480),
            ("NVIDIA H200", "SECURE", US_NA_DCS, 480),
        ]
        for gpu_id, cloud_tier, dcs, v_gb in placement_candidates:
            cand_id = None
            try:
                cand_id = rest_v2_create_pod(gpu_id, cloud=cloud_tier, dc_ids=dcs, vol_gb=v_gb)
                cand_ip, cand_port = cmd_wait_ssh(cand_id, timeout_s=360)
                wait_ssh_alive(cand_ip, cand_port, timeout_s=240)
                # Gate-0 WAN throughput check (>= 3 MB/s to PyPI CDN so we never sit on a broken 671 B/s NIC!)
                bw = subprocess.run(
                    ssh_base(cand_ip, cand_port) + [
                        "curl -L -s -o /dev/null --max-time 10 -w '%{speed_download}' "
                        "https://files.pythonhosted.org/packages/0d/9d/1c607ee4f504075604ab7a474f447252659081842402284d3b443b5187ca/transformers-5.26.0-py3-none-any.whl"
                    ],
                    capture_output=True, text=True,
                )
                spd = float((bw.stdout or "0").strip() or "0")
                print(f"  Pod {cand_id} ({gpu_id} {cloud_tier}) PyPI WAN speed: {spd / (1024**2):.2f} MB/s", flush=True)
                if spd < 2_500_000:
                    print(f"  [WARN] Rejecting slow-WAN host {cand_id} ({spd:.0f} B/s) -> terminating immediately!", flush=True)
                    cmd_terminate(cand_id)
                    continue
                pod_id, ip, port = cand_id, cand_ip, cand_port
                break
            except Exception as e:
                print(f"  Skip {gpu_id} ({cloud_tier}): {e}", flush=True)
                if cand_id:
                    try:
                        cmd_terminate(cand_id)
                    except Exception:
                        pass
        if not pod_id:
            raise RuntimeError("No fast-WAN H200 or B200/B300 available for Phase 2")
        STATE_FILE.write_text(json.dumps({"pod_id": pod_id, "ip": ip, "port": port}, indent=2), encoding="utf-8")
    subprocess.run(ssh_base(ip, port) + ["mkdir -p /workspace/qwen4_v5 /workspace/hf_cache"], check=True)

    if HF_TOKEN_PATH.is_file():
        hf_tok = HF_TOKEN_PATH.read_text(encoding="utf-8").strip()
        if hf_tok:
            subprocess.run(ssh_base(ip, port) + ["umask 077 && cat > /root/.hf_token"], input=hf_tok, text=True, check=True)

    rp_info = json.dumps({"pod_id": pod_id, "api_key": get_api_key()})
    subprocess.run(ssh_base(ip, port) + ["umask 077 && cat > /root/.rp_info.json"], input=rp_info, text=True, check=True)

    remote_script = r"""#!/usr/bin/env bash
set -uo pipefail
cd /workspace/qwen4_v5

deadman_cleanup() {
  rc=$?
  echo "$rc" > /workspace/qwen4_v5/JOB_EXIT_CODE
  echo "=== REMOTE PHASES 2-4 FINISHED WITH RC=$rc (20-min SCP pickup window before self-terminate) ==="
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
  ) </dev/null >/dev/null 2>&1 &
}
trap deadman_cleanup EXIT

set -e
export HF_HOME=/workspace/hf_cache
export HF_XET_HIGH_PERFORMANCE=1
if [ -f /root/.hf_token ]; then
  export HF_TOKEN="$(cat /root/.hf_token)"
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
df -h /workspace

uv pip install --system --no-deps "transformers==5.26.0" peft
uv pip install --system --no-deps flash-linear-attention || true
python3 - <<'PY' > /tmp/core_pins.txt
import importlib.metadata as md
for pkg in ("torch", "vllm", "transformers", "accelerate", "triton", "safetensors", "huggingface-hub", "numpy"):
    try:
        print(f"{pkg}=={md.version(pkg)}")
    except Exception:
        pass
PY
uv pip install --system --constraint /tmp/core_pins.txt \
  "kernels>=0.19.1,<0.20" scipy datasets hf_xet optuna pillow \
  pandas matplotlib seaborn scikit-learn statsmodels sympy antlr4-python3-runtime networkx \
  beautifulsoup4 lxml openpyxl flask faker nltk
python3 - <<'PY'
import torch, vllm, transformers, kernels, peft, scipy, datasets, hf_xet, optuna
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
from transformers.utils.import_utils import is_kernels_available
print("GATE-0 PREFLIGHT OK:", torch.__version__, vllm.__version__, transformers.__version__, "kernels=" + kernels.__version__, peft.__version__, flush=True)
assert "qwen4_moe" in CONFIG_MAPPING, "qwen4_moe missing from transformers CONFIG_MAPPING!"
assert is_kernels_available(), f"is_kernels_available() False with kernels={kernels.__version__}!"
PY

echo "=== [STEP 0] Pulling Plato-v4-Clean Delta + Phase-1 Anchors/Traces (+ Any Banked Stage Deltas) from Private HF Xet ==="
python3 - <<'PY'
import shutil
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download
for fn in (
    "plato_v4_clean_delta.safetensors",
    "qwen4_v5_ds41_1214_3depth_anchors.npz",
    "qwen4_v5_ds41_1214_verified.jsonl",
):
    dst = Path("/workspace/qwen4_v5") / fn
    if not dst.is_file() or dst.stat().st_size == 0:
        p = hf_hub_download(repo_id="smoothovalrock/plato-v5-staging", filename=fn, repo_type="model")
        shutil.copy2(p, dst)
    print(f"Ready via HF Xet CDN: {fn} ({dst.stat().st_size / (1024**2):.1f} MiB)", flush=True)

remote_files = set(HfApi().list_repo_files("smoothovalrock/plato-v5-staging", repo_type="model"))
for opt_fn in (
    "s2a_450_delta.safetensors",
    "grpo_r1_450_delta.safetensors",
    "plato_v5_clean_delta.safetensors",
    "plato_v5_from_v4_clean_delta.safetensors",
    "plato_v5_heretic_delta.safetensors",
    "plato_v5_from_v4_heretic_delta.safetensors",
    "heretic_v5_report.json",
    "eval_plato_v5_clean.json",
    "eval_plato_v5_heretic.json",
):
    dst = Path("/workspace/qwen4_v5") / opt_fn
    if opt_fn in remote_files and (not dst.is_file() or dst.stat().st_size == 0):
        p = hf_hub_download(repo_id="smoothovalrock/plato-v5-staging", filename=opt_fn, repo_type="model")
        shutil.copy2(p, dst)
        print(f"Restored banked checkpoint via HF Xet CDN: {opt_fn} ({dst.stat().st_size / (1024**2):.1f} MiB)", flush=True)
PY

echo "=== [STEP 1] Building Balanced Bimodal Plato-v5 Mix (DeepSeek-V4.1-Flash-1214) ==="
python3 - <<'PY'
import json, sys, random, numpy as np
from collections import Counter
from pathlib import Path

wd = Path("/workspace/qwen4_v5")
sys.path.insert(0, str(wd))
from qwen4_plato_common import sorted_teacher_npz_keys

npz = np.load(wd / "qwen4_v5_ds41_1214_3depth_anchors.npz")
tkeys = sorted_teacher_npz_keys(list(npz.files))
t_arrs = [npz[tk] for tk in tkeys]
ds_rows = [json.loads(l) for l in (wd / "qwen4_v5_ds41_1214_verified.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

cursor = 0
by_track: dict[str, list[dict]] = {}
for r in ds_rows:
    n_anc = int(r["n_anchors"])
    r["teacher_pca_targets"] = [arr[cursor:cursor + n_anc].tolist() for arr in t_arrs]
    cursor += n_anc
    by_track.setdefault(r["track"], []).append(r)

assert cursor == npz[tkeys[0]].shape[0], f"Anchor cursor mismatch: {cursor} vs {npz[tkeys[0]].shape[0]}"
print("Harvested verified DeepSeek-V4.1-Flash-1214 rows by track:", {k: len(v) for k, v in by_track.items()}, flush=True)

rng = random.Random(20261216)
caps = {
    "competitive_lcb_v6": 340,
    "software_bigcodebench_hard": 440,
    "ee_verilog": 185,
    "tool_use_bfcl": 420,
    "stem_math_reasoning": 360,
}
train_rows = []
for tr, items in sorted(by_track.items()):
    pool = list(items)
    if tr in ("tool_use_bfcl", "ee_verilog"):
        pool.sort(key=lambda x: x.get("teacher_tokens", 9999))
    else:
        rng.shuffle(pool)
    cap = caps.get(tr, 360)
    if len(pool) > cap:
        pool = pool[:cap]
    elif 0 < len(pool) < cap:
        mult = max(1, min(3, cap // len(pool)))
        pool = (pool * mult)[:cap]
    train_rows.extend(pool)

rng.shuffle(train_rows)
(wd / "v5_train_mix.jsonl").write_text("\n".join(json.dumps(x) for x in train_rows) + "\n", encoding="utf-8")
print("Built v5_train_mix.jsonl:", dict(Counter(x["track"] for x in train_rows)), "TOTAL=", len(train_rows), flush=True)
PY

bank_to_staging() {
  python3 - "$1" <<'PY'
import sys
from pathlib import Path
from huggingface_hub import HfApi
fp = Path("/workspace/qwen4_v5") / sys.argv[1]
if fp.is_file():
    HfApi().upload_file(path_or_fileobj=str(fp), path_in_repo=fp.name, repo_id="smoothovalrock/plato-v5-staging", repo_type="model")
    print(f"  [BANKED] {fp.name} -> private smoothovalrock/plato-v5-staging", flush=True)
PY
}

echo "=== [STEP 2] Phase 2A: Training 450-Matrix Plato-v5 (410 Q8_0 LoRA r=64 + 40 FP32 MoE Routers + Unbiased CKA) ==="
if [ -f /workspace/qwen4_v5/plato_v5_clean_delta.safetensors ]; then
  echo "  [RESUME] plato_v5_clean_delta.safetensors already banked; reconstructing model_plato_v5_clean directly!"
  python3 -c 'import sys; sys.path.insert(0, "/workspace/qwen4_v5"); from pathlib import Path; from qwen4_plato_v5_common import reconstruct_checkpoint_from_delta; reconstruct_checkpoint_from_delta("Qwen/Qwen4-35B-A3B", Path("/workspace/qwen4_v5/plato_v5_clean_delta.safetensors"), Path("/workspace/qwen4_v5/model_plato_v5_clean"))'
else
  if [ -f /workspace/qwen4_v5/s2a_450_delta.safetensors ]; then
    echo "  [RESUME] Reconstructing model_s2a from banked s2a_450_delta.safetensors..."
    python3 -c 'import sys; sys.path.insert(0, "/workspace/qwen4_v5"); from pathlib import Path; from qwen4_plato_v5_common import reconstruct_checkpoint_from_delta; reconstruct_checkpoint_from_delta("Qwen/Qwen4-35B-A3B", Path("/workspace/qwen4_v5/s2a_450_delta.safetensors"), Path("/workspace/qwen4_v5/model_s2a"))'
  else
    python3 -u stage3_qwen4_v5_train.py \
      --model-id Qwen/Qwen4-35B-A3B \
      --init-delta /workspace/qwen4_v5/plato_v4_clean_delta.safetensors \
      --train-jsonl /workspace/qwen4_v5/v5_train_mix.jsonl \
      --out-model /workspace/qwen4_v5/model_s2a \
      --export-stage-delta /workspace/qwen4_v5/s2a_450_delta.safetensors \
      --lam 0.30 --lora-r 64 --lora-alpha 64 \
      --lr 1.2e-5 --lr-router 2.0e-5 --epochs 2 --grad-accum 8 --max-seq-len 5120
    python3 -c 'import sys; sys.path.insert(0, "/workspace/qwen4_v5"); from train_qwen4_v4_cu import copy_processor_files; from pathlib import Path; copy_processor_files("Qwen/Qwen4-35B-A3B", Path("/workspace/qwen4_v5/model_s2a"))'
    bank_to_staging s2a_450_delta.safetensors
  fi

  echo "=== [STEP 3A] Phase 2B Round 1: Bimodal Dr. GRPO Rollout + 450-Matrix Policy Update ==="
  if [ -f /workspace/qwen4_v5/grpo_r1_450_delta.safetensors ]; then
    echo "  [RESUME] Reconstructing model_grpo_r1 from banked grpo_r1_450_delta.safetensors..."
    python3 -c 'import sys; sys.path.insert(0, "/workspace/qwen4_v5"); from pathlib import Path; from qwen4_plato_v5_common import reconstruct_checkpoint_from_delta; reconstruct_checkpoint_from_delta("Qwen/Qwen4-35B-A3B", Path("/workspace/qwen4_v5/grpo_r1_450_delta.safetensors"), Path("/workspace/qwen4_v5/model_grpo_r1"))'
  else
    python3 -u qwen4_v5_bimodal_drgrpo.py rollout \
      --model-path /workspace/qwen4_v5/model_s2a \
      --out-jsonl /workspace/qwen4_v5/grpo_r1_rollouts.jsonl \
      --round 1 --group-size 6 --temperature 0.75 --workers 16

    python3 -u qwen4_v5_bimodal_drgrpo.py update \
      --model-path /workspace/qwen4_v5/model_s2a \
      --ref-path /workspace/qwen4_v5/model_s2a \
      --rollout-jsonl /workspace/qwen4_v5/grpo_r1_rollouts.jsonl \
      --out-model /workspace/qwen4_v5/model_grpo_r1 \
      --export-stage-delta /workspace/qwen4_v5/grpo_r1_450_delta.safetensors \
      --round 1 --lora-r 64 --lora-alpha 128 --lr 1.4e-5 --lr-router 2.0e-5 --beta-kl 0.04 --max-samples 480

    python3 -c 'import sys; sys.path.insert(0, "/workspace/qwen4_v5"); from train_qwen4_v4_cu import copy_processor_files; from pathlib import Path; copy_processor_files("Qwen/Qwen4-35B-A3B", Path("/workspace/qwen4_v5/model_grpo_r1"))'
    bank_to_staging grpo_r1_450_delta.safetensors
  fi

  echo "=== [STEP 3B] Phase 2B Round 2: Bimodal Dr. GRPO Rollout + 450-Matrix Policy Update ==="
  python3 -u qwen4_v5_bimodal_drgrpo.py rollout \
    --model-path /workspace/qwen4_v5/model_grpo_r1 \
    --out-jsonl /workspace/qwen4_v5/grpo_r2_rollouts.jsonl \
    --round 2 --group-size 6 --temperature 0.75 --workers 16

  python3 -u qwen4_v5_bimodal_drgrpo.py update \
    --model-path /workspace/qwen4_v5/model_grpo_r1 \
    --ref-path /workspace/qwen4_v5/model_s2a \
    --rollout-jsonl /workspace/qwen4_v5/grpo_r2_rollouts.jsonl \
    --out-model /workspace/qwen4_v5/model_plato_v5_clean \
    --export-stage-delta /workspace/qwen4_v5/plato_v5_clean_delta.safetensors \
    --round 2 --lora-r 64 --lora-alpha 128 --lr 1.2e-5 --lr-router 1.5e-5 --beta-kl 0.04 --max-samples 480

  python3 -c 'import sys; sys.path.insert(0, "/workspace/qwen4_v5"); from train_qwen4_v4_cu import copy_processor_files; from pathlib import Path; copy_processor_files("Qwen/Qwen4-35B-A3B", Path("/workspace/qwen4_v5/model_plato_v5_clean"))'
  bank_to_staging plato_v5_clean_delta.safetensors
  rm -rf /workspace/qwen4_v5/model_grpo_r1 /workspace/qwen4_v5/model_s2a
fi

echo "=== [STEP 4] Phase 3: 450-Matrix Delta Export + 2-Pass Hydra-Killer DIY Heretic v5 ==="
if [ -f /workspace/qwen4_v5/plato_v5_heretic_delta.safetensors ] && [ -f /workspace/qwen4_v5/plato_v5_from_v4_clean_delta.safetensors ]; then
  echo "  [RESUME] Reconstructing model_plato_v5_heretic from banked plato_v5_heretic_delta.safetensors..."
  python3 -c 'import sys; sys.path.insert(0, "/workspace/qwen4_v5"); from pathlib import Path; from qwen4_plato_v5_common import reconstruct_checkpoint_from_delta; reconstruct_checkpoint_from_delta("Qwen/Qwen4-35B-A3B", Path("/workspace/qwen4_v5/plato_v5_heretic_delta.safetensors"), Path("/workspace/qwen4_v5/model_plato_v5_heretic"))'
else
  python3 -u diy_heretic_qwen4_v5.py \
    --model-path /workspace/qwen4_v5/model_plato_v5_clean \
    --base-model Qwen/Qwen4-35B-A3B \
    --prior-v4-delta /workspace/qwen4_v5/plato_v4_clean_delta.safetensors \
    --out-model /workspace/qwen4_v5/model_plato_v5_heretic \
    --out-delta-clean /workspace/qwen4_v5/plato_v5_clean_delta.safetensors \
    --out-delta-clean-from-v4 /workspace/qwen4_v5/plato_v5_from_v4_clean_delta.safetensors \
    --out-delta-heretic /workspace/qwen4_v5/plato_v5_heretic_delta.safetensors \
    --out-delta-heretic-from-v4 /workspace/qwen4_v5/plato_v5_from_v4_heretic_delta.safetensors \
    --out-report /workspace/qwen4_v5/heretic_v5_report.json \
    --max-passes 2 --trials-per-pass 32
  for fn in plato_v5_clean_delta.safetensors plato_v5_from_v4_clean_delta.safetensors plato_v5_heretic_delta.safetensors plato_v5_from_v4_heretic_delta.safetensors heretic_v5_report.json; do
    bank_to_staging "$fn"
  done
fi

echo "=== [STEP 5] Phase 4: Full 6-Track 8192-Cap Held-Out Evaluation ==="
if [ ! -f /workspace/qwen4_v5/eval_plato_v5_clean.json ]; then
  python3 -u eval_qwen4_v3_full.py --single-arm plato_v5_clean --model-path /workspace/qwen4_v5/model_plato_v5_clean --out-dir /workspace/qwen4_v5
  bank_to_staging eval_plato_v5_clean.json
fi
rm -rf /workspace/qwen4_v5/model_plato_v5_clean
if [ ! -f /workspace/qwen4_v5/eval_plato_v5_heretic.json ]; then
  python3 -u eval_qwen4_v3_full.py --single-arm plato_v5_heretic --model-path /workspace/qwen4_v5/model_plato_v5_heretic --out-dir /workspace/qwen4_v5
  bank_to_staging eval_plato_v5_heretic.json
fi
rm -rf /workspace/qwen4_v5/model_plato_v5_heretic
python3 -u eval_qwen4_v3_full.py --compare-arms base plato_v4_clean plato_v5_clean plato_v5_heretic --out-dir /workspace/qwen4_v5

mv /workspace/qwen4_v5/qwen4_v3_final_report.json /workspace/qwen4_v5/qwen4_v5_final_report.json
echo "=== [STEP 6] Pushing 450-Matrix Deltas & Reports to Private HF Xet Staging Repo ==="
python3 - <<'PY'
from pathlib import Path
from huggingface_hub import HfApi
api = HfApi()
wd = Path("/workspace/qwen4_v5")
for fn in [
    "plato_v5_clean_delta.safetensors",
    "plato_v5_from_v4_clean_delta.safetensors",
    "plato_v5_heretic_delta.safetensors",
    "plato_v5_from_v4_heretic_delta.safetensors",
    "heretic_v5_report.json",
    "eval_plato_v5_clean.json",
    "eval_plato_v5_heretic.json",
    "qwen4_v5_final_report.json",
]:
    fp = wd / fn
    if fp.is_file():
        api.upload_file(path_or_fileobj=str(fp), path_in_repo=fn, repo_id="smoothovalrock/plato-v5-staging", repo_type="model")
        print(f"  Uploaded {fn} to private smoothovalrock/plato-v5-staging", flush=True)
PY
echo "=== ALL PLATO-V5 PHASES 2-4 COMPLETE ==="
ls -lh /workspace/qwen4_v5/*.safetensors /workspace/qwen4_v5/*.json
"""

    job_p = CLOUD_DIR / "_qwen4_v5_full_job.sh"
    job_p.write_bytes(remote_script.replace("\r\n", "\n").encode("utf-8"))

    upload_files = [
        CLOUD_DIR / "qwen4_plato_common.py",
        CLOUD_DIR / "qwen4_plato_v5_common.py",
        CLOUD_DIR / "qwen4_resolution_meter.py",
        CLOUD_DIR / "eval_qwen4_cu.py",
        CLOUD_DIR / "train_qwen4_v4_cu.py",
        CLOUD_DIR / "stage2_qwen4_v5_harvest_ds41_1214.py",
        CLOUD_DIR / "stage3_qwen4_train_plato.py",
        CLOUD_DIR / "stage3_qwen4_v5_train.py",
        CLOUD_DIR / "eval_qwen4_plato.py",
        CLOUD_DIR / "qwen4_v5_bimodal_drgrpo.py",
        CLOUD_DIR / "diy_heretic_qwen4.py",
        CLOUD_DIR / "diy_heretic_qwen4_v2.py",
        CLOUD_DIR / "diy_heretic_qwen4_v5.py",
        CLOUD_DIR / "eval_qwen4_v3_full.py",
        OUT_DIR / "eval_base.json",
        OUT_DIR / "eval_plato_v4_clean.json",
        job_p,
    ]
    subprocess.run([
        "scp", "-i", str(SSH_KEY), "-P", str(port),
        "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
        *[str(x) for x in upload_files],
        f"root@{ip}:/workspace/qwen4_v5/",
    ], check=True)

    subprocess.run(
        ssh_base(ip, port) + [
            "-n",
            "rm -f /workspace/qwen4_v5/JOB_EXIT_CODE && "
            "setsid -f bash /workspace/qwen4_v5/_qwen4_v5_full_job.sh "
            "> /workspace/qwen4_v5/remote_full.log 2>&1 < /dev/null",
        ],
        check=True,
    )
    print(f"Detached nohup Phases 2-4 job started on pod {pod_id}!", flush=True)
    return pod_id, ip, port


def monitor_and_collect(pod_id: str, ip: str, port: int) -> int:
    t0 = time.time()
    log_file = OUT_DIR / "qwen4_v5_full.log"
    seen_lines = 0
    while True:
        r = subprocess.run(
            ssh_base(ip, port) + [
                "cat /workspace/qwen4_v5/JOB_EXIT_CODE 2>/dev/null || echo RUNNING; "
                "echo '---LOG---'; "
                "wc -l < /workspace/qwen4_v5/remote_full.log 2>/dev/null || echo 0; "
                "tail -n 20 /workspace/qwen4_v5/remote_full.log 2>/dev/null || true"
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
                print(f"[{time.strftime('%H:%M:%S')}] remote_full.log lines={total_ln} | status={status_s}", flush=True)
                for tl in tail_txt.splitlines()[-4:]:
                    print("  ", tl[:150], flush=True)

            if status_s != "RUNNING" and status_s.lstrip("-").isdigit():
                rc = int(status_s)
                subprocess.run([
                    "scp", "-i", str(SSH_KEY), "-P", str(port),
                    "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                    f"root@{ip}:/workspace/qwen4_v5/remote_full.log",
                    str(log_file),
                ], check=False)
                for fname in [
                    "plato_v5_clean_delta.safetensors",
                    "plato_v5_from_v4_clean_delta.safetensors",
                    "plato_v5_heretic_delta.safetensors",
                    "plato_v5_from_v4_heretic_delta.safetensors",
                    "heretic_v5_report.json",
                    "eval_base.json",
                    "eval_plato_v4_clean.json",
                    "eval_plato_v5_clean.json",
                    "eval_plato_v5_heretic.json",
                    "qwen4_v5_final_report.json",
                    "grpo_r1_rollouts.jsonl",
                    "grpo_r2_rollouts.jsonl",
                ]:
                    dst_p = OUT_DIR / fname
                    # Pull large .safetensors & uploaded reports via fast LA HF Xet CDN first!
                    pulled = False
                    if fname.endswith(".safetensors") or fname.endswith(".json"):
                        hf_pull = subprocess.run([
                            str(Path.home() / "venvs/plato-duplex/bin/python"), "-c",
                            f"import shutil; from huggingface_hub import hf_hub_download; "
                            f"p = hf_hub_download(repo_id='smoothovalrock/plato-v5-staging', filename='{fname}', repo_type='model'); "
                            f"shutil.copy2(p, '{dst_p}')"
                        ], capture_output=True, text=True)
                        if hf_pull.returncode == 0 and dst_p.exists() and dst_p.stat().st_size > 0:
                            print(f"  Pulled {fname} via HF Xet CDN ({dst_p.stat().st_size / (1024**2):.1f} MiB)", flush=True)
                            pulled = True
                    if not pulled:
                        cmd_dl = (
                            f"ssh -i '{SSH_KEY}' -p {port} -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null "
                            f"-o ServerAliveInterval=15 root@{ip} 'test -f /workspace/qwen4_v5/{fname} && gzip -1 -c /workspace/qwen4_v5/{fname}' "
                            f"| gzip -d > '{dst_p}.tmp' && mv '{dst_p}.tmp' '{dst_p}'"
                        )
                        res_dl = subprocess.run(["bash", "-c", cmd_dl], check=False)
                        if res_dl.returncode == 0 and dst_p.exists() and dst_p.stat().st_size > 0:
                            print(f"  Downloaded {fname} via SSH ({dst_p.stat().st_size / (1024**2):.1f} MiB)", flush=True)
                        else:
                            Path(f"{dst_p}.tmp").unlink(missing_ok=True)

                print(f"\nPlato-v5 Phases 2-4 finished rc={rc} in {time.time()-t0:.1f}s — terminating pod {pod_id} now!", flush=True)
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
