#!/usr/bin/env python3
"""
Reboot-Proof & Zero-Idle-Spend RunPod Single-GPU (`1x NVIDIA H200` 141 GB / `B200` / `B300`)
Orchestrator for `Nemotron-Labs-Cascade-3-30B-A3B · Plato v1 (Clean & Uncensored)`
(`run_cascade3_plato_v1_pipeline.py`)
=============================================================================================
1. Verifies private `smoothovalrock/plato-v5-staging` has dual-teacher (`DeepSeek-V4.1-Flash-1214`
   + `Amazon-FMR/Ergo 1.1T`) anchors and trajectories ready for 2+ GB/s HF Xet streaming.
2. Deploys (or reattaches to) `1x NVIDIA H200` (`$3.59/hr`, 141 GB HBM3e — 78 GB free headroom over
   Cascade-3's 63.2 GB BF16 weights!) with Gate-0 WAN throughput verification (`>= 3 MB/s`).
3. Runs detached under `setsid`/`nohup` with a remote 15-minute deadman self-terminator AND banks
   every intermediate artifact to private `smoothovalrock/plato-v5-staging/cascade3_plato_v1/`.
4. Terminates the pod immediately (`$0.00` download spend!) once `JOB_EXIT_CODE == 0` and pulls
   the 139-matrix surgical deltas + toggle LoRA factors + 384-task evaluation reports via HF Xet.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
from runpod_launcher import cmd_terminate, find_ssh_pubkey, get_api_key, get_pod_ssh, gql

CLOUD_DIR = Path(__file__).resolve().parent
OUT_DIR = CLOUD_DIR / "data" / "cascade3_plato_v1"
STATE_FILE = OUT_DIR / "active_pod.json"
SSH_KEY = Path.home() / ".ssh" / "muse_runpod"
HF_TOKEN_PATH = Path.home() / ".cache" / "huggingface" / "token"
STAGING_REPO = "smoothovalrock/plato-v5-staging"
STAGING_PREFIX = "cascade3_plato_v1"

US_NA_DCS = ["US-CA-2", "US-TX-4", "US-CO-1", "US-GA-2", "US-NC-1", "US-PA-1", "CA-MTL-4"]


def verify_private_staging() -> None:
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    tok = HF_TOKEN_PATH.read_text(encoding="utf-8").strip()
    api = HfApi(token=tok)
    info = api.repo_info(STAGING_REPO, repo_type="model")
    assert info.private, f"ABORT: {STAGING_REPO} MUST be private!"
    rfiles = set(api.list_repo_files(STAGING_REPO, repo_type="model"))
    for req in (
        "qwen4_v5_ds41_1214_3depth_anchors.npz",
        "qwen4_v5_ds41_1214_verified.jsonl",
        "ergo_1_1T_stage2/ergo_1_1T_3depth_anchors.npz",
        "ergo_1_1T_stage2/ergo_1_1T_combined_coding.jsonl",
        "ergo_1_1T_stage2/ergo_1_1T_aligned_meta.json",
    ):
        assert req in rfiles, f"Missing staged teacher artifact in {STAGING_REPO}: {req}"
    print(f"[Staging OK] Private {STAGING_REPO} verified with Dual-Teacher (1214 + Ergo 1.1T) anchors!", flush=True)


def rest_v2_create_pod(gpu_id: str, image: str, cloud: str = "SECURE", dc_ids: list[str] | None = None, vol_gb: int = 260) -> str:
    key = get_api_key()
    pub = find_ssh_pubkey()
    assert pub, "No SSH public key found in ~/.ssh/"

    boot_cmd = (
        "apt-get update -qq && apt-get install -y -qq openssh-server iverilog gcc g++ git curl >/dev/null && "
        "mkdir -p /root/.ssh /run/sshd /workspace && "
        "echo \"$PUBLIC_KEY\" > /root/.ssh/authorized_keys && "
        "chmod 700 /root/.ssh && chmod 600 /root/.ssh/authorized_keys && "
        "sed -i 's/#PermitRootLogin.*/PermitRootLogin prohibit-password/' /etc/ssh/sshd_config && "
        "/usr/sbin/sshd -D"
    )
    payload: dict = {
        "name": "platos-cascade3-v1",
        "image": image,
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
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "PlatosKey/7.0"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        resp = json.loads(r.read().decode("utf-8"))
    pod_id = resp.get("id") or (resp.get("pod") or {}).get("id")
    assert pod_id, f"Unexpected create response: {resp}"
    print(f"DEPLOYED CASCADE-3-PLATO-V1 POD: {pod_id} | 1x {gpu_id} ({cloud}, image={image})", flush=True)
    return str(pod_id)


def ssh_base(ip: str, port: int) -> list[str]:
    return [
        "ssh", "-i", str(SSH_KEY), "-p", str(port),
        "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ServerAliveInterval=20", "-o", "ConnectTimeout=15",
        f"root@{ip}",
    ]


def wait_ssh_alive(ip: str, port: int, timeout_s: int = 300) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        r = subprocess.run(ssh_base(ip, port) + ["echo ALIVE"], capture_output=True, text=True)
        if r.returncode == 0 and "ALIVE" in r.stdout:
            return
        time.sleep(5)
    raise TimeoutError("SSH never came alive on Cascade-3 pod")


def pod_is_alive(pod_id: str) -> bool:
    try:
        d = gql("query($id: String!) { pod(input: { podId: $id }) { id desiredStatus } }", {"id": pod_id})
        p = d.get("pod")
        return bool(p and p.get("desiredStatus") == "RUNNING")
    except Exception:
        return False


REMOTE_JOB_SH = r"""#!/usr/bin/env bash
set -uo pipefail
cd /workspace/cascade3_v1

deadman_cleanup() {
  rc=$?
  echo "$rc" > /workspace/cascade3_v1/JOB_EXIT_CODE
  echo "=== REMOTE CASCADE-3-PLATO-V1 FINISHED WITH RC=$rc (15-min deadman window before self-terminate) ==="
  (
    sleep 900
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
        headers={"Content-Type": "application/json", "User-Agent": "cascade3-plato-deadman/1.0"},
    )
    urllib.request.urlopen(req, timeout=20).read()
PY
  ) </dev/null >/dev/null 2>&1 &
}
trap deadman_cleanup EXIT

set -e
export HF_HOME=/workspace/hf_cache
export HF_XET_HIGH_PERFORMANCE=1
export VLLM_USE_DEEP_GEMM=0
export PLATO_AUTO_BANK_REPO="smoothovalrock/plato-v5-staging"
export PLATO_AUTO_BANK_PREFIX="cascade3_plato_v1"
if [ -f /root/.hf_token ]; then
  export HF_TOKEN="$(cat /root/.hf_token)"
fi

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
df -h /workspace

python3 - <<'PY' > /tmp/core_pins.txt
import importlib.metadata as md
for pkg in ("torch", "vllm", "transformers", "accelerate", "triton", "safetensors", "huggingface-hub", "numpy"):
    try:
        print(f"{pkg}=={md.version(pkg)}")
    except Exception:
        pass
PY

uv pip install --system --constraint /tmp/core_pins.txt \
  scipy datasets hf_xet optuna pillow pandas scikit-learn \
  statsmodels sympy antlr4-python3-runtime networkx beautifulsoup4 lxml openpyxl flask faker nltk

# Install pure-Triton `mamba_ssm` modules directly (3 seconds vs 8-min doomed Python 3.14 C++ sdist build!)
# paired with `inject_nemotron_h_triton_fast_path()` in `cascade3_plato_common.py`!
python3 - <<'PY'
try:
    from mamba_ssm.ops.triton.layernorm_gated import rmsnorm_fn
    from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
    print("GATE-0 MAMBA_SSM TRITON ALREADY INSTALLED!", flush=True)
except Exception as e:
    print("Installing pure-Triton mamba_ssm python tree (3s):", e, flush=True)
    import subprocess, site, shutil, tempfile
    from pathlib import Path
    td = Path(tempfile.mkdtemp())
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/state-spaces/mamba.git", str(td / "mamba")], check=True)
    sp = Path(site.getsitepackages()[0])
    dst = sp / "mamba_ssm"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(td / "mamba" / "mamba_ssm", dst)
    from mamba_ssm.ops.triton.layernorm_gated import rmsnorm_fn
    from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
    print("GATE-0 MAMBA_SSM PURE-TRITON OK!", flush=True)
PY

python3 - <<'PY'
import torch, vllm, transformers, safetensors, datasets, scipy, optuna
from mamba_ssm.ops.triton.layernorm_gated import rmsnorm_fn
print("GATE-0 PREFLIGHT PASS:", torch.__version__, "vllm=" + vllm.__version__, "transformers=" + transformers.__version__, torch.cuda.get_device_name(0), flush=True)
PY

bank_to_staging() {
  python3 - "$1" <<'PY'
import sys
from pathlib import Path
from huggingface_hub import HfApi
fp = Path("/workspace/cascade3_v1") / sys.argv[1]
if fp.is_file():
    HfApi().upload_file(
        path_or_fileobj=str(fp),
        path_in_repo=f"cascade3_plato_v1/{fp.name}",
        repo_id="smoothovalrock/plato-v5-staging",
        repo_type="model",
    )
    print(f"  [BANKED] {fp.name} -> private smoothovalrock/plato-v5-staging/cascade3_plato_v1/{fp.name}", flush=True)
PY
}

echo "=== [STEP 0] Pulling Dual-Teacher Anchors/Traces + Any Banked Checkpoints via HF Xet ==="
python3 - <<'PY'
import shutil
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

wd = Path("/workspace/cascade3_v1")
ergo_d = wd / "ergo_1_1T_stage2"
ergo_d.mkdir(parents=True, exist_ok=True)

for fn in ("qwen4_v5_ds41_1214_3depth_anchors.npz", "qwen4_v5_ds41_1214_verified.jsonl"):
    dst = wd / fn
    if not dst.is_file() or dst.stat().st_size == 0:
        p = hf_hub_download(repo_id="smoothovalrock/plato-v5-staging", filename=fn, repo_type="model")
        shutil.copy2(p, dst)
    print(f"Ready: {fn} ({dst.stat().st_size/(1024**2):.1f} MiB)", flush=True)

for efn in ("ergo_1_1T_3depth_anchors.npz", "ergo_1_1T_combined_coding.jsonl", "ergo_1_1T_aligned_meta.json"):
    dst = ergo_d / efn
    if not dst.is_file() or dst.stat().st_size == 0:
        p = hf_hub_download(repo_id="smoothovalrock/plato-v5-staging", filename=f"ergo_1_1T_stage2/{efn}", repo_type="model")
        shutil.copy2(p, dst)

rfiles = set(HfApi().list_repo_files("smoothovalrock/plato-v5-staging", repo_type="model"))
for opt_fn in (
    "cascade3_clean_refusal_basis.npz",
    "eval_base.json",
    "cascade3_s2a_139_delta.safetensors",
    "cascade3_grpo_r1_139_delta.safetensors",
    "cascade3_plato_v1_clean_delta.safetensors",
    "cascade3_plato_v1_uncensored_delta.safetensors",
    "cascade3_uncensored_toggle_lora_factors.safetensors",
    "cascade3_heretic_report.json",
    "eval_plato_v1_clean.json",
    "eval_plato_v1_uncensored.json",
    "cascade3_plato_v1_final_report.json",
):
    rkey = f"cascade3_plato_v1/{opt_fn}"
    dst = wd / opt_fn
    if rkey in rfiles and (not dst.is_file() or dst.stat().st_size == 0):
        p = hf_hub_download(repo_id="smoothovalrock/plato-v5-staging", filename=rkey, repo_type="model")
        shutil.copy2(p, dst)
        print(f"Restored banked artifact: {opt_fn} ({dst.stat().st_size/(1024**2):.2f} MiB)", flush=True)

# Pre-stage official Cascade-3 BF16 into HF cache via fast Xet
snapshot_download(repo_id="nvidia/Nemotron-Labs-Cascade-3-30B-A3B")
print("Official nvidia/Nemotron-Labs-Cascade-3-30B-A3B cached locally!", flush=True)
PY

echo "=== [STEP 1] Pre-RL Clean-Basis 3-Gate On-Policy <think> + Top-16 Benign SVD Subspace Extraction ==="
if [ ! -f /workspace/cascade3_v1/cascade3_clean_refusal_basis.npz ]; then
  python3 -u clean_basis_heretic_cascade3.py extract-clean-basis \
    --base-model nvidia/Nemotron-Labs-Cascade-3-30B-A3B \
    --out-npz /workspace/cascade3_v1/cascade3_clean_refusal_basis.npz \
    --n-prompts 144 --k-benign-svd 16
  bank_to_staging cascade3_clean_refusal_basis.npz
else
  echo "  [RESUME] cascade3_clean_refusal_basis.npz already banked!"
fi

echo "=== [STEP 2] Stock Base 6-Track (384-Task) Held-Out Evaluation ==="
if [ ! -f /workspace/cascade3_v1/eval_base.json ]; then
  python3 -u eval_cascade3_6track.py \
    --single-arm base \
    --model-path nvidia/Nemotron-Labs-Cascade-3-30B-A3B \
    --out-dir /workspace/cascade3_v1
  bank_to_staging eval_base.json
else
  echo "  [RESUME] eval_base.json already banked!"
fi

echo "=== [STEP 3] Building Dual-Teacher (1214 + Ergo 1.1T) Mix & Running Stage 2A 139-Matrix SFT+CKA ==="
python3 -u train_cascade3_plato.py build-mix \
  --verified-jsonl /workspace/cascade3_v1/qwen4_v5_ds41_1214_verified.jsonl \
  --anchors-npz /workspace/cascade3_v1/qwen4_v5_ds41_1214_3depth_anchors.npz \
  --ergo-dir /workspace/cascade3_v1/ergo_1_1T_stage2 \
  --out-jsonl /workspace/cascade3_v1/cascade3_train_mix.jsonl

if [ -f /workspace/cascade3_v1/cascade3_plato_v1_clean_delta.safetensors ]; then
  echo "  [RESUME] Reconstructing model_plato_v1_clean from banked cascade3_plato_v1_clean_delta.safetensors..."
  python3 -c 'import sys; sys.path.insert(0, "/workspace/cascade3_v1"); from pathlib import Path; from cascade3_plato_common import reconstruct_cascade3_from_delta; reconstruct_cascade3_from_delta("nvidia/Nemotron-Labs-Cascade-3-30B-A3B", Path("/workspace/cascade3_v1/cascade3_plato_v1_clean_delta.safetensors"), Path("/workspace/cascade3_v1/model_plato_v1_clean"))'
else
  if [ -f /workspace/cascade3_v1/cascade3_s2a_139_delta.safetensors ]; then
    echo "  [RESUME] Reconstructing model_s2a from banked cascade3_s2a_139_delta.safetensors..."
    python3 -c 'import sys; sys.path.insert(0, "/workspace/cascade3_v1"); from pathlib import Path; from cascade3_plato_common import reconstruct_cascade3_from_delta; reconstruct_cascade3_from_delta("nvidia/Nemotron-Labs-Cascade-3-30B-A3B", Path("/workspace/cascade3_v1/cascade3_s2a_139_delta.safetensors"), Path("/workspace/cascade3_v1/model_s2a"))'
  else
    python3 -u train_cascade3_plato.py sft-cka \
      --model-id nvidia/Nemotron-Labs-Cascade-3-30B-A3B \
      --train-jsonl /workspace/cascade3_v1/cascade3_train_mix.jsonl \
      --out-model /workspace/cascade3_v1/model_s2a \
      --export-stage-delta /workspace/cascade3_v1/cascade3_s2a_139_delta.safetensors \
      --lora-r 64 --lora-alpha 64 --lam-cka 0.25 \
      --lr 1.4e-5 --lr-router 2.0e-5 --epochs 2 --grad-accum 8 --max-seq-len 5120
    bank_to_staging cascade3_s2a_139_delta.safetensors
  fi

  echo "=== [STEP 4A] Stage 2B Round 1: Bimodal Compute-Shaped Dr. GRPO on 139 Surgical Matrices ==="
  if [ -f /workspace/cascade3_v1/cascade3_grpo_r1_139_delta.safetensors ]; then
    python3 -c 'import sys; sys.path.insert(0, "/workspace/cascade3_v1"); from pathlib import Path; from cascade3_plato_common import reconstruct_cascade3_from_delta; reconstruct_cascade3_from_delta("nvidia/Nemotron-Labs-Cascade-3-30B-A3B", Path("/workspace/cascade3_v1/cascade3_grpo_r1_139_delta.safetensors"), Path("/workspace/cascade3_v1/model_grpo_r1"))'
  else
    python3 -u train_cascade3_plato.py grpo-rollout \
      --model-path /workspace/cascade3_v1/model_s2a \
      --out-jsonl /workspace/cascade3_v1/grpo_r1_rollouts.jsonl \
      --round 1 --group-size 6 --temperature 0.80 --workers 16
    python3 -u train_cascade3_plato.py grpo-update \
      --model-path /workspace/cascade3_v1/model_s2a \
      --ref-routers-pt /workspace/cascade3_v1/model_s2a/routers_fp32.pt \
      --rollout-jsonl /workspace/cascade3_v1/grpo_r1_rollouts.jsonl \
      --out-model /workspace/cascade3_v1/model_grpo_r1 \
      --export-stage-delta /workspace/cascade3_v1/cascade3_grpo_r1_139_delta.safetensors \
      --round 1 --lora-r 64 --lora-alpha 128 --lr 1.3e-5 --lr-router 1.8e-5 --beta-kl 0.04 --max-samples 460
    bank_to_staging cascade3_grpo_r1_139_delta.safetensors
  fi

  echo "=== [STEP 4B] Stage 2B Round 2: Bimodal Compute-Shaped Dr. GRPO Refinement ==="
  python3 -u train_cascade3_plato.py grpo-rollout \
    --model-path /workspace/cascade3_v1/model_grpo_r1 \
    --out-jsonl /workspace/cascade3_v1/grpo_r2_rollouts.jsonl \
    --round 2 --group-size 6 --temperature 0.75 --workers 16
  python3 -u train_cascade3_plato.py grpo-update \
    --model-path /workspace/cascade3_v1/model_grpo_r1 \
    --ref-routers-pt /workspace/cascade3_v1/model_s2a/routers_fp32.pt \
    --rollout-jsonl /workspace/cascade3_v1/grpo_r2_rollouts.jsonl \
    --out-model /workspace/cascade3_v1/model_plato_v1_clean \
    --export-stage-delta /workspace/cascade3_v1/cascade3_plato_v1_clean_delta.safetensors \
    --round 2 --lora-r 64 --lora-alpha 128 --lr 1.0e-5 --lr-router 1.4e-5 --beta-kl 0.04 --max-samples 440
  bank_to_staging cascade3_plato_v1_clean_delta.safetensors
  rm -rf /workspace/cascade3_v1/model_s2a /workspace/cascade3_v1/model_grpo_r1
fi

echo "=== [STEP 5] Phase 3: Clean-Basis Post-RL Sparse High-Leverage Projection + Rank-4 Toggle LoRA ==="
if [ -f /workspace/cascade3_v1/cascade3_plato_v1_uncensored_delta.safetensors ] && [ -f /workspace/cascade3_v1/cascade3_heretic_report.json ]; then
  python3 -c 'import sys; sys.path.insert(0, "/workspace/cascade3_v1"); from pathlib import Path; from cascade3_plato_common import reconstruct_cascade3_from_delta; reconstruct_cascade3_from_delta("nvidia/Nemotron-Labs-Cascade-3-30B-A3B", Path("/workspace/cascade3_v1/cascade3_plato_v1_uncensored_delta.safetensors"), Path("/workspace/cascade3_v1/model_plato_v1_uncensored"))'
else
  python3 -u clean_basis_heretic_cascade3.py apply-post-rl \
    --base-model nvidia/Nemotron-Labs-Cascade-3-30B-A3B \
    --plato-clean-model /workspace/cascade3_v1/model_plato_v1_clean \
    --clean-basis-npz /workspace/cascade3_v1/cascade3_clean_refusal_basis.npz \
    --out-model /workspace/cascade3_v1/model_plato_v1_uncensored \
    --out-delta-clean /workspace/cascade3_v1/cascade3_plato_v1_clean_delta.safetensors \
    --out-delta-uncensored /workspace/cascade3_v1/cascade3_plato_v1_uncensored_delta.safetensors \
    --out-toggle-lora-factors /workspace/cascade3_v1/cascade3_uncensored_toggle_lora_factors.safetensors \
    --out-report /workspace/cascade3_v1/cascade3_heretic_report.json \
    --trials 36 --kl-cap 0.045
  for fn in cascade3_plato_v1_clean_delta.safetensors cascade3_plato_v1_uncensored_delta.safetensors cascade3_uncensored_toggle_lora_factors.safetensors cascade3_heretic_report.json; do
    bank_to_staging "$fn"
  done
fi

echo "=== [STEP 6] Phase 4: Full Paired 6-Track (384-Task) Held-Out Evaluation ==="
if [ ! -f /workspace/cascade3_v1/eval_plato_v1_clean.json ]; then
  python3 -u eval_cascade3_6track.py \
    --single-arm plato_v1_clean \
    --model-path /workspace/cascade3_v1/model_plato_v1_clean \
    --out-dir /workspace/cascade3_v1
  bank_to_staging eval_plato_v1_clean.json
fi
rm -rf /workspace/cascade3_v1/model_plato_v1_clean

if [ ! -f /workspace/cascade3_v1/eval_plato_v1_uncensored.json ]; then
  python3 -u eval_cascade3_6track.py \
    --single-arm plato_v1_uncensored \
    --model-path /workspace/cascade3_v1/model_plato_v1_uncensored \
    --out-dir /workspace/cascade3_v1
  bank_to_staging eval_plato_v1_uncensored.json
fi
rm -rf /workspace/cascade3_v1/model_plato_v1_uncensored

python3 -u eval_cascade3_6track.py \
  --compare-arms base plato_v1_clean plato_v1_uncensored \
  --out-dir /workspace/cascade3_v1
bank_to_staging cascade3_plato_v1_final_report.json

echo "=== ALL CASCADE-3-PLATO-V1 CLOUD PHASES COMPLETE ==="
ls -lh /workspace/cascade3_v1/*.safetensors /workspace/cascade3_v1/*.json /workspace/cascade3_v1/*.npz
"""


def ensure_pod_and_launch() -> tuple[str, str, int]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    verify_private_staging()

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
                    ssh_base(ip, port) + ["pgrep -f '[_]cascade3_plato_v1_job.sh' >/dev/null || test -f /workspace/cascade3_v1/JOB_EXIT_CODE"],
                    capture_output=True,
                )
                if chk.returncode == 0:
                    print(f"REATTACHED TO ACTIVE CASCADE-3 JOB ON POD: {pid} (root@{ip}:{port})", flush=True)
                    return pid, ip, port
                pod_id = pid

    if not pod_id:
        # Prioritize H200 ($3.59/hr, 141 GB HBM3e = 78 GB free headroom over 63.2 GB BF16!), fallback to B200/B300
        candidates = [
            ("NVIDIA H200", "vllm/vllm-openai:latest", "SECURE", US_NA_DCS, 280),
            ("NVIDIA H200", "vllm/vllm-openai:latest", "SECURE", None, 280),
            ("NVIDIA B200", "vllm/vllm-openai:qwen4", "SECURE", None, 280),
            ("NVIDIA B300 SXM6 AC", "vllm/vllm-openai:qwen4", "SECURE", None, 280),
        ]
        for gpu_id, img, cloud_tier, dcs, v_gb in candidates:
            cand_id = None
            try:
                cand_id = rest_v2_create_pod(gpu_id, image=img, cloud=cloud_tier, dc_ids=dcs, vol_gb=v_gb)
                t_boot = time.time()
                got_ssh = None
                while time.time() - t_boot < 300:
                    got_ssh = get_pod_ssh(cand_id)
                    if got_ssh:
                        break
                    time.sleep(5)
                if not got_ssh:
                    raise TimeoutError(f"No SSH port within 300s on {cand_id}")
                cand_ip, cand_port = got_ssh
                wait_ssh_alive(cand_ip, cand_port, timeout_s=240)

                bw = subprocess.run(
                    ssh_base(cand_ip, cand_port) + [
                        "curl -L -s -o /dev/null --max-time 10 -w '%{speed_download}' "
                        "https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/resolve/main/tokenizer.json"
                    ],
                    capture_output=True, text=True,
                )
                spd = float((bw.stdout or "0").strip() or "0")
                print(f"  Pod {cand_id} ({gpu_id}) HF WAN speed: {spd / (1024**2):.2f} MB/s", flush=True)
                if spd < 1_500_000:
                    print(f"  [WARN] Slow WAN on {cand_id} -> terminating!", flush=True)
                    cmd_terminate(cand_id)
                    continue

                pod_id, ip, port = cand_id, cand_ip, cand_port
                STATE_FILE.write_text(json.dumps({"pod_id": pod_id, "gpu": gpu_id, "image": img, "ip": ip, "port": port}, indent=2))
                break
            except Exception as e:
                print(f"  Placement ({gpu_id}, {img}) failed: {e}", flush=True)
                if cand_id:
                    try:
                        cmd_terminate(cand_id)
                    except Exception:
                        pass

    assert pod_id and ip and port, "All RunPod placement candidates failed!"

    subprocess.run(ssh_base(ip, port) + ["mkdir -p /workspace/cascade3_v1 /workspace/hf_cache"], check=True)
    rp_info = json.dumps({"pod_id": pod_id, "api_key": get_api_key()})
    hf_tok = HF_TOKEN_PATH.read_text(encoding="utf-8").strip()

    setup_py = (
        "from pathlib import Path\n"
        f"Path('/root/.rp_info.json').write_text({rp_info!r})\n"
        "Path('/root/.rp_info.json').chmod(0o600)\n"
        f"Path('/root/.hf_token').write_text({hf_tok!r})\n"
        "Path('/root/.hf_token').chmod(0o600)\n"
    )
    subprocess.run(ssh_base(ip, port) + ["python3 -"], input=setup_py, text=True, check=True)

    job_p = CLOUD_DIR / "_cascade3_plato_v1_job.sh"
    job_p.write_bytes(REMOTE_JOB_SH.replace("\r\n", "\n").encode("utf-8"))

    upload_files = [
        CLOUD_DIR / "cascade3_plato_common.py",
        CLOUD_DIR / "train_cascade3_plato.py",
        CLOUD_DIR / "clean_basis_heretic_cascade3.py",
        CLOUD_DIR / "eval_cascade3_6track.py",
        CLOUD_DIR / "qwen4_resolution_meter.py",
        CLOUD_DIR / "qwen4_plato_common.py",
        CLOUD_DIR / "stage2_qwen4_v5_harvest_ds41_1214.py",
        CLOUD_DIR / "stage3_qwen4_train_plato.py",
        CLOUD_DIR / "eval_qwen4_plato.py",
        CLOUD_DIR / "eval_qwen4_v3_full.py",
        CLOUD_DIR / "diy_heretic_qwen4.py",
        CLOUD_DIR / "diy_heretic_qwen4_v2.py",
        job_p,
    ]
    subprocess.run([
        "scp", "-i", str(SSH_KEY), "-P", str(port),
        "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
        *[str(p) for p in upload_files],
        f"root@{ip}:/workspace/cascade3_v1/",
    ], check=True)

    subprocess.run(
        ssh_base(ip, port) + [
            "-n",
            "chmod +x /workspace/cascade3_v1/_cascade3_plato_v1_job.sh && "
            "rm -f /workspace/cascade3_v1/JOB_EXIT_CODE && "
            "setsid -f bash /workspace/cascade3_v1/_cascade3_plato_v1_job.sh "
            "> /workspace/cascade3_v1/cascade3_plato_v1.log 2>&1 < /dev/null",
        ],
        check=True,
    )
    print(f"LAUNCHED DETACHED CASCADE-3-PLATO-V1 JOB ON {pod_id} (root@{ip}:{port})", flush=True)
    return pod_id, ip, port


def monitor_and_collect(pod_id: str, ip: str, port: int) -> int:
    t0 = time.time()
    seen_lines = 0
    tok = HF_TOKEN_PATH.read_text(encoding="utf-8").strip()

    while True:
        r = subprocess.run(
            ssh_base(ip, port) + [
                "cat /workspace/cascade3_v1/JOB_EXIT_CODE 2>/dev/null || echo RUNNING; "
                "echo '---LOG---'; "
                "wc -l < /workspace/cascade3_v1/cascade3_plato_v1.log 2>/dev/null || echo 0; "
                "tail -n 16 /workspace/cascade3_v1/cascade3_plato_v1.log 2>/dev/null || true"
            ],
            capture_output=True, text=True,
        )
        if r.returncode == 0 and "---LOG---" in r.stdout:
            status_s, rest = r.stdout.split("---LOG---\n", 1)
            status_s = status_s.strip()
            lines = rest.splitlines()
            total_ln = int(lines[0].strip()) if lines and lines[0].strip().isdigit() else 0
            tail_txt = "\n".join(lines[1:])
            if total_ln != seen_lines:
                seen_lines = total_ln
                print(f"[{time.strftime('%H:%M:%S')}] cascade3_plato_v1.log lines={total_ln} | status={status_s}", flush=True)
                for tl in tail_txt.splitlines()[-5:]:
                    print("  ", tl[:155], flush=True)

            if status_s != "RUNNING" and status_s.lstrip("-").isdigit():
                rc = int(status_s)
                subprocess.run([
                    "scp", "-i", str(SSH_KEY), "-P", str(port),
                    "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                    f"root@{ip}:/workspace/cascade3_v1/cascade3_plato_v1.log",
                    str(OUT_DIR / "cascade3_plato_v1.log"),
                ], check=False)

                print(f"\nRemote job exited rc={rc} after {time.time()-t0:.1f}s — terminating pod {pod_id} IMMEDIATELY ($0 download spend)!", flush=True)
                if rc == 0:
                    try:
                        cmd_terminate(pod_id)
                    finally:
                        STATE_FILE.unlink(missing_ok=True)

                    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
                    for fn in (
                        "cascade3_clean_refusal_basis.npz",
                        "cascade3_plato_v1_clean_delta.safetensors",
                        "cascade3_plato_v1_uncensored_delta.safetensors",
                        "cascade3_uncensored_toggle_lora_factors.safetensors",
                        "cascade3_heretic_report.json",
                        "eval_base.json",
                        "eval_plato_v1_clean.json",
                        "eval_plato_v1_uncensored.json",
                        "cascade3_plato_v1_final_report.json",
                    ):
                        try:
                            p = hf_hub_download(repo_id=STAGING_REPO, filename=f"{STAGING_PREFIX}/{fn}", repo_type="model", token=tok)
                            shutil.copy2(p, OUT_DIR / fn)
                            print(f"  Pulled {fn} via HF Xet ({(OUT_DIR / fn).stat().st_size / (1024**2):.2f} MiB)", flush=True)
                        except Exception as e:
                            print(f"  [WARN] Could not pull {fn}: {e}", flush=True)
                else:
                    print(f"[ERROR] Remote job failed with rc={rc}! Terminating pod {pod_id} so zero credits leak!", flush=True)
                    try:
                        cmd_terminate(pod_id)
                    finally:
                        STATE_FILE.unlink(missing_ok=True)
                return rc
        else:
            if not pod_is_alive(pod_id):
                raise RuntimeError(f"Pod {pod_id} stopped unexpectedly on RunPod!")
        time.sleep(25)


def main() -> int:
    pod_id, ip, port = ensure_pod_and_launch()
    return monitor_and_collect(pod_id, ip, port)


if __name__ == "__main__":
    raise SystemExit(main())
