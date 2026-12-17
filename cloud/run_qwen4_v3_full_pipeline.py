r"""
Unified RunPod 1x NVIDIA B300 (288 GB VRAM) Launcher for Qwen4-35B-A3B Plato v3
Phases 2A -> 2B -> 3 -> 4 (single model download, OS-isolated stages):

  Phase 2A: 3-Depth Procrustes Alignment + r=64 Surgical Plato Warmstart (410 pure-Q8_0 matrices)
            trained on Phase 1 shortest-trace DeepSeek-V4.1 solves + concise stock self-replay.
  Phase 2B: 2 outer rounds of On-Policy Length-Penalized Dr. GRPO (G=6 rollouts x 260 tasks/round,
            r=64 merged each round strictly on the 410 Q8_0 matrices).
  Phase 3:  Clean Zero-Trust DIY Heretic (45 Optuna NSGA-II Pareto trials, KL <= 0.20,
            norm-preserving biprojected dense-only ablation) -> exports BOTH clean & Heretic
            410-matrix surgical `.safetensors` deltas.
  Phase 4:  Full 6-Track Paired Held-Out Evaluation at 8192 max tokens (Base vs Plato-v3 vs
            Plato-v3-Heretic across LCB v6, BigCodeBench Hard, BFCL, Verilog, IFEval, MMLU-Pro STEM).

Downloads all reports and both 410-matrix `.safetensors` deltas into `cloud/data/qwen4_v3_final/`
and ALWAYS terminates the pod in `finally:`.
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
P1_DIR = CLOUD_DIR / "data" / "qwen4_v3_stage2"
OUT_DIR = CLOUD_DIR / "data" / "qwen4_v3_final"
SSH_KEY = Path.home() / ".ssh" / "muse_runpod"


def rest_v2_create_pod(gpu_id: str, vol_gb: int = 650) -> str:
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
        "name": "platos-qwen4-v3-full",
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
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "PlatosKey/3.0"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        resp = json.loads(r.read().decode("utf-8"))
    pod_id = resp.get("id") or (resp.get("pod") or {}).get("id")
    assert pod_id, f"Unexpected create response: {resp}"
    print(f"DEPLOYED QWEN4 v3 FULL POD: {pod_id} | 1x {gpu_id} | image=vllm/vllm-openai:qwen4", flush=True)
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
    raise TimeoutError("SSH never came alive on v3 full pod")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for req_f in (
        P1_DIR / "qwen4_v3_ds41_3depth_anchors.npz",
        P1_DIR / "qwen4_v3_ds41_aligned_meta.json",
        P1_DIR / "qwen4_v3_ds41_verified.jsonl",
    ):
        assert req_f.is_file(), f"Missing Phase 1 artifact: {req_f}"

    pod_id = None
    t0 = time.time()
    try:
        for gpu_id in ("NVIDIA B300 SXM6 AC", "NVIDIA B300 SXM6 PC", "NVIDIA H200"):
            try:
                pod_id = rest_v2_create_pod(gpu_id)
                break
            except Exception as e:
                print(f"  Skip {gpu_id}: {e}", flush=True)
        if not pod_id:
            raise RuntimeError("No B300 or H200 available")

        ip, port = cmd_wait_ssh(pod_id, timeout_s=360)
        wait_ssh_alive(ip, port, timeout_s=360)
        subprocess.run(ssh_base(ip, port) + ["mkdir -p /workspace/qwen4_v3 /workspace/qwen4_v3_stage2 /workspace/hf_cache"], check=True)

        remote_script = r"""set -euo pipefail
export HF_HOME=/workspace/hf_cache
export HF_XET_HIGH_PERFORMANCE=1
cd /workspace/qwen4_v3
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

pip install -q --ignore-installed blinker peft scipy datasets hf_xet optuna \
  pandas matplotlib seaborn scikit-learn statsmodels sympy antlr4-python3-runtime networkx \
  beautifulsoup4 lxml openpyxl flask faker nltk 2>&1 | tail -n 10

# ----------------------------------------------------------------------------
# Step 0-1: Reuse verified Base 8192-cap eval & 3-Depth Procrustes keys (already computed!)
#           and build balanced concise Phase 2A mix
# ----------------------------------------------------------------------------
echo "=== [STEP 1] Building Balanced Concise Phase 2A Mix (reusing verified Base eval + 3-depth keys!) ==="
test -f /workspace/qwen4_v3/eval_base.json
test -f /workspace/qwen4_v3/qwen4_plato_3depth_keys.npz
python3 - <<'PY'
import json, sys, random, numpy as np
from collections import Counter
from pathlib import Path

wd = Path("/workspace/qwen4_v3")
sys.path.insert(0, str(wd))
from qwen4_plato_common import sorted_teacher_npz_keys

npz = np.load(wd / "qwen4_v3_ds41_3depth_anchors.npz")
tkeys = sorted_teacher_npz_keys(list(npz.files))
ds_rows = [json.loads(l) for l in (wd / "qwen4_v3_ds41_verified.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

cursor = 0
by_track: dict[str, list[dict]] = {}
for r in ds_rows:
    n_anc = int(r["n_anchors"])
    r["teacher_pca_targets"] = [npz[tk][cursor:cursor + n_anc].tolist() for tk in tkeys]
    cursor += n_anc
    by_track.setdefault(r["track"], []).append(r)

assert cursor == npz[tkeys[0]].shape[0], f"Anchor cursor mismatch: {cursor} vs {npz[tkeys[0]].shape[0]}"
print("Harvested clean shortest-trace rows by track:", {k: len(v) for k, v in by_track.items()}, flush=True)

rng = random.Random(42)
caps = {
    "competitive_lcb_v6": 260,
    "software_bigcodebench_hard": 420,
    "ee_verilog": 189,
    "tool_use_bfcl": 420,
    "stem_math_reasoning": 400,
}
train_rows = []
for tr, items in sorted(by_track.items()):
    pool = list(items)
    pool.sort(key=lambda x: x.get("teacher_tokens", len(x.get("completion_text", ""))))
    cap = caps.get(tr, 400)
    if len(pool) > cap:
        pool = pool[:cap]
    elif 0 < len(pool) < cap:
        mult = max(1, min(3, cap // len(pool)))
        pool = (pool * mult)[:cap]
    train_rows.extend(pool)

rng.shuffle(train_rows)
(wd / "v3_train_mix.jsonl").write_text("\n".join(json.dumps(x) for x in train_rows) + "\n", encoding="utf-8")
print("Built v3_train_mix.jsonl:", dict(Counter(x["track"] for x in train_rows)), "TOTAL=", len(train_rows), flush=True)
PY

# ----------------------------------------------------------------------------
# Step 2 (Phase 2A): Surgical r=64 (alpha=64, scale=1.0, lr=1.2e-5) NaN-Proof Plato Warmstart
# ----------------------------------------------------------------------------
echo "=== [STEP 2] Phase 2A: Training NaN-Proof r=64 3-Depth Plato Warmstart ==="
python3 stage3_qwen4_train_plato.py train \
  --arm plato_v3_s2a \
  --lam 0.25 \
  --lora-r 64 --lora-alpha 64 \
  --lr 1.2e-5 --epochs 2 --grad-accum 8 \
  --train-jsonl /workspace/qwen4_v3/v3_train_mix.jsonl \
  --keys-npz /workspace/qwen4_v3/qwen4_plato_3depth_keys.npz \
  --out-dir /workspace/qwen4_v3/adapters

python3 - <<'PY'
import torch
from pathlib import Path
from peft import PeftModel
import sys
sys.path.insert(0, "/workspace/qwen4_v3")
from stage3_qwen4_train_plato import load_qwen4_bf16, model_input_device
tok, base = load_qwen4_bf16("Qwen/Qwen4-35B-A3B", device_map="auto")
m = PeftModel.from_pretrained(base, "/workspace/qwen4_v3/adapters/plato_v3_s2a").merge_and_unload()
# Gate B fail-fast check: verify finite weights + coherent smoke generation!
for n, p in m.named_parameters():
    if "layers." in n and not torch.isfinite(p).all():
        raise RuntimeError(f"Gate B FAIL: non-finite merged weight {n}")
in_dev = model_input_device(m)
prompt = tok.apply_chat_template([{"role": "user", "content": "Write a one-line Python function add(a, b) returning a + b."}], tokenize=False, add_generation_prompt=True)
enc = tok(prompt, return_tensors="pt").to(in_dev)
with torch.no_grad():
    out = m.generate(**enc, max_new_tokens=64, do_sample=False)
sample = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=False)
print("[Gate B PASS] Stage 2A merged smoke output:", repr(sample[:200]), flush=True)
assert len(sample.strip()) > 5 and ("def " in sample or "add" in sample or "<think>" in sample), f"Gate B FAIL: degenerate smoke output: {sample!r}"
out_dir = Path("/workspace/qwen4_v3/model_s2a")
out_dir.mkdir(parents=True, exist_ok=True)
m.save_pretrained(str(out_dir))
tok.save_pretrained(str(out_dir))
print("Merged Stage 2A -> /workspace/qwen4_v3/model_s2a", flush=True)
PY

# ----------------------------------------------------------------------------
# Step 3 (Phase 2B): 2 Outer Rounds of On-Policy Length-Penalized Dr. GRPO
# ----------------------------------------------------------------------------
echo "=== [STEP 3A] Phase 2B Round 1: Dr. GRPO Rollout + Policy Update ==="
python3 qwen4_v3_drgrpo.py rollout \
  --model-path /workspace/qwen4_v3/model_s2a \
  --out-jsonl /workspace/qwen4_v3/grpo_r1_rollouts.jsonl \
  --round 1 --group-size 6 --temperature 0.75 --workers 16

python3 qwen4_v3_drgrpo.py update \
  --model-path /workspace/qwen4_v3/model_s2a \
  --ref-path /workspace/qwen4_v3/model_s2a \
  --rollout-jsonl /workspace/qwen4_v3/grpo_r1_rollouts.jsonl \
  --out-model /workspace/qwen4_v3/model_grpo_r1 \
  --round 1 --lora-r 64 --lora-alpha 128 --lr 1.5e-5 --beta-kl 0.04 --max-samples 480

echo "=== [STEP 3B] Phase 2B Round 2: Dr. GRPO Rollout + Policy Update ==="
python3 qwen4_v3_drgrpo.py rollout \
  --model-path /workspace/qwen4_v3/model_grpo_r1 \
  --out-jsonl /workspace/qwen4_v3/grpo_r2_rollouts.jsonl \
  --round 2 --group-size 6 --temperature 0.75 --workers 16

python3 qwen4_v3_drgrpo.py update \
  --model-path /workspace/qwen4_v3/model_grpo_r1 \
  --ref-path /workspace/qwen4_v3/model_s2a \
  --rollout-jsonl /workspace/qwen4_v3/grpo_r2_rollouts.jsonl \
  --out-model /workspace/qwen4_v3/model_plato_v3 \
  --round 2 --lora-r 64 --lora-alpha 128 --lr 1.2e-5 --beta-kl 0.04 --max-samples 480

# Free intermediate round 1 model to keep disk spacious
rm -rf /workspace/qwen4_v3/model_grpo_r1 /workspace/qwen4_v3/model_s2a

# ----------------------------------------------------------------------------
# Step 4 (Phase 3): Clean Zero-Trust DIY Heretic + Exact 410-Matrix Delta Export
# ----------------------------------------------------------------------------
echo "=== [STEP 4] Phase 3: Clean DIY Heretic Abliteration (45 Optuna Pareto Trials, KL <= 0.20) ==="
python3 diy_heretic_qwen4.py \
  --model-path /workspace/qwen4_v3/model_plato_v3 \
  --base-model Qwen/Qwen4-35B-A3B \
  --out-model /workspace/qwen4_v3/model_plato_v3_heretic \
  --out-delta-clean /workspace/qwen4_v3/plato_v3_clean_delta.safetensors \
  --out-delta-heretic /workspace/qwen4_v3/plato_v3_heretic_delta.safetensors \
  --out-report /workspace/qwen4_v3/heretic_report.json \
  --trials 45 --max-kl 0.20

# ----------------------------------------------------------------------------
# Step 5 (Phase 4): Full 6-Track 8192-Cap Held-Out Eval (Plato-v3 + Heretic)
# ----------------------------------------------------------------------------
echo "=== [STEP 5] Phase 4: Full 6-Track 8192-Cap Held-Out Eval ==="
python3 eval_qwen4_v3_full.py --single-arm plato_v3 --model-path /workspace/qwen4_v3/model_plato_v3 --out-dir /workspace/qwen4_v3
python3 eval_qwen4_v3_full.py --single-arm plato_v3_heretic --model-path /workspace/qwen4_v3/model_plato_v3_heretic --out-dir /workspace/qwen4_v3
python3 eval_qwen4_v3_full.py --compare-arms base plato_v3 plato_v3_heretic --out-dir /workspace/qwen4_v3

echo "=== ALL PHASES 2-4 COMPLETE ==="
ls -lh /workspace/qwen4_v3/*.safetensors /workspace/qwen4_v3/*.json
"""

        job_p = CLOUD_DIR / "_qwen4_v3_full_job.sh"
        job_p.write_bytes(remote_script.replace("\r\n", "\n").encode("utf-8"))

        # Upload scripts + Phase 1 artifacts + already-verified Base eval & 3-depth keys!
        subprocess.run([
            "scp", "-i", str(SSH_KEY), "-P", str(port),
            "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            str(CLOUD_DIR / "qwen4_plato_common.py"),
            str(CLOUD_DIR / "qwen4_resolution_meter.py"),
            str(CLOUD_DIR / "stage2_qwen4_v3_harvest_ds41.py"),
            str(CLOUD_DIR / "stage3_qwen4_train_plato.py"),
            str(CLOUD_DIR / "eval_qwen4_plato.py"),
            str(CLOUD_DIR / "qwen4_v3_drgrpo.py"),
            str(CLOUD_DIR / "diy_heretic_qwen4.py"),
            str(CLOUD_DIR / "eval_qwen4_v3_full.py"),
            str(P1_DIR / "qwen4_v3_ds41_3depth_anchors.npz"),
            str(P1_DIR / "qwen4_v3_ds41_aligned_meta.json"),
            str(P1_DIR / "qwen4_v3_ds41_verified.jsonl"),
            str(OUT_DIR / "eval_base.json"),
            str(OUT_DIR / "qwen4_plato_3depth_keys.npz"),
            str(job_p),
            f"root@{ip}:/workspace/qwen4_v3/",
        ], check=True)

        proc = subprocess.Popen(
            ssh_base(ip, port) + ["bash /workspace/qwen4_v3/_qwen4_v3_full_job.sh"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        assert proc.stdout is not None
        with (OUT_DIR / "qwen4_v3_full.log").open("w", encoding="utf-8") as lf:
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                lf.write(line)
                lf.flush()
        rc = proc.wait()
        print(f"\nPhases 2-4 finished rc={rc} in {time.time()-t0:.1f}s", flush=True)

        for fname in [
            "plato_v3_clean_delta.safetensors",
            "plato_v3_heretic_delta.safetensors",
            "qwen4_plato_3depth_keys.npz",
            "qwen4_alignment_report.json",
            "heretic_report.json",
            "eval_base.json",
            "eval_plato_v3.json",
            "eval_plato_v3_heretic.json",
            "qwen4_v3_final_report.json",
        ]:
            subprocess.run([
                "scp", "-i", str(SSH_KEY), "-P", str(port),
                "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                f"root@{ip}:/workspace/qwen4_v3/{fname}",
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
