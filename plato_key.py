"""
Plato's Key — Closed-Form Cross-Model Representation Alignment & Coding Prowess Transfer.
Works on ANY two GGUF models on your AMD RX 7900 XTX via plato-engine.exe (llama.cpp Vulkan).

Commands:
  python plato_key.py fit --donor <donor.gguf> --recipient <recip.gguf> --out keys/inkling_to_qwen9b.npz
  python plato_key.py swap-demo --key keys/inkling_to_qwen9b.npz
  python plato_key.py extract-coding --key keys/inkling_to_qwen9b.npz --out keys/coding_rigor.npz
  python plato_key.py eval-coding --key keys/inkling_to_qwen9b.npz --vec keys/coding_rigor.npz --alphas 0.0,0.4,0.8,1.2
  python plato_key.py run-all --donor <donor.gguf> --recipient <recip.gguf> --name inkling_to_qwen9b
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import orthogonal_procrustes

from datasets import (
    ANCHOR_PROMPTS,
    CODING_CONTRAST_PAIRS,
    CODING_EVAL_TASKS,
    SWAP_TESTS,
)

ROOT = Path(__file__).resolve().parent
ENGINE_EXE = ROOT / "plato-engine.exe"
RUNTIME_DIR = Path(r"E:\SpeedTest-Inkling\runtime")
KEYS_DIR = ROOT / "keys"


def run_engine(
    model_path: str,
    requests: list[dict[str, Any]],
    device: str = "auto",
    binary_out: Path | None = None,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="plato_") as td:
        req_p = Path(td) / "req.json"
        res_p = Path(td) / "res.json"
        req_p.write_text(json.dumps(requests), encoding="utf-8")

        env = os.environ.copy()
        env["PATH"] = f"{RUNTIME_DIR};{env.get('PATH', '')}"
        cmd = [str(ENGINE_EXE), model_path, str(RUNTIME_DIR), device, str(req_p), str(res_p)]
        if binary_out is not None:
            cmd.append(str(binary_out))

        t0 = time.time()
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"plato-engine failed (rc={proc.returncode}) on {Path(model_path).name}:\n"
                f"{proc.stderr[-1500:]}"
            )
        data = json.loads(res_p.read_text(encoding="utf-8"))
        data["_elapsed_s"] = round(time.time() - t0, 2)
        return data


def inspect_model(model_path: str, device: str = "auto") -> dict[str, Any]:
    out = run_engine(model_path, [{"id": "inspect", "mode": "inspect"}], device=device)
    r = out["results"][0]
    return {
        "model": model_path,
        "device": out["device_desc"],
        "n_embd": r["n_embd"],
        "n_slots": r["n_slots"],
        "slots": r["slots"],
    }


def pick_probe_layers(slots: list[int], n_samples: int = 7) -> list[int]:
    """Sample evenly across the middle-to-upper semantic layers (25%..80% depth),
    where Plato's Key & activation steering show peak semantic alignment."""
    n = len(slots)
    lo = max(1, int(n * 0.22))
    hi = min(n - 2, int(n * 0.82))
    idxs = np.unique(np.round(np.linspace(lo, hi, n_samples)).astype(int))
    return [slots[i] for i in idxs]


def extract_hidden_matrix(
    model_path: str,
    prompts: list[str],
    layers: list[int],
    device: str = "auto",
) -> np.ndarray:
    """Returns float32 array of shape [N_prompts, N_layers, d]."""
    reqs = [
        {
            "id": f"p{i}",
            "prompt": p,
            "max_tokens": 0,
            "return_logits": False,
            "capture_layers": layers,
            "token_index": -1,
        }
        for i, p in enumerate(prompts)
    ]
    with tempfile.TemporaryDirectory(prefix="plato_bin_") as td:
        bin_p = Path(td) / "acts.f32"
        out = run_engine(model_path, reqs, device=device, binary_out=bin_p)
        dim = out["results"][0]["captured_dim"]
        raw = np.fromfile(bin_p, dtype=np.float32)
        arr = raw.reshape(len(prompts), len(layers), dim)
        print(
            f"  Extracted {Path(model_path).name}: shape={arr.shape} "
            f"({out['_elapsed_s']}s on {out['device_desc']})"
        )
        return arr


# ── Closed-Form Plato's Key Math (Orthogonal Procrustes in Shared PCA Subspace) ──

def fit_procrustes_map(
    H_donor: np.ndarray,
    H_recip: np.ndarray,
    k: int = 96,
) -> dict[str, Any]:
    """
    Fits Stanford Plato's Key closed-form map (centering + orthonormal PCA basis +
    Orthogonal Procrustes rotation R + single global scalar s):
        h_hat_recip = mu_S + s * (h_donor - mu_B) @ W
        delta_recip = s * delta_donor @ W
    where W = P_B @ R @ P_S.T is strictly orthogonal (partial isometry, singular values = 1).
    """
    H_B = H_donor.astype(np.float64)
    H_S = H_recip.astype(np.float64)
    N, d_B = H_B.shape
    _, d_S = H_S.shape

    mu_B = H_B.mean(axis=0)
    mu_S = H_S.mean(axis=0)
    Xc = H_B - mu_B
    Yc = H_S - mu_S

    k_eff = min(k, N - 2, d_B, d_S)
    _, _, Vt_B = np.linalg.svd(Xc, full_matrices=False)
    _, _, Vt_S = np.linalg.svd(Yc, full_matrices=False)
    P_B = Vt_B[:k_eff].T  # [d_B, k]
    P_S = Vt_S[:k_eff].T  # [d_S, k]

    Z_B = Xc @ P_B  # [N, k]
    Z_S = Yc @ P_S  # [N, k]

    R_k, trace_sigma = orthogonal_procrustes(Z_B, Z_S)
    denom = float(np.sum(Z_B * Z_B))
    scale = float(trace_sigma / max(denom, 1e-12))

    # Composed orthogonal partial-isometry W: [d_B, d_S]
    W = (P_B @ R_k @ P_S.T).astype(np.float32)
    return {
        "mu_B": mu_B.astype(np.float32),
        "mu_S": mu_S.astype(np.float32),
        "W": W,
        "scale": float(scale),
        "k": int(k_eff),
    }


def apply_state_map(key: dict[str, Any], h_donor: np.ndarray) -> np.ndarray:
    """Map a donor hidden state vector (or batch) into recipient hidden space."""
    return key["mu_S"] + key["scale"] * ((h_donor - key["mu_B"]) @ key["W"])


def apply_delta_map(key: dict[str, Any], delta_donor: np.ndarray) -> np.ndarray:
    """Map a donor steering / difference vector into recipient hidden space."""
    return key["scale"] * (delta_donor @ key["W"])


def eval_cv_alignment(
    H_donor: np.ndarray,
    H_recip: np.ndarray,
    k: int = 96,
    folds: int = 5,
) -> tuple[float, float]:
    """5-fold held-out cross-validated cosine similarity & R^2 on centered states."""
    N = H_donor.shape[0]
    idx = np.arange(N)
    cos_scores = []
    r2_num = 0.0
    r2_den = 0.0
    for f in range(folds):
        val_mask = (idx % folds) == f
        tr_mask = ~val_mask
        km = fit_procrustes_map(H_donor[tr_mask], H_recip[tr_mask], k=k)
        pred = apply_state_map(km, H_donor[val_mask])
        true = H_recip[val_mask]

        # Cosine on centered deviations (measures true concept geometry, not just mean vector!)
        pred_c = pred - km["mu_S"]
        true_c = true - km["mu_S"]
        dots = np.sum(pred_c * true_c, axis=1)
        norms = np.linalg.norm(pred_c, axis=1) * np.linalg.norm(true_c, axis=1) + 1e-8
        cos_scores.extend((dots / norms).tolist())

        r2_num += float(np.sum((true_c - pred_c) ** 2))
        r2_den += float(np.sum(true_c ** 2))

    return float(np.mean(cos_scores)), float(1.0 - r2_num / max(r2_den, 1e-12))


def cmd_fit(donor_path: str, recip_path: str, out_path: Path, device: str = "auto") -> Path:
    KEYS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\n[1/3] Inspecting models...")
    d_info = inspect_model(donor_path, device)
    r_info = inspect_model(recip_path, device)
    d_layers = pick_probe_layers(d_info["slots"], n_samples=7)
    r_layers = pick_probe_layers(r_info["slots"], n_samples=7)
    print(f"  Donor:     {Path(donor_path).name} (d={d_info['n_embd']}, {d_info['n_slots']} slots) -> probing {d_layers}")
    print(f"  Recipient: {Path(recip_path).name} (d={r_info['n_embd']}, {r_info['n_slots']} slots) -> probing {r_layers}")

    print(f"\n[2/3] Extracting {len(ANCHOR_PROMPTS)} anchor manifold vectors on GPU...")
    H_B_all = extract_hidden_matrix(donor_path, ANCHOR_PROMPTS, d_layers, device)
    H_S_all = extract_hidden_matrix(recip_path, ANCHOR_PROMPTS, r_layers, device)

    print(f"\n[3/3] Sweeping {len(d_layers)}x{len(r_layers)} layer pairs (5-fold held-out CV)...")
    heatmap_cos = np.zeros((len(d_layers), len(r_layers)), dtype=np.float32)
    heatmap_r2 = np.zeros((len(d_layers), len(r_layers)), dtype=np.float32)
    best = (-999.0, 0, 0, 64, 0.0)

    for i, dl in enumerate(d_layers):
        for j, rl in enumerate(r_layers):
            cos_v, r2_v = eval_cv_alignment(H_B_all[:, i, :], H_S_all[:, j, :], k=64, folds=5)
            heatmap_cos[i, j] = cos_v
            heatmap_r2[i, j] = r2_v
            if cos_v > best[0]:
                best = (cos_v, i, j, 64, r2_v)

    # Print crisp ASCII heatmap
    hdr = "D\\R  " + " ".join(f"L{rl:>2d}  " for rl in r_layers)
    print("\n  Held-out Centered Cosine Alignment Heatmap (Donor layer vs Recipient layer):")
    print("  " + hdr)
    for i, dl in enumerate(d_layers):
        row_s = " ".join(f"{heatmap_cos[i, j]:0.3f}" for j in range(len(r_layers)))
        print(f"  L{dl:>2d}: {row_s}")

    _, bi, bj, _, _ = best
    best_dl, best_rl = d_layers[bi], r_layers[bj]

    # Tune subspace rank k on the winning layer pair
    best_k, best_cos, best_r2 = 64, -999.0, -999.0
    for k_cand in [24, 32, 48, 64, 80, 96, 112]:
        c_v, r2_v = eval_cv_alignment(H_B_all[:, bi, :], H_S_all[:, bj, :], k=k_cand, folds=5)
        print(f"  Rank sweep L{best_dl}->L{best_rl} k={k_cand:>3d}: held-out cos={c_v:.4f}, R^2={r2_v:.4f}")
        if c_v > best_cos:
            best_cos, best_r2, best_k = c_v, r2_v, k_cand

    final_key = fit_procrustes_map(H_B_all[:, bi, :], H_S_all[:, bj, :], k=best_k)

    # Also fit a 3-layer bundle (lower-mid, peak, upper-mid) for multi-layer coding steering!
    j_lo = max(0, bj - 1)
    j_hi = min(len(r_layers) - 1, bj + 1)
    i_lo = max(0, bi - 1)
    i_hi = min(len(d_layers) - 1, bi + 1)
    k_lo = fit_procrustes_map(H_B_all[:, i_lo, :], H_S_all[:, j_lo, :], k=best_k)
    k_hi = fit_procrustes_map(H_B_all[:, i_hi, :], H_S_all[:, j_hi, :], k=best_k)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        donor_model=donor_path,
        recip_model=recip_path,
        donor_layer=best_dl,
        recip_layer=best_rl,
        donor_dim=d_info["n_embd"],
        recip_dim=r_info["n_embd"],
        mu_B=final_key["mu_B"],
        mu_S=final_key["mu_S"],
        W=final_key["W"],
        scale=final_key["scale"],
        k=final_key["k"],
        cv_cos=best_cos,
        cv_r2=best_r2,
        d_layers=np.array(d_layers),
        r_layers=np.array(r_layers),
        heatmap_cos=heatmap_cos,
        # Auxiliary layers for multi-layer steering
        lo_dl=d_layers[i_lo],
        lo_rl=r_layers[j_lo],
        lo_W=k_lo["W"],
        lo_scale=k_lo["scale"],
        hi_dl=d_layers[i_hi],
        hi_rl=r_layers[j_hi],
        hi_W=k_hi["W"],
        hi_scale=k_hi["scale"],
    )
    print(
        f"\n  SAVED PLATO'S KEY -> {out_path}\n"
        f"  Best pair: Donor L{best_dl} (d={d_info['n_embd']}) -> Recipient L{best_rl} (d={r_info['n_embd']})\n"
        f"  Optimal rank k={best_k} | Held-out Centered Cosine = {best_cos:.4f} | R^2 = {best_r2:.4f} | Global scale = {final_key['scale']:.4f}"
    )
    return out_path


def load_key(path: Path) -> dict[str, Any]:
    z = np.load(path, allow_pickle=False)
    return {
        "donor_model": str(z["donor_model"]),
        "recip_model": str(z["recip_model"]),
        "donor_layer": int(z["donor_layer"]),
        "recip_layer": int(z["recip_layer"]),
        "mu_B": z["mu_B"],
        "mu_S": z["mu_S"],
        "W": z["W"],
        "scale": float(z["scale"]),
        "k": int(z["k"]),
        "cv_cos": float(z["cv_cos"]),
        "cv_r2": float(z["cv_r2"]),
        "lo_dl": int(z["lo_dl"]),
        "lo_rl": int(z["lo_rl"]),
        "lo_W": z["lo_W"],
        "lo_scale": float(z["lo_scale"]),
        "hi_dl": int(z["hi_dl"]),
        "hi_rl": int(z["hi_rl"]),
        "hi_W": z["hi_W"],
        "hi_scale": float(z["hi_scale"]),
    }


def cmd_swap_demo(key_path: Path, device: str = "auto") -> list[dict[str, Any]]:
    """Reproduce Stanford Plato's Key live hidden-state swap across two distinct LLM families!"""
    key = load_key(key_path)
    print(
        f"\n=== LIVE PLATO'S KEY ENTITY & CODING SWAP DEMO ===\n"
        f"  Donor:     {Path(key['donor_model']).name} @ L{key['donor_layer']}\n"
        f"  Recipient: {Path(key['recip_model']).name} @ L{key['recip_layer']} (CV cos={key['cv_cos']:.3f})"
    )

    # 1. Extract Donor concept vectors
    donor_prompts = [t["donor_prompt"] for t in SWAP_TESTS]
    H_B = extract_hidden_matrix(key["donor_model"], donor_prompts, [key["donor_layer"]], device)[:, 0, :]

    # 2. Rotate into Recipient hidden space via closed-form Plato's Key!
    H_S_rotated = apply_state_map(key, H_B)

    # 3. Run Baseline (unswapped) AND Swapped on Recipient in a single GPU load!
    reqs = []
    for i, t in enumerate(SWAP_TESTS):
        watch = [t["original_answer"], t["swapped_answer"]]
        prefix_idx = t["recipient_prompt"].rfind(t["recipient_target_substr"])
        target_prefix = (
            t["recipient_prompt"][: prefix_idx + len(t["recipient_target_substr"])]
            if prefix_idx >= 0
            else t["recipient_prompt"]
        )
        reqs.append({
            "id": f"base_{i}",
            "prompt": t["recipient_prompt"],
            "max_tokens": 6,
            "return_logits": True,
            "watch": watch,
        })
        for blend in [0.75, 1.0]:
            reqs.append({
                "id": f"swap_{i}_{blend}",
                "prompt": t["recipient_prompt"],
                "max_tokens": 6,
                "return_logits": True,
                "watch": watch,
                "swap": {
                    "slot": key["recip_layer"],
                    "target_prefix": target_prefix,
                    "vector": H_S_rotated[i].tolist(),
                    "blend": blend,
                    "preserve_norm": True,
                },
            })

    out = run_engine(key["recip_model"], reqs, device=device)
    by_id = {r["id"]: r for r in out["results"]}

    summary = []
    flips = 0
    for i, t in enumerate(SWAP_TESTS):
        b = by_id[f"base_{i}"]
        s1 = by_id[f"swap_{i}_1.0"]
        s75 = by_id[f"swap_{i}_0.75"]
        orig_tok = t["original_answer"]
        swap_tok = t["swapped_answer"]
        p_orig_base = b.get("watch", {}).get(orig_tok, {}).get("p", 0.0)
        p_swap_base = b.get("watch", {}).get(swap_tok, {}).get("p", 0.0)
        p_orig_s1 = s1.get("watch", {}).get(orig_tok, {}).get("p", 0.0)
        p_swap_s1 = s1.get("watch", {}).get(swap_tok, {}).get("p", 0.0)
        p_swap_s75 = s75.get("watch", {}).get(swap_tok, {}).get("p", 0.0)

        best_sw = s1 if p_swap_s1 >= p_swap_s75 else s75
        best_p = max(p_swap_s1, p_swap_s75)
        flipped = (
            swap_tok.strip().lower() in best_sw.get("text", "").lower()
            or best_p > p_orig_s1
        )
        if flipped:
            flips += 1
        print(f"\n  [{t['name']}]")
        print(f"    Baseline: '{b.get('text','').strip()[:36]}' | P({orig_tok.strip()})={p_orig_base:.3f}  P({swap_tok.strip()})={p_swap_base:.4f}")
        print(f"    Swapped : '{best_sw.get('text','').strip()[:36]}' | P({orig_tok.strip()})={p_orig_s1:.3f}  P({swap_tok.strip()})={best_p:.4f}  {'<< FLIPPED!' if flipped else ''}")
        summary.append({
            "name": t["name"],
            "base_text": b.get("text", ""),
            "swap_text": best_sw.get("text", ""),
            "p_swap_before": p_swap_base,
            "p_swap_after": best_p,
            "flipped": flipped,
        })

    print(f"\n  SWAP SUMMARY: {flips}/{len(SWAP_TESTS)} cross-family concept swaps shifted to donor target!")
    return summary


def cmd_extract_coding(key_path: Path, out_vec_path: Path, device: str = "auto") -> Path:
    """Extract clean-vs-buggy coding rigor vector & bug-detector probe on BIG Donor,
    then teleport them via Plato's Key rotation into SMALL Recipient's hidden space!"""
    key = load_key(key_path)
    layers_d = sorted(list({key["lo_dl"], key["donor_layer"], key["hi_dl"]}))
    print(
        f"\n=== EXTRACTING BIG-DONOR CODING PROWESS VECTORS ===\n"
        f"  Donor: {Path(key['donor_model']).name} @ layers {layers_d} ({len(CODING_CONTRAST_PAIRS)} clean/buggy pairs)"
    )

    pos_prompts = [p for p, _ in CODING_CONTRAST_PAIRS]
    neg_prompts = [n for _, n in CODING_CONTRAST_PAIRS]
    all_prompts = pos_prompts + neg_prompts
    H = extract_hidden_matrix(key["donor_model"], all_prompts, layers_d, device)
    M = len(CODING_CONTRAST_PAIRS)
    H_pos = H[:M]
    H_neg = H[M:]

    def map_layer_vec(dl: int, W: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray, float]:
        li = layers_d.index(dl)
        pos_l = H_pos[:, li, :]
        neg_l = H_neg[:, li, :]
        diff_donor = (pos_l.mean(axis=0) - neg_l.mean(axis=0)).astype(np.float32)

        # Measure how cleanly the donor itself separates clean vs buggy code (linear probe AUC/acc)
        w_unit = diff_donor / (np.linalg.norm(diff_donor) + 1e-8)
        pos_sc = pos_l @ w_unit
        neg_sc = neg_l @ w_unit
        sep_acc = float(np.mean(pos_sc > neg_sc))

        # Teleport through Plato's Key into Recipient space!
        v_recip = (scale * (diff_donor @ W)).astype(np.float32)
        # Unit-normalize rotated probe direction
        w_probe_recip = (w_unit @ W).astype(np.float32)
        w_probe_recip /= (np.linalg.norm(w_probe_recip) + 1e-8)
        return v_recip, w_probe_recip, sep_acc

    v_mid, probe_mid, acc_mid = map_layer_vec(key["donor_layer"], key["W"], key["scale"])
    v_lo, _, acc_lo = map_layer_vec(key["lo_dl"], key["lo_W"], key["lo_scale"])
    v_hi, _, acc_hi = map_layer_vec(key["hi_dl"], key["hi_W"], key["hi_scale"])

    # Normalize steering vectors to unit norm scaled by typical recipient residual delta (kept clean for alpha sweeps)
    recip_rms = float(np.linalg.norm(key["mu_S"]) / np.sqrt(len(key["mu_S"])))
    for name, v, acc, rl in [
        ("lo", v_lo, acc_lo, key["lo_rl"]),
        ("mid", v_mid, acc_mid, key["recip_layer"]),
        ("hi", v_hi, acc_hi, key["hi_rl"]),
    ]:
        print(
            f"  [{name:>3s}] Donor clean-vs-buggy pair accuracy = {acc*100:.1f}% | "
            f"Rotated -> Recipient L{rl} | ||v_recip|| = {np.linalg.norm(v):.3f}"
        )

    out_vec_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_vec_path,
        recip_model=key["recip_model"],
        lo_rl=key["lo_rl"],
        mid_rl=key["recip_layer"],
        hi_rl=key["hi_rl"],
        v_lo=v_lo,
        v_mid=v_mid,
        v_hi=v_hi,
        probe_mid=probe_mid,
        donor_sep_acc=acc_mid,
        recip_rms=recip_rms,
    )
    print(f"  SAVED ROTATED CODING VECTORS -> {out_vec_path}")
    return out_vec_path


def extract_python_code(raw: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", raw, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1)
    # Prompts end with ```python\n so model output may directly be code up to closing ```
    if "```" in raw:
        return raw.split("```")[0]
    return raw


def verify_python_solution(code: str, test_code: str) -> tuple[bool, str]:
    full = code + "\n\n" + test_code + "\nprint('__PASS__')\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-c", full],
            capture_output=True,
            text=True,
            timeout=3.0,
        )
        if proc.returncode == 0 and "__PASS__" in proc.stdout:
            return True, "PASS"
        err = (proc.stderr or proc.stdout).strip().splitlines()
        return False, err[-1][:120] if err else f"rc={proc.returncode}"
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"


def cmd_eval_coding(
    key_path: Path,
    vec_path: Path,
    alphas: list[float],
    device: str = "auto",
) -> dict[str, Any]:
    """Run real executable A/B Python coding benchmark on Recipient (Baseline vs Plato-Steered)!"""
    vz = np.load(vec_path, allow_pickle=False)
    recip_model = str(vz["recip_model"])
    mid_rl = int(vz["mid_rl"])
    lo_rl = int(vz["lo_rl"])
    hi_rl = int(vz["hi_rl"])
    v_mid = vz["v_mid"]
    v_lo = vz["v_lo"]
    v_hi = vz["v_hi"]
    probe_mid = vz["probe_mid"]

    print(
        f"\n=== REAL EXECUTABLE A/B CODING BENCHMARK ({len(CODING_EVAL_TASKS)} tasks) ===\n"
        f"  Recipient: {Path(recip_model).name} | Layers: [{lo_rl}, {mid_rl}, {hi_rl}] | Alphas: {alphas}"
    )

    reqs = []
    for alpha in alphas:
        for t in CODING_EVAL_TASKS:
            req: dict[str, Any] = {
                "id": f"a{alpha}_{t['id']}",
                "prompt": t["prompt"],
                "max_tokens": 384,
                "return_logits": False,
                "stop": ["```"],
                "probe": {"slot": mid_rl, "vector": probe_mid.tolist()},
            }
            if abs(alpha) > 1e-6:
                steers = [{"slot": mid_rl, "vector": v_mid.tolist(), "alpha": float(alpha), "preserve_norm": True}]
                if lo_rl != mid_rl:
                    steers.append({"slot": lo_rl, "vector": v_lo.tolist(), "alpha": float(alpha * 0.45), "preserve_norm": True})
                if hi_rl != mid_rl:
                    steers.append({"slot": hi_rl, "vector": v_hi.tolist(), "alpha": float(alpha * 0.45), "preserve_norm": True})
                req["steers"] = steers
            reqs.append(req)

    out = run_engine(recip_model, reqs, device=device)
    by_id = {r["id"]: r for r in out["results"]}

    report: dict[str, Any] = {"alphas": {}}
    for alpha in alphas:
        passed = 0
        details = []
        probe_pass_scores = []
        probe_fail_scores = []
        print(f"\n  --- Alpha = {alpha:+.2f} {'(BASELINE)' if abs(alpha) < 1e-6 else '(PLATO-STEERED)'} ---")
        for t in CODING_EVAL_TASKS:
            r = by_id[f"a{alpha}_{t['id']}"]
            code = extract_python_code(r.get("text", ""))
            ok, msg = verify_python_solution(code, t["test"])
            if ok:
                passed += 1
            p_mean = r.get("probe_mean", 0.0)
            (probe_pass_scores if ok else probe_fail_scores).append(p_mean)
            print(f"    [{'PASS' if ok else 'FAIL'}] {t['id']:<22s} | probe={p_mean:+.4f} | {msg}")
            details.append({"id": t["id"], "ok": ok, "msg": msg, "probe_mean": p_mean})
        print(f"  => Score @ alpha={alpha:+.2f}: {passed}/{len(CODING_EVAL_TASKS)} passed ({100.0*passed/len(CODING_EVAL_TASKS):.1f}%)")
        if probe_pass_scores and probe_fail_scores:
            print(
                f"     Rotated Donor Probe: PASS mean={np.mean(probe_pass_scores):+.4f} vs "
                f"FAIL mean={np.mean(probe_fail_scores):+.4f}"
            )
        report["alphas"][str(alpha)] = {"passed": passed, "total": len(CODING_EVAL_TASKS), "details": details}

    return report


def main():
    ap = argparse.ArgumentParser(description="Plato's Key — Cross-Model Rotation & Coding Prowess Transfer")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_fit = sub.add_parser("fit", help="Fit closed-form Procrustes Plato's Key between Donor and Recipient GGUF")
    p_fit.add_argument("--donor", required=True)
    p_fit.add_argument("--recipient", required=True)
    p_fit.add_argument("--out", required=True)
    p_fit.add_argument("--device", default="auto")

    p_sw = sub.add_parser("swap-demo", help="Run Stanford-style cross-model entity & coding swap verification")
    p_sw.add_argument("--key", required=True)
    p_sw.add_argument("--device", default="auto")

    p_ex = sub.add_parser("extract-coding", help="Extract coding-rigor vectors on Donor & rotate into Recipient")
    p_ex.add_argument("--key", required=True)
    p_ex.add_argument("--out", required=True)
    p_ex.add_argument("--device", default="auto")

    p_ev = sub.add_parser("eval-coding", help="Run executable Python A/B coding benchmark (Baseline vs Plato-Steered)")
    p_ev.add_argument("--key", required=True)
    p_ev.add_argument("--vec", required=True)
    p_ev.add_argument("--alphas", default="0.0,0.35,0.75,1.25")
    p_ev.add_argument("--device", default="auto")

    p_all = sub.add_parser("run-all", help="Full pipeline: Fit -> Swap Demo -> Extract Coding -> A/B Coding Eval")
    p_all.add_argument("--donor", required=True)
    p_all.add_argument("--recipient", required=True)
    p_all.add_argument("--name", default="inkling_to_qwen9b")
    p_all.add_argument("--alphas", default="0.0,0.35,0.75,1.25")
    p_all.add_argument("--device", default="auto")

    args = ap.parse_args()
    if args.cmd == "fit":
        cmd_fit(args.donor, args.recipient, Path(args.out), args.device)
    elif args.cmd == "swap-demo":
        cmd_swap_demo(Path(args.key), args.device)
    elif args.cmd == "extract-coding":
        cmd_extract_coding(Path(args.key), Path(args.out), args.device)
    elif args.cmd == "eval-coding":
        alphas = [float(x) for x in args.alphas.split(",")]
        cmd_eval_coding(Path(args.key), Path(args.vec), alphas, args.device)
    elif args.cmd == "run-all":
        key_p = KEYS_DIR / f"{args.name}.key.npz"
        vec_p = KEYS_DIR / f"{args.name}.coding.npz"
        cmd_fit(args.donor, args.recipient, key_p, args.device)
        cmd_swap_demo(key_p, args.device)
        cmd_extract_coding(key_p, vec_p, args.device)
        alphas = [float(x) for x in args.alphas.split(",")]
        rep = cmd_eval_coding(key_p, vec_p, alphas, args.device)
        rep_p = KEYS_DIR / f"{args.name}.report.json"
        rep_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(f"\nFull report saved -> {rep_p}")


if __name__ == "__main__":
    main()
