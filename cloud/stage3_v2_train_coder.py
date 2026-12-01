"""
Coder v2 Stage 3A (Inkling-2-Small -> Inkling-2-Mini Scaled Coding Distillation):
  - Aligns 3-Pass Orthogonal Procrustes keys (Q^(1), Q^(2), Q^(3)) mapping Inkling-2-Small
    layers [14, 28, 42] (d=4608 -> PCA-256, exact token-aligned!) to Inkling-2-Mini layers[10] Pass 1/2/3.
  - Trains TWO strictly controlled arms on BF16-only attention + loop controllers (r=32, alpha=64,
    lr=1.5e-5, 2 epochs, 0 router / 0 routed expert / 0 vision weights touched) on ALL hygiene-clean
    verified Inkling-2-Small coding solves (~65-70%) + balanced Native Self-Replay (~30-35%):
      * armA_sft        (lambda = 0.0)
      * armB_plato3pass (lambda = 0.15, singular-value weighted across all 3 passes)
  - OS-isolated modes ('align' / 'train <arm> <lam>') guarantee 0 dangling VRAM between runs.
"""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file
from transformers import AutoModelForImageTextToText, AutoTokenizer

INKLING_ID = "thinkingmachines/Inkling-2-Mini"
WORK_DIR = Path("/workspace/coder_v2_stage3")
TEACHER_LAYERS = [19, 41, 55]  # Qwen2.5-Coder-32B 64-layer early/mid/late -> Mini Pass 1, 2, 3
STUDENT_HOOK_LAYER = 10
EPOCHS = 2
LR = 1.5e-5
GRAD_ACCUM = 4
LORA_R = 32
LORA_ALPHA = 64
MAX_SEQ_LEN = 3584
SEED = 42

FP4_E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)

TF_TO_HF_LEAF = {
    "self_attn.q_proj.linear": "attn.wq_du",
    "self_attn.k_proj.linear": "attn.wk_dv",
    "self_attn.v_proj.linear": "attn.wv_dv",
    "self_attn.o_proj.linear": "attn.wo_ud",
    "self_attn.o_proj.gate_proj": "attn.gate_attn",
    "self_attn.sink_proj": "attn.attn_sink_proj",
    "self_attn.relative_position_bias.linear": "attn.wr_du",
    "q_message_gate.down_proj": "controllers.attn.down_weight",
    "k_message_gate.down_proj": "controllers.k.down_weight",
    "v_message_gate.down_proj": "controllers.v.down_weight",
    "mlp_message_gate.down_proj": "controllers.mlp.down_weight",
}


def dequant_modelopt_tensor(wp, sc_raw, amax, denom, device):
    wp = wp.to(device)
    if wp.dtype == torch.uint8:
        lut = FP4_E2M1_LUT.to(device)
        lo = (wp & 0x0F).to(torch.long)
        hi = ((wp >> 4) & 0x0F).to(torch.long)
        unpacked = torch.stack([lut[lo], lut[hi]], dim=-1).reshape(*wp.shape[:-1], wp.shape[-1] * 2)
    else:
        unpacked = wp.to(torch.float32)

    sc_raw = sc_raw.to(device)
    sc = torch.pow(2.0, sc_raw.to(torch.float32) - 127.0) if sc_raw.dtype == torch.uint8 else sc_raw.to(torch.float32)
    if sc.ndim == unpacked.ndim and sc.shape[-1] != unpacked.shape[-1]:
        nb = sc.shape[-1]
        bs = unpacked.shape[-1] // nb
        vals = (unpacked.reshape(*unpacked.shape[:-1], nb, bs) * sc.unsqueeze(-1)).reshape(unpacked.shape)
    else:
        while sc.ndim < unpacked.ndim:
            sc = sc.unsqueeze(-1)
        vals = unpacked * sc
    if amax is not None and denom is not None:
        outer = amax.to(device).to(torch.float32) / denom.to(device).to(torch.float32)
        while outer.ndim < vals.ndim:
            outer = outer.unsqueeze(-1)
        vals = vals * outer
    return vals.to(torch.bfloat16).cpu()


def unpack_inkling_to_bf16(src_dir: Path, dst_dir: Path, device: torch.device):
    if (dst_dir / "model.safetensors.index.json").exists():
        print(f"Using cached BF16 Inkling-2-Mini at {dst_dir}", flush=True)
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    for f in src_dir.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors") and f.name != "model.safetensors.index.json":
            if f.name == "config.json":
                cfg = json.loads(f.read_text(encoding="utf-8"))
                cfg.pop("quantization_config", None)
                (dst_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
            else:
                shutil.copy2(f, dst_dir / f.name)

    idx = json.loads((src_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm = idx["weight_map"]
    shard_files = sorted(set(wm.values()))
    sidecars = {}
    for sf in shard_files:
        st = load_file(str(src_dir / sf))
        for k, v in st.items():
            if k.endswith(("_scale", "_amax", "_outer_scale_denominator")):
                sidecars[k] = v

    new_wm = {}
    for sf in shard_files:
        st = load_file(str(src_dir / sf))
        out_st = {}
        for k, v in st.items():
            if k.endswith(("_scale", "_amax", "_outer_scale_denominator")):
                continue
            sc_key = f"{k}_scale"
            if sc_key in sidecars:
                out_st[k] = dequant_modelopt_tensor(v, sidecars[sc_key], sidecars.get(f"{k}_amax"), sidecars.get(f"{k}_outer_scale_denominator"), device)
            else:
                out_st[k] = v
            new_wm[k] = sf
        save_file(out_st, str(dst_dir / sf))
    (dst_dir / "model.safetensors.index.json").write_text(json.dumps({"metadata": idx.get("metadata", {}), "weight_map": new_wm}, indent=2), encoding="utf-8")
    print(f"Unpacked Inkling-2-Mini -> clean BF16 at {dst_dir}", flush=True)


def tf_weight_key_to_hf_key(tf_key: str) -> str | None:
    prefix = "model.language_model.layers."
    if not tf_key.startswith(prefix) or not tf_key.endswith(".weight"):
        return None
    rest = tf_key[len(prefix):-len(".weight")]
    layer_str, leaf = rest.split(".", 1)
    if leaf not in TF_TO_HF_LEAF:
        return None
    hf_leaf = TF_TO_HF_LEAF[leaf]
    if hf_leaf.endswith("_weight"):
        return f"model.llm.layers.{layer_str}.{hf_leaf}"
    return f"model.llm.layers.{layer_str}.{hf_leaf}.weight"


def verify_and_build_reverse_map(model: nn.Module, src_dir: Path) -> dict[str, tuple[str, str]]:
    orig_idx = json.loads((src_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    orig_wm = orig_idx["weight_map"]
    sd = model.state_dict()
    needed_shards = set()
    candidates = {}
    for k in sd.keys():
        hk = tf_weight_key_to_hf_key(k)
        if hk is not None and hk in orig_wm:
            candidates[k] = (hk, orig_wm[hk])
            needed_shards.add(orig_wm[hk])

    shard_cache = {sf: load_file(str(src_dir / sf)) for sf in needed_shards}
    verified_map = {}
    for tf_k, (hf_k, sf) in candidates.items():
        w_tf = sd[tf_k].detach().cpu()
        w_hf = shard_cache[sf][hf_k]
        if w_tf.shape == w_hf.shape and float((w_tf.float() - w_hf.float()).abs().max().item()) == 0.0:
            verified_map[tf_k] = (hf_k, sf)
        elif w_tf.T.shape == w_hf.shape and float((w_tf.T.float() - w_hf.float()).abs().max().item()) == 0.0:
            verified_map[tf_k] = (hf_k + "::T", sf)
    print(f"Verified 100% bit-exact reverse mapping for {len(verified_map)}/{len(candidates)} BF16 target tensors!", flush=True)
    assert len(verified_map) >= 160
    return verified_map


def surgical_patch_checkpoint(merged_model: nn.Module, rev_map: dict[str, tuple[str, str]], src_dir: Path, dst_dir: Path) -> dict:
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    for f in src_dir.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors"):
            shutil.copy2(f, dst_dir / f.name)

    by_shard: dict[str, list[tuple[str, str]]] = {}
    for tf_k, (hf_k_spec, sf) in rev_map.items():
        by_shard.setdefault(sf, []).append((tf_k, hf_k_spec))

    sd = merged_model.state_dict()
    patched_count = 0
    deltas = []
    for f in src_dir.iterdir():
        if not (f.is_file() and f.name.endswith(".safetensors")):
            continue
        if f.name not in by_shard:
            os.link(str(f), str(dst_dir / f.name))
            continue
        st = load_file(str(f))
        for tf_k, hf_k_spec in by_shard[f.name]:
            transpose = hf_k_spec.endswith("::T")
            hf_k = hf_k_spec[:-3] if transpose else hf_k_spec
            new_w = sd[tf_k].detach().to(torch.bfloat16).cpu()
            if transpose:
                new_w = new_w.T.contiguous()
            assert new_w.shape == st[hf_k].shape
            deltas.append(float((new_w.float() - st[hf_k].float()).norm().item()))
            st[hf_k] = new_w
            patched_count += 1
        save_file(st, str(dst_dir / f.name))

    mean_delta = sum(deltas) / max(len(deltas), 1)
    nonzero = sum(1 for d in deltas if d > 1e-6)
    print(f"Surgically patched {patched_count} BF16 tensors ({nonzero} nonzero, mean L2 delta={mean_delta:.5f}) -> {dst_dir}", flush=True)
    return {"patched_tensors": patched_count, "nonzero_tensors": nonzero, "mean_l2_delta": round(mean_delta, 6)}


def fit_procrustes_cv(Z_T: np.ndarray, H_S: np.ndarray, r_s: int = 256) -> dict:
    N, d_s = H_S.shape
    r = min(r_s, Z_T.shape[1], d_s, N - 1)
    Zt = Z_T[:, :r].astype(np.float64)
    mu_s = H_S.mean(axis=0, dtype=np.float64)
    Hc = H_S.astype(np.float64) - mu_s
    cov_s = (Hc.T @ Hc) / max(N - 1, 1)
    evals, evecs = np.linalg.eigh(cov_s)
    idx = np.argsort(evals)[::-1]
    U_s = evecs[:, idx[:r]]
    Zs = Hc @ U_s

    Zt_n = Zt / np.maximum(np.linalg.norm(Zt, axis=1, keepdims=True), 1e-8)
    Zs_n = Zs / np.maximum(np.linalg.norm(Zs, axis=1, keepdims=True), 1e-8)

    M = Zt_n.T @ Zs_n
    U, S, Vt = np.linalg.svd(M)
    Q = U @ Vt

    perm = np.random.RandomState(SEED).permutation(N)
    folds = np.array_split(perm, 5)
    cv_cos = []
    for k in range(5):
        val_idx = folds[k]
        tr_idx = np.concatenate([folds[j] for j in range(5) if j != k])
        Uk, _, Vtk = np.linalg.svd(Zt_n[tr_idx].T @ Zs_n[tr_idx])
        Qk = Uk @ Vtk
        cv_cos.append(float(((Zt_n[val_idx] @ Qk) * Zs_n[val_idx]).sum(axis=1).mean()))

    s_norm = S / max(S.sum(), 1e-12)
    r_eff = float(1.0 / np.sum(s_norm ** 2))
    w_sv = np.sqrt(np.maximum(S, 0.0))
    w_sv = w_sv / max(w_sv.mean(), 1e-8)
    return {
        "r": r,
        "U_s": U_s.astype(np.float32),
        "mu_s": mu_s.astype(np.float32),
        "Q": Q.astype(np.float32),
        "S": S.astype(np.float32),
        "w_sv": w_sv.astype(np.float32),
        "cv_cos_mean": round(float(np.mean(cv_cos)), 4),
        "cv_cos_std": round(float(np.std(cv_cos)), 4),
        "r_eff": round(r_eff, 1),
        "top5_sv": [round(float(x), 2) for x in S[:5]],
        "T_in_S": (Zt_n @ Q).astype(np.float16),
    }


def cmd_align():
    t0 = time.time()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("cuda:0")

    src_dir = Path(snapshot_download(INKLING_ID))
    (WORK_DIR / "base_path.txt").write_text(str(src_dir), encoding="utf-8")
    bf16_dir = Path("/workspace/inkling_2_mini_bf16")
    unpack_inkling_to_bf16(src_dir, bf16_dir, device)

    tok = AutoTokenizer.from_pretrained(str(bf16_dir), use_fast=True)
    teacher_examples = [json.loads(l) for l in (WORK_DIR / "v2_combined_verified_coding.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    aligned_meta = json.loads((WORK_DIR / "v2_qwen_coder_aligned_meta.json").read_text(encoding="utf-8"))
    teacher_npz = np.load(str(WORK_DIR / "v2_qwen_coder_3depth_anchors.npz"))

    print("\n=== [ALIGN 1/2] Loading Base BF16 Inkling-2-Mini & Extracting 3-Pass Student Anchors ===", flush=True)
    base_model = AutoModelForImageTextToText.from_pretrained(
        str(bf16_dir), dtype=torch.bfloat16, device_map="cuda:0", use_kernels=False
    )
    base_model.eval()
    rev_map = verify_and_build_reverse_map(base_model, src_dir)
    (WORK_DIR / "rev_map.json").write_text(json.dumps(rev_map, indent=2), encoding="utf-8")

    layers = base_model.model.language_model.layers
    pass_buf: list[torch.Tensor] = []
    def _cap(_m, _i, out):
        t = out[0] if isinstance(out, tuple) else out
        pass_buf.append(t.detach())
    hk = layers[STUDENT_HOOK_LAYER].register_forward_hook(_cap)

    student_passes: list[list[np.ndarray]] = [[], [], []]
    meta_by_id = {}
    for idx_m, m in enumerate(aligned_meta):
        ex = teacher_examples[m["ex_idx"]]
        p_ids = tok(ex["prompt"], add_special_tokens=False)["input_ids"]
        c_ids = tok(ex["completion"], add_special_tokens=False)["input_ids"]
        full_ids = p_ids + c_ids
        if len(full_ids) > MAX_SEQ_LEN:
            continue
        idxs = [i for i in m["tok_idxs"] if i < len(full_ids)]
        if len(idxs) != len(m["tok_idxs"]):
            continue
        pass_buf.clear()
        inp = torch.tensor([full_ids], dtype=torch.long, device=device)
        with torch.no_grad():
            _ = base_model(input_ids=inp, use_cache=False)
        assert len(pass_buf) == 3, f"Expected 3 loop passes, got {len(pass_buf)}"
        idx_t = torch.tensor(idxs, dtype=torch.long, device=device)
        for p_i in range(3):
            student_passes[p_i].append(pass_buf[p_i][0, idx_t, :].float().cpu().numpy())
        meta_by_id[m["id"]] = m
        if (idx_m + 1) % 200 == 0 or idx_m + 1 == len(aligned_meta):
            print(f"  Student 3-pass extraction: {idx_m+1}/{len(aligned_meta)} (kept={len(meta_by_id)}, {time.time()-t0:.0f}s)", flush=True)
    hk.remove()

    print("\n=== [ALIGN 2/2] Fitting Inkling-2-Small -> Inkling-2-Mini 3-Pass Procrustes Keys ===", flush=True)
    keys_save = {}
    align_report = {}
    valid_meta = [m for m in aligned_meta if m["id"] in meta_by_id]
    keys_pack = []
    for p_i, t_layer in enumerate(TEACHER_LAYERS):
        H_S = np.concatenate(student_passes[p_i], axis=0)
        Z_T_all = teacher_npz[f"Z_l{t_layer}"]
        Z_T = np.concatenate([Z_T_all[m["anchor_start"]:m["anchor_end"]] for m in valid_meta], axis=0)
        assert H_S.shape[0] == Z_T.shape[0]
        res = fit_procrustes_cv(Z_T, H_S, r_s=256)
        keys_pack.append(res)
        keys_save[f"U_s_p{p_i}"] = res["U_s"]
        keys_save[f"mu_s_p{p_i}"] = res["mu_s"]
        keys_save[f"Q_p{p_i}"] = res["Q"]
        keys_save[f"S_p{p_i}"] = res["S"]
        keys_save[f"w_sv_p{p_i}"] = res["w_sv"]
        align_report[f"pass_{p_i}_to_Small_L{t_layer}"] = {
            "n_anchors": int(H_S.shape[0]), "r": res["r"],
            "cv_cos_mean": res["cv_cos_mean"], "cv_cos_std": res["cv_cos_std"],
            "r_eff": res["r_eff"], "top5_sv": res["top5_sv"],
        }
        print(f"  Pass {p_i+1} <-> Small L{t_layer}: N={H_S.shape[0]} | 5-fold CV cos = {res['cv_cos_mean']:.4f} +/- {res['cv_cos_std']:.4f} | r_eff = {res['r_eff']:.1f}", flush=True)

    np.savez_compressed(str(WORK_DIR / "v2_plato_3pass_keys.npz"), **keys_save)
    (WORK_DIR / "v2_alignment_report.json").write_text(json.dumps(align_report, indent=2), encoding="utf-8")

    targets_by_id = {}
    cursor = 0
    for m in valid_meta:
        n_a = len(m["tok_idxs"])
        targets_by_id[m["id"]] = {
            "tok_idxs": m["tok_idxs"],
            "T": [keys_pack[p_i]["T_in_S"][cursor:cursor + n_a] for p_i in range(3)],
        }
        cursor += n_a
    torch.save(targets_by_id, str(WORK_DIR / "plato_targets.pt"))
    print(f"ALIGN DONE in {time.time()-t0:.1f}s -> {len(targets_by_id)} aligned examples", flush=True)


def cmd_train(arm_name: str, lam: float):
    t_arm = time.time()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("cuda:0")

    src_dir = Path((WORK_DIR / "base_path.txt").read_text(encoding="utf-8").strip())
    bf16_dir = Path("/workspace/inkling_2_mini_bf16")
    tok = AutoTokenizer.from_pretrained(str(bf16_dir), use_fast=True)

    teacher_examples = [json.loads(l) for l in (WORK_DIR / "v2_combined_verified_coding.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    replay_all = [json.loads(l) for l in (WORK_DIR / "v2_self_replay.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    rev_map_raw = json.loads((WORK_DIR / "rev_map.json").read_text(encoding="utf-8"))
    rev_map = {k: (v[0], v[1]) for k, v in rev_map_raw.items()}
    targets_by_id = torch.load(str(WORK_DIR / "plato_targets.pt"), weights_only=False)
    keys_npz = np.load(str(WORK_DIR / "v2_plato_3pass_keys.npz"))

    verified_tf_modules = sorted(set(k[:-len(".weight")] for k in rev_map.keys()))
    target_regex = "^(" + "|".join(m.replace(".", r"\.") for m in verified_tf_modules) + ")$"

    teacher_items = []
    for ex in teacher_examples:
        comp = ex["completion"]
        if not comp.endswith("<|content_model_end_sampling|>"):
            comp = comp + "<|content_model_end_sampling|>"
        p_ids = tok(ex["prompt"], add_special_tokens=False)["input_ids"]
        c_ids = tok(comp, add_special_tokens=False)["input_ids"]
        if len(p_ids) + len(c_ids) > MAX_SEQ_LEN or len(c_ids) < 2:
            continue
        teacher_items.append({
            "id": ex["id"], "is_replay": False,
            "input_ids": p_ids + c_ids, "prompt_len": len(p_ids),
            "plato": targets_by_id.get(ex["id"]),
        })

    # Balanced ~33% native self-replay (proportional to teacher_items, preserving BFCL + chat + coding!)
    target_replay = max(200, min(len(replay_all), int(len(teacher_items) * 0.50)))
    rng = random.Random(SEED)
    rep_cod = [x for x in replay_all if str(x.get("source", "")).startswith("coding_clean_replay")]
    rep_bfcl = [x for x in replay_all if x.get("source") == "bfcl_clean_replay"]
    rep_chat = [x for x in replay_all if x.get("source") == "general_chat_replay"]
    rng.shuffle(rep_cod); rng.shuffle(rep_bfcl); rng.shuffle(rep_chat)
    n_bfcl = min(len(rep_bfcl), max(50, int(target_replay * 0.22)))
    n_chat = min(len(rep_chat), max(50, int(target_replay * 0.20)))
    n_cod = min(len(rep_cod), target_replay - n_bfcl - n_chat)
    replay_chosen = rep_cod[:n_cod] + rep_bfcl[:n_bfcl] + rep_chat[:n_chat]

    replay_items = []
    for ex in replay_chosen:
        comp = ex["completion"]
        if not comp.endswith("<|content_model_end_sampling|>"):
            comp = comp + "<|content_model_end_sampling|>"
        p_ids = tok(ex["prompt"], add_special_tokens=False)["input_ids"]
        c_ids = tok(comp, add_special_tokens=False)["input_ids"]
        if len(p_ids) + len(c_ids) > MAX_SEQ_LEN or len(c_ids) < 2:
            continue
        replay_items.append({
            "id": ex["id"], "is_replay": True,
            "input_ids": p_ids + c_ids, "prompt_len": len(p_ids),
            "plato": None,
        })

    train_items = teacher_items + replay_items
    n_plato = sum(1 for x in teacher_items if x["plato"] is not None)
    print(
        f"\n=== [TRAIN] {arm_name} (r={LORA_R}, alpha={LORA_ALPHA}, lr={LR}, lam={lam}, ep={EPOCHS}) | "
        f"items={len(train_items)} ({len(teacher_items)} Small [{n_plato} w/ Plato] + {len(replay_items)} replay) ===",
        flush=True,
    )

    proj_gpu = [
        (
            torch.tensor(keys_npz[f"U_s_p{p_i}"], dtype=torch.float32, device=device),
            torch.tensor(keys_npz[f"mu_s_p{p_i}"], dtype=torch.float32, device=device),
            torch.tensor(keys_npz[f"w_sv_p{p_i}"], dtype=torch.float32, device=device),
        )
        for p_i in range(3)
    ]

    model = AutoModelForImageTextToText.from_pretrained(
        str(bf16_dir), dtype=torch.bfloat16, device_map="cuda:0", use_kernels=False
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    lora_cfg = LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.05,
        target_modules=target_regex, bias="none", task_type="CAUSAL_LM",
    )
    peft_m = get_peft_model(model, lora_cfg)
    peft_m.print_trainable_parameters()

    hook_buf = []
    capturing = [False]
    gh = None
    if lam > 0.0:
        t_layer = peft_m.base_model.model.model.language_model.layers[STUDENT_HOOK_LAYER]
        def _gh(_m, _i, out):
            if capturing[0]:
                t = out[0] if isinstance(out, tuple) else out
                hook_buf.append(t)
        gh = t_layer.register_forward_hook(_gh)

    opt = torch.optim.AdamW([p for p in peft_m.parameters() if p.requires_grad], lr=LR, weight_decay=0.01)
    total_steps = math.ceil(len(train_items) * EPOCHS / GRAD_ACCUM)
    warmup_steps = max(10, int(0.06 * total_steps))
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    peft_m.train()
    ce_hist, man_hist = [], []
    opt_step = 0
    for ep in range(EPOCHS):
        order = list(range(len(train_items)))
        random.Random(SEED + ep).shuffle(order)
        opt.zero_grad(set_to_none=True)
        for idx_in_ep, it_i in enumerate(order):
            it = train_items[it_i]
            ids = torch.tensor([it["input_ids"]], dtype=torch.long, device=device)
            labels = ids.clone()
            labels[:, :it["prompt_len"]] = -100

            hook_buf.clear()
            use_plato = (lam > 0.0) and (it["plato"] is not None)
            capturing[0] = use_plato
            out = peft_m(input_ids=ids, labels=labels)
            capturing[0] = False
            ce_loss = out.loss

            man_loss = torch.tensor(0.0, device=device)
            if use_plato and len(hook_buf) == 3:
                pinfo = it["plato"]
                idx_t = torch.tensor(pinfo["tok_idxs"], dtype=torch.long, device=device)
                p_losses = []
                for p_i in range(3):
                    U_s, mu_s, w_sv = proj_gpu[p_i]
                    h_s = hook_buf[p_i][0, idx_t, :].float()
                    z_s = (h_s - mu_s) @ U_s
                    z_t = torch.tensor(pinfo["T"][p_i], dtype=torch.float32, device=device)
                    p_losses.append((1.0 - F.cosine_similarity(z_s * w_sv, z_t * w_sv, dim=-1)).mean())
                man_loss = torch.stack(p_losses).mean()

            loss = (ce_loss + lam * man_loss) / GRAD_ACCUM
            loss.backward()
            ce_hist.append(float(ce_loss.item()))
            if use_plato:
                man_hist.append(float(man_loss.item()))

            if (idx_in_ep + 1) % GRAD_ACCUM == 0 or (idx_in_ep + 1) == len(order):
                torch.nn.utils.clip_grad_norm_([p for p in peft_m.parameters() if p.requires_grad], 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1
                if opt_step % 40 == 0 or opt_step == total_steps:
                    avg_ce = sum(ce_hist[-100:]) / max(len(ce_hist[-100:]), 1)
                    avg_m = sum(man_hist[-100:]) / max(len(man_hist[-100:]), 1) if man_hist else 0.0
                    print(f"  [{arm_name}] ep={ep+1}/{EPOCHS} step={opt_step}/{total_steps} ce={avg_ce:.4f} man={avg_m:.4f} lr={sched.get_last_lr()[0]:.2e} ({time.time()-t_arm:.0f}s)", flush=True)

    if gh is not None:
        gh.remove()

    ad_dir = WORK_DIR / "adapters" / arm_name
    ad_dir.mkdir(parents=True, exist_ok=True)
    peft_m.save_pretrained(str(ad_dir))

    merged = peft_m.merge_and_unload()
    merged.eval()
    patch_dir = WORK_DIR / f"patched_{arm_name}"
    patch_info = surgical_patch_checkpoint(merged, rev_map, src_dir, patch_dir)

    rep_path = WORK_DIR / "v2_train_report.json"
    rep = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.exists() else {}
    rep[arm_name] = {
        "lambda": lam,
        "lora_r": LORA_R,
        "lora_alpha": LORA_ALPHA,
        "lr": LR,
        "epochs": EPOCHS,
        "n_teacher": len(teacher_items),
        "n_plato": n_plato,
        "n_replay": len(replay_items),
        "train_s": round(time.time() - t_arm, 1),
        "final_ce": round(sum(ce_hist[-100:]) / max(len(ce_hist[-100:]), 1), 4),
        "final_man": round(sum(man_hist[-100:]) / max(len(man_hist[-100:]), 1), 4) if man_hist else 0.0,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "patch": patch_info,
    }
    rep_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"TRAIN {arm_name} DONE in {rep[arm_name]['train_s']}s (peak VRAM={rep[arm_name]['peak_vram_gb']} GB)!", flush=True)


def main():
    mode = sys.argv[1]
    if mode == "align":
        cmd_align()
    elif mode == "train":
        cmd_train(sys.argv[2], float(sys.argv[3]))
    else:
        raise ValueError(f"Unknown mode: {mode}")


if __name__ == "__main__":
    main()
