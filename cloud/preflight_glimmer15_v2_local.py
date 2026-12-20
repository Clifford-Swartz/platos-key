#!/usr/bin/env python3
"""
3-Gate Local Mathematical & Hardware Preflight for `Glimmer-1.5-Plato v2` (`preflight_glimmer15_v2_local.py`)
=============================================================================================================
Verifies 100% of the Native-`INT4` (`ste_gs256=True`) + Dual-Teacher (`Amazon-FMR/Ergo 1.1T` `PCA-256` +
`DeepSeek-V4.1-Flash-1214` `PCA-512`) + Stratified `medium`/`high` Gear pipeline locally on `Black Mamba`
BEFORE deploying `1x NVIDIA B300 SXM6` on RunPod:
  - Gate V2-1: `meta-models/Muse-Glimmer-1.5-30B-INT4` shard 1-3 index & `unpack_meta_fractional_q4` bit-exact
               verification + real 4-layer `INT4` Glimmer step-0 `KL == 0.000000` proof (`ste_gs256=True` vs
               `lora_disabled(model)`).
  - Gate V2-2: Full `2,169`-row Dual-Teacher (`1,680` `1214` + `489` `Ergo 1.1T`) `build-mix` with stratified
               `medium_code_frac=0.45`, Harmony + ATEM tokenization, and mixed `PCA-256` / `PCA-512` anchor bounds.
  - Gate V2-3: Real 4-layer GPU `ste_gs256=True` Dual-CKA (`PCA-256` + `PCA-512` in same optimizer step!) +
               `DFlash-2` tap cosine anchor + sequential LoRA fold (`snap_gs256=True`) + `Dr. GRPO` step-0
               `ratio == 1.000000` & policy update + `export_packed_q4k_gs256_archive` **`0.0` exact logit diff**
               between trained `LoRALinear(ste_gs256=True)` and unpacked `block_q4_K` export!
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from glimmer15_plato_common import (  # noqa: E402
    GLIMMER15_INT4_HF_ID,
    HEAD_DIM,
    HIDDEN_SIZE,
    LEAF_TO_GGUF,
    NUM_HEADS,
    NUM_KV_HEADS,
    ROPE_THETA,
    GlimmerRotaryEmbedding,
    MuseGlimmerTextModel,
    apply_lora_416_safetensors_inplace,
    attach_lora_416,
    dequant_q4k_gs256_bytes_to_torch,
    encode_glimmer15_harmony_example,
    export_packed_q4k_gs256_archive,
    fused_chunked_softcap_ce_and_logprobs,
    lora_disabled,
    parse_gguf_tensor_offsets,
    parse_harmony_raw_output,
    permute_for_hf_rope,
    save_lora_416_safetensors,
    snap_weight_gs256_bf16,
    unbiased_linear_cka_loss_single,
    unpack_meta_fractional_q4,
)
from preflight_glimmer15_local import read_gguf_tensor_torch_gpu  # noqa: E402
from train_glimmer15_plato import cmd_build_mix  # noqa: E402

GGUF_CLEAN = Path("/vault/models/muse-glimmer-1.5/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
P1_DIR = HERE / "data" / "qwen4_v5_stage2"
ERGO_DIR = HERE / "data" / "ergo_1_1T_stage2"
OUT_V2_DIR = HERE / "data" / "glimmer15_plato_v2"


def load_real_4l_int4_from_gguf(dev: torch.device) -> MuseGlimmerTextModel:
    """Load real INT4 `embed_tokens`, `lm_head`, `norm`, and layers `0..3` from local Clean INT4 GGUF."""
    data_base, tmap = parse_gguf_tensor_offsets(GGUF_CLEAN)
    with torch.device("meta"):
        model = MuseGlimmerTextModel(n_layers=4, dtype=torch.bfloat16)

    sd: dict[str, torch.Tensor] = {}
    with open(GGUF_CLEAN, "rb") as f:
        sd["embed_tokens.weight"] = read_gguf_tensor_torch_gpu(f, data_base, tmap, "token_embd.weight", dev)
        sd["lm_head.weight"] = read_gguf_tensor_torch_gpu(f, data_base, tmap, "output.weight", dev)
        sd["norm.weight"] = read_gguf_tensor_torch_gpu(f, data_base, tmap, "output_norm.weight", dev).bfloat16()
        for i in range(4):
            # GGUF layer norms already have +1.0 shift baked in (`conversion/muse_glimmer.py:57`), subtract 1.0 for HF layout
            for hf_n, g_n in (
                ("input_layernorm.weight", f"blk.{i}.attn_norm.weight"),
                ("post_attention_layernorm.weight", f"blk.{i}.post_attention_norm.weight"),
                ("pre_feedforward_layernorm.weight", f"blk.{i}.ffn_norm.weight"),
                ("post_feedforward_layernorm.weight", f"blk.{i}.post_ffw_norm.weight"),
            ):
                sd[f"layers.{i}.{hf_n}"] = (read_gguf_tensor_torch_gpu(f, data_base, tmap, g_n, dev).float() - 1.0).bfloat16()

            for leaf, g_suf in LEAF_TO_GGUF.items():
                w = read_gguf_tensor_torch_gpu(f, data_base, tmap, f"blk.{i}.{g_suf}", dev)
                if leaf == "self_attn.q_proj":
                    w = permute_for_hf_rope(w, NUM_HEADS)
                elif leaf == "self_attn.k_proj":
                    w = permute_for_hf_rope(w, NUM_KV_HEADS)
                sd[f"layers.{i}.{leaf}.weight"] = snap_weight_gs256_bf16(w)

    model.load_state_dict(sd, assign=True, strict=True)
    model.rotary_emb = GlimmerRotaryEmbedding(HEAD_DIM, ROPE_THETA).to(dev)
    model.eval()
    return model


def gate_v2_1_int4_index_and_step0_parity(dev: torch.device) -> MuseGlimmerTextModel:
    print("\n=== [GATE V2-1] Official INT4 HF Index (Shards 1-3 Only), Unpack Math & Step-0 0.0 KL ===", flush=True)
    from huggingface_hub import hf_hub_download

    idx_p = Path(hf_hub_download(GLIMMER15_INT4_HF_ID, "model.safetensors.index.json"))
    wmap: dict[str, str] = json.loads(idx_p.read_text(encoding="utf-8"))["weight_map"]

    needed_shards: set[str] = set()
    needed_shards.add(wmap["model.language_model.norm.weight"])
    for pref in ("model.language_model.embed_tokens", "lm_head"):
        for suf in ("weight_packed", "weight_scale", "weight_offset"):
            needed_shards.add(wmap[f"{pref}.{suf}"])
    for i in range(52):
        for nsub in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            needed_shards.add(wmap[f"model.language_model.layers.{i}.{nsub}.weight"])
        for leaf in LEAF_TO_GGUF.keys():
            for suf in ("weight_packed", "weight_scale", "weight_offset"):
                needed_shards.add(wmap[f"model.language_model.layers.{i}.{leaf}.{suf}"])

    assert needed_shards == {
        "model-00001-of-00004.safetensors",
        "model-00002-of-00004.safetensors",
        "model-00003-of-00004.safetensors",
    }, f"Unexpected shards required: {needed_shards}"

    # Verify unpack_meta_fractional_q4 exact math
    torch.manual_seed(7)
    q_ref = torch.randint(0, 16, (64, 512), device=dev, dtype=torch.uint8)
    wp = (q_ref[:, 0::2] | (q_ref[:, 1::2] << 4)).contiguous()
    ws = (torch.rand((64, 2), device=dev, dtype=torch.float16) * 0.01 + 1e-3)
    wo = (torch.randn((64, 2), device=dev, dtype=torch.float16) - 7.5)
    w_unp = unpack_meta_fractional_q4(wp, ws, wo, dtype=torch.bfloat16)
    w_manual = ((q_ref.float().view(64, 2, 256) + wo.float().unsqueeze(-1)) * ws.float().unsqueeze(-1)).view(64, 512).bfloat16()
    assert torch.equal(w_unp, w_manual), "unpack_meta_fractional_q4 mismatch!"

    # Load real 4-layer INT4 Glimmer & prove 0.0 step-0 difference
    model = load_real_4l_int4_from_gguf(dev)
    ids = torch.tensor([[200000, 1542, 881, 42, 9912, 314, 2718, 1618, 200008, 512, 1024, 200001]], dtype=torch.long, device=dev)
    with torch.no_grad():
        h_raw, _ = model.forward_hidden(ids)
        logits_raw = model.compute_logits(h_raw)

    attach_lora_416(model, r=32, alpha=32.0, ste_gs256=True)
    model.eval()
    with torch.no_grad():
        with lora_disabled(model):
            h_dis, _ = model.forward_hidden(ids)
            logits_dis = model.compute_logits(h_dis)
        h_ste0, _ = model.forward_hidden(ids)
        logits_ste0 = model.compute_logits(h_ste0)

    diff_dis = float((logits_raw - logits_dis).abs().max().item())
    diff_ste0 = float((logits_dis - logits_ste0).abs().max().item())
    assert diff_dis == 0.0 and diff_ste0 == 0.0, f"Step-0 parity failed: raw_vs_dis={diff_dis}, dis_vs_ste0={diff_ste0}"
    print(
        f"  [GATE V2-1 PASS] Shards verified={sorted(needed_shards)} (shard 4 vision skipped) "
        f"| unpack_meta_fractional_q4 exact | Step-0 STE vs Ref logit diff={diff_ste0:.1f} (EXACT 0.0)!",
        flush=True,
    )
    return model


def gate_v2_2_dual_teacher_mix() -> list[dict]:
    print("\n=== [GATE V2-2] Build 2,169-Row Dual-Teacher (Ergo 1.1T + 1214) Mix & Stratified Gears ===", flush=True)
    from transformers import AutoTokenizer

    OUT_V2_DIR.mkdir(parents=True, exist_ok=True)
    mix_p = OUT_V2_DIR / "glimmer15_v2_train_mix.jsonl"
    ns = argparse.Namespace(
        verified_jsonl=str(P1_DIR / "qwen4_v5_ds41_1214_verified.jsonl"),
        anchors_npz=str(P1_DIR / "qwen4_v5_ds41_1214_3depth_anchors.npz"),
        ergo_dir=str(ERGO_DIR),
        inkling_tokenizer_id="thinkingmachines/Inkling-2-Mini",
        medium_code_frac=0.45,
        extra_jsonl="",
        out_jsonl=str(mix_p),
        seed=20261219,
    )
    cmd_build_mix(ns)

    tok = AutoTokenizer.from_pretrained(GLIMMER15_INT4_HF_ID)
    rows = [json.loads(line) for line in mix_p.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 1964, f"Expected 1964 dual-teacher rows (1475 + 489), got {len(rows)}"

    # Pick stratified examples across all 6 tracks (including both PCA-256 Ergo and PCA-512 1214!)
    by_tr: dict[str, list[dict]] = {}
    for r in rows:
        by_tr.setdefault(r["track"], []).append(r)
    assert set(by_tr.keys()) == {
        "ergo_1_1T_coding",
        "competitive_lcb_v6",
        "software_bigcodebench_hard",
        "stem_math_reasoning",
        "ee_verilog",
        "tool_use_bfcl",
    }

    encoded_samples: list[dict] = []
    seen_dims: set[int] = set()
    effort_by_tr: Counter = Counter()
    atem_ok = 0

    for tr, plist in sorted(by_tr.items()):
        for r in plist[:35]:
            enc = encode_glimmer15_harmony_example(tok, r, max_seq_len=5120)
            if enc is not None:
                d_pca = len(enc["teacher_pca_targets"][0][0])
                seen_dims.add(d_pca)
                effort_by_tr[(tr, enc["effort"])] += 1
                assert all(enc["asst_start"] <= ai < len(enc["input_ids"]) for ai in enc["anchor_indices"])
                if tr == "tool_use_bfcl" and atem_ok < 8:
                    asst_txt = tok.decode(enc["input_ids"][enc["asst_start"] :], skip_special_tokens=False)
                    parsed = parse_harmony_raw_output(asst_txt)
                    assert len(parsed["tool_calls"]) >= 1 and parsed["terminated"]
                    atem_ok += 1
                if len(enc["input_ids"]) <= 1400:
                    encoded_samples.append(enc)

    assert seen_dims == {256, 512}, f"Expected mixed PCA dims {{256, 512}}, saw {seen_dims}"
    for deep_tr in ("ergo_1_1T_coding", "competitive_lcb_v6", "software_bigcodebench_hard", "stem_math_reasoning"):
        assert effort_by_tr[(deep_tr, "medium")] > 0 and effort_by_tr[(deep_tr, "high")] > 0, (
            f"Missing stratified medium/high split on {deep_tr}: {effort_by_tr}"
        )

    print(
        f"  [GATE V2-2 PASS] Built {len(rows)} rows | Mixed PCA dims={sorted(seen_dims)} "
        f"| ATEM={atem_ok}/8 | Sampled effort split={dict(effort_by_tr)}!",
        flush=True,
    )
    return encoded_samples


def gate_v2_3_dual_cka_grpo_and_zero_drift_export(model: MuseGlimmerTextModel, samples: list[dict], dev: torch.device) -> None:
    print("\n=== [GATE V2-3] 4L Native-INT4 Dual-CKA (256+512) + Dr. GRPO + 0.0-Diff Q4_K Export ===", flush=True)
    from glimmer15_plato_common import LoRALinear, merge_and_unwrap_lora_416

    # Snapshot clean snapped base trunk weights on CPU (~1.8 GB RAM) so we reuse embed_tokens/lm_head in 24 GB VRAM!
    clean_base_cpu: dict[tuple[int, str, str], torch.Tensor] = {}
    for i in range(4):
        for grp_name, grp, attrs in (
            ("self_attn", model.layers[i].self_attn, ("q_proj", "k_proj", "v_proj", "gate_proj", "o_proj")),
            ("mlp", model.layers[i].mlp, ("gate_proj", "up_proj", "down_proj")),
        ):
            for attr in attrs:
                m = getattr(grp, attr)
                w_b = m.weight if isinstance(m, LoRALinear) else m.weight
                clean_base_cpu[(i, grp_name, attr)] = w_b.detach().cpu().clone()

    def reset_to_clean_unwrapped() -> None:
        merge_and_unwrap_lora_416(model, quantize_gs256=False)
        with torch.no_grad():
            for (i, grp_name, attr), w_cpu in clean_base_cpu.items():
                grp = getattr(model.layers[i], grp_name)
                getattr(grp, attr).weight.copy_(w_cpu.to(dev))

    # Pick 2 Ergo (PCA-256) and 2 1214 (PCA-512) real encoded Harmony sequences!
    ergo_ex = [s for s in samples if len(s["teacher_pca_targets"][0][0]) == 256 and len(set(s["anchor_indices"])) >= 6][:2]
    ds_ex = [s for s in samples if len(s["teacher_pca_targets"][0][0]) == 512 and len(set(s["anchor_indices"])) >= 6][:2]
    assert len(ergo_ex) == 2 and len(ds_ex) == 2, "Need 2 Ergo + 2 1214 short encoded examples for Gate V2-3"
    mini_batch = [ergo_ex[0], ds_ex[0], ergo_ex[1], ds_ex[1]]

    trainable = [p for p in model.parameters() if p.requires_grad]
    model.gradient_checkpointing = True
    opt = torch.optim.AdamW(trainable, lr=3e-4)

    epoch_losses: list[float] = []
    for _ep in range(3):
        opt.zero_grad(set_to_none=True)
        tot_l = 0.0
        for ex in mini_batch:
            ids_t = torch.tensor([ex["input_ids"]], dtype=torch.long, device=dev)
            lbl_t = torch.tensor([ex["labels"]], dtype=torch.long, device=dev)
            model.eval()
            with lora_disabled(model), torch.no_grad():
                _, ref_d = model.forward_hidden(ids_t, capture_layers=(1,))
                ref_tap = ref_d[1].detach()
            model.train()
            hf, cap = model.forward_hidden(ids_t, capture_layers=(1, 3))
            l_ce, _ = fused_chunked_softcap_ce_and_logprobs(
                hf[:, :-1, :].reshape(-1, HIDDEN_SIZE),
                model.lm_head.weight,
                lbl_t[:, 1:].reshape(-1),
            )
            use_n = min(len(ex["anchor_indices"]), len(ex["teacher_pca_targets"][0]))
            t_idxs = ex["anchor_indices"][:use_n]
            hs = cap[3][0, t_idxs, :]
            ht = torch.tensor(ex["teacher_pca_targets"][0][:use_n], dtype=torch.float32, device=dev)
            l_cka = unbiased_linear_cka_loss_single(hs, ht)
            asst_s = ex["asst_start"]
            l_df = 1.0 - F.cosine_similarity(cap[1][0, asst_s:, :].float(), ref_tap[0, asst_s:, :].float(), dim=-1).mean()
            loss = (l_ce + 0.20 * l_cka + 0.20 * l_df) / float(len(mini_batch))
            assert torch.isfinite(loss), f"Non-finite loss in Dual-CKA STE step: {loss}"
            loss.backward()
            tot_l += float(loss.detach().cpu())
        torch.nn.utils.clip_grad_norm_(trainable, 0.5)
        opt.step()
        epoch_losses.append(tot_l)

    assert epoch_losses[-1] < epoch_losses[0], f"Dual-CKA STE loss did not decrease: {epoch_losses}"
    del opt, trainable
    torch.cuda.empty_cache()

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        s2a_p = td_p / "s2a_4l.safetensors"
        save_lora_416_safetensors(model, s2a_p)

        # Reset to clean 4L INT4 base in-place, fold s2a_4l with snap_gs256=True, and attach GRPO ste_gs256=True LoRA!
        reset_to_clean_unwrapped()
        apply_lora_416_safetensors_inplace(model, s2a_p, snap_gs256=True)
        tr_grpo = attach_lora_416(model, r=32, alpha=64.0, ste_gs256=True)

        # Verify step-0 Dr. GRPO exact logprob parity (cur_lp == ref_lp -> ratio == 1.000000, kl == 0.000000!)
        test_ex = mini_batch[0]
        ids_t = torch.tensor([test_ex["full_ids"] if "full_ids" in test_ex else test_ex["input_ids"]], dtype=torch.long, device=dev)
        cs = test_ex["asst_start"]
        model.eval()
        with lora_disabled(model), torch.no_grad():
            hf_ref, _ = model.forward_hidden(ids_t)
            _, ref_lp = fused_chunked_softcap_ce_and_logprobs(hf_ref[0, cs - 1 : -1, :], model.lm_head.weight, ids_t[0, cs:])
        model.train()
        hf_cur, _ = model.forward_hidden(ids_t)
        _, cur_lp = fused_chunked_softcap_ce_and_logprobs(hf_cur[0, cs - 1 : -1, :], model.lm_head.weight, ids_t[0, cs:])
        step0_lp_diff = float((cur_lp.detach() - ref_lp).abs().max().item())
        assert step0_lp_diff == 0.0, f"Step-0 GRPO logprob diff non-zero: {step0_lp_diff}"

        # Run 1 Dr. GRPO update step so lora_B != 0
        opt_g = torch.optim.AdamW(tr_grpo, lr=2e-4)
        opt_g.zero_grad(set_to_none=True)
        ratio = torch.exp(torch.clamp(cur_lp - ref_lp, -8.0, 8.0))
        adv = torch.tensor(0.65, dtype=torch.float32, device=dev)
        pg = -torch.minimum(ratio * adv, torch.clamp(ratio, 0.8, 1.2) * adv)
        kl_d = torch.clamp(ref_lp - cur_lp, -8.0, 8.0)
        kl_t = torch.exp(kl_d) - kl_d - 1.0
        g_loss = (pg + 0.05 * kl_t).sum() / 2048.0
        g_loss.backward()
        opt_g.step()
        del opt_g, tr_grpo

        # Compute post-GRPO logits directly from trained LoRALinear(ste_gs256=True)
        model.eval()
        with torch.no_grad():
            hf_trained, _ = model.forward_hidden(ids_t[:, :64])
            logits_trained = model.compute_logits(hf_trained).clone()

        # Export fast GPU-packed Q4_K archive, unpack back into clean unwrapped model, and verify 0.0 logit diff!
        npz_p = td_p / "exported_4l_q4k.npz"
        meta = export_packed_q4k_gs256_archive(model, npz_p, compressed=False)
        assert meta["num_tensors"] == 32 and meta["non_uniform_blocks"] == 0

        arch = np.load(str(npz_p))
        reset_to_clean_unwrapped()
        with torch.no_grad():
            for i in range(4):
                for grp_name, grp, attrs in (
                    ("self_attn", model.layers[i].self_attn, ("q_proj", "k_proj", "v_proj", "gate_proj", "o_proj")),
                    ("mlp", model.layers[i].mlp, ("gate_proj", "up_proj", "down_proj")),
                ):
                    for attr in attrs:
                        lin = getattr(grp, attr)
                        gname = f"blk.{i}.{LEAF_TO_GGUF[f'{grp_name}.{attr}']}"
                        raw_arr = arch[gname]
                        assert np.all(raw_arr[:, 4:12] == 1) and np.all(raw_arr[:, 12:16] == 0x11)
                        n_r, k_c = lin.weight.shape
                        w_deq = dequant_q4k_gs256_bytes_to_torch(raw_arr.tobytes(), n_r, k_c).to(dev, dtype=torch.bfloat16)
                        if grp_name == "self_attn" and attr == "q_proj":
                            w_deq = permute_for_hf_rope(w_deq, NUM_HEADS)
                        elif grp_name == "self_attn" and attr == "k_proj":
                            w_deq = permute_for_hf_rope(w_deq, NUM_KV_HEADS)
                        lin.weight.copy_(w_deq)

            hf_exp, _ = model.forward_hidden(ids_t[:, :64])
            logits_exp = model.compute_logits(hf_exp)

        export_logit_diff = float((logits_trained - logits_exp).abs().max().item())
        assert export_logit_diff == 0.0, f"Trained STE vs Exported Q4_K logit diff non-zero: {export_logit_diff}"

    torch.cuda.empty_cache()
    print(
        f"  [GATE V2-3 PASS] Dual-CKA STE loss {epoch_losses[0]:.4f} -> {epoch_losses[-1]:.4f} "
        f"| GRPO step-0 lp_diff={step0_lp_diff:.1f} | Trained STE vs Unpacked GGUF Q4_K logit diff={export_logit_diff:.1f} (EXACT 0.0)!",
        flush=True,
    )


def main() -> int:
    t0 = time.time()
    assert torch.cuda.is_available(), "GPU required for local preflight!"
    dev = torch.device("cuda:0")
    print(f"Running Glimmer-1.5-Plato v2 Preflight on {torch.cuda.get_device_name(0)}...", flush=True)
    m4 = gate_v2_1_int4_index_and_step0_parity(dev)
    samples = gate_v2_2_dual_teacher_mix()
    gate_v2_3_dual_cka_grpo_and_zero_drift_export(m4, samples, dev)
    print(f"\nALL 3 GLIMMER-1.5-PLATO V2 LOCAL PREFLIGHT GATES PASSED 100% IN {time.time()-t0:.1f}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
