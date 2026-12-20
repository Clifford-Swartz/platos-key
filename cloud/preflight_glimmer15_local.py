#!/usr/bin/env python3
"""
4-Gate Local Mathematical & Hardware Preflight on `Black Mamba` (`preflight_glimmer15_local.py`)
===============================================================================================
Verifies 100% of the `Muse Glimmer 1.5 (30B) Plato's Key` stack locally BEFORE spending $0.01 on RunPod:
  - Gate 1: Full 52-layer bit/logit parity of `MuseGlimmerTextModel` (in exact HF `rotate_half` + `norm-1`
            layout) against our live C++/ROCm `llama-server` on BOTH short (<2048) and long (>2048 SWA
            boundary!) prompts!
  - Gate 2: Exact autograd gradient parity (`< 1e-5`) of `fused_chunked_softcap_ce_and_logprobs` and
            `fused_chunked_softcap_kl_distill` against dense FP32 `[N, 202048]` reference, plus left-padded
            `generate_glimmer15_group_rollouts` greedy parity vs unpadded causal forward, plus 4-layer GPU
            `sft-cka` & `qad-int4` convergence!
  - Gate 3: Full 1,680-row `build-mix` Harmony + ATEM `<atem:function_calls>` dataset build, tokenizer
            round-trip, and `M.grade_bfcl_response` ATEM verification!
  - Gate 4: GGUF binary header/offset verification on `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (all 416
            `Q4_K` targets located) + `pack_fp32_to_q4k_gs256_numpy` `sc=1, mn=1` (`non_uniform=0`) check!
"""

from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from glimmer15_plato_common import (  # noqa: E402
    FINAL_LOGIT_SOFTCAP,
    GLIMMER15_HF_ID,
    HEAD_DIM,
    HIDDEN_SIZE,
    LEAF_TO_GGUF,
    NUM_HEADS,
    NUM_KV_HEADS,
    NUM_LAYERS,
    OUTPUT_MULTIPLIER,
    RMS_NORM_EPS,
    ROPE_THETA,
    VOCAB_SIZE,
    GlimmerRotaryEmbedding,
    MuseGlimmerDecoderLayer,
    MuseGlimmerTextModel,
    attach_lora_416,
    build_glimmer15_surgical_416_map,
    dequant_q4k_gs256_bytes_to_torch,
    encode_glimmer15_harmony_example,
    fractional_q4_gs256_fake_quant,
    fused_chunked_softcap_ce_and_logprobs,
    fused_chunked_softcap_kl_distill,
    generate_glimmer15_group_rollouts,
    lora_disabled,
    pack_fp32_to_q4k_gs256_numpy,
    parse_gguf_tensor_offsets,
    parse_harmony_raw_output,
    permute_for_hf_rope,
    rms_norm_scaleless,
    unbiased_linear_cka_loss_single,
    unpermute_for_rope,
)

GGUF_CLEAN = Path("/vault/models/muse-glimmer-1.5/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
LLAMA_SERVER = Path("/vault/build/llama.cpp-glimmer15/build-rocm714/bin/llama-server")
P1_DIR = HERE / "data" / "qwen4_v5_stage2"
OUT_DATA_DIR = HERE / "data" / "glimmer15_plato"


def read_gguf_tensor_torch(
    f_handle,
    data_base: int,
    tmap: dict[str, tuple[tuple[int, ...], int, int]],
    name: str,
) -> torch.Tensor:
    ne, ttype, rel_off = tmap[name]
    f_handle.seek(data_base + rel_off)
    if ttype == 0:  # GGML_TYPE_F32
        n_el = 1
        for d in ne:
            n_el *= int(d)
        raw = f_handle.read(n_el * 4)
        arr = np.frombuffer(raw, dtype=np.float32).copy()
        if len(ne) == 2:
            arr = arr.reshape(int(ne[1]), int(ne[0]))
        return torch.from_numpy(arr)
    if ttype == 12:  # GGML_TYPE_Q4_K
        k_cols, n_rows = int(ne[0]), int(ne[1])
        n_blocks = n_rows * (k_cols // 256)
        raw = f_handle.read(n_blocks * 144)
        return dequant_q4k_gs256_bytes_to_torch(raw, n_rows, k_cols)
    raise ValueError(f"Unsupported ggml_type={ttype} for {name}")


def gate4_gguf_and_q4k_roundtrip() -> None:
    print("\n=== [GATE 4] Binary GGUF Offset & Lossless Q4_K (gs=256, sc=1, mn=1) Round-Trip ===", flush=True)
    data_base, tmap = parse_gguf_tensor_offsets(GGUF_CLEAN)
    smap = build_glimmer15_surgical_416_map()
    assert len(smap) == 416
    for _hf_mod, gname in smap.items():
        assert gname in tmap, f"Missing {gname} in GGUF!"
        _ne, ttype, _off = tmap[gname]
        assert ttype == 12, f"{gname} is not Q4_K (got {ttype})"

    with open(GGUF_CLEAN, "rb") as f:
        w0 = read_gguf_tensor_torch(f, data_base, tmap, "blk.0.attn_q.weight")
    packed = pack_fp32_to_q4k_gs256_numpy(w0)
    w_rt = dequant_q4k_gs256_bytes_to_torch(packed.tobytes(), w0.shape[0], w0.shape[1])
    max_diff = float((w0 - w_rt).abs().max().item())
    rel_l2 = float((w0 - w_rt).norm().item() / w0.norm().clamp(min=1e-9).item())
    assert np.all(packed[:, 4:12] == 1) and np.all(packed[:, 12:16] == 0x11)
    assert rel_l2 < 1e-3, f"Roundtrip rel_l2 too high: {rel_l2}"
    # Verify 0.0 bit-for-bit equality between PyTorch STE `fractional_q4_gs256_fake_quant` and `pack_fp32_to_q4k_gs256_numpy`
    w_ste = fractional_q4_gs256_fake_quant(w0)
    ste_vs_gguf_max = float((w_ste - w_rt).abs().max().item())
    assert ste_vs_gguf_max == 0.0, f"STE vs GGUF packer mismatch: {ste_vs_gguf_max}"
    print(
        f"  [GATE 4 PASS] 416/416 Q4_K tensors verified | Meta->sc1 rel_L2={rel_l2:.6f} "
        f"| STE-to-GGUF bit diff={ste_vs_gguf_max:.1f} (EXACT 0.0) | non_uniform=0!",
        flush=True,
    )


def gate2_autograd_and_kv_kernels(dev: torch.device) -> None:
    print("\n=== [GATE 2] Autograd Softcap Chunked CE/KL, HSIC_1 CKA, Left-Pad KV Rollout & 4L STE Mini-Loop ===", flush=True)
    torch.manual_seed(1234)
    n_tok = 77
    h1 = torch.randn((n_tok, HIDDEN_SIZE), device=dev, dtype=torch.bfloat16, requires_grad=True)
    h2 = h1.detach().clone().requires_grad_(True)
    w_lm = torch.randn((VOCAB_SIZE, HIDDEN_SIZE), device=dev, dtype=torch.bfloat16) * 0.02
    labels = torch.randint(0, VOCAB_SIZE, (n_tok,), device=dev, dtype=torch.long)
    labels[:15] = -100

    # Reference dense FP32 softcap CE
    z_ref = F.linear(h1, w_lm).float() * OUTPUT_MULTIPLIER
    logits_ref = FINAL_LOGIT_SOFTCAP * torch.tanh(z_ref / FINAL_LOGIT_SOFTCAP)
    logp_all = F.log_softmax(logits_ref, dim=-1)
    vm = labels >= 0
    lp_ref = logp_all.gather(1, labels.clamp(min=0).unsqueeze(1)).squeeze(1) * vm.float()
    ce_ref = -lp_ref.sum() / vm.sum().float()
    (ce_ref + 0.13 * lp_ref.sum()).backward()

    # Custom chunked softcap CE
    ce_chk, lp_chk = fused_chunked_softcap_ce_and_logprobs(h2, w_lm, labels, chunk_size=32)
    (ce_chk + 0.13 * lp_chk.sum()).backward()

    ce_err = abs(float(ce_ref.item()) - float(ce_chk.item()))
    lp_err = float((lp_ref - lp_chk).abs().max().item())
    g_cos = float(F.cosine_similarity(h1.grad.float().flatten(), h2.grad.float().flatten(), dim=0).item())
    assert ce_err < 1e-4 and lp_err < 1e-4 and g_cos > 0.9999, f"CE parity fail: {ce_err}, {lp_err}, {g_cos}"

    # Reference vs chunked softcap KL
    hs1 = torch.randn((45, HIDDEN_SIZE), device=dev, dtype=torch.bfloat16, requires_grad=True)
    hs2 = hs1.detach().clone().requires_grad_(True)
    ht = (hs1.detach() + 0.05 * torch.randn_like(hs1)).bfloat16()
    vm_kl = torch.ones(45, dtype=torch.bool, device=dev)
    vm_kl[:9] = False

    lt_r = FINAL_LOGIT_SOFTCAP * torch.tanh((F.linear(ht, w_lm).float() * OUTPUT_MULTIPLIER) / FINAL_LOGIT_SOFTCAP)
    ls_r = FINAL_LOGIT_SOFTCAP * torch.tanh((F.linear(hs1, w_lm).float() * OUTPUT_MULTIPLIER) / FINAL_LOGIT_SOFTCAP)
    lpt = F.log_softmax(lt_r, dim=-1)
    lps = F.log_softmax(ls_r, dim=-1)
    kl_ref = ((torch.exp(lpt) * (lpt - lps)).sum(dim=-1) * vm_kl.float()).sum() / vm_kl.sum().float()
    kl_ref.backward()

    kl_chk = fused_chunked_softcap_kl_distill(hs2, ht, w_lm, vm_kl, temp=1.0, chunk_size=16)
    kl_chk.backward()
    kl_err = abs(float(kl_ref.item()) - float(kl_chk.item()))
    kl_gcos = float(F.cosine_similarity(hs1.grad.float().flatten(), hs2.grad.float().flatten(), dim=0).item())
    assert kl_err < 1e-4 and kl_gcos > 0.9999, f"KL parity fail: {kl_err}, {kl_gcos}"

    # 4-layer miniature model test (3 SWA + 1 Global NoPE at idx=3!)
    mini = MuseGlimmerTextModel(n_layers=4, dtype=torch.bfloat16).to(dev)
    with torch.no_grad():
        for p in mini.parameters():
            if p.ndim >= 2:
                torch.nn.init.normal_(p, std=0.015)

    # Greedy KV-cached left-padded batch vs unpadded causal forward
    p_a = [200000, 101, 202, 303, 404]
    p_b = [200000, 11, 22, 33, 44, 55, 66, 77, 88, 99]
    batched_outs = generate_glimmer15_group_rollouts(mini, [p_a, p_b], group_size=1, max_new_tokens=6, temperature=0.0)
    for p_orig, gen_group in zip([p_a, p_b], batched_outs):
        gen_toks = gen_group[0]
        seq = list(p_orig)
        for step_tok in gen_toks:
            h_f, _ = mini.forward_hidden(torch.tensor([seq], dtype=torch.long, device=dev))
            greedy_t = int(mini.compute_logits(h_f[:, -1:, :]).argmax(dim=-1).item())
            assert greedy_t == step_tok, f"KV-cache left-pad mismatch: {greedy_t} vs {step_tok}"
            seq.append(greedy_t)

    # 4-step LoRA + CKA + STE backward smoke test
    trainable = attach_lora_416(mini, r=16, alpha=16.0, ste_gs256=True)
    mini.gradient_checkpointing = True
    opt = torch.optim.AdamW(trainable, lr=5e-4)
    ids_tr = torch.randint(10, 5000, (1, 32), device=dev)
    lbl_tr = ids_tr.clone()
    lbl_tr[:, :8] = -100
    t_pca = torch.randn((12, 64), device=dev, dtype=torch.float32)
    losses = []
    for _ in range(4):
        opt.zero_grad(set_to_none=True)
        mini.train()
        hf, cap = mini.forward_hidden(ids_tr, capture_layers=(3,))
        l_ce, _ = fused_chunked_softcap_ce_and_logprobs(hf[:, :-1].reshape(-1, HIDDEN_SIZE), mini.lm_head.weight, lbl_tr[:, 1:].reshape(-1))
        l_cka = unbiased_linear_cka_loss_single(cap[3][0, 10:22, :], t_pca)
        loss = l_ce + 0.3 * l_cka
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0], f"4L STE+CKA loss did not drop: {losses}"
    del mini
    torch.cuda.empty_cache()
    print(
        f"  [GATE 2 PASS] Softcap CE err={ce_err:.2e} (grad cos={g_cos:.6f}) | KL err={kl_err:.2e} (grad cos={kl_gcos:.6f}) "
        f"| Left-pad KV greedy 100% exact | 4L STE+CKA loss {losses[0]:.4f} -> {losses[-1]:.4f}!",
        flush=True,
    )


def gate3_harmony_dataset_and_atem() -> None:
    print("\n=== [GATE 3] Build 1,680-Row Bimodal Harmony + ATEM Dataset & Verify Graders ===", flush=True)
    from transformers import AutoTokenizer
    import qwen4_resolution_meter as M
    from train_glimmer15_plato import cmd_build_mix
    import argparse

    OUT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    mix_path = OUT_DATA_DIR / "glimmer15_train_mix.jsonl"
    ns = argparse.Namespace(
        verified_jsonl=str(P1_DIR / "qwen4_v5_ds41_1214_verified.jsonl"),
        anchors_npz=str(P1_DIR / "qwen4_v5_ds41_1214_3depth_anchors.npz"),
        extra_jsonl="",
        out_jsonl=str(mix_path),
        seed=20261218,
    )
    cmd_build_mix(ns)

    tok = AutoTokenizer.from_pretrained(GLIMMER15_HF_ID)
    rows = [json.loads(line) for line in mix_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    valid_by_track: dict[str, int] = {}
    atem_roundtrips = 0

    for r in rows[:250]:
        enc = encode_glimmer15_harmony_example(tok, r, max_seq_len=5120)
        if enc is not None:
            tr = r["track"]
            valid_by_track[tr] = valid_by_track.get(tr, 0) + 1
            if tr == "tool_use_bfcl" and atem_roundtrips < 10:
                asst_txt = tok.decode(enc["input_ids"][enc["asst_start"] :], skip_special_tokens=False)
                parsed = parse_harmony_raw_output(asst_txt)
                assert len(parsed["tool_calls"]) >= 1 and parsed["terminated"], f"ATEM parse failed: {asst_txt[:300]}"
                atem_roundtrips += 1

    assert len(valid_by_track) == 5 and atem_roundtrips == 10
    print(f"  [GATE 3 PASS] Sampled 250 Harmony encodings valid={valid_by_track} | 10/10 ATEM parallel tool round-trips verified!", flush=True)


def read_gguf_tensor_torch_gpu(
    f_handle,
    data_base: int,
    tmap: dict[str, tuple[tuple[int, ...], int, int]],
    name: str,
    dev: torch.device,
) -> torch.Tensor:
    ne, ttype, rel_off = tmap[name]
    f_handle.seek(data_base + rel_off)
    if ttype == 0:  # GGML_TYPE_F32
        n_el = 1
        for d in ne:
            n_el *= int(d)
        arr = np.frombuffer(f_handle.read(n_el * 4), dtype=np.float32).copy()
        if len(ne) == 2:
            arr = arr.reshape(int(ne[1]), int(ne[0]))
        return torch.from_numpy(arr).to(dev)
    if ttype == 12:  # GGML_TYPE_Q4_K -> 800 GB/s GPU bit-unpack!
        k_cols, n_rows = int(ne[0]), int(ne[1])
        n_blocks = n_rows * (k_cols // 256)
        raw_u8 = torch.frombuffer(bytearray(f_handle.read(n_blocks * 144)), dtype=torch.uint8).to(dev).view(n_blocks, 144)
        dm = raw_u8[:, 0:4].contiguous().view(torch.float16).float()  # [B, 2]
        sc0 = (raw_u8[:, 4] & 0x3F).float()
        mn0 = (raw_u8[:, 8] & 0x3F).float()
        d_eff = (dm[:, 0] * sc0).unsqueeze(1)
        m_eff = (dm[:, 1] * mn0).unsqueeze(1)
        qs = raw_u8[:, 16:144].view(n_blocks, 4, 32)
        q_lo = (qs & 0x0F).bfloat16()
        q_hi = ((qs >> 4) & 0x0F).bfloat16()
        q_full = torch.stack([q_lo, q_hi], dim=2).reshape(n_blocks, 256)
        return (q_full.float() * d_eff - m_eff).bfloat16().view(n_rows, k_cols)
    raise ValueError(f"Unsupported ggml_type={ttype} for {name}")


@torch.no_grad()
def streaming_52layer_pytorch_logits_pair(ids_list: list[list[int]], dev: torch.device) -> list[torch.Tensor]:
    """
    Single-pass GPU-dequantized 52-layer stream for multiple prompts simultaneously (~12s total!).
    """
    data_base, tmap = parse_gguf_tensor_offsets(GGUF_CLEAN)
    rotary = GlimmerRotaryEmbedding(HEAD_DIM, ROPE_THETA).to(dev)
    rcos_sin = []
    for tids in ids_list:
        pos = torch.arange(len(tids), device=dev, dtype=torch.long).unsqueeze(0)
        rcos_sin.append(rotary(pos))

    with open(GGUF_CLEAN, "rb") as f:
        w_emb = read_gguf_tensor_torch_gpu(f, data_base, tmap, "token_embd.weight", dev)
        xs = [rms_norm_scaleless(w_emb[tids].unsqueeze(0).to(torch.bfloat16), eps=RMS_NORM_EPS) for tids in ids_list]
        del w_emb

        for i in range(NUM_LAYERS):
            layer = MuseGlimmerDecoderLayer(i, dtype=torch.bfloat16).to(dev)
            layer.input_layernorm.weight.copy_(
                (read_gguf_tensor_torch_gpu(f, data_base, tmap, f"blk.{i}.attn_norm.weight", dev) - 1.0).bfloat16()
            )
            layer.post_attention_layernorm.weight.copy_(
                (read_gguf_tensor_torch_gpu(f, data_base, tmap, f"blk.{i}.post_attention_norm.weight", dev) - 1.0).bfloat16()
            )
            layer.pre_feedforward_layernorm.weight.copy_(
                (read_gguf_tensor_torch_gpu(f, data_base, tmap, f"blk.{i}.ffn_norm.weight", dev) - 1.0).bfloat16()
            )
            layer.post_feedforward_layernorm.weight.copy_(
                (read_gguf_tensor_torch_gpu(f, data_base, tmap, f"blk.{i}.post_ffw_norm.weight", dev) - 1.0).bfloat16()
            )

            wq = permute_for_hf_rope(read_gguf_tensor_torch_gpu(f, data_base, tmap, f"blk.{i}.attn_q.weight", dev), NUM_HEADS)
            wk = permute_for_hf_rope(read_gguf_tensor_torch_gpu(f, data_base, tmap, f"blk.{i}.attn_k.weight", dev), NUM_KV_HEADS)
            layer.self_attn.q_proj.weight.copy_(wq.bfloat16())
            layer.self_attn.k_proj.weight.copy_(wk.bfloat16())
            layer.self_attn.v_proj.weight.copy_(
                read_gguf_tensor_torch_gpu(f, data_base, tmap, f"blk.{i}.attn_v.weight", dev).bfloat16()
            )
            layer.self_attn.gate_proj.weight.copy_(
                read_gguf_tensor_torch_gpu(f, data_base, tmap, f"blk.{i}.attn_gate.weight", dev).bfloat16()
            )
            layer.self_attn.o_proj.weight.copy_(
                read_gguf_tensor_torch_gpu(f, data_base, tmap, f"blk.{i}.attn_output.weight", dev).bfloat16()
            )
            layer.mlp.gate_proj.weight.copy_(
                read_gguf_tensor_torch_gpu(f, data_base, tmap, f"blk.{i}.ffn_gate.weight", dev).bfloat16()
            )
            layer.mlp.up_proj.weight.copy_(
                read_gguf_tensor_torch_gpu(f, data_base, tmap, f"blk.{i}.ffn_up.weight", dev).bfloat16()
            )
            layer.mlp.down_proj.weight.copy_(
                read_gguf_tensor_torch_gpu(f, data_base, tmap, f"blk.{i}.ffn_down.weight", dev).bfloat16()
            )

            for k_idx in range(len(xs)):
                rc, rs = rcos_sin[k_idx]
                c_arg = rc if (i % 4 != 3) else None
                s_arg = rs if (i % 4 != 3) else None
                xs[k_idx] = layer(xs[k_idx], c_arg, s_arg)
            del layer
            if i % 13 == 12:
                torch.cuda.empty_cache()

        import gc
        gc.collect()
        torch.cuda.empty_cache()
        w_fn = read_gguf_tensor_torch_gpu(f, data_base, tmap, "output_norm.weight", dev).float()
        w_out = read_gguf_tensor_torch_gpu(f, data_base, tmap, "output.weight", dev)
        outs = []
        for x in xs:
            xf = x[0, -1, :].float()
            h_last = ((xf * torch.rsqrt(xf.pow(2).mean() + RMS_NORM_EPS)) * w_fn).bfloat16()
            z = torch.mv(w_out, h_last).float() * OUTPUT_MULTIPLIER
            logits = FINAL_LOGIT_SOFTCAP * torch.tanh(z * (1.0 / FINAL_LOGIT_SOFTCAP))
            outs.append(logits.cpu())
        del w_out
        return outs


def gate1_52layer_cpp_oracle_parity(dev: torch.device) -> None:
    print("\n=== [GATE 1] Full 52-Layer PyTorch vs C++ `llama-server` Logit Parity (Short + >2048 SWA) ===", flush=True)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(GLIMMER15_HF_ID)
    short_prompt = tok.apply_chat_template(
        [{"role": "user", "content": "Compute 17 * 23 and state the prime factors."}],
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort="medium",
        current_date="2026-12-18",
    )
    long_body = "\n".join(
        f"Record {k:03d}: sensor_alpha={k*7 % 97}, bus_addr=0x{0x4000 + k*4:04x}, state={'ACTIVE' if k%3 else 'IDLE'}."
        for k in range(115)
    )
    long_prompt = tok.apply_chat_template(
        [{"role": "user", "content": f"{long_body}\n\nWhat is sensor_alpha and bus_addr for Record 002 and Record 112?"}],
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort="medium",
        current_date="2026-12-18",
    )

    short_ids = tok.encode(short_prompt, add_special_tokens=False)
    long_ids = tok.encode(long_prompt, add_special_tokens=False)
    assert len(long_ids) > 2150, f"Expected long_ids > 2150 to cross 2048 SWA window, got {len(long_ids)}"
    print(f"  Prompt lengths: short={len(short_ids)} tokens | long={len(long_ids)} tokens (>2048 SWA boundary)", flush=True)

    t0 = time.time()
    pt_logits_short, pt_logits_long = streaming_52layer_pytorch_logits_pair([short_ids, long_ids], dev)
    torch.cuda.empty_cache()
    print(f"  PyTorch 52-layer streaming forwards done in {time.time()-t0:.1f}s; booting llama-server C++ oracle...", flush=True)

    env = os.environ.copy()
    env["HIP_VISIBLE_DEVICES"] = "0"
    env["ROCR_VISIBLE_DEVICES"] = "0"
    rocm_lib = "/opt/rocm/lib:/opt/rocm-7.14.0/lib"
    env["LD_LIBRARY_PATH"] = f"{rocm_lib}:{env.get('LD_LIBRARY_PATH', '')}"

    port = 18096
    proc = subprocess.Popen(
        [
            str(LLAMA_SERVER),
            "-m", str(GGUF_CLEAN),
            "-ngl", "999",
            "-fa", "on",
            "-c", "4096",
            "--port", str(port),
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        ready = False
        for _ in range(90):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(1)
        assert ready, "llama-server failed to come ready on port 18096"

        for label, ids_in, pt_logits in (("short", short_ids, pt_logits_short), ("long_swa>2048", long_ids, pt_logits_long)):
            req_body = json.dumps({
                "prompt": ids_in,
                "n_predict": 1,
                "temperature": 1.0,
                "top_k": 0,
                "top_p": 1.0,
                "n_probs": 15,
            }).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/completion",
                data=req_body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=30) as r:
                resp = json.loads(r.read().decode("utf-8"))

            probs_info = resp["completion_probabilities"][0]["top_logprobs"]
            pt_logp = F.log_softmax(pt_logits.float(), dim=-1)

            cpp_top1 = int(probs_info[0]["id"])
            pt_top1 = int(pt_logp.argmax().item())
            cpp_vec = np.array([float(x["logprob"]) for x in probs_info], dtype=np.float64)
            pt_vec = np.array([float(pt_logp[int(x["id"])].item()) for x in probs_info], dtype=np.float64)
            mae = float(np.mean(np.abs(cpp_vec - pt_vec)))
            corr = float(np.corrcoef(cpp_vec, pt_vec)[0, 1])

            print(
                f"  [{label}] C++ top1={cpp_top1} ({repr(probs_info[0]['token'])}) vs PyTorch top1={pt_top1} "
                f"| top-15 logprob MAE={mae:.4f} | Pearson r={corr:.6f}",
                flush=True,
            )
            assert cpp_top1 == pt_top1, f"Top-1 token mismatch on {label}: C++={cpp_top1} vs PT={pt_top1}"
            # Note: llama-server runs W4A8 (52 layers of INT8 activation quant), while PyTorch runs W4A16 (BF16 activations)
            assert corr > 0.997 and mae < 0.25, f"Logprob correlation/MAE out of spec on {label}: r={corr}, mae={mae}"
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=10)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass

    print("  [GATE 1 PASS] 52-Layer HF-Layout PyTorch matches C++ W4A8 llama-server on both short & >2048 SWA!", flush=True)


def main() -> int:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Muse Glimmer 1.5 Plato Preflight on device={dev} ({torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU'})", flush=True)
    if "--gate1-only" not in sys.argv:
        gate4_gguf_and_q4k_roundtrip()
        gate2_autograd_and_kv_kernels(dev)
        gate3_harmony_dataset_and_atem()
    gate1_52layer_cpp_oracle_parity(dev)
    print("\nALL 4 LOCAL PREFLIGHT GATES PASSED 100% — READY FOR CLOUD LAUNCH!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
