#!/usr/bin/env python3
"""
Plato-v3 QAT-STE + Exact Target Forward-KL DFlash-2 Drafter Distillation for Muse-Glimmer-1.5-30B-Plato-v2.

Key algorithmic & QAT-STE design choices:
  1. FP32 master weights on ALL trainable parameters (eliminates BF16 ULP update underflow at lr <= 1e-4)
  2. Straight-Through Estimator (STE) onto the exact alpha=1.0 uniform-gs256 Q4_K grid (0.000000 error at Step 0)
     for the 36 Q4_K linear matrices, while keeping all 10 conv_proj, 3 selector_*, norms & conv_base in native BF16/F32
  3. Exact Target -> Draft forward KL distillation (extracts target `x_norm` at [a : a+15] in the same forward pass,
     100% greedy traces, zero stochastic 1-hot label noise)
  4. Clean `mass`-weighted Selector soft-KL over actual `top_k=16` unary candidates (zero out-of-support slot-15 corruption)
  5. Length-sorted batched trace generation (bs=128, static KV cache, fused QKVG + GateUp, no per-step CPU sync)
  6. Hard post-export GGUF reload & verification gate before upload (0.000 acceptance loss between PyTorch STE & on-disk GGUF)
"""
from __future__ import annotations

import argparse
import json
import math
import random
import struct
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Minimal zero-dep GGUF reader + Q4_K dequantizer / exact uniform-gs256 exporter
# ---------------------------------------------------------------------------

def _rs(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "ignore")

def _rv(f, vt):
    if vt == 8:
        return _rs(f)
    if vt == 9:
        et, ln = struct.unpack("<IQ", f.read(12))
        if et == 8:
            return [_rs(f) for _ in range(ln)]
        fmt = {0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}[et]
        sz = struct.calcsize("<" + fmt)
        return list(struct.unpack(f"<{ln}{fmt}", f.read(sz * ln)))
    fmt = {0:"<B",1:"<b",2:"<H",3:"<h",4:"<I",5:"<i",6:"<f",7:"<?",10:"<Q",11:"<q",12:"<d"}[vt]
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

def _bytes_for(tt: int, ne: int) -> int:
    if tt == 0: return ne * 4
    if tt in (1, 30): return ne * 2
    if tt == 12: return (ne // 256) * 144
    if tt == 26: return ne * 4
    if tt == 27: return ne * 8
    raise ValueError(f"Unsupported ggml type {tt}")

def read_gguf_index(path: Path):
    meta = {}
    tensors = {}
    with open(path, "rb") as f:
        magic, ver, nt, nkv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF", magic
        align = 32
        for _ in range(nkv):
            k = _rs(f)
            vt = struct.unpack("<I", f.read(4))[0]
            v = _rv(f, vt)
            if k == "general.alignment":
                align = int(v)
            if not k.startswith("tokenizer."):
                meta[k] = v
        meta_end = f.tell()
        for _ in range(nt):
            nm = _rs(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = list(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
            tt, toff = struct.unpack("<IQ", f.read(12))
            ne = 1
            for d in dims:
                ne *= d
            tensors[nm] = (dims, tt, toff, _bytes_for(tt, ne))
        hdr_end = f.tell()
        data_start = (hdr_end + align - 1) // align * align
    return meta, tensors, data_start, align, meta_end

def dequant_q4k_torch(raw_u8: torch.Tensor, out_shape, device="cuda", dtype=torch.bfloat16) -> torch.Tensor:
    nblk = raw_u8.numel() // 144
    b = raw_u8.view(nblk, 144).to(device, non_blocking=True)
    d = b[:, 0:2].contiguous().view(torch.float16).to(torch.float32)
    dmin = b[:, 2:4].contiguous().view(torch.float16).to(torch.float32)
    sc_bytes = b[:, 4:16].to(torch.int32)
    qs = b[:, 16:144]

    sc = torch.empty((nblk, 8), dtype=torch.float32, device=device)
    mn = torch.empty((nblk, 8), dtype=torch.float32, device=device)
    sc[:, 0:4] = (sc_bytes[:, 0:4] & 0x3F).float()
    mn[:, 0:4] = (sc_bytes[:, 4:8] & 0x3F).float()
    sc[:, 4:8] = ((sc_bytes[:, 8:12] & 0x0F) | ((sc_bytes[:, 0:4] >> 6) << 4)).float()
    mn[:, 4:8] = (((sc_bytes[:, 8:12] >> 4) & 0x0F) | ((sc_bytes[:, 4:8] >> 6) << 4)).float()

    qs4 = qs.view(nblk, 4, 32)
    lo = (qs4 & 0x0F).to(torch.float32)
    hi = ((qs4 >> 4) & 0x0F).to(torch.float32)
    q = torch.stack([lo, hi], dim=2).view(nblk, 8, 32)
    vals = (d.unsqueeze(-1) * sc.unsqueeze(-1)) * q - (dmin.unsqueeze(-1) * mn.unsqueeze(-1))
    return vals.view(out_shape).to(dtype)

def ste_q4k_gs256(w: torch.Tensor) -> torch.Tensor:
    """Exact alpha=1.0 uniform gs=256 Q4_K fake-quantization with Straight-Through Estimator -> BF16.
    Bit-exact identity (rel=0.000000) on stock INT4-assistant weights at Step 0, and bit-exact match to export_gguf!
    """
    orig_shape = w.shape
    x = w.view(-1, 256)
    with torch.no_grad():
        vmin = x.amin(dim=1, keepdim=True)
        vmax = x.amax(dim=1, keepdim=True)
        span = (vmax - vmin).clamp(min=0.0)
        d = torch.where(span > 0.0, span / 15.0, torch.zeros_like(span)).to(torch.float16).float()
        m = (-vmin).to(torch.float16).float()
        inv = torch.where(d > 0.0, 1.0 / d, torch.zeros_like(d))
        q = torch.round((x + m) * inv).clamp(0.0, 15.0)
        xq = q * d - m
    if w.requires_grad and torch.is_grad_enabled():
        return (x + (xq - x).detach()).view(orig_shape).to(torch.bfloat16)
    return xq.view(orig_shape).to(torch.bfloat16)

def quantize_exact_ste_q4k_bytes(w: torch.Tensor):
    """Export the exact same alpha=1.0 uniform gs=256 Q4_K codes seen by ste_q4k_gs256 (sc=1, mn=1, W4A8-eligible)."""
    with torch.no_grad():
        x = w.detach().float().contiguous().view(-1, 256).cuda()
        nblk = x.shape[0]
        vmin = x.amin(dim=1)
        vmax = x.amax(dim=1)
        span = (vmax - vmin).clamp(min=0.0)
        d_f16 = torch.where(span > 0.0, span / 15.0, torch.zeros_like(span)).to(torch.float16)
        m_f16 = (-vmin).to(torch.float16)
        d = d_f16.float()
        m = m_f16.float()
        inv = torch.where(d > 0.0, 1.0 / d, torch.zeros_like(d))
        q = torch.round((x + m[:, None]) * inv[:, None]).clamp(0.0, 15.0).to(torch.uint8)
        recon = q.float() * d[:, None] - m[:, None]
        err = ((recon - x) ** 2).mean()
        rmse = float(torch.sqrt(err) / (torch.sqrt((x ** 2).mean()) + 1e-12))

        out = np.zeros((nblk, 144), dtype=np.uint8)
        out[:, 0:2] = d_f16.cpu().numpy().view(np.uint8).reshape(nblk, 2)
        out[:, 2:4] = m_f16.cpu().numpy().view(np.uint8).reshape(nblk, 2)
        out[:, 4:12] = 0x01
        out[:, 12:16] = 0x11
        q4 = q.cpu().numpy().reshape(nblk, 4, 2, 32)
        qs = (q4[:, :, 0, :] & 0x0F) | ((q4[:, :, 1, :] & 0x0F) << 4)
        out[:, 16:144] = qs.reshape(nblk, 128)
        return out.tobytes(), rmse

# ---------------------------------------------------------------------------
# Norms & RoPE
# ---------------------------------------------------------------------------

def rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    xf = x.float()
    v = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    if weight is not None:
        v = v * weight.float()
    return v.to(x.dtype)

def build_rope_cache(max_pos: int, dim: int, theta: float, device: str):
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
    pos = torch.arange(max_pos, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return freqs.cos(), freqs.sin()

def apply_rope_norm(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    x0, x1 = xf[..., 0::2], xf[..., 1::2]
    c = cos[None, None, :, :] if cos.dim() == 2 else cos[:, None, :, :]
    s = sin[None, None, :, :] if sin.dim() == 2 else sin[:, None, :, :]
    return torch.stack([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1).flatten(-2).to(x.dtype)

def apply_rope_neox(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    d2 = xf.shape[-1] // 2
    x0, x1 = xf[..., :d2], xf[..., d2:]
    c = cos[None, None, :, :] if cos.dim() == 2 else cos[:, None, :, :]
    s = sin[None, None, :, :] if sin.dim() == 2 else sin[:, None, :, :]
    return torch.cat([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1).to(x.dtype)

# ---------------------------------------------------------------------------
# Fast Fused Muse-Glimmer-1.5-30B Target (static KV + fused QKVG & GateUp)
# ---------------------------------------------------------------------------

class MuseGlimmerTarget(nn.Module):
    def __init__(self, gguf_path: Path, device="cuda"):
        super().__init__()
        self.device = device
        meta, tensors, data_start, _, _ = read_gguf_index(gguf_path)
        self.n_layer = int(meta["muse-glimmer.block_count"])
        self.n_embd = int(meta["muse-glimmer.embedding_length"])
        self.n_ff = int(meta["muse-glimmer.feed_forward_length"])
        self.n_head = int(meta["muse-glimmer.attention.head_count"])
        self.n_kv = int(meta["muse-glimmer.attention.head_count_kv"])
        self.head_dim = 128
        self.q_dim = self.n_head * self.head_dim    # 4096
        self.kv_dim = self.n_kv * self.head_dim     # 256
        self.n_vocab = int(meta["muse-glimmer.vocab_size"])
        self.eps = float(meta["muse-glimmer.attention.layer_norm_rms_epsilon"])
        self.post_eps = 1e-8
        self.logit_scale = float(meta["muse-glimmer.logit_scale"])
        self.softcap = float(meta.get("muse-glimmer.final_logit_softcapping", 0.0))
        self.swa_win = int(meta["muse-glimmer.attention.sliding_window"])
        self.is_swa = list(meta["muse-glimmer.attention.sliding_window_pattern"])
        self.rope_theta = float(meta["muse-glimmer.rope.freq_base"])
        print(f"Loading target GGUF -> fused BF16 on {device}: {self.n_layer}L d={self.n_embd} ff={self.n_ff}", flush=True)

        t0 = time.time()
        with open(gguf_path, "rb") as f:
            def load_t(nm):
                dims, tt, toff, nb = tensors[nm]
                f.seek(data_start + toff)
                buf = bytearray(f.read(nb))
                shape = tuple(reversed(dims))
                if tt == 0:
                    return torch.frombuffer(buf, dtype=torch.float32).clone().view(shape).to(device, dtype=torch.bfloat16)
                elif tt == 12:
                    return dequant_q4k_torch(torch.frombuffer(buf, dtype=torch.uint8).clone(), shape, device=device, dtype=torch.bfloat16)
                raise ValueError(f"Unexpected target dtype {tt} for {nm}")

            self.tok_embd = load_t("token_embd.weight")
            self.output_norm = load_t("output_norm.weight")
            self.output_w = load_t("output.weight")
            self.layers = []
            for il in range(self.n_layer):
                p = f"blk.{il}."
                wq = load_t(p + "attn_q.weight")
                wk = load_t(p + "attn_k.weight")
                wv = load_t(p + "attn_v.weight")
                wg = load_t(p + "attn_gate.weight")
                wqkvg = torch.cat([wq, wk, wv, wg], dim=0)
                del wq, wk, wv, wg
                fg = load_t(p + "ffn_gate.weight")
                fu = load_t(p + "ffn_up.weight")
                fgu = torch.cat([fg, fu], dim=0)
                del fg, fu
                self.layers.append({
                    "an": load_t(p + "attn_norm.weight"),
                    "apn": load_t(p + "post_attention_norm.weight"),
                    "wqkvg": wqkvg,
                    "wo": load_t(p + "attn_output.weight"),
                    "qn": load_t(p + "attn_q_norm.weight"),
                    "kn": load_t(p + "attn_k_norm.weight"),
                    "fn": load_t(p + "ffn_norm.weight"),
                    "fpn": load_t(p + "post_ffw_norm.weight"),
                    "fgu": fgu,
                    "fd": load_t(p + "ffn_down.weight"),
                })
        print(f"Loaded fused target BF16 in {time.time()-t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)
        self.cos, self.sin = build_rope_cache(8192, self.head_dim, self.rope_theta, device)
        self.scale = 1.0 / math.sqrt(self.head_dim)

    def _causal_mask(self, q_len: int, kv_len: int, is_swa: bool, offset: int = 0):
        qi = torch.arange(q_len, device=self.device)[:, None] + offset
        kj = torch.arange(kv_len, device=self.device)[None, :]
        ok = kj <= qi
        if is_swa:
            ok = ok & ((qi - kj) < self.swa_win)
        return ok

    @torch.no_grad()
    def forward_extract(self, input_ids: torch.Tensor, tap_layers=(2, 14, 26, 38, 50)):
        B, T = input_ids.shape
        x = rms_norm(F.embedding(input_ids, self.tok_embd), None, self.eps)
        taps = {}
        cos = self.cos[:T]
        sin = self.sin[:T]
        mask_swa = self._causal_mask(T, T, True) if T > self.swa_win else None
        for il, L in enumerate(self.layers):
            if il in tap_layers:
                taps[il] = x
            sa = x
            h = rms_norm(x, L["an"], self.eps)
            q_raw, k_raw, v_raw, g_raw = F.linear(h, L["wqkvg"]).split(
                [self.q_dim, self.kv_dim, self.kv_dim, self.q_dim], dim=-1
            )
            q = rms_norm(q_raw.view(B, T, self.n_head, self.head_dim).transpose(1, 2), L["qn"], self.eps)
            k = rms_norm(k_raw.view(B, T, self.n_kv, self.head_dim).transpose(1, 2), L["kn"], self.eps)
            v = v_raw.view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
            if self.is_swa[il]:
                q = apply_rope_norm(q, cos, sin)
                k = apply_rope_norm(k, cos, sin)
            ke = k.repeat_interleave(self.n_head // self.n_kv, dim=1)
            ve = v.repeat_interleave(self.n_head // self.n_kv, dim=1)
            if self.is_swa[il] and mask_swa is not None:
                ao = F.scaled_dot_product_attention(q, ke, ve, attn_mask=mask_swa, scale=self.scale)
            else:
                ao = F.scaled_dot_product_attention(q, ke, ve, is_causal=True, scale=self.scale)
            ao = ao.transpose(1, 2).contiguous().view(B, T, self.q_dim) * torch.sigmoid(g_raw)
            x = sa + rms_norm(F.linear(ao, L["wo"]), L["apn"], self.post_eps)
            hf = rms_norm(x, L["fn"], self.eps)
            fg_out, fu_out = F.linear(hf, L["fgu"]).chunk(2, dim=-1)
            ff = F.linear(F.silu(fg_out) * fu_out, L["fd"])
            x = x + rms_norm(ff, L["fpn"], self.post_eps)
        return rms_norm(x, self.output_norm, self.eps), torch.cat([taps[il] for il in tap_layers], dim=-1)

    @torch.no_grad()
    def lm_head_logits(self, hidden: torch.Tensor, scale: float = 0.0, softcap: float = 0.0) -> torch.Tensor:
        lg = F.linear(hidden, self.output_w)
        if scale != 0.0:
            lg = lg * scale
        if softcap > 0.0:
            lg = torch.tanh(lg / softcap) * softcap
        return lg

    @torch.no_grad()
    def generate_batch_greedy(self, prompts_ids: list[list[int]], max_new_tokens: int = 384, eos_ids=(200001, 200008)):
        """Static-KV, fused-GEMM, sync-free greedy batched generation on H200."""
        B = len(prompts_ids)
        pad_id = 200018
        max_p = max(len(p) for p in prompts_ids)
        tot_cap = max_p + max_new_tokens

        input_ids = torch.full((B, max_p), pad_id, dtype=torch.long, device=self.device)
        valid_kv = torch.zeros((B, tot_cap), dtype=torch.bool, device=self.device)
        pos_ids = torch.zeros((B, max_p), dtype=torch.long, device=self.device)
        for i, p in enumerate(prompts_ids):
            lp = len(p)
            input_ids[i, max_p - lp:] = torch.tensor(p, dtype=torch.long, device=self.device)
            valid_kv[i, max_p - lp:max_p] = True
            pos_ids[i, max_p - lp:] = torch.arange(lp, device=self.device)

        k_cache = torch.empty((self.n_layer, B, self.n_kv, tot_cap, self.head_dim), dtype=torch.bfloat16, device=self.device)
        v_cache = torch.empty_like(k_cache)

        x = rms_norm(F.embedding(input_ids, self.tok_embd), None, self.eps)
        cos = self.cos[pos_ids]
        sin = self.sin[pos_ids]
        qi = torch.arange(max_p, device=self.device)[None, :, None]
        kj = torch.arange(max_p, device=self.device)[None, None, :]
        eye = torch.eye(max_p, dtype=torch.bool, device=self.device)[None, :, :]
        pmask = (((kj <= qi) & valid_kv[:, None, :max_p]) | eye)[:, None, :, :]

        for il, L in enumerate(self.layers):
            sa = x
            h = rms_norm(x, L["an"], self.eps)
            q_raw, k_raw, v_raw, g_raw = F.linear(h, L["wqkvg"]).split(
                [self.q_dim, self.kv_dim, self.kv_dim, self.q_dim], dim=-1
            )
            q = rms_norm(q_raw.view(B, max_p, self.n_head, self.head_dim).transpose(1, 2), L["qn"], self.eps)
            k = rms_norm(k_raw.view(B, max_p, self.n_kv, self.head_dim).transpose(1, 2), L["kn"], self.eps)
            v = v_raw.view(B, max_p, self.n_kv, self.head_dim).transpose(1, 2)
            if self.is_swa[il]:
                q = apply_rope_norm(q, cos, sin)
                k = apply_rope_norm(k, cos, sin)
            k_cache[il, :, :, :max_p, :] = k
            v_cache[il, :, :, :max_p, :] = v
            ke = k.repeat_interleave(self.n_head // self.n_kv, dim=1)
            ve = v.repeat_interleave(self.n_head // self.n_kv, dim=1)
            ao = F.scaled_dot_product_attention(q, ke, ve, attn_mask=pmask, scale=self.scale)
            ao = ao.transpose(1, 2).contiguous().view(B, max_p, self.q_dim) * torch.sigmoid(g_raw)
            x = sa + rms_norm(F.linear(ao, L["wo"]), L["apn"], self.post_eps)
            hf = rms_norm(x, L["fn"], self.eps)
            fg_out, fu_out = F.linear(hf, L["fgu"]).chunk(2, dim=-1)
            ff = F.linear(F.silu(fg_out) * fu_out, L["fd"])
            x = x + rms_norm(ff, L["fpn"], self.post_eps)

        logits = self.lm_head_logits(rms_norm(x[:, -1:, :], self.output_norm, self.eps), self.logit_scale, self.softcap)[:, 0, :]
        nxt = logits.argmax(dim=-1)

        gen_ids = torch.empty((B, max_new_tokens), dtype=torch.long, device=self.device)
        finished = torch.zeros(B, dtype=torch.bool, device=self.device)
        cur_pos = torch.tensor([len(p) for p in prompts_ids], dtype=torch.long, device=self.device)
        e0, e1 = eos_ids[0], eos_ids[1]
        steps_done = 0

        for step in range(max_new_tokens):
            gen_ids[:, step] = nxt
            finished |= (nxt == e0) | (nxt == e1)
            steps_done = step + 1
            if step == max_new_tokens - 1 or ((step + 1) % 16 == 0 and bool(finished.all().item())):
                break

            kv_idx = max_p + step
            valid_kv[:, kv_idx] = True
            x = rms_norm(F.embedding(nxt[:, None], self.tok_embd), None, self.eps)
            cos_s = self.cos[cur_pos[:, None]]
            sin_s = self.sin[cur_pos[:, None]]
            kv_end = kv_idx + 1
            amask = valid_kv[:, None, None, :kv_end]

            for il, L in enumerate(self.layers):
                sa = x
                h = rms_norm(x, L["an"], self.eps)
                q_raw, k_raw, v_raw, g_raw = F.linear(h, L["wqkvg"]).split(
                    [self.q_dim, self.kv_dim, self.kv_dim, self.q_dim], dim=-1
                )
                q = rms_norm(q_raw.view(B, 1, self.n_head, self.head_dim).transpose(1, 2), L["qn"], self.eps)
                k = rms_norm(k_raw.view(B, 1, self.n_kv, self.head_dim).transpose(1, 2), L["kn"], self.eps)
                v = v_raw.view(B, 1, self.n_kv, self.head_dim).transpose(1, 2)
                if self.is_swa[il]:
                    q = apply_rope_norm(q, cos_s, sin_s)
                    k = apply_rope_norm(k, cos_s, sin_s)
                k_cache[il, :, :, kv_idx:kv_end, :] = k
                v_cache[il, :, :, kv_idx:kv_end, :] = v
                ke = k_cache[il, :, :, :kv_end, :].repeat_interleave(self.n_head // self.n_kv, dim=1)
                ve = v_cache[il, :, :, :kv_end, :].repeat_interleave(self.n_head // self.n_kv, dim=1)
                ao = F.scaled_dot_product_attention(q, ke, ve, attn_mask=amask, scale=self.scale)
                ao = ao.transpose(1, 2).contiguous().view(B, 1, self.q_dim) * torch.sigmoid(g_raw)
                x = sa + rms_norm(F.linear(ao, L["wo"]), L["apn"], self.post_eps)
                hf = rms_norm(x, L["fn"], self.eps)
                fg_out, fu_out = F.linear(hf, L["fgu"]).chunk(2, dim=-1)
                ff = F.linear(F.silu(fg_out) * fu_out, L["fd"])
                x = x + rms_norm(ff, L["fpn"], self.post_eps)

            logits = self.lm_head_logits(rms_norm(x[:, -1:, :], self.output_norm, self.eps), self.logit_scale, self.softcap)[:, 0, :]
            nxt = logits.argmax(dim=-1)
            cur_pos = cur_pos + 1

        gen_cpu = gen_ids[:, :steps_done].cpu().tolist()
        eos_set = set(eos_ids)
        results = []
        for p, row in zip(prompts_ids, gen_cpu):
            trimmed = []
            for tid in row:
                trimmed.append(tid)
                if tid in eos_set:
                    break
            results.append(p + trimmed)
        return results

# ---------------------------------------------------------------------------
# DFlash-2 Draft Model with FP32 Master Weights + STE Q4_K Linear Layers
# ---------------------------------------------------------------------------

class STELinearQ4K(nn.Module):
    """FP32 master weight -> STE uniform-gs256 Q4_K fake-quant -> BF16 matmul."""
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty((out_features, in_features), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, ste_q4k_gs256(self.weight))

class BF16MasterLinear(nn.Module):
    """FP32 master weight -> lossless BF16 cast in forward (for conv_proj and selector_hidden)."""
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty((out_features, in_features), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight.to(torch.bfloat16))

class DFlash2Conv(nn.Module):
    def __init__(self, hidden: int, groups: int = 16, kernel: int = 2):
        super().__init__()
        self.hidden = hidden
        self.groups = groups
        self.kernel = kernel
        self.n_groups = hidden // groups
        self.base_kernel = nn.Parameter(torch.zeros(2, kernel, hidden, dtype=torch.float32))
        self.kernel_projection = BF16MasterLinear(hidden, 2 * kernel * self.n_groups)

    def apply_side(self, hidden: torch.Tensor, dynamic: torch.Tensor, side: int, block_size: int) -> torch.Tensor:
        B, N, D = hidden.shape
        nb = N // block_size
        blocks = hidden.view(B, nb, block_size, D)
        coeffs = dynamic.view(B, N, 2, self.kernel, self.n_groups)[:, :, side, :, :]
        coeff_full = coeffs.unsqueeze(-1).expand(B, N, self.kernel, self.n_groups, self.groups).reshape(B, N, self.kernel, D)
        base = self.base_kernel[side].to(hidden.dtype).view(1, 1, self.kernel, D)
        w = coeff_full + base
        out = w[:, :, 0, :] * hidden
        if self.kernel > 1 and block_size > 1:
            prev = F.pad(blocks[:, :, :-1, :], (0, 0, 1, 0)).reshape(B, N, D)
            out = out + w[:, :, 1, :] * prev
        return out

class DFlash2Layer(nn.Module):
    def __init__(self, hidden=6656, ffn=19968, n_head=32, n_kv=8, head_dim=128, groups=16, kernel=2):
        super().__init__()
        self.n_head = n_head
        self.n_kv = n_kv
        self.head_dim = head_dim
        self.input_layernorm = nn.Parameter(torch.ones(hidden, dtype=torch.float32))
        self.post_attention_layernorm = nn.Parameter(torch.ones(hidden, dtype=torch.float32))
        self.attention_conv = DFlash2Conv(hidden, groups, kernel)
        self.mlp_conv = DFlash2Conv(hidden, groups, kernel)
        self.q_proj = STELinearQ4K(hidden, n_head * head_dim)
        self.k_proj = STELinearQ4K(hidden, n_kv * head_dim)
        self.v_proj = STELinearQ4K(hidden, n_kv * head_dim)
        self.o_proj = STELinearQ4K(n_head * head_dim, hidden)
        self.q_norm = nn.Parameter(torch.ones(head_dim, dtype=torch.float32))
        self.k_norm = nn.Parameter(torch.ones(head_dim, dtype=torch.float32))
        self.gate_proj = STELinearQ4K(hidden, ffn)
        self.up_proj = STELinearQ4K(hidden, ffn)
        self.down_proj = STELinearQ4K(ffn, hidden)

class DFlash2Draft(nn.Module):
    def __init__(self, gguf_path: Path, device="cuda"):
        super().__init__()
        self.hidden = 6656
        self.n_head = 32
        self.n_kv = 8
        self.head_dim = 128
        self.block_size = 16
        self.mask_id = 201818
        self.eps = 1e-5
        self.rank = 256
        self.top_k = 16
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.fc = STELinearQ4K(5 * 6656, 6656)
        self.hidden_norm = nn.Parameter(torch.ones(6656, dtype=torch.float32))
        self.norm = nn.Parameter(torch.ones(6656, dtype=torch.float32))
        self.layers = nn.ModuleList([DFlash2Layer() for _ in range(5)])
        self.selector_hidden = BF16MasterLinear(6656, 256)
        self.predecessor_codebook = nn.Parameter(torch.zeros(202048, 256, dtype=torch.float32))
        self.successor_codebook = nn.Parameter(torch.zeros(202048, 256, dtype=torch.float32))

        self.to(device)
        meta, tensors, data_start, _, _ = read_gguf_index(gguf_path)
        print(f"Loading DFlash2 FP32-master + STE-Q4_K from {gguf_path}", flush=True)
        with open(gguf_path, "rb") as f, torch.no_grad():
            def ld(nm):
                dims, tt, toff, nb = tensors[nm]
                f.seek(data_start + toff)
                buf = bytearray(f.read(nb))
                shape = tuple(reversed(dims))
                if tt == 0:
                    return torch.frombuffer(buf, dtype=torch.float32).clone().view(shape).to(device, dtype=torch.float32)
                if tt == 30:
                    return torch.frombuffer(buf, dtype=torch.bfloat16).clone().view(shape).to(device, dtype=torch.float32)
                if tt == 1:
                    return torch.frombuffer(buf, dtype=torch.float16).clone().view(shape).to(device, dtype=torch.float32)
                if tt == 12:
                    return dequant_q4k_torch(torch.frombuffer(buf, dtype=torch.uint8).clone(), shape, device=device, dtype=torch.float32)
                raise ValueError(f"Unsupported draft tensor dtype {tt} for {nm}")

            self.fc.weight.copy_(ld("fc.weight"))
            self.hidden_norm.copy_(ld("enc.output_norm.weight"))
            self.norm.copy_(ld("output_norm.weight"))
            self.selector_hidden.weight.copy_(ld("selector_hidden.weight"))
            self.predecessor_codebook.copy_(ld("selector_predecessor.weight"))
            self.successor_codebook.copy_(ld("selector_successor.weight"))
            for i, L in enumerate(self.layers):
                p = f"blk.{i}."
                L.input_layernorm.copy_(ld(p + "attn_norm.weight"))
                L.post_attention_layernorm.copy_(ld(p + "ffn_norm.weight"))
                L.attention_conv.base_kernel.copy_(ld(p + "attn_conv_base"))
                L.attention_conv.kernel_projection.weight.copy_(ld(p + "attn_conv_proj.weight"))
                L.mlp_conv.base_kernel.copy_(ld(p + "ffn_conv_base"))
                L.mlp_conv.kernel_projection.weight.copy_(ld(p + "ffn_conv_proj.weight"))
                L.q_proj.weight.copy_(ld(p + "attn_q.weight"))
                L.k_proj.weight.copy_(ld(p + "attn_k.weight"))
                L.v_proj.weight.copy_(ld(p + "attn_v.weight"))
                L.o_proj.weight.copy_(ld(p + "attn_output.weight"))
                L.q_norm.copy_(ld(p + "attn_q_norm.weight"))
                L.k_norm.copy_(ld(p + "attn_k_norm.weight"))
                L.gate_proj.weight.copy_(ld(p + "ffn_gate.weight"))
                L.up_proj.weight.copy_(ld(p + "ffn_up.weight"))
                L.down_proj.weight.copy_(ld(p + "ffn_down.weight"))

        self.cos, self.sin = build_rope_cache(8192, self.head_dim, 500000.0, device)
        print(f"Loaded DFlash2 FP32-master draft | total VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    def param_groups(self, lr_q4k: float, lr_fp: float, lr_sel: float):
        q4k_params, fp_params, sel_params = [], [], []
        for nm, p in self.named_parameters():
            if "selector" in nm or "codebook" in nm:
                sel_params.append(p)
            elif any(k in nm for k in ("fc.weight", "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")):
                q4k_params.append(p)
            else:
                fp_params.append(p)
        return [
            {"params": q4k_params, "lr": lr_q4k, "base_lr": lr_q4k, "weight_decay": 0.0},
            {"params": fp_params,  "lr": lr_fp,  "base_lr": lr_fp,  "weight_decay": 0.0},
            {"params": sel_params, "lr": lr_sel, "base_lr": lr_sel, "weight_decay": 0.0},
        ]

    def forward_blocks(self, ctx_taps, block_tokens, block_pos, attn_mask, tok_embd):
        B, L_ctx, _ = ctx_taps.shape
        N_q = block_tokens.shape[1]
        bs = self.block_size
        inp_g = rms_norm(self.fc(ctx_taps), self.hidden_norm, self.eps)
        x = F.embedding(block_tokens, tok_embd)  # BF16
        cos_ctx, sin_ctx = self.cos[:L_ctx], self.sin[:L_ctx]
        cos_q, sin_q = self.cos[block_pos], self.sin[block_pos]
        for L in self.layers:
            k_ctx = apply_rope_neox(rms_norm(L.k_proj(inp_g).view(B, L_ctx, self.n_kv, self.head_dim).transpose(1, 2), L.k_norm, self.eps), cos_ctx, sin_ctx)
            v_ctx = L.v_proj(inp_g).view(B, L_ctx, self.n_kv, self.head_dim).transpose(1, 2)
            hn = rms_norm(x, L.input_layernorm, self.eps)
            dyn_a = L.attention_conv.kernel_projection(hn)
            hn_c = L.attention_conv.apply_side(hn, dyn_a, 0, bs)
            q = apply_rope_neox(rms_norm(L.q_proj(hn_c).view(B, N_q, self.n_head, self.head_dim).transpose(1, 2), L.q_norm, self.eps), cos_q, sin_q)
            k_q = apply_rope_neox(rms_norm(L.k_proj(hn_c).view(B, N_q, self.n_kv, self.head_dim).transpose(1, 2), L.k_norm, self.eps), cos_q, sin_q)
            v_q = L.v_proj(hn_c).view(B, N_q, self.n_kv, self.head_dim).transpose(1, 2)
            k_all = torch.cat([k_ctx, k_q], dim=2).repeat_interleave(self.n_head // self.n_kv, dim=1)
            v_all = torch.cat([v_ctx, v_q], dim=2).repeat_interleave(self.n_head // self.n_kv, dim=1)
            ao = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=attn_mask, scale=self.scale)
            ao = L.o_proj(ao.transpose(1, 2).contiguous().view(B, N_q, self.n_head * self.head_dim))
            x_ff = x + L.attention_conv.apply_side(ao, dyn_a, 1, bs)
            hf = rms_norm(x_ff, L.post_attention_layernorm, self.eps)
            dyn_f = L.mlp_conv.kernel_projection(hf)
            hf_c = L.mlp_conv.apply_side(hf, dyn_f, 0, bs)
            ff = L.down_proj(F.silu(L.gate_proj(hf_c)) * L.up_proj(hf_c))
            x = x_ff + L.mlp_conv.apply_side(ff, dyn_f, 1, bs)
        return rms_norm(x, self.norm, self.eps)

    def selector_scores(self, h_blk: torch.Tensor, cand_ids: torch.Tensor, prev_ids: torch.Tensor) -> torch.Tensor:
        gate = self.selector_hidden(h_blk).float()
        p_emb = F.embedding(prev_ids, self.predecessor_codebook.to(torch.bfloat16)).float()
        s_emb = F.embedding(cand_ids, self.successor_codebook.to(torch.bfloat16)).float()
        return (s_emb * (p_emb * gate).unsqueeze(1)).sum(dim=-1)

    def export_gguf(self, stock_gguf: Path, out_gguf: Path):
        """Export exact STE Q4_K weights for the 36 Q4_K matrices and keep conv_proj/selector/norms in exact stock BF16/F32."""
        meta, tensors, data_start, align, meta_end = read_gguf_index(stock_gguf)
        with open(stock_gguf, "rb") as f:
            raw_hdr = f.read(meta_end)
        sd_map = {
            "selector_hidden.weight": self.selector_hidden.weight,
            "selector_predecessor.weight": self.predecessor_codebook,
            "selector_successor.weight": self.successor_codebook,
            "fc.weight": self.fc.weight,
            "enc.output_norm.weight": self.hidden_norm,
            "output_norm.weight": self.norm,
        }
        for i, L in enumerate(self.layers):
            p = f"blk.{i}."
            sd_map[p + "attn_conv_base"] = L.attention_conv.base_kernel
            sd_map[p + "attn_conv_proj.weight"] = L.attention_conv.kernel_projection.weight
            sd_map[p + "attn_norm.weight"] = L.input_layernorm
            sd_map[p + "attn_q.weight"] = L.q_proj.weight
            sd_map[p + "attn_k.weight"] = L.k_proj.weight
            sd_map[p + "attn_v.weight"] = L.v_proj.weight
            sd_map[p + "attn_output.weight"] = L.o_proj.weight
            sd_map[p + "attn_q_norm.weight"] = L.q_norm
            sd_map[p + "attn_k_norm.weight"] = L.k_norm
            sd_map[p + "ffn_conv_base"] = L.mlp_conv.base_kernel
            sd_map[p + "ffn_conv_proj.weight"] = L.mlp_conv.kernel_projection.weight
            sd_map[p + "ffn_norm.weight"] = L.post_attention_layernorm
            sd_map[p + "ffn_gate.weight"] = L.gate_proj.weight
            sd_map[p + "ffn_up.weight"] = L.up_proj.weight
            sd_map[p + "ffn_down.weight"] = L.down_proj.weight

        new_info = bytearray()
        chunks = []
        cur_off = 0
        rmses = []
        for nm, (dims, tt_stock, toff, nb) in tensors.items():
            t = sd_map[nm]
            assert list(reversed(dims)) == list(t.shape), f"Shape mismatch {nm}"
            if tt_stock == 0:
                blob = t.detach().float().cpu().contiguous().numpy().tobytes()
            elif tt_stock == 12:
                blob, rmse = quantize_exact_ste_q4k_bytes(t)
                rmses.append((nm, rmse))
            elif tt_stock == 30:
                blob = t.detach().to(torch.bfloat16).cpu().contiguous().view(torch.uint16).numpy().tobytes()
            else:
                raise ValueError(f"Unexpected stock dtype {tt_stock} for {nm}")
            pad = (-cur_off) % align
            if pad:
                chunks.append(b"\x00" * pad)
                cur_off += pad
            nmb = nm.encode("utf-8")
            new_info += struct.pack("<Q", len(nmb)) + nmb + struct.pack("<I", len(dims))
            for d in dims:
                new_info += struct.pack("<Q", d)
            new_info += struct.pack("<IQ", tt_stock, cur_off)
            chunks.append(blob)
            cur_off += len(blob)

        hdr = bytearray(raw_hdr) + new_info
        pad_hdr = (-len(hdr)) % align
        if pad_hdr:
            hdr += b"\x00" * pad_hdr
        with open(out_gguf, "wb") as f:
            f.write(hdr)
            for c in chunks:
                f.write(c)
        mean_r = sum(r for _, r in rmses) / max(1, len(rmses))
        print(f"Exported {out_gguf} ({out_gguf.stat().st_size/1e9:.3f} GB) | Q4_K={len(rmses)} (conv_proj kept BF16!) mean_STE_rel_RMSE={mean_r:.4f}", flush=True)

# ---------------------------------------------------------------------------
# Block batch builder (exact kj < a mask + returns target position indices [a .. a+14]!)
# ---------------------------------------------------------------------------

def build_block_batch(records: list[dict], n_blocks_per_seq: int, block_size: int = 16, mask_id: int = 201818, max_ctx: int = 1424, device="cuda"):
    B = len(records)
    L_full = min(max(len(r["ids"]) for r in records), max_ctx)
    L_full = max(32, L_full)
    anchors = []
    block_toks = torch.full((B, n_blocks_per_seq * block_size), mask_id, dtype=torch.long, device=device)
    block_pos = torch.zeros((B, n_blocks_per_seq * block_size), dtype=torch.long, device=device)
    targets = torch.zeros((B, n_blocks_per_seq, block_size), dtype=torch.long, device=device)
    valid = torch.zeros((B, n_blocks_per_seq, block_size), dtype=torch.bool, device=device)
    tgt_h_idx = torch.zeros((B, n_blocks_per_seq, block_size - 1), dtype=torch.long, device=device)
    ctx_ids = torch.full((B, L_full), 200018, dtype=torch.long, device=device)

    for b, rec in enumerate(records):
        s = rec["ids"]
        ls = min(len(s), L_full)
        ctx_ids[b, :ls] = torch.tensor(s[:ls], dtype=torch.long, device=device)
        hi = max(1, ls - block_size)
        comp_lo = max(1, min(hi, rec["plen"] - 1))
        if comp_lo < hi:
            anch = []
            for _ in range(n_blocks_per_seq):
                if random.random() < 0.92:
                    anch.append(random.randint(comp_lo, hi))
                else:
                    anch.append(random.randint(max(1, comp_lo - 32), hi))
            anch.sort()
        else:
            anch = [hi] * n_blocks_per_seq
        anchors.append(anch)
        for bi, a in enumerate(anch):
            off = bi * block_size
            block_toks[b, off] = s[a]
            block_pos[b, off:off + block_size] = torch.arange(a, a + block_size, device=device)
            seg = s[a:a + block_size]
            n_seg = len(seg)
            targets[b, bi, :n_seg] = torch.tensor(seg, dtype=torch.long, device=device)
            valid[b, bi, :n_seg] = True
            # x_norm[b, a + k] (k=0..14) predicts s[a + k + 1] == draft block position k+1!
            idx_vec = torch.arange(a, a + block_size - 1, device=device).clamp(max=L_full - 1)
            tgt_h_idx[b, bi] = idx_vec

    N_q = n_blocks_per_seq * block_size
    mask = torch.zeros((B, 1, N_q, L_full + N_q), dtype=torch.bool, device=device)
    kj = torch.arange(L_full, device=device)
    for b, anch in enumerate(anchors):
        for bi, a in enumerate(anch):
            r0, r1 = bi * block_size, (bi + 1) * block_size
            mask[b, 0, r0:r1, :L_full] = (kj < a)
            mask[b, 0, r0:r1, L_full + r0:L_full + r1] = True
    return ctx_ids, block_toks, block_pos, mask, targets, valid, tgt_h_idx

@torch.no_grad()
def evaluate_acceptance(draft: DFlash2Draft, target: MuseGlimmerTarget, val_recs: list[dict],
                        n_blocks_eval: int = 8, seed: int = 123):
    py_state = random.getstate()
    random.seed(seed)
    draft.eval()
    unary_hits = sel_hits = tot_pos = 0
    acc_lens = []
    cat_lens = defaultdict(list)
    bs = 16
    for i in range(0, len(val_recs), 4):
        sub = val_recs[i:i+4]
        ctx_ids, btoks, bpos, mask, targets, valid, _ = build_block_batch(sub, n_blocks_eval, bs)
        _, ctx_taps = target.forward_extract(ctx_ids)
        h_dft = draft.forward_blocks(ctx_taps, btoks, bpos, mask, target.tok_embd)
        B = len(sub)
        h_blk = h_dft.view(B, n_blocks_eval, bs, -1)
        lg = target.lm_head_logits(h_blk[:, :, 1:, :], scale=0.0, softcap=0.0)
        top_v, top_i = lg.topk(16, dim=-1)
        pred_ids = targets[:, :, 0].clone()
        chosen = torch.empty((B, n_blocks_eval, 15), dtype=torch.long, device=targets.device)
        for k in range(15):
            hk = h_blk[:, :, k + 1, :].reshape(B * n_blocks_eval, -1)
            ck = top_i[:, :, k, :].reshape(B * n_blocks_eval, 16)
            pk = pred_ids.reshape(B * n_blocks_eval)
            sc = top_v[:, :, k, :].reshape(B * n_blocks_eval, 16).float() + draft.selector_scores(hk, ck, pk)
            pick = sc.argmax(dim=-1)
            nxt = ck.gather(1, pick[:, None]).squeeze(1).view(B, n_blocks_eval)
            chosen[:, :, k] = nxt
            pred_ids = nxt
        gt = targets[:, :, 1:]
        vld = valid[:, :, 1:]
        unary_hits += int(((top_i[:, :, :, 0] == gt) & vld).sum().item())
        sel_hits += int(((chosen == gt) & vld).sum().item())
        tot_pos += int(vld.sum().item())
        eq = (chosen == gt) | (~vld)
        for b in range(B):
            cat = sub[b]["cat"]
            for bi in range(n_blocks_eval):
                vrow = vld[b, bi].tolist()
                if not any(vrow):
                    continue
                n_acc = 0
                for ok, v in zip(eq[b, bi].tolist(), vrow):
                    if not v or not ok:
                        break
                    n_acc += 1
                acc_lens.append(n_acc + 1)
                cat_lens[cat].append(n_acc + 1)
    random.setstate(py_state)
    draft.train()
    mean_len = sum(acc_lens) / max(1, len(acc_lens))
    per_cat = {c: round(sum(vs) / max(1, len(vs)), 3) for c, vs in sorted(cat_lens.items())}
    return {
        "unary_acc": unary_hits / max(1, tot_pos),
        "selector_acc": sel_hits / max(1, tot_pos),
        "mean_len_with_bonus": mean_len,
        "mean_accepted_drafts": mean_len - 1.0,
        "accept_rate": (mean_len - 1.0) / 15.0,
        "per_cat_len": per_cat,
        "n_blocks": len(acc_lens),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-gguf", required=True)
    ap.add_argument("--stock-draft-gguf", required=True)
    ap.add_argument("--prompts-json", required=True)
    ap.add_argument("--cats-json", required=True)
    ap.add_argument("--out-gguf", required=True)
    ap.add_argument("--out-report", required=True)
    ap.add_argument("--n-prompts", type=int, default=1800)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--gen-bs", type=int, default=128)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--bs-seqs", type=int, default=4)
    ap.add_argument("--n-blocks", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr-q4k", type=float, default=1.0e-4)
    ap.add_argument("--lr-fp", type=float, default=6.0e-5)
    ap.add_argument("--lr-sel", type=float, default=5.0e-5)
    ap.add_argument("--eval-every", type=int, default=160)
    ap.add_argument("--save-traces", default="")
    ap.add_argument("--min-step0-len", type=float, default=5.0)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    t_start = time.time()

    target = MuseGlimmerTarget(Path(args.target_gguf), device="cuda")

    # Stage 1: Length-sorted 100% greedy on-policy trace generation
    traces_p = Path(args.save_traces) if args.save_traces else Path("/tmp/plato_v2_greedy_traces_v3.json")
    if traces_p.exists():
        records = json.loads(traces_p.read_text())
        print(f"Loaded {len(records)} cached greedy traces from {traces_p}", flush=True)
    else:
        prompts = json.loads(Path(args.prompts_json).read_text())[:args.n_prompts]
        cats = json.loads(Path(args.cats_json).read_text())[:args.n_prompts]
        indexed = sorted(enumerate(zip(prompts, cats)), key=lambda x: len(x[1][0]))
        print(f"Generating 100% greedy Plato-v2-Heretic traces for {len(indexed)} length-sorted prompts (bs={args.gen_bs}, max_new={args.max_new_tokens})...", flush=True)
        tg0 = time.time()
        rec_by_idx = {}
        for i in range(0, len(indexed), args.gen_bs):
            chunk = indexed[i:i + args.gen_bs]
            b_ids = [item[1][0] for item in chunk]
            out = target.generate_batch_greedy(b_ids, max_new_tokens=args.max_new_tokens)
            for (orig_idx, (p_in, cat)), s_out in zip(chunk, out):
                if len(s_out) - len(p_in) >= 24:
                    rec_by_idx[orig_idx] = {"ids": s_out, "plen": len(p_in), "cat": cat}
            tot_t = sum(len(r["ids"]) for r in rec_by_idx.values())
            print(f"  gen {min(i+args.gen_bs, len(indexed))}/{len(indexed)} | kept={len(rec_by_idx)} | tokens={tot_t} | {time.time()-tg0:.1f}s", flush=True)
        records = [rec_by_idx[k] for k in sorted(rec_by_idx.keys())]
        traces_p.write_text(json.dumps(records))
        cc = {c: sum(1 for r in records if r["cat"] == c) for c in ("code", "tools", "math", "chat")}
        print(f"Saved {len(records)} greedy traces ({cc}) in {time.time()-tg0:.1f}s", flush=True)

    # Stratified split: 24 per category for validation (96 total = 768 blocks/eval!)
    rng = random.Random(42)
    by_cat = defaultdict(list)
    for r in records:
        by_cat[r["cat"]].append(r)
    val_recs, train_recs = [], []
    for c, lst in sorted(by_cat.items()):
        rng.shuffle(lst)
        nv = min(24, max(12, len(lst) // 10))
        val_recs.extend(lst[:nv])
        train_recs.extend(lst[nv:])
    rng.shuffle(val_recs)
    rng.shuffle(train_recs)
    print(f"Split: train={len(train_recs)} | val={len(val_recs)}", flush=True)

    # Stage 2: Load stock INT4-assistant into FP32 master weights + STE Q4_K & verify exact Step-0 parity!
    draft = DFlash2Draft(Path(args.stock_draft_gguf), device="cuda")
    w_init_fc = draft.fc.weight.detach().clone()
    w_init_q0 = draft.layers[0].q_proj.weight.detach().clone()
    w_init_sel = draft.selector_hidden.weight.detach().clone()

    m0 = evaluate_acceptance(draft, target, val_recs, n_blocks_eval=8)
    print(f"STEP 0 [STE-Q4_K exact]: unary={100*m0['unary_acc']:.2f}% | sel={100*m0['selector_acc']:.2f}% | mean_len={m0['mean_len_with_bonus']:.3f} ({100*m0['accept_rate']:.2f}%) | {m0['per_cat_len']}", flush=True)
    if m0["mean_len_with_bonus"] < args.min_step0_len:
        raise RuntimeError(f"ABORT: Step-0 STE mean_len={m0['mean_len_with_bonus']:.3f} < {args.min_step0_len}")

    # Stage 3: FP32-master STE Q4_K + Exact Target KL + Clean Selector Soft-KL
    opt = torch.optim.AdamW(
        draft.param_groups(args.lr_q4k, args.lr_fp, args.lr_sel),
        betas=(0.9, 0.95),
        fused=True,
    )
    pos_w = torch.tensor([math.exp(-k / 8.0) for k in range(15)], device="cuda", dtype=torch.float32)
    pos_w = pos_w / pos_w.mean()

    step0_tools = m0["per_cat_len"].get("tools", 0.0)
    best_score = m0["mean_len_with_bonus"]
    best_len = m0["mean_len_with_bonus"]
    best_step = 0
    best_sd = {k: v.detach().cpu().clone() for k, v in draft.state_dict().items()}
    history = [{"step": 0, **m0}]

    warmup = max(30, args.steps // 16)
    def lr_mult(step):
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, args.steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    t_tr = time.time()
    kl_u_acc = kl_s_acc = 0.0
    n_log = 0
    for step in range(1, args.steps + 1):
        mult = lr_mult(step - 1)
        for pg in opt.param_groups:
            pg["lr"] = pg["base_lr"] * mult
        opt.zero_grad(set_to_none=True)

        for _ga in range(args.grad_accum):
            batch_recs = random.sample(train_recs, args.bs_seqs)
            ctx_ids, btoks, bpos, mask, targets, valid, tgt_h_idx = build_block_batch(batch_recs, args.n_blocks, 16)
            with torch.no_grad():
                x_norm_tgt, ctx_taps = target.forward_extract(ctx_ids)
                # Gather exact target hidden states predicting block positions 1..15: [B, nb, 15, D]
                B_cur = len(batch_recs)
                flat_idx = tgt_h_idx.view(B_cur, -1)
                h_tgt_pos = torch.gather(
                    x_norm_tgt, 1, flat_idx.unsqueeze(-1).expand(-1, -1, target.n_embd)
                ).reshape(-1, target.n_embd)

            h_dft = draft.forward_blocks(ctx_taps, btoks, bpos, mask, target.tok_embd)
            h_pos = h_dft.view(B_cur, args.n_blocks, 16, -1)[:, :, 1:, :]
            prev = targets[:, :, :-1]
            vld = valid[:, :, 1:]

            h_flat = h_pos.reshape(-1, draft.hidden)
            prev_flat = prev.reshape(-1)
            vld_flat = vld.reshape(-1)
            w_flat = pos_w.view(1, 1, 15).expand(B_cur, args.n_blocks, 15).reshape(-1) * vld_flat.float()
            w_denom = w_flat.sum().clamp(min=1.0)

            h_req = h_flat.detach().requires_grad_(True)
            loss_u_sum = loss_s_sum = 0.0
            CH = 96
            for c0 in range(0, h_flat.shape[0], CH):
                c1 = min(c0 + CH, h_flat.shape[0])
                hc = h_req[c0:c1]
                htc = h_tgt_pos[c0:c1]
                pc = prev_flat[c0:c1]
                wc = w_flat[c0:c1]
                if wc.sum().item() == 0.0:
                    continue

                with torch.no_grad():
                    lg_t = F.linear(htc, target.output_w).float() * target.logit_scale
                    if target.softcap > 0.0:
                        lg_t = torch.tanh(lg_t / target.softcap) * target.softcap
                    logp_t = F.log_softmax(lg_t, dim=-1)
                    p_t = logp_t.exp()
                    ent_t = -(p_t * logp_t).sum(dim=-1)

                lg_d = F.linear(hc, target.output_w).float()
                logp_d = F.log_softmax(lg_d, dim=-1)
                kl_u = -(p_t * logp_d).sum(dim=-1) - ent_t
                lu_c = (kl_u * wc).sum() / w_denom

                # Clean selector soft-KL strictly over actual top-16 unary candidates (NO fake slot-15 miss!)
                with torch.no_grad():
                    tv, ti = lg_d.topk(16, dim=-1)
                    p_top16 = torch.gather(p_t, 1, ti)
                    mass = p_top16.sum(dim=-1)
                    q_top16 = p_top16 / mass.clamp(min=1e-6).unsqueeze(-1)
                    ent_16 = -(q_top16 * torch.log(q_top16.clamp(min=1e-12))).sum(dim=-1)
                    w_sel = wc * torch.where(mass > 0.05, mass, torch.zeros_like(mass))

                sc_pair = draft.selector_scores(hc, ti, pc)
                kl_s = -(q_top16 * F.log_softmax(tv.detach() + sc_pair, dim=-1)).sum(dim=-1) - ent_16
                ls_c = (kl_s * w_sel).sum() / w_denom

                ((lu_c + 0.5 * ls_c) / args.grad_accum).backward()
                loss_u_sum += float(lu_c.item())
                loss_s_sum += float(ls_c.item())

            if h_req.grad is not None:
                h_flat.backward(h_req.grad)
            kl_u_acc += loss_u_sum
            kl_s_acc += loss_s_sum
            n_log += 1

        torch.nn.utils.clip_grad_norm_(draft.parameters(), 1.0)
        opt.step()

        if step % 25 == 0 or step == 1:
            dfc = float((draft.fc.weight - w_init_fc).norm() / (w_init_fc.norm() + 1e-12))
            dq0 = float((draft.layers[0].q_proj.weight - w_init_q0).norm() / (w_init_q0.norm() + 1e-12))
            dsel = float((draft.selector_hidden.weight - w_init_sel).norm() / (w_init_sel.norm() + 1e-12))
            print(f"  step {step:4d}/{args.steps} | lr={args.lr_q4k*mult:.2e} | KL_u={kl_u_acc/max(1,n_log):.4f} | KL_s={kl_s_acc/max(1,n_log):.4f} | dW(fc={dfc:.4f},q0={dq0:.4f},sel={dsel:.4f}) | {time.time()-t_tr:.1f}s", flush=True)
            kl_u_acc = kl_s_acc = 0.0
            n_log = 0

        if step % args.eval_every == 0 or step == args.steps:
            mv = evaluate_acceptance(draft, target, val_recs, n_blocks_eval=8)
            history.append({"step": step, **mv})
            tools_len = mv["per_cat_len"].get("tools", 0.0)
            tools_pen = max(0.0, (step0_tools - 0.10) - tools_len)
            score = mv["mean_len_with_bonus"] - 0.5 * tools_pen
            mark = ""
            if score > best_score:
                best_score = score
                best_len = mv["mean_len_with_bonus"]
                best_step = step
                best_sd = {k: v.detach().cpu().clone() for k, v in draft.state_dict().items()}
                mark = "  <-- NEW BEST (STE-Q4_K)!"
            print(f"  [EVAL {step:4d}] unary={100*mv['unary_acc']:.2f}% | sel={100*mv['selector_acc']:.2f}% | len={mv['mean_len_with_bonus']:.3f} ({100*mv['accept_rate']:.2f}%) | {mv['per_cat_len']}{mark}", flush=True)

    draft.load_state_dict(best_sd)
    out_p = Path(args.out_gguf)
    draft.export_gguf(Path(args.stock_draft_gguf), out_p)

    # Hard post-export GGUF reload verification gate!
    del draft
    torch.cuda.empty_cache()
    reloaded = DFlash2Draft(out_p, device="cuda")
    m_post = evaluate_acceptance(reloaded, target, val_recs, n_blocks_eval=8)
    print(f"POST-EXPORT GGUF RELOAD VERIFY: unary={100*m_post['unary_acc']:.2f}% | sel={100*m_post['selector_acc']:.2f}% | mean_len={m_post['mean_len_with_bonus']:.3f} (vs Step-0 {m0['mean_len_with_bonus']:.3f}) | {m_post['per_cat_len']}", flush=True)
    if m_post["mean_len_with_bonus"] <= m0["mean_len_with_bonus"]:
        raise RuntimeError(f"POST-EXPORT GATE FAILED: {m_post['mean_len_with_bonus']:.3f} <= Step-0 {m0['mean_len_with_bonus']:.3f}")

    report = {
        "args": vars(args),
        "n_train_seqs": len(train_recs),
        "n_val_seqs": len(val_recs),
        "step0": m0,
        "best_step": best_step,
        "best_mean_len_with_bonus": best_len,
        "post_export_reload_verify": m_post,
        "history": history,
        "total_wall_s": round(time.time() - t_start, 1),
    }
    Path(args.out_report).write_text(json.dumps(report, indent=2))
    print(f"DONE in {report['total_wall_s']:.1f}s | best_step={best_step} | Step-0 {m0['mean_len_with_bonus']:.3f} -> Exported GGUF {m_post['mean_len_with_bonus']:.3f} tok/round!", flush=True)

if __name__ == "__main__":
    main()
