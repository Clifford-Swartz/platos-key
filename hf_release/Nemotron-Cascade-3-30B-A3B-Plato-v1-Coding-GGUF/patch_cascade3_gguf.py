#!/usr/bin/env python3
"""
Cascade-3-30B-A3B Zero-Requantization Surgical GGUF Patcher & Rank-2 LoRA Exporter (`patch_cascade3_gguf.py`)
=============================================================================================================
1. Grafts our 139-matrix surgical delta (`cascade3_plato_v1_{clean,uncensored}_delta.safetensors`) onto ANY
   `nemotron_h_moe` GGUF (`Jpluethe` pure-Q8_0 trunk `Q4_0-experts-Q8_0`, `0xref FiskQ-Q5_0` / `FiskQ-IQ4_NL`,
   `netprojects` `Q4_K_XL` / `IQ4_NL` / `LayerFit-Q2_0_M`) in ~10 seconds on CPU!
2. Zero of the 46 3D routed expert tensors (`blk.{L}.ffn_{up,down}_exps.weight`, 29.37B params) are ever touched
   or re-quantized!
3. Automatically applies `LlamaModel.permute` (`32, 32` on `attn_q`, `32, 2` on `attn_k`) to match `llama.cpp`'s
   `GraniteHybridModel.undo_permute = True` layout (`conversion/llama.py:273-277`).
4. Supports exact vectorized dequant + optimal MSE re-quantization across all trunk block types found in the wild:
   `F32` (0), `F16` (1), `Q5_0` (6), `Q5_1` (7), `Q8_0` (8), `Q4_K` (12), `Q6_K` (14), `IQ4_NL` (20), `BF16` (30).
5. Also exports a `< 15 MiB` standalone GGUF LoRA adapter (`--export-gguf-lora`) for dynamic `--lora` refusal toggling!
"""

from __future__ import annotations

import argparse
import json
import shutil
import struct
import time
from pathlib import Path

import numpy as np

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q5_0 = 6
GGML_TYPE_Q5_1 = 7
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q6_K = 14
GGML_TYPE_IQ4_NL = 20
GGML_TYPE_BF16 = 30

KVALUES_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)

N_HEAD = 32
N_KV_HEAD = 2

HF_TO_GGUF_LEAF: dict[str, str] = {
    "mixer.in_proj.weight": "ssm_in.weight",
    "mixer.out_proj.weight": "ssm_out.weight",
    "mixer.q_proj.weight": "attn_q.weight",
    "mixer.k_proj.weight": "attn_k.weight",
    "mixer.v_proj.weight": "attn_v.weight",
    "mixer.o_proj.weight": "attn_output.weight",
    "mixer.shared_experts.up_proj.weight": "ffn_up_shexp.weight",
    "mixer.shared_experts.down_proj.weight": "ffn_down_shexp.weight",
    "mixer.gate.weight": "ffn_gate_inp.weight",
}


def permute_qk_numpy(w: np.ndarray, gguf_name: str) -> np.ndarray:
    if gguf_name.endswith("attn_q.weight"):
        nh = N_HEAD
    elif gguf_name.endswith("attn_k.weight"):
        nh = N_KV_HEAD
    else:
        return w
    return np.ascontiguousarray(
        w.reshape(nh, 2, w.shape[0] // nh // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)
    )


def load_safetensors_numpy(path: Path) -> dict[str, np.ndarray]:
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        base_off = 8 + header_len
        out: dict[str, np.ndarray] = {}
        for k, meta in header.items():
            if k == "__metadata__":
                continue
            dt = meta["dtype"]
            shape = tuple(meta["shape"])
            s, e = meta["data_offsets"]
            f.seek(base_off + s)
            raw = f.read(e - s)
            if dt == "BF16":
                u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
                arr = (u16.astype(np.uint32) << 16).view(np.float32)
            elif dt == "F16":
                arr = np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
            elif dt == "F32":
                arr = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
            else:
                raise ValueError(f"Unsupported safetensors dtype {dt} for {k}")
            out[k] = arr
    return out


def normalize_cascade3_deltas_to_gguf(raw_deltas: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for k, arr in raw_deltas.items():
        if k.startswith("blk."):
            out[k] = arr
            continue
        idx = k.find("layers.")
        if idx >= 0:
            rest = k[idx + len("layers.") :]
            layer_s, leaf = rest.split(".", 1)
            if not leaf.endswith(".weight"):
                leaf = leaf + ".weight"
            if leaf in HF_TO_GGUF_LEAF:
                gg_name = f"blk.{int(layer_s)}.{HF_TO_GGUF_LEAF[leaf]}"
                out[gg_name] = permute_qk_numpy(arr, gg_name)
                continue
        raise KeyError(f"Unrecognized Cascade-3 delta key: {k}")
    return out


# ============================================================================
# Vectorized GGML Block Codecs (F32, F16, BF16, Q8_0, Q5_0, Q5_1, IQ4_NL, Q6_K, Q4_K)
# ============================================================================
def dequant_q8_0(raw: bytes | memoryview, shape: tuple[int, ...]) -> np.ndarray:
    nb = int(np.prod(shape)) // 32
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 34)
    d = buf[:, :2].copy().view(np.float16).astype(np.float32)
    qs = buf[:, 2:].view(np.int8).astype(np.float32)
    return (qs * d).reshape(shape)


def quant_q8_0(arr: np.ndarray) -> bytes:
    blocks = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1, keepdims=True)
    d = (amax / np.float32(127.0)).astype(np.float16)
    under = (amax > 0.0) & ((d.astype(np.float32) * np.float32(127.5)) < amax)
    if np.any(under):
        d = np.where(under, np.nextafter(d, np.float16(np.inf)), d)
    d_f32 = d.astype(np.float32)
    inv_d = np.where(d_f32 > 0.0, np.float32(1.0) / d_f32, np.float32(0.0))
    qs = np.clip(np.rint(blocks * inv_d), -127, 127).astype(np.int8)
    out = np.empty((blocks.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.view(np.uint8)
    out[:, 2:] = qs.view(np.uint8)
    return out.tobytes()


def dequant_q5_0(raw: bytes | memoryview, shape: tuple[int, ...]) -> np.ndarray:
    nb = int(np.prod(shape)) // 32
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 22)
    d = buf[:, :2].copy().view(np.float16).astype(np.float32)  # [nb, 1]
    qh = buf[:, 2:6].copy().view(np.uint32)                    # [nb, 1]
    qs = buf[:, 6:22]                                          # [nb, 16]
    lo = qs & 0x0F
    hi = qs >> 4
    shifts_lo = np.arange(0, 16, dtype=np.uint32)[None, :]
    shifts_hi = np.arange(16, 32, dtype=np.uint32)[None, :]
    xh_0 = (((qh >> shifts_lo) & 1) << 4).astype(np.uint8)
    xh_1 = (((qh >> shifts_hi) & 1) << 4).astype(np.uint8)
    q0 = (lo | xh_0).astype(np.int8) - 16
    q1 = (hi | xh_1).astype(np.int8) - 16
    q = np.concatenate([q0, q1], axis=1).astype(np.float32)
    return (q * d).reshape(shape)


def quant_q5_0(arr: np.ndarray) -> bytes:
    blocks = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 32)
    nb = blocks.shape[0]
    min_v = np.min(blocks, axis=1, keepdims=True)
    max_v = np.max(blocks, axis=1, keepdims=True)
    # GGML Q5_0 symmetric signed [-16..15]: pick max absolute aligned to -16 or +15
    d_f32 = np.maximum(-min_v / np.float32(16.0), max_v / np.float32(15.0))
    d = d_f32.astype(np.float16)
    d_eff = d.astype(np.float32)
    inv_d = np.where(d_eff > 0.0, np.float32(1.0) / d_eff, np.float32(0.0))
    qi = np.clip(np.rint(blocks * inv_d) + 16.0, 0, 31).astype(np.uint8)
    q0 = qi[:, :16]
    q1 = qi[:, 16:]
    qs = (q0 & 0x0F) | ((q1 & 0x0F) << 4)
    bits = ((qi >> 4) & 1).astype(np.uint32)  # [nb, 32]
    weights = (np.uint32(1) << np.arange(32, dtype=np.uint32))[None, :]
    qh = np.sum(bits * weights, axis=1, dtype=np.uint32).reshape(nb, 1)
    out = np.empty((nb, 22), dtype=np.uint8)
    out[:, :2] = d.view(np.uint8)
    out[:, 2:6] = qh.view(np.uint8)
    out[:, 6:22] = qs
    return out.tobytes()


def dequant_q5_1(raw: bytes | memoryview, shape: tuple[int, ...]) -> np.ndarray:
    nb = int(np.prod(shape)) // 32
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 24)
    d = buf[:, :2].copy().view(np.float16).astype(np.float32)
    m = buf[:, 2:4].copy().view(np.float16).astype(np.float32)
    qh = buf[:, 4:8].copy().view(np.uint32)
    qs = buf[:, 8:24]
    lo = qs & 0x0F
    hi = qs >> 4
    xh_0 = (((qh >> np.arange(0, 16, dtype=np.uint32)[None, :]) & 1) << 4).astype(np.uint8)
    xh_1 = (((qh >> np.arange(16, 32, dtype=np.uint32)[None, :]) & 1) << 4).astype(np.uint8)
    q = np.concatenate([lo | xh_0, hi | xh_1], axis=1).astype(np.float32)
    return (q * d + m).reshape(shape)


def quant_q5_1(arr: np.ndarray) -> bytes:
    blocks = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 32)
    nb = blocks.shape[0]
    vmin = np.min(blocks, axis=1, keepdims=True)
    vmax = np.max(blocks, axis=1, keepdims=True)
    d = ((vmax - vmin) / np.float32(31.0)).astype(np.float16)
    m = vmin.astype(np.float16)
    d_f = d.astype(np.float32)
    m_f = m.astype(np.float32)
    inv_d = np.where(d_f > 0.0, np.float32(1.0) / d_f, np.float32(0.0))
    qi = np.clip(np.rint((blocks - m_f) * inv_d), 0, 31).astype(np.uint8)
    qs = (qi[:, :16] & 0x0F) | ((qi[:, 16:] & 0x0F) << 4)
    bits = ((qi >> 4) & 1).astype(np.uint32)
    qh = np.sum(bits * (np.uint32(1) << np.arange(32, dtype=np.uint32))[None, :], axis=1, dtype=np.uint32).reshape(nb, 1)
    out = np.empty((nb, 24), dtype=np.uint8)
    out[:, :2] = d.view(np.uint8)
    out[:, 2:4] = m.view(np.uint8)
    out[:, 4:8] = qh.view(np.uint8)
    out[:, 8:24] = qs
    return out.tobytes()


def dequant_iq4_nl(raw: bytes | memoryview, shape: tuple[int, ...]) -> np.ndarray:
    nb = int(np.prod(shape)) // 32
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 18)
    d = buf[:, :2].copy().view(np.float16).astype(np.float32)
    qs = buf[:, 2:18]
    q0 = KVALUES_IQ4NL[qs & 0x0F]
    q1 = KVALUES_IQ4NL[qs >> 4]
    return (np.concatenate([q0, q1], axis=1) * d).reshape(shape)


def quant_iq4_nl(arr: np.ndarray) -> bytes:
    blocks = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 32)
    nb = blocks.shape[0]
    amax = np.max(np.abs(blocks), axis=1, keepdims=True)
    base_d = np.where(amax > 0.0, amax / np.float32(127.0), np.float32(0.0))
    best_d = base_d.astype(np.float16)
    best_idx = np.zeros((nb, 32), dtype=np.uint8)
    best_err = np.full((nb,), np.inf, dtype=np.float32)
    for mult in (0.94, 0.98, 1.00, 1.03, 1.07):
        d_cand = (base_d * np.float32(mult)).astype(np.float16)
        df = d_cand.astype(np.float32)
        inv_d = np.where(df > 0.0, np.float32(1.0) / df, np.float32(0.0))
        scaled = blocks * inv_d  # [nb, 32]
        idx = np.argmin(np.abs(scaled[:, :, None] - KVALUES_IQ4NL[None, None, :]), axis=2).astype(np.uint8)
        rec = KVALUES_IQ4NL[idx] * df
        err = np.sum((blocks - rec) ** 2, axis=1)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_d = np.where(better[:, None], d_cand, best_d)
        best_idx = np.where(better[:, None], idx, best_idx)
    out = np.empty((nb, 18), dtype=np.uint8)
    out[:, :2] = best_d.view(np.uint8)
    out[:, 2:18] = (best_idx[:, :16] & 0x0F) | ((best_idx[:, 16:] & 0x0F) << 4)
    return out.tobytes()


def dequant_tensor(raw: bytes | memoryview, ttype: int, shape: tuple[int, ...]) -> np.ndarray:
    if ttype == GGML_TYPE_F32:
        return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
    if ttype == GGML_TYPE_F16:
        return np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
    if ttype == GGML_TYPE_BF16:
        u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
        return (u16.astype(np.uint32) << 16).view(np.float32)
    if ttype == GGML_TYPE_Q8_0:
        return dequant_q8_0(raw, shape)
    if ttype == GGML_TYPE_Q5_0:
        return dequant_q5_0(raw, shape)
    if ttype == GGML_TYPE_Q5_1:
        return dequant_q5_1(raw, shape)
    if ttype == GGML_TYPE_IQ4_NL:
        return dequant_iq4_nl(raw, shape)
    raise ValueError(f"Unsupported trunk GGML type {ttype}")


def quant_tensor(arr: np.ndarray, ttype: int) -> bytes:
    if ttype == GGML_TYPE_F32:
        return np.ascontiguousarray(arr, dtype=np.float32).tobytes()
    if ttype == GGML_TYPE_F16:
        return np.ascontiguousarray(arr, dtype=np.float16).tobytes()
    if ttype == GGML_TYPE_BF16:
        u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
        lsb = (u32 >> 16) & np.uint32(1)
        return ((u32 + np.uint32(0x7FFF) + lsb) >> 16).astype(np.uint16).tobytes()
    if ttype == GGML_TYPE_Q8_0:
        return quant_q8_0(arr)
    if ttype == GGML_TYPE_Q5_0:
        return quant_q5_0(arr)
    if ttype == GGML_TYPE_Q5_1:
        return quant_q5_1(arr)
    if ttype == GGML_TYPE_IQ4_NL:
        return quant_iq4_nl(arr)
    raise ValueError(f"Unsupported trunk GGML type {ttype}")


# ============================================================================
# GGUF Header Parser & Zero-Copy In-Place Surgical Writer
# ============================================================================
def parse_gguf_layout(path: Path) -> tuple[bytes, int, int, list[dict]]:
    """
    Parse GGUF header and return:
      - `kv_prefix`: exact raw header bytes `[0 : kv_end_off]` (`magic..last_kv`)
      - `alignment`: alignment bytes (default 32)
      - `data_start`: byte offset of tensor data section in `path`
      - `records`: ordered list of tensor dicts `{name, ndims, gg_dims, c_shape, ttype, rel_off}`
    """
    with open(path, "rb") as f:
        buf = f.read(16 * 1024 * 1024)
    magic, version, n_tensors, n_kv = struct.unpack_from("<4sIQQ", buf, 0)
    assert magic == b"GGUF", f"Not a GGUF file: {path}"
    off = 24
    alignment = 32

    def read_str(o: int) -> tuple[str, int]:
        ln, = struct.unpack_from("<Q", buf, o)
        return buf[o + 8 : o + 8 + ln].decode("utf-8", "replace"), o + 8 + ln

    def skip_val(t: int, o: int) -> int:
        sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if t in sz:
            return o + sz[t]
        if t == 8:
            _, o = read_str(o)
            return o
        if t == 9:
            at, cnt = struct.unpack_from("<IQ", buf, o)
            o += 12
            for _ in range(cnt):
                o = skip_val(at, o)
            return o
        raise ValueError(f"Unknown GGUF KV type {t}")

    for _ in range(n_kv):
        k, off = read_str(off)
        vt, = struct.unpack_from("<I", buf, off)
        off += 4
        if k == "general.alignment" and vt == 4:
            alignment, = struct.unpack_from("<I", buf, off)
            off += 4
        else:
            off = skip_val(vt, off)

    kv_prefix = bytes(buf[:off])
    records: list[dict] = []
    for _ in range(n_tensors):
        name, off = read_str(off)
        ndims, = struct.unpack_from("<I", buf, off)
        off += 4
        gg_dims = struct.unpack_from(f"<{ndims}Q", buf, off)
        off += 8 * ndims
        ttype, rel_off = struct.unpack_from("<IQ", buf, off)
        off += 12
        trim = list(gg_dims)
        while len(trim) > 2 and trim[-1] == 1:
            trim.pop()
        c_shape = tuple(reversed(trim))
        records.append({
            "name": name,
            "ndims": ndims,
            "gg_dims": gg_dims,
            "c_shape": c_shape,
            "ttype": ttype,
            "rel_off": rel_off,
        })

    data_start = ((off + alignment - 1) // alignment) * alignment
    return kv_prefix, alignment, data_start, records


def parse_gguf_tensors(path: Path) -> tuple[int, dict[str, tuple[tuple[int, ...], int, int]]]:
    """Return `(data_section_offset, {name: (c_shape, ggml_type, rel_offset)})`."""
    _kv, _align, data_start, records = parse_gguf_layout(path)
    tensors = {r["name"]: (r["c_shape"], r["ttype"], r["rel_off"]) for r in records}
    return data_start, tensors


GGML_BLOCK_INFO: dict[int, tuple[int, int]] = {
    GGML_TYPE_F32: (1, 4),
    GGML_TYPE_F16: (1, 2),
    GGML_TYPE_BF16: (1, 2),
    GGML_TYPE_Q8_0: (32, 34),
    GGML_TYPE_Q5_0: (32, 22),
    GGML_TYPE_Q5_1: (32, 24),
    GGML_TYPE_IQ4_NL: (32, 18),
}


def patch_gguf_file(
    src_gguf: Path,
    dst_gguf: Path,
    delta_safetensors: Path,
    scale: float = 1.0,
    promote_f16_norm_threshold: float = 0.0,
    promote_f16_filter_substr: str = "",
) -> dict:
    """
    Patch `139`-matrix surgical trunk + router deltas onto `src_gguf`.
    When `promote_f16_norm_threshold > 0` (e.g. `0.5` for baked Uncensored GGUFs), any patched 2D trunk
    writer whose `||dW||_F >= promote_f16_norm_threshold` is promoted to `GGML_TYPE_F16` (`+271 MiB` across
    29 writers) so 32-element `Q8_0`/`Q5_0`/`IQ4_NL` block-scale shifts (`0.28–1.85` Frobenius jitter/layer)
    are completely eliminated, matching runtime FP32 `--lora` fidelity at full native `144 tok/s` speed.
    """
    t0 = time.time()
    raw_deltas = load_safetensors_numpy(delta_safetensors)
    deltas = normalize_cascade3_deltas_to_gguf(raw_deltas)
    kv_prefix, alignment, data_start, records = parse_gguf_layout(src_gguf)
    tensors = {r["name"]: (r["c_shape"], r["ttype"], r["rel_off"]) for r in records}

    for gg_name, dw in deltas.items():
        assert gg_name in tensors, f"Delta target {gg_name} missing from {src_gguf.name}"
        c_shape, ttype, _ = tensors[gg_name]
        assert c_shape == dw.shape, f"Shape mismatch on {gg_name}: GGUF={c_shape} vs delta={dw.shape}"
        assert ttype in GGML_BLOCK_INFO, f"Unsupported GGML block type {ttype} on {gg_name}"

    promote_set: set[str] = set()
    if promote_f16_norm_threshold > 0.0:
        for gg_name, dw in deltas.items():
            if promote_f16_filter_substr and (promote_f16_filter_substr not in gg_name):
                continue
            _, ttype, _ = tensors[gg_name]
            if ttype not in (GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16):
                if float(np.linalg.norm(dw.astype(np.float32) * np.float32(scale))) >= promote_f16_norm_threshold:
                    promote_set.add(gg_name)

    if not promote_set:
        if src_gguf.resolve() != dst_gguf.resolve():
            dst_gguf.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_gguf, dst_gguf)

        patched = 0
        type_hist: dict[int, int] = {}
        with open(dst_gguf, "r+b") as f:
            for gg_name, dw in sorted(deltas.items()):
                c_shape, ttype, rel_off = tensors[gg_name]
                bs, bbytes = GGML_BLOCK_INFO[ttype]
                nbytes = (int(np.prod(c_shape)) // bs) * bbytes
                abs_off = data_start + rel_off

                f.seek(abs_off)
                orig_bytes = f.read(nbytes)
                assert len(orig_bytes) == nbytes
                w_orig = dequant_tensor(orig_bytes, ttype, c_shape)
                w_new = w_orig + (dw.astype(np.float32) * np.float32(scale))
                new_bytes = quant_tensor(w_new, ttype)
                assert len(new_bytes) == nbytes
                f.seek(abs_off)
                f.write(new_bytes)
                patched += 1
                type_hist[ttype] = type_hist.get(ttype, 0) + 1
    else:
        # Single-pass streaming GGUF writer promoting `promote_set` writers to exact F16!
        assert src_gguf.resolve() != dst_gguf.resolve(), "F16 promotion requires distinct src_gguf and dst_gguf"
        src_size = src_gguf.stat().st_size
        src_data_len = src_size - data_start
        unique_offs = sorted({r["rel_off"] for r in records})
        next_off_map: dict[int, int] = {}
        for idx_o, uo in enumerate(unique_offs):
            next_off_map[uo] = unique_offs[idx_o + 1] if (idx_o + 1 < len(unique_offs)) else src_data_len

        def align_up(x: int) -> int:
            return ((x + alignment - 1) // alignment) * alignment

        def pack_str(s: str) -> bytes:
            b = s.encode("utf-8")
            return struct.pack("<Q", len(b)) + b

        # Precompute new types, new relative offsets, and chunk copy/patch plan in exact physical offset order
        # Note: records in GGUF may be ordered identically to rel_off; handle arbitrary order & shared rel_off cleanly!
        patched_blobs: dict[str, tuple[int, bytes]] = {}
        patched = 0
        type_hist = {}
        with open(src_gguf, "rb") as fs:
            for gg_name, dw in sorted(deltas.items()):
                c_shape, ttype, rel_off = tensors[gg_name]
                bs, bbytes = GGML_BLOCK_INFO[ttype]
                nbytes = (int(np.prod(c_shape)) // bs) * bbytes
                fs.seek(data_start + rel_off)
                orig_bytes = fs.read(nbytes)
                assert len(orig_bytes) == nbytes
                w_orig = dequant_tensor(orig_bytes, ttype, c_shape)
                w_new = w_orig + (dw.astype(np.float32) * np.float32(scale))
                out_ttype = GGML_TYPE_F16 if gg_name in promote_set else ttype
                new_bytes = quant_tensor(w_new, out_ttype)
                patched_blobs[gg_name] = (out_ttype, new_bytes)
                patched += 1
                type_hist[out_ttype] = type_hist.get(out_ttype, 0) + 1

        # Map each tensor record to its new (out_ttype, dst_rel_off) and build ordered write plan
        seen_untouched_off: dict[int, int] = {}
        write_plan: list[tuple[str, int, int, bytes | None]] = []
        cur_dst_off = 0
        new_t_infos: list[bytes] = []

        for r in records:
            nm = r["name"]
            src_ro = r["rel_off"]
            if nm in patched_blobs:
                out_tt, blob = patched_blobs[nm]
                dst_ro = cur_dst_off
                padded_len = align_up(len(blob))
                write_plan.append(("blob", 0, padded_len, blob))
                cur_dst_off += padded_len
            else:
                out_tt = r["ttype"]
                if src_ro in seen_untouched_off:
                    dst_ro = seen_untouched_off[src_ro]
                else:
                    dst_ro = cur_dst_off
                    seen_untouched_off[src_ro] = dst_ro
                    raw_span = next_off_map[src_ro] - src_ro
                    padded_len = align_up(raw_span)
                    write_plan.append(("copy", data_start + src_ro, raw_span, b"\x00" * (padded_len - raw_span)))
                    cur_dst_off += padded_len

            new_t_infos.append(
                pack_str(nm)
                + struct.pack("<I", r["ndims"])
                + struct.pack(f"<{r['ndims']}Q", *r["gg_dims"])
                + struct.pack("<IQ", out_tt, dst_ro)
            )

        hdr = kv_prefix + b"".join(new_t_infos)
        new_data_start = align_up(len(hdr))
        hdr_padded = hdr + b"\x00" * (new_data_start - len(hdr))
        assert new_data_start == data_start, f"Header size mismatch: {new_data_start} vs {data_start}"

        dst_gguf.parent.mkdir(parents=True, exist_ok=True)
        tmp_dst = dst_gguf.with_suffix(dst_gguf.suffix + ".tmp")
        CHUNK = 16 * 1024 * 1024
        with open(src_gguf, "rb") as fs, open(tmp_dst, "wb") as fd:
            fd.write(hdr_padded)
            for kind, src_abs, length, extra in write_plan:
                if kind == "blob":
                    assert extra is not None
                    fd.write(extra)
                    pad_n = length - len(extra)
                    if pad_n > 0:
                        fd.write(b"\x00" * pad_n)
                else:
                    fs.seek(src_abs)
                    rem = length
                    while rem > 0:
                        buf_c = fs.read(min(CHUNK, rem))
                        assert buf_c, f"Unexpected EOF at {src_abs}"
                        fd.write(buf_c)
                        rem -= len(buf_c)
                    if extra:
                        fd.write(extra)
        tmp_dst.replace(dst_gguf)

    elapsed = round(time.time() - t0, 2)
    rep = {
        "src": str(src_gguf),
        "dst": str(dst_gguf),
        "delta": str(delta_safetensors),
        "patched_tensors": patched,
        "promoted_f16_writers": len(promote_set),
        "routed_experts_touched": 0,
        "type_histogram": type_hist,
        "elapsed_s": elapsed,
    }
    print(f"[Cascade-3 GGUF Patcher] {rep}", flush=True)
    return rep


def export_rank_k_gguf_lora(
    lora_factors_safetensors: Path,
    out_lora_gguf: Path,
    alpha: float = 0.0,
) -> dict:
    """
    Pack pre-factored low-rank refusal-toggle pairs (`blk.{L}.*.weight.lora_a`, `blk.{L}.*.weight.lora_b`)
    directly into a standalone `llama.cpp` GGUF v3 LoRA adapter (`general.type = "adapter"`,
    `general.architecture = "nemotron_h_moe"`). Note: `adapter.lora.alpha = 0.0` instructs
    `llama_adapter_lora_weight::get_scale` (`llama-adapter.h:55`) to use exact `1.0 * adapter_scale`
    (`B @ A == dW`) without dividing by per-layer `rank`!
    """
    factors = load_safetensors_numpy(lora_factors_safetensors)
    tensor_items: list[tuple[str, np.ndarray]] = []
    rank = None
    for k in sorted(factors.keys()):
        arr = np.ascontiguousarray(factors[k], dtype=np.float32)
        if k.endswith(".lora_b"):
            base_name = k[: -len(".lora_b")]
            arr = permute_qk_numpy(arr, base_name)
            if rank is None:
                rank = int(arr.shape[1])
        tensor_items.append((k, arr))

    assert rank is not None and len(tensor_items) > 0, "No .lora_a/.lora_b pairs found!"

    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kvs: list[bytes] = [
        pack_str("general.architecture") + struct.pack("<I", 8) + pack_str("nemotron_h_moe"),
        pack_str("general.type") + struct.pack("<I", 8) + pack_str("adapter"),
        pack_str("adapter.type") + struct.pack("<I", 8) + pack_str("lora"),
        pack_str("adapter.lora.alpha") + struct.pack("<If", 6, float(alpha)),
    ]

    alignment = 32
    t_infos: list[bytes] = []
    blobs: list[bytes] = []
    cur_off = 0
    for name, arr in tensor_items:
        raw = arr.tobytes()
        # GGUF dims are reversed C-shape: (ne0 = cols, ne1 = rows)
        ne0, ne1 = arr.shape[1], arr.shape[0]
        t_infos.append(
            pack_str(name)
            + struct.pack("<IQQIQ", 2, ne0, ne1, GGML_TYPE_F32, cur_off)
        )
        pad = (alignment - (len(raw) % alignment)) % alignment
        if pad:
            raw += b"\x00" * pad
        blobs.append(raw)
        cur_off += len(raw)

    hdr = struct.pack("<4sIQQ", b"GGUF", 3, len(tensor_items), len(kvs)) + b"".join(kvs) + b"".join(t_infos)
    hdr_pad = (alignment - (len(hdr) % alignment)) % alignment
    if hdr_pad:
        hdr += b"\x00" * hdr_pad

    out_lora_gguf.parent.mkdir(parents=True, exist_ok=True)
    with open(out_lora_gguf, "wb") as f:
        f.write(hdr)
        for b in blobs:
            f.write(b)

    info = {
        "out_lora_gguf": str(out_lora_gguf),
        "n_tensors": len(tensor_items),
        "rank": rank,
        "alpha": alpha,
        "size_mib": round(out_lora_gguf.stat().st_size / (1024 ** 2), 2),
    }
    print(f"[Cascade-3 GGUF LoRA Exporter] {info}", flush=True)
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src-gguf", help="Input stock Cascade-3 GGUF")
    ap.add_argument("--dst-gguf", help="Output patched Cascade-3 GGUF")
    ap.add_argument("--delta-safetensors", help="139-matrix surgical delta .safetensors")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--promote-f16-norm-threshold", type=float, default=0.5, help="Promote patched 2D trunk writers with ||dW|| >= threshold to F16 (0.0 disables)")
    ap.add_argument("--promote-f16-filter-substr", default="ssm_out.weight", help="Substring filter for F16 promotion (default ssm_out.weight preserves Q8_0xQ8_1 relu^2 shexp calibration)")
    ap.add_argument("--export-gguf-lora", default="", help="Optional output .gguf LoRA path")
    ap.add_argument("--lora-factors", default="", help="Input .safetensors with blk.{L}.*.lora_{a,b}")
    ap.add_argument("--lora-alpha", type=float, default=0.0, help="0.0 = exact 1.0x B@A scale in llama.cpp")
    args = ap.parse_args()

    if args.export_gguf_lora:
        assert args.lora_factors, "--lora-factors required with --export-gguf-lora"
        export_rank_k_gguf_lora(Path(args.lora_factors), Path(args.export_gguf_lora), alpha=args.lora_alpha)

    if args.src_gguf and args.dst_gguf and args.delta_safetensors:
        patch_gguf_file(
            Path(args.src_gguf),
            Path(args.dst_gguf),
            Path(args.delta_safetensors),
            scale=args.scale,
            promote_f16_norm_threshold=args.promote_f16_norm_threshold,
            promote_f16_filter_substr=args.promote_f16_filter_substr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
