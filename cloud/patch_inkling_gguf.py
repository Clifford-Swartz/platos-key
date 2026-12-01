"""
Zero-Cloud, Zero-Expert-Requantization Surgical GGUF LoRA Patcher for Inkling-2-Mini.
Applies a trained BF16-only attention + loop-controller PEFT LoRA adapter directly into a
copy of Inkling-2-Mini-IQ4_NL.gguf (where all 168 attention weights are Q8_0 and all 48
loop controllers are F32, while all 48 IQ4_NL routed experts stay 100% bit-for-bit untouched!).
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
GGML_TYPE_Q8_0 = 8

LEAF_TO_GGUF = {
    "self_attn.q_proj.linear": "attn_q.weight",
    "self_attn.k_proj.linear": "attn_k.weight",
    "self_attn.v_proj.linear": "attn_v.weight",
    "self_attn.o_proj.linear": "attn_output.weight",
    "self_attn.o_proj.gate_proj": "attn_gate.weight",
    "self_attn.sink_proj": "attn_sink_proj.weight",
    "self_attn.relative_position_bias.linear": "attn_rel.weight",
    "q_message_gate.down_proj": "loop_q_ctrl_down.weight",
    "k_message_gate.down_proj": "loop_k_ctrl_down.weight",
    "v_message_gate.down_proj": "loop_v_ctrl_down.weight",
    "mlp_message_gate.down_proj": "loop_ffn_ctrl_down.weight",
}


def load_safetensors_numpy(path: Path) -> dict[str, np.ndarray]:
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        base_off = 8 + hlen
        out = {}
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            dt = meta["dtype"]
            shape = tuple(meta["shape"])
            s, e = meta["data_offsets"]
            f.seek(base_off + s)
            raw = f.read(e - s)
            if dt == "F32":
                arr = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
            elif dt == "F16":
                arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape).copy()
            elif dt == "BF16":
                u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
                arr = u16.view(np.float32).reshape(shape).copy()
            else:
                raise ValueError(f"Unsupported safetensors dtype {dt} for {k}")
            out[k] = arr
    return out


def parse_gguf_header(path: Path) -> tuple[int, dict[str, dict]]:
    """Return (tensor_data_start_offset, {name: {dims, type, offset}})."""
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", f"Not a GGUF file: {magic!r}"
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        alignment = 32

        def read_str() -> str:
            ln = struct.unpack("<Q", f.read(8))[0]
            return f.read(ln).decode("utf-8", errors="replace")

        def read_val(vtype: int):
            fmts = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
            if vtype in fmts:
                sz = struct.calcsize(fmts[vtype])
                return struct.unpack(fmts[vtype], f.read(sz))[0]
            if vtype == 8:
                return read_str()
            if vtype == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                if et in fmts:
                    f.seek(struct.calcsize(fmts[et]) * cnt, 1)
                else:
                    for _ in range(cnt):
                        read_val(et)
                return None
            raise ValueError(f"Unknown GGUF kv vtype={vtype}")

        for _ in range(n_kv):
            k = read_str()
            vt = struct.unpack("<I", f.read(4))[0]
            val = read_val(vt)
            if k == "general.alignment" and isinstance(val, int) and val > 0:
                alignment = val

        tensors = {}
        for _ in range(n_tensors):
            name = read_str()
            ndim = struct.unpack("<I", f.read(4))[0]
            dims = list(struct.unpack(f"<{ndim}Q", f.read(8 * ndim)))
            t_type, rel_off = struct.unpack("<IQ", f.read(12))
            tensors[name] = {"dims": dims, "type": t_type, "offset": rel_off}

        pos = f.tell()
        data_start = ((pos + alignment - 1) // alignment) * alignment
    return data_start, tensors


def dequant_q8_0(raw: bytes, shape: tuple[int, int]) -> np.ndarray:
    """Decode GGML Q8_0 (34 bytes per 32 floats: f16 scale + 32x int8) -> float32 [out, in]."""
    n_elems = shape[0] * shape[1]
    assert n_elems % 32 == 0
    n_blocks = n_elems // 32
    assert len(raw) == n_blocks * 34, f"Expected {n_blocks * 34} bytes, got {len(raw)}"
    blk = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 34)
    d = blk[:, :2].copy().view(np.float16).astype(np.float32)  # [n_blocks, 1]
    qs = blk[:, 2:].view(np.int8).astype(np.float32)          # [n_blocks, 32]
    return (qs * d).reshape(shape)


def quant_q8_0(arr: np.ndarray) -> bytes:
    """Encode float32 [out, in] -> exact GGML Q8_0 bytes."""
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 32)
    amax = np.max(np.abs(flat), axis=1, keepdims=True)
    d = (amax / 127.0).astype(np.float16)
    d_f32 = d.astype(np.float32)
    inv_d = np.where(d_f32 > 0.0, 1.0 / d_f32, 0.0)
    qs = np.rint(flat * inv_d).clip(-127, 127).astype(np.int8)
    out = np.empty((flat.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.view(np.uint8)
    out[:, 2:] = qs.view(np.uint8)
    return out.tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-gguf", required=True)
    ap.add_argument("--dst-gguf", required=True)
    ap.add_argument("--adapter-dir", action="append", required=True, help="One or more PEFT adapter dirs (summed in fp32)")
    ap.add_argument("--weight", action="append", type=float, default=None, help="Optional per-adapter scalar weight")
    args = ap.parse_args()

    t0 = time.time()
    src = Path(args.src_gguf)
    dst = Path(args.dst_gguf)
    ad_dirs = [Path(p) for p in args.adapter_dir]
    weights = args.weight if args.weight is not None else [1.0] * len(ad_dirs)
    assert len(weights) == len(ad_dirs), "Number of --weight args must match --adapter-dir"

    combined_deltas: dict[str, np.ndarray] = {}
    for ad_dir, w_mult in zip(ad_dirs, weights):
        cfg = json.loads((ad_dir / "adapter_config.json").read_text(encoding="utf-8"))
        scale = w_mult * float(cfg["lora_alpha"]) / float(cfg["r"])
        print(f"Adapter: {ad_dir} | r={cfg['r']} alpha={cfg['lora_alpha']} w={w_mult} eff_scale={scale}", flush=True)

        ad_tensors = load_safetensors_numpy(ad_dir / "adapter_model.safetensors")
        n_mapped = 0
        for k in sorted(ad_tensors.keys()):
            if not k.endswith(".lora_A.weight"):
                continue
            kb = k.replace(".lora_A.weight", ".lora_B.weight")
            assert kb in ad_tensors, f"Missing {kb}"
            rest = k.split(".layers.", 1)[1][:-len(".lora_A.weight")]
            layer_idx_str, leaf = rest.split(".", 1)
            assert leaf in LEAF_TO_GGUF, f"Unmapped LoRA leaf: {leaf}"
            gguf_name = f"blk.{layer_idx_str}.{LEAF_TO_GGUF[leaf]}"
            dW = (scale * (ad_tensors[kb] @ ad_tensors[k])).astype(np.float32)
            if gguf_name in combined_deltas:
                combined_deltas[gguf_name] = combined_deltas[gguf_name] + dW
            else:
                combined_deltas[gguf_name] = dW
            n_mapped += 1
        print(f"  Mapped {n_mapped} LoRA pairs -> GGUF tensors", flush=True)
    print(f"Total unique GGUF target tensors: {len(combined_deltas)}", flush=True)

    print(f"Copying {src.name} ({src.stat().st_size/1e9:.2f} GB) -> {dst} ...", flush=True)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    print(f"Copy finished in {time.time()-t0:.1f}s. Parsing GGUF header...", flush=True)

    data_start, gguf_tensors = parse_gguf_header(dst)
    print(f"GGUF data_start={data_start}, total_tensors={len(gguf_tensors)}", flush=True)

    deltas = []
    rms_list = []
    q8_count, f32_count = 0, 0
    with open(dst, "r+b") as f:
        for gguf_name, dW in sorted(combined_deltas.items()):
            assert gguf_name in gguf_tensors, f"Missing GGUF tensor: {gguf_name}"
            info = gguf_tensors[gguf_name]
            dims = info["dims"]
            assert len(dims) == 2, f"Expected 2D tensor for {gguf_name}, got {dims}"
            row_shape = (dims[1], dims[0])
            assert dW.shape == row_shape, f"Shape mismatch {gguf_name}: dW={dW.shape} vs gguf={row_shape}"

            abs_off = data_start + info["offset"]
            t_type = info["type"]
            if t_type == GGML_TYPE_Q8_0:
                nbytes = (row_shape[0] * row_shape[1] // 32) * 34
                f.seek(abs_off)
                raw = f.read(nbytes)
                W = dequant_q8_0(raw, row_shape)
                rms = float(np.sqrt(np.mean(W ** 2)))
                assert 1e-4 < rms < 2.0, f"Suspicious Q8_0 RMS {rms} for {gguf_name}"
                W_new = W + dW
                raw_new = quant_q8_0(W_new)
                assert len(raw_new) == nbytes
                f.seek(abs_off)
                f.write(raw_new)
                q8_count += 1
            elif t_type == GGML_TYPE_F32:
                nbytes = row_shape[0] * row_shape[1] * 4
                f.seek(abs_off)
                raw = f.read(nbytes)
                W = np.frombuffer(raw, dtype=np.float32).reshape(row_shape).copy()
                rms = float(np.sqrt(np.mean(W ** 2)))
                assert 1e-5 < rms < 5.0, f"Suspicious F32 RMS {rms} for {gguf_name}"
                W_new = (W + dW).astype(np.float32)
                raw_new = np.ascontiguousarray(W_new).tobytes()
                assert len(raw_new) == nbytes
                f.seek(abs_off)
                f.write(raw_new)
                f32_count += 1
            else:
                raise ValueError(f"Unexpected GGML dtype {t_type} for {gguf_name}")

            deltas.append(float(np.linalg.norm(dW)))
            rms_list.append(rms)

    mean_delta = sum(deltas) / max(len(deltas), 1)
    print(
        f"PATCHED {len(combined_deltas)} TENSORS (Q8_0={q8_count}, F32={f32_count}, IQ4_NL experts UNTOUCHED!) "
        f"in {time.time()-t0:.1f}s!\n"
        f"  mean_l2_delta = {mean_delta:.6f}\n"
        f"  weight RMS min/median/max = {min(rms_list):.4f} / {sorted(rms_list)[len(rms_list)//2]:.4f} / {max(rms_list):.4f}\n"
        f"  Output: {dst}",
        flush=True,
    )


if __name__ == "__main__":
    main()
