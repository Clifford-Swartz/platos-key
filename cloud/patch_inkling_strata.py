"""
Zero-Cloud, Zero-Expert-Requantization Surgical .strata v1.1 LoRA Patcher for Inkling-2-Mini.
Applies one or more BF16-only attention + loop-controller PEFT LoRA adapters directly into a
copy of Inkling-2-Mini-SQ-15.strata (patching all 216 target tensors across BF16, F32, and
Q8_ROW formats while leaving 100% of routed experts AND the bundled DSpark drafter untouched!).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
import time
from pathlib import Path

import numpy as np
import zstandard as zstd

from patch_inkling_gguf import load_safetensors_numpy

STRATA_SECTION1_OFFSET = 4096

TF_TO_STRATA_LEAF = {
    "self_attn.q_proj.linear": "attn.wq_du.weight",
    "self_attn.k_proj.linear": "attn.wk_dv.weight",
    "self_attn.v_proj.linear": "attn.wv_dv.weight",
    "self_attn.o_proj.linear": "attn.wo_ud.weight",
    "self_attn.o_proj.gate_proj": "attn.gate_attn.weight",
    "self_attn.sink_proj": "attn.attn_sink_proj.weight",
    "self_attn.relative_position_bias.linear": "attn.wr_du.weight",
    "q_message_gate.down_proj": "controllers.attn.down_weight",
    "k_message_gate.down_proj": "controllers.k.down_weight",
    "v_message_gate.down_proj": "controllers.v.down_weight",
    "mlp_message_gate.down_proj": "controllers.mlp.down_weight",
}


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """Round-to-nearest-even float32 -> BF16 uint16 bytes."""
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    rounding_bias = ((u32 >> 16) & 1) + np.uint32(0x7FFF)
    bf16 = ((u32 + rounding_bias) >> 16).astype(np.uint16)
    return bf16.tobytes()


def dequant_q8_row(raw: bytes, shape: tuple[int, int]) -> np.ndarray:
    rows, cols = shape
    s = np.frombuffer(raw[: rows * 4], dtype=np.float32).reshape(rows, 1)
    q = np.frombuffer(raw[rows * 4 :], dtype=np.int8).astype(np.float32).reshape(rows, cols)
    return (q * s).copy()


def quant_q8_row(arr: np.ndarray) -> bytes:
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    amax = np.max(np.abs(arr), axis=1, keepdims=True)
    scales = (amax / 127.0).astype(np.float32)
    inv_s = np.where(scales > 0.0, 1.0 / scales, 0.0)
    q = np.rint(arr * inv_s).clip(-127, 127).astype(np.int8)
    return scales.reshape(-1).tobytes() + q.tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-strata", required=True)
    ap.add_argument("--dst-strata", required=True)
    ap.add_argument("--adapter-dir", action="append", required=True)
    ap.add_argument("--weight", action="append", type=float, default=None)
    args = ap.parse_args()

    t0 = time.time()
    src = Path(args.src_strata)
    dst = Path(args.dst_strata)
    ad_dirs = [Path(p) for p in args.adapter_dir]
    weights = args.weight if args.weight is not None else [1.0] * len(ad_dirs)
    assert len(weights) == len(ad_dirs)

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
            rest = k.split(".layers.", 1)[1][:-len(".lora_A.weight")]
            layer_str, leaf = rest.split(".", 1)
            s_name = f"model.llm.layers.{layer_str}.{TF_TO_STRATA_LEAF[leaf]}"
            dW = (scale * (ad_tensors[kb] @ ad_tensors[k])).astype(np.float32)
            combined_deltas[s_name] = combined_deltas[s_name] + dW if s_name in combined_deltas else dW
            n_mapped += 1
        print(f"  Mapped {n_mapped} LoRA pairs -> .strata trunk_tensors", flush=True)

    print(f"Copying {src.name} ({src.stat().st_size/1e9:.2f} GB) -> {dst} ...", flush=True)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    print(f"Copy finished in {time.time()-t0:.1f}s. Reading .strata manifest...", flush=True)

    with open(dst, "r+b") as f:
        hdr = f.read(64)
        assert hdr[:6] == b"STRATA", f"Bad magic: {hdr[:6]!r}"
        man_off, man_len = struct.unpack("<QQ", hdr[16:32])
        hdr_sha = hdr[32:64].hex()
        f.seek(man_off)
        man_comp = f.read(man_len)
        assert hashlib.sha256(man_comp).hexdigest() == hdr_sha, "Manifest SHA mismatch"
        man = json.loads(zstd.ZstdDecompressor().decompress(man_comp).decode("utf-8"))
        by_name = {t["name"]: t for t in man["trunk_tensors"]}

        deltas = []
        rms_list = []
        counts = {"F32": 0, "BF16": 0, "Q8_ROW": 0}
        for s_name, dW in sorted(combined_deltas.items()):
            assert s_name in by_name, f"Missing .strata tensor: {s_name}"
            t = by_name[s_name]
            sh = tuple(t["shape"])
            assert dW.shape == sh, f"Shape mismatch {s_name}: dW={dW.shape} vs strata={sh}"
            fmt = t["format"]
            abs_off = STRATA_SECTION1_OFFSET + int(t["offset"])
            nbytes = int(t["bytes"])

            f.seek(abs_off)
            raw = f.read(nbytes)
            assert len(raw) == nbytes

            if fmt == "F32":
                W = np.frombuffer(raw, dtype=np.float32).reshape(sh).copy()
                rms = float(np.sqrt(np.mean(W ** 2)))
                assert 1e-5 < rms < 5.0
                W_new = (W + dW).astype(np.float32)
                raw_new = np.ascontiguousarray(W_new).tobytes()
            elif fmt == "BF16":
                u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
                W = u16.view(np.float32).reshape(sh).copy()
                rms = float(np.sqrt(np.mean(W ** 2)))
                assert 1e-4 < rms < 2.0
                raw_new = f32_to_bf16_bytes(W + dW)
            elif fmt == "Q8_ROW":
                W = dequant_q8_row(raw, sh)
                rms = float(np.sqrt(np.mean(W ** 2)))
                assert 1e-4 < rms < 2.0
                raw_new = quant_q8_row(W + dW)
            else:
                raise ValueError(f"Unsupported .strata format {fmt} for {s_name}")

            assert len(raw_new) == nbytes
            f.seek(abs_off)
            f.write(raw_new)
            counts[fmt] += 1
            deltas.append(float(np.linalg.norm(dW)))
            rms_list.append(rms)

        # Recompute and update Section 1 SHA-256 checksum stored at header byte offset 96!
        s1_len = int(man["section1_bytes"])
        f.seek(STRATA_SECTION1_OFFSET)
        h_s1 = hashlib.sha256()
        rem = s1_len
        while rem > 0:
            chunk = f.read(min(rem, 16 * 1024 * 1024))
            h_s1.update(chunk)
            rem -= len(chunk)
        f.seek(96)
        f.write(h_s1.digest())

    print(
        f"PATCHED {len(combined_deltas)} TENSORS ({counts}, experts & DSpark 100% UNTOUCHED!) in {time.time()-t0:.1f}s!\n"
        f"  mean_l2_delta = {sum(deltas)/len(deltas):.6f}\n"
        f"  weight RMS min/median/max = {min(rms_list):.4f} / {sorted(rms_list)[len(rms_list)//2]:.4f} / {max(rms_list):.4f}\n"
        f"  Output: {dst}",
        flush=True,
    )


if __name__ == "__main__":
    main()
