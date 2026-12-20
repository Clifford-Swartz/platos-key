#!/usr/bin/env python3
"""
Direct GPU WiSE-FT Scaled LoRA -> Uniform `gs=256` `Q4_K` (`sc=1, mn=1`, `non_uniform=0`) GGUF Patcher
======================================================================================================
Streams Clean Stock `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` tensor-by-tensor on GPU, applies one or more
416-matrix `Plato v2` LoRAs scaled by `--scale` (`W_gguf + scale * unpermute(sum_k B_k @ A_k * sc_k)`),
packs directly into `block_q4_K` (`non_uniform=0` for `w4a8-gfx1100.cu`), and writes `out_gguf` in ~25s!
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from glimmer15_plato_common import (  # noqa: E402
    LEAF_TO_GGUF,
    NUM_HEADS,
    NUM_KV_HEADS,
    NUM_LAYERS,
    pack_fp32_to_q4k_gs256_fast,
    parse_gguf_tensor_offsets,
    snap_weight_gs256_bf16,
    unpermute_for_rope,
)


def dequant_gguf_q4k_gpu(raw_bytes: bytes, n_rows: int, k_cols: int, dev: torch.device) -> torch.Tensor:
    n_blocks = n_rows * (k_cols // 256)
    raw_u8 = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8).to(dev).view(n_blocks, 144)
    dm = raw_u8[:, 0:4].contiguous().view(torch.float16).float()
    sc0 = (raw_u8[:, 4] & 0x3F).float()
    mn0 = (raw_u8[:, 8] & 0x3F).float()
    d_eff = (dm[:, 0] * sc0).unsqueeze(1)
    m_eff = (dm[:, 1] * mn0).unsqueeze(1)
    qs = raw_u8[:, 16:144].view(n_blocks, 4, 32)
    q_lo = (qs & 0x0F).float()
    q_hi = ((qs >> 4) & 0x0F).float()
    q_full = torch.stack([q_lo, q_hi], dim=2).reshape(n_blocks, 256)
    return (q_full * d_eff - m_eff).view(n_rows, k_cols)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-gguf", required=True)
    ap.add_argument("--out-gguf", required=True)
    ap.add_argument("--loras", nargs="+", required=True)
    ap.add_argument("--scales", nargs="+", type=float, required=True, help="One global scale or per-LoRA scales")
    ap.add_argument("--sequential-snap", action="store_true")
    ap.add_argument("--skip-copy", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    base_p = Path(args.base_gguf)
    out_p = Path(args.out_gguf)
    lora_paths = [Path(p) for p in args.loras]
    scales = args.scales if len(args.scales) == len(lora_paths) else [args.scales[0]] * len(lora_paths)
    assert len(scales) == len(lora_paths)

    if (not args.skip_copy or not out_p.is_file()) and base_p.resolve() != out_p.resolve():
        shutil.copyfile(base_p, out_p)

    data_base, tmap = parse_gguf_tensor_offsets(base_p)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    handles = [safe_open(str(lp), framework="pt", device="cpu") for lp in lora_paths]

    patched = 0
    with torch.no_grad(), open(base_p, "rb") as fin, open(out_p, "r+b") as fout:
        for i in range(NUM_LAYERS):
            for leaf, g_suf in LEAF_TO_GGUF.items():
                gname = f"blk.{i}.{g_suf}"
                ne, ttype, rel_off = tmap[gname]
                assert ttype == 12
                k_cols, n_rows = int(ne[0]), int(ne[1])
                n_blocks = n_rows * (k_cols // 256)
                fin.seek(data_base + rel_off)
                w = dequant_gguf_q4k_gpu(fin.read(n_blocks * 144), n_rows, k_cols, dev)
                if args.sequential_snap:
                    w = snap_weight_gs256_bf16(w).float()

                pref = f"layers.{i}.{leaf}"
                for lf, mult in zip(handles, scales):
                    if abs(mult) < 1e-8:
                        continue
                    la = lf.get_tensor(f"{pref}.lora_A").to(dev, dtype=torch.float32)
                    lb = lf.get_tensor(f"{pref}.lora_B").to(dev, dtype=torch.float32)
                    sc = float(lf.get_tensor(f"{pref}.scale").item()) * float(mult)
                    delta = torch.matmul(lb, la) * sc
                    if leaf == "self_attn.q_proj":
                        delta = unpermute_for_rope(delta, NUM_HEADS)
                    elif leaf == "self_attn.k_proj":
                        delta = unpermute_for_rope(delta, NUM_KV_HEADS)
                    w = w + delta
                    if args.sequential_snap:
                        w = snap_weight_gs256_bf16(w).float()

                packed = pack_fp32_to_q4k_gs256_fast(w)
                assert packed.shape == (n_blocks, 144)
                assert np.all(packed[:, 4:12] == 1) and np.all(packed[:, 12:16] == 0x11)
                fout.seek(data_base + rel_off)
                fout.write(packed.tobytes())
                patched += 1

    print(f"Patched {patched}/416 Q4_K tensors (scales={scales}, non_uniform=0) -> {out_p} in {time.time()-t0:.1f}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
