#!/usr/bin/env python3
"""
Standalone Zero-Dependency GGUF Surgical Patcher for `Muse-Glimmer-1.5-30B-Plato`
=================================================================================
Applies `glimmer15_plato_q4k_gs256.npz` (416 QAD `gs=256` `sc=1, mn=1` `Q4_K` trunk matrices,
`non_uniform = 0`) onto `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` in ~12 seconds, preserving 100%
compatibility with `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`,
and bare-metal `W4A8` (`gs=256`) kernels!

Usage:
  python3 patch_glimmer15_plato_gguf.py \
    --base-gguf Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
    --patch-npz glimmer15_plato_q4k_gs256.npz \
    --out-gguf Muse-Glimmer-1.5-30B-Plato-INT4-Q4_K.gguf
"""

from __future__ import annotations

import argparse
import os
import shutil
import struct
import time
from pathlib import Path

import numpy as np

_GGUF_VAL_TYPES = {
    0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2),
    4: ("<I", 4), 5: ("<i", 4), 6: ("<f", 4), 7: ("<?", 1),
    10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8),
}


def parse_gguf_offsets(gguf_path: Path):
    with open(gguf_path, "rb") as f:
        magic, version, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF" and version >= 2, f"Invalid GGUF: {magic} v{version}"

        def read_str() -> str:
            (slen,) = struct.unpack("<Q", f.read(8))
            return f.read(slen).decode("utf-8")

        def skip_val(vt: int):
            if vt == 8:
                (slen,) = struct.unpack("<Q", f.read(8))
                f.seek(slen, os.SEEK_CUR)
            elif vt == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                if et in _GGUF_VAL_TYPES:
                    f.seek(_GGUF_VAL_TYPES[et][1] * cnt, os.SEEK_CUR)
                else:
                    for _ in range(cnt):
                        skip_val(et)
            else:
                f.seek(_GGUF_VAL_TYPES[vt][1], os.SEEK_CUR)

        alignment = 32
        for _ in range(n_kv):
            k = read_str()
            (vt,) = struct.unpack("<I", f.read(4))
            if k == "general.alignment" and vt == 4:
                (alignment,) = struct.unpack("<I", f.read(4))
            else:
                skip_val(vt)

        tensors = {}
        for _ in range(n_tensors):
            name = read_str()
            (nd,) = struct.unpack("<I", f.read(4))
            ne = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            tt, roff = struct.unpack("<IQ", f.read(12))
            tensors[name] = (ne, tt, roff)

        pos = f.tell()
        data_base = ((pos + alignment - 1) // alignment) * alignment
        return data_base, tensors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-gguf", required=True, type=Path)
    ap.add_argument("--patch-npz", required=True, type=Path)
    ap.add_argument("--out-gguf", required=True, type=Path)
    args = ap.parse_args()

    t0 = time.time()
    data_base, tmap = parse_gguf_offsets(args.base_gguf)
    npz = np.load(str(args.patch_npz))
    keys = sorted(npz.files)
    assert len(keys) == 416, f"Expected 416 surgical trunk matrices, got {len(keys)}"

    args.out_gguf.parent.mkdir(parents=True, exist_ok=True)
    if args.base_gguf.resolve() != args.out_gguf.resolve():
        print(f"Copying base GGUF -> {args.out_gguf} ...", flush=True)
        shutil.copyfile(args.base_gguf, args.out_gguf)

    patched_bytes = 0
    with open(args.out_gguf, "r+b") as f:
        for name in keys:
            ne, tt, roff = tmap[name]
            assert tt == 12, f"Expected Q4_K (12) for {name}, got {tt}"
            k_cols, n_rows = int(ne[0]), int(ne[1])
            arr = npz[name]
            assert arr.shape == (n_rows * (k_cols // 256), 144) and arr.dtype == np.uint8
            assert np.all(arr[:, 4:12] == 1) and np.all(arr[:, 12:16] == 0x11), f"Non-uniform block in {name}!"
            raw = arr.tobytes()
            f.seek(data_base + roff)
            f.write(raw)
            patched_bytes += len(raw)

    print(
        f"Patched 416/416 Q4_K gs=256 matrices ({patched_bytes / (1024**3):.2f} GiB, non_uniform=0) "
        f"into {args.out_gguf} in {time.time()-t0:.1f}s!",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
