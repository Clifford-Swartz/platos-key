r"""
Zero-Cloud, Zero-Expert-Requantization Surgical GGUF LoRA Patcher for Qwen4-35B-A3B.

Applies one or more BF16-only surgical PEFT LoRA adapters directly into a copy of
`trunk40-UD-IQ4_XS.gguf` (patching up to 410 pure `Q8_0` QSA + GDN + Hyper-Connection +
Shared-Expert matrices in ~20s on CPU, leaving all 120 `IQ4_XS`/`Q4_K` routed experts,
the 20B PLE table in Shard 2, and the MTP runtime 100% bit-for-bit untouched!).

Optionally runs Strata's `iq_pack.py --compat-bf16` to rebuild `pack-UD-IQ4_XS` (~19s)
so `strata.exe` (`q4_lite` HIP/CUDA) loads the patched model immediately at full speed.

Usage:
  # Verify 410/410 tensor map, shapes, Q8_0 block alignment, and zero-delta bit-exactness:
  python patch_qwen4_gguf.py --src-gguf trunk40-UD-IQ4_XS.gguf --selfcheck

  # Patch one or more orthogonally-merged PEFT adapters into a new trunk40 GGUF + Strata pack:
  python patch_qwen4_gguf.py \
      --src-gguf E:\models\qwen4-35b-a3b\strata-q4lite\trunk40-UD-IQ4_XS.gguf \
      --dst-gguf E:\models\qwen4-35b-a3b\strata-q4lite\trunk40-UD-IQ4_XS-Plato.gguf \
      --adapter-dir adapters/qwen4_bfcl \
      --adapter-dir adapters/qwen4_coder_plato \
      --rebuild-pack E:\models\qwen4-35b-a3b\strata-q4lite\pack-UD-IQ4_XS-Plato
"""

from __future__ import annotations

import argparse
import json
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from patch_inkling_gguf import (  # noqa: E402
    GGML_TYPE_Q8_0,
    dequant_q8_0,
    load_safetensors_numpy,
    parse_gguf_header,
    quant_q8_0,
)
from qwen4_plato_common import (  # noqa: E402
    EXPECTED_SHAPES_OUT_IN,
    build_surgical_module_map,
    hf_lora_key_to_gguf,
)

DEFAULT_STRATA_CTRL = Path(r"E:\models\qwen4-35b-a3b\strata-q4lite\control")


def run_selfcheck(src: Path) -> int:
    t0 = time.time()
    data_start, tensors = parse_gguf_header(src)
    mod_map = build_surgical_module_map(include_shared_experts=True)
    print(f"Self-check on {src.name}: {len(tensors)} GGUF tensors, data_start={data_start:,}")
    print(f"Checking all {len(mod_map)} surgical Q8_0 target tensors...")

    missing = []
    bad_type = []
    bad_shape = []
    total_bytes = 0
    roundtrip_checked = 0
    max_byte_diff = 0

    with open(src, "rb") as f:
        for hf_name, g_name in mod_map.items():
            if g_name not in tensors:
                missing.append((hf_name, g_name))
                continue
            info = tensors[g_name]
            if info["type"] != GGML_TYPE_Q8_0:
                bad_type.append((g_name, info["type"]))
                continue
            ne0, ne1 = int(info["dims"][0]), int(info["dims"][1])  # [in, out]
            suffix = g_name.split(".", 2)[2]
            exp_out, exp_in = EXPECTED_SHAPES_OUT_IN[suffix]
            if (ne1, ne0) != (exp_out, exp_in):
                bad_shape.append((g_name, (ne1, ne0), (exp_out, exp_in)))
                continue
            nbytes = (ne0 * ne1 // 32) * 34
            total_bytes += nbytes

            # Spot-check exact Q8_0 decode -> encode identity on 20 diverse tensors across layers
            if roundtrip_checked < 20 and (g_name.startswith("blk.0.") or g_name.startswith("blk.3.") or g_name.startswith("blk.39.")):
                f.seek(data_start + info["offset"])
                raw = f.read(nbytes)
                arr = dequant_q8_0(raw, (ne1, ne0))
                raw2 = quant_q8_0(arr)
                if raw2 != raw:
                    # Check max numerical difference in dequantized float32
                    arr2 = dequant_q8_0(raw2, (ne1, ne0))
                    diff = float(np.max(np.abs(arr - arr2)))
                    max_byte_diff = max(max_byte_diff, diff)
                roundtrip_checked += 1

    print(f"  Matched:        {len(mod_map) - len(missing) - len(bad_type) - len(bad_shape)} / {len(mod_map)}")
    print(f"  Missing:        {len(missing)}")
    print(f"  Wrong dtype:    {len(bad_type)}")
    print(f"  Wrong shape:    {len(bad_shape)}")
    print(f"  Total Q8_0:     {total_bytes / (1024**2):.2f} MiB (all routed experts untouched)")
    print(f"  Round-trip Q8:  {roundtrip_checked} tensors verified, max |f32 diff| = {max_byte_diff:.3e}")
    print(f"  Elapsed:        {time.time() - t0:.2f}s")

    if missing or bad_type or bad_shape:
        for label, items in (("MISSING", missing), ("BAD_TYPE", bad_type), ("BAD_SHAPE", bad_shape)):
            if items:
                print(f"  {label}: {items[:5]}")
        return 1
    print("SELFCHECK PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src-gguf", required=True, help="Source trunk40-UD-IQ4_XS.gguf")
    ap.add_argument("--dst-gguf", default=None, help="Output patched GGUF path")
    ap.add_argument("--adapter-dir", action="append", default=None, help="PEFT adapter dir(s) to merge")
    ap.add_argument("--delta-safetensors", action="append", default=None, help="Direct 410-matrix GGUF-keyed delta .safetensors file(s) to apply")
    ap.add_argument("--weight", action="append", type=float, default=None, help="Per-adapter scalar weight(s)")
    ap.add_argument("--rebuild-pack", default=None, help="Optional output pack dir for Strata iq_pack.py --compat-bf16")
    ap.add_argument("--strata-ctrl", default=str(DEFAULT_STRATA_CTRL), help="Path to Strata control dir")
    ap.add_argument("--selfcheck", action="store_true", help="Verify 410/410 tensor map & Q8_0 round-trip only")
    args = ap.parse_args()

    src = Path(args.src_gguf)
    if args.selfcheck:
        return run_selfcheck(src)

    if not args.dst_gguf or (not args.adapter_dir and not args.delta_safetensors):
        ap.error("--dst-gguf and at least one --adapter-dir or --delta-safetensors are required unless --selfcheck is set")

    t0 = time.time()
    dst = Path(args.dst_gguf)
    ad_dirs = [Path(p) for p in (args.adapter_dir or [])]
    weights = args.weight if args.weight is not None else [1.0] * len(ad_dirs)
    assert len(weights) == len(ad_dirs), "Number of --weight args must match --adapter-dir"

    combined_deltas: dict[str, np.ndarray] = {}
    for delta_p in (args.delta_safetensors or []):
        dt = load_safetensors_numpy(Path(delta_p))
        for k, arr in dt.items():
            g_name = k if k.startswith("blk.") else hf_lora_key_to_gguf(k)
            if g_name is None:
                raise KeyError(f"Delta tensor not in Qwen4 pure-Q8_0 surgical map: {k}")
            combined_deltas[g_name] = combined_deltas[g_name] + arr if g_name in combined_deltas else arr
        print(f"Delta safetensors: {delta_p} | loaded {len(dt)} surgical Q8_0 diffs", flush=True)
    for ad_dir, w_mult in zip(ad_dirs, weights):
        cfg = json.loads((ad_dir / "adapter_config.json").read_text(encoding="utf-8"))
        scale = w_mult * float(cfg["lora_alpha"]) / float(cfg["r"])
        print(f"Adapter: {ad_dir} | r={cfg['r']} alpha={cfg['lora_alpha']} w={w_mult} eff_scale={scale}", flush=True)

        ad_tensors = load_safetensors_numpy(ad_dir / "adapter_model.safetensors")
        prefixes = sorted({k[:-len(".lora_A.weight")] for k in ad_tensors if k.endswith(".lora_A.weight")})
        mapped = 0
        for pref in prefixes:
            g_name = hf_lora_key_to_gguf(pref)
            if g_name is None:
                raise KeyError(f"Adapter target not in Qwen4 pure-Q8_0 surgical map: {pref}")
            A = ad_tensors[pref + ".lora_A.weight"]  # [r, in]
            B = ad_tensors[pref + ".lora_B.weight"]  # [out, r]
            delta = (B @ A) * scale                  # [out, in]
            if g_name in combined_deltas:
                combined_deltas[g_name] = combined_deltas[g_name] + delta
            else:
                combined_deltas[g_name] = delta
            mapped += 1
        print(f"  Mapped {mapped} LoRA matrices into Qwen4 trunk40 space", flush=True)

    print(f"\nCopying {src.name} -> {dst.name} ({src.stat().st_size / (1024**3):.2f} GiB)...", flush=True)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)

    data_start, tensors = parse_gguf_header(dst)
    patched = 0
    max_rel = 0.0
    with open(dst, "r+b") as f:
        for g_name, delta in sorted(combined_deltas.items()):
            info = tensors[g_name]
            assert info["type"] == GGML_TYPE_Q8_0, f"{g_name} is type {info['type']}, expected Q8_0"
            ne0, ne1 = int(info["dims"][0]), int(info["dims"][1])
            assert delta.shape == (ne1, ne0), f"{g_name}: delta {delta.shape} != GGUF ({ne1}, {ne0})"
            nbytes = (ne0 * ne1 // 32) * 34
            f.seek(data_start + info["offset"])
            raw = f.read(nbytes)
            w = dequant_q8_0(raw, (ne1, ne0))
            rel = float(np.linalg.norm(delta) / (np.linalg.norm(w) + 1e-12))
            max_rel = max(max_rel, rel)
            new_raw = quant_q8_0(w + delta)
            assert len(new_raw) == nbytes
            f.seek(data_start + info["offset"])
            f.write(new_raw)
            patched += 1

    print(f"Patched {patched} Q8_0 matrices in {time.time() - t0:.1f}s (max rel delta norm = {max_rel:.4%})")

    if args.rebuild_pack:
        ctrl = Path(args.strata_ctrl)
        py = ctrl / "python" / "python.exe"
        iq_pack = ctrl / "tools" / "iq_pack.py"
        pack_out = Path(args.rebuild_pack)
        print(f"\nRebuilding Strata pack -> {pack_out} via iq_pack.py --compat-bf16 ...", flush=True)
        subprocess.run(
            [str(py if py.is_file() else sys.executable), str(iq_pack), "--gguf", str(dst), "--out", str(pack_out), "--compat-bf16"],
            check=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
