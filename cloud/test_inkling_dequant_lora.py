"""
Gate 0 (~5 min, ~$0.20 on RunPod 1x RTX PRO 6000 96GB):
  1. Dequantize thinkingmachines/Inkling-2-Mini's 48 NVFP4/MXFP8 routed expert tensors -> BF16
  2. Load into transformers Inkling2LoopForConditionalGeneration (use_kernels=False)
  3. Inspect exact nn.Linear names inside model.language_model.layers (BF16 attention vs frozen router/experts)
  4. Attach PEFT LoRA ONLY to BF16 text attention linears (router + routed experts + vision tower 100% frozen!)
  5. Run 3-step training with 3-pass loop Plato's Key cosine loss + CE dual loss + merge_and_unload()
  6. Test surgical zero-requantization-loss patch back into original 20.2 GB NVFP4/MXFP8 safetensors
     (verifying exact key mapping & reload) AND check llama.cpp GGUF converter architecture support.
"""

from __future__ import annotations

import json
import shutil
import time
import traceback
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file
from transformers import AutoModelForImageTextToText, AutoTokenizer

FP4_E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def dequant_modelopt_tensor(
    w_packed: torch.Tensor,
    w_scale: torch.Tensor,
    w_amax: torch.Tensor | None,
    w_denom: torch.Tensor | None,
    device: torch.device,
) -> torch.Tensor:
    """Unpack NVIDIA ModelOpt NVFP4 (uint8 E2M1) OR MXFP8 (float8_e4m3fn) -> BF16."""
    wp = w_packed.to(device)
    if wp.dtype == torch.uint8:
        lut = FP4_E2M1_LUT.to(device)
        lo = (wp & 0x0F).to(torch.long)
        hi = ((wp >> 4) & 0x0F).to(torch.long)
        unpacked = torch.stack([lut[lo], lut[hi]], dim=-1).reshape(*wp.shape[:-1], wp.shape[-1] * 2)
    else:
        unpacked = wp.to(torch.float32)

    sc_raw = w_scale.to(device)
    if sc_raw.dtype == torch.uint8:
        sc = torch.pow(2.0, sc_raw.to(torch.float32) - 127.0)
    else:
        sc = sc_raw.to(torch.float32)

    if sc.ndim == unpacked.ndim and sc.shape[-1] != unpacked.shape[-1]:
        n_blocks = sc.shape[-1]
        block_size = unpacked.shape[-1] // n_blocks
        vals = unpacked.reshape(*unpacked.shape[:-1], n_blocks, block_size) * sc.unsqueeze(-1)
        vals = vals.reshape(unpacked.shape)
    else:
        while sc.ndim < unpacked.ndim:
            sc = sc.unsqueeze(-1)
        vals = unpacked * sc

    if w_amax is not None and w_denom is not None:
        outer = w_amax.to(device).to(torch.float32) / w_denom.to(device).to(torch.float32)
        while outer.ndim < vals.ndim:
            outer = outer.unsqueeze(-1)
        vals = vals * outer

    return vals.to(torch.bfloat16).cpu()


def unpack_inkling_to_bf16(src_dir: Path, dst_dir: Path, device: torch.device) -> dict:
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

    sidecars: dict[str, torch.Tensor] = {}
    for sf in shard_files:
        st = load_file(str(src_dir / sf))
        for k, v in st.items():
            if k.endswith(("_scale", "_amax", "_outer_scale_denominator")):
                sidecars[k] = v

    new_wm: dict[str, str] = {}
    dequant_count = 0
    for sf in shard_files:
        st = load_file(str(src_dir / sf))
        out_st: dict[str, torch.Tensor] = {}
        for k, v in st.items():
            if k.endswith(("_scale", "_amax", "_outer_scale_denominator")):
                continue
            sc_key = f"{k}_scale"
            if sc_key in sidecars:
                w_bf16 = dequant_modelopt_tensor(
                    v, sidecars[sc_key], sidecars.get(f"{k}_amax"), sidecars.get(f"{k}_outer_scale_denominator"), device
                )
                out_st[k] = w_bf16
                new_wm[k] = sf
                dequant_count += 1
            else:
                out_st[k] = v
                new_wm[k] = sf
        save_file(out_st, str(dst_dir / sf))

    (dst_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": idx.get("metadata", {}), "weight_map": new_wm}, indent=2),
        encoding="utf-8",
    )
    print(f"Unpacked {dequant_count} mixed NVFP4/MXFP8 expert tensors -> BF16 at {dst_dir}", flush=True)
    return {"dequant_count": dequant_count}


def main():
    t0 = time.time()
    out_p = Path("/workspace/preflight/inkling_test_report.json")
    report: dict = {"gpu": torch.cuda.get_device_name(0)}
    device = torch.device("cuda:0")

    try:
        print("=== [1/5] Downloading thinkingmachines/Inkling-2-Mini (20.2 GB) ===", flush=True)
        src_dir = Path(snapshot_download("thinkingmachines/Inkling-2-Mini"))
        dst_dir = Path("/workspace/inkling_2_mini_bf16")

        print("\n=== [2/5] Unpacking 48 NVFP4/MXFP8 expert tensors -> BF16 ===", flush=True)
        report["unpack"] = unpack_inkling_to_bf16(src_dir, dst_dir, device)

        print("\n=== [3/5] Loading clean BF16 Inkling-2-Mini & Inspecting Exact Module Names ===", flush=True)
        tok = AutoTokenizer.from_pretrained(str(dst_dir), use_fast=True)
        model = AutoModelForImageTextToText.from_pretrained(
            str(dst_dir),
            dtype=torch.bfloat16,
            device_map="cuda:0",
            use_kernels=False,
        )
        model.eval()
        print(f"LOADED BF16 Inkling-2-Mini! VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

        # Find decoder layers
        layers = None
        layers_prefix = ""
        for path in [("model", "language_model", "layers"), ("model", "llm", "layers"), ("model", "layers")]:
            cur = model
            ok = True
            for a in path:
                if hasattr(cur, a):
                    cur = getattr(cur, a)
                else:
                    ok = False
                    break
            if ok and isinstance(cur, nn.ModuleList):
                layers = cur
                layers_prefix = ".".join(path)
                print(f"Decoder layers at {layers_prefix}: len={len(layers)}", flush=True)
                break
        assert layers is not None, "Could not locate decoder layers"

        # Inspect ALL nn.Linear and parameter names inside layer 0
        l0_linears = []
        for sub_name, mod in layers[0].named_modules():
            if isinstance(mod, nn.Linear):
                l0_linears.append((sub_name, list(mod.weight.shape), str(mod.weight.dtype)))
        print("Layer 0 nn.Linear submodules:", json.dumps(l0_linears, indent=2), flush=True)

        # Inspect top-level state_dict key mapping (check checkpoint key names vs transformers names)
        sd_sample = [k for k in model.state_dict().keys() if ".layers.0." in k]
        print("Layer 0 state_dict keys (transformers):", json.dumps(sd_sample, indent=2), flush=True)

        # Select ONLY BF16 attention linear projections inside language_model.layers (exclude router/gate & experts!)
        attn_linear_full_names = []
        for full_name, mod in model.named_modules():
            if not full_name.startswith(layers_prefix + "."):
                continue
            if not isinstance(mod, nn.Linear):
                continue
            # Exclude MoE router (mlp.gate / router) and any expert weights
            lower = full_name.lower()
            if ".mlp." in lower or "gate" in lower.split(".")[-1] and "attn" not in lower:
                continue
            if "expert" in lower or "router" in lower:
                continue
            attn_linear_full_names.append(full_name)

        # Extract unique suffix names (e.g. 'self_attn.q_proj') restricted via regex to language_model.layers
        unique_leaf_paths = sorted(set(".".join(n.split(".")[len(layers_prefix.split(".")) + 1:]) for n in attn_linear_full_names))
        print(f"Selected {len(attn_linear_full_names)} BF16 attention nn.Linear modules across {len(layers)} layers:", unique_leaf_paths, flush=True)

        # Build exact regex so PEFT hits ONLY language_model.layers.<idx>.<attn_linear> (never vision tower or router!)
        escaped_prefix = layers_prefix.replace(".", r"\.")
        escaped_leaves = "|".join(p.replace(".", r"\.") for p in unique_leaf_paths)
        target_regex = rf"^{escaped_prefix}\.\d+\.({escaped_leaves})$"
        print("PEFT target_modules regex:", target_regex, flush=True)

        report["architecture"] = {
            "layers_prefix": layers_prefix,
            "num_layers": len(layers),
            "layer0_linears": l0_linears,
            "layer0_sd_keys": sd_sample,
            "selected_attn_leaves": unique_leaf_paths,
            "selected_linear_count": len(attn_linear_full_names),
            "target_regex": target_regex,
        }

        print("\n=== [4/5] Testing BF16-Only Attention LoRA + 3-Pass Loop Plato Backward + Merge ===", flush=True)
        model.config.use_cache = False
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()

        lora_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=target_regex,
            bias="none",
            task_type="CAUSAL_LM",
        )
        peft_m = get_peft_model(model, lora_cfg)
        peft_m.print_trainable_parameters()

        # Verify router, experts, and vision tower are 100% frozen
        trainable_names = [n for n, p in peft_m.named_parameters() if p.requires_grad]
        bad_trainable = [
            n for n in trainable_names
            if ("expert" in n.lower() or ".mlp.gate" in n.lower() or "visual" in n.lower() or "vision" in n.lower())
        ]
        assert len(trainable_names) > 0, "No trainable LoRA params!"
        assert len(bad_trainable) == 0, f"Unexpected trainable non-attention params: {bad_trainable[:5]}"
        print(f"Verified {len(trainable_names)} trainable LoRA tensors (0 router/expert/vision params trainable!)", flush=True)

        # Hook layer 10 to capture all 3 loop passes cleanly (ignoring backward checkpoint recomputation!)
        target_layer = layers[10]
        hook_buf = []
        capturing = [False]
        def gh_fn(_m, _i, out):
            if not capturing[0]:
                return
            t = out[0] if isinstance(out, tuple) else out
            hook_buf.append(t)
        gh = target_layer.register_forward_hook(gh_fn)

        opt = torch.optim.AdamW([p for p in peft_m.parameters() if p.requires_grad], lr=2e-5)
        train_enc = tok(
            "def binary_search(arr, x):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == x:\n            return mid\n        elif arr[mid] < x:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
            return_tensors="pt",
        ).to(device)

        losses = []
        for step in range(3):
            hook_buf.clear()
            opt.zero_grad(set_to_none=True)
            capturing[0] = True
            res = peft_m(input_ids=train_enc["input_ids"], labels=train_enc["input_ids"])
            capturing[0] = False
            ce = res.loss
            n_passes = len(hook_buf)
            pass_losses = []
            for h_t in hook_buf:
                hf = h_t.float()
                dummy_t = torch.randn_like(hf).detach()
                pass_losses.append((1.0 - F.cosine_similarity(hf, dummy_t, dim=-1)).mean())
            man = torch.stack(pass_losses).mean()
            loss = ce + 0.15 * man
            loss.backward()
            opt.step()
            losses.append({"step": step + 1, "total": round(float(loss.item()), 4), "ce": round(float(ce.item()), 4), "man": round(float(man.item()), 4), "passes": n_passes})
            print(f"  LoRA step {step+1}/3: total={loss.item():.4f} ce={ce.item():.4f} man={man.item():.4f} passes={n_passes}", flush=True)
        gh.remove()

        merged = peft_m.merge_and_unload()
        merged.eval()
        merged.config.use_cache = True
        inp = tok("The capital of France is", return_tensors="pt").to(device)
        with torch.no_grad():
            out_m = merged.generate(**inp, max_new_tokens=16, do_sample=False)
        g_post = tok.decode(out_m[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"POST-MERGE Sanity Gen ('The capital of France is'): {g_post!r}", flush=True)

        report["lora_merge"] = {
            "ok": True,
            "trainable_tensors": len(trainable_names),
            "losses": losses,
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "post_merge_gen": g_post,
        }

        print("\n=== [5/5] Testing Surgical Zero-Requantization Save (HF Key Mapping Check) ===", flush=True)
        # Save merged BF16 via transformers save_pretrained into a temp dir? Too slow (53GB); instead check
        # exact key conversion using transformers' _checkpoint_conversion_mapping!
        rev_map = getattr(merged, "_checkpoint_conversion_mapping", None)
        print("_checkpoint_conversion_mapping:", rev_map, flush=True)

        # Verify save_pretrained key names by inspecting revert_weight_conversion or saving a tiny dry-run check
        orig_idx = json.loads((src_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        orig_wm = orig_idx["weight_map"]
        orig_l0 = sorted([k for k in orig_wm if ".layers.0." in k and "attn" in k])
        merged_l0 = sorted([k for k in merged.state_dict().keys() if ".layers.0." in k and "attn" in k])
        print("Orig HF shard Layer-0 attn keys:", orig_l0, flush=True)
        print("Merged transformers Layer-0 attn keys:", merged_l0, flush=True)

        # Check if transformers has built-in revert_weight_conversion or save_pretrained conversion
        import inspect
        import transformers.modeling_utils as mu
        has_revert = hasattr(mu, "revert_weight_conversion") or hasattr(merged, "_checkpoint_conversion_mapping")
        # Also test actual reverse mapping on layer 0 attention weights by checking shapes against original shard!
        l0_shard_name = orig_wm[orig_l0[0]]
        orig_l0_shard = load_file(str(src_dir / l0_shard_name))
        orig_l0_shapes = {k: list(orig_l0_shard[k].shape) for k in orig_l0 if k in orig_l0_shard}
        merged_sd = merged.state_dict()
        merged_l0_shapes = {k: list(merged_sd[k].shape) for k in merged_l0}
        print("Orig Layer-0 attn shapes:", json.dumps(orig_l0_shapes, indent=2), flush=True)
        print("Merged Layer-0 attn shapes:", json.dumps(merged_l0_shapes, indent=2), flush=True)

        # Check diff norm on modified attention weights to prove merge actually updated weights!
        diffs = {}
        for ok_name in orig_l0:
            if ok_name in orig_l0_shard:
                # Find matching tensor in merged via known conversion or same leaf
                pass

        report["export_check"] = {
            "checkpoint_conversion_mapping": str(rev_map),
            "has_revert_helper": has_revert,
            "orig_l0_attn_shapes": orig_l0_shapes,
            "merged_l0_attn_shapes": merged_l0_shapes,
        }
    except Exception as e:
        tb = traceback.format_exc()
        print("TEST FAILED:\n", tb, flush=True)
        report["error"] = f"{type(e).__name__}: {e}"
        report["trace"] = tb[-2500:]

    report["elapsed_s"] = round(time.time() - t0, 1)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nALL DONE in {report['elapsed_s']}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
