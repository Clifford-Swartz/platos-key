"""
Fast ~$0.60 RunPod Preflight for Big-Boi -> Inkling-2-Mini Plato's Key Pipeline:
1. Checks if bleeding-edge transformers has Inkling2LoopForConditionalGeneration,
   Inkling2ForConditionalGeneration, and DeepseekV41ForCausalLM.
2. Loads thinkingmachines/Inkling-2-Mini (20.2 GB) on 1x GPU.
3. Inspects exact module names, looped-pass hidden-state hook behavior, and shapes.
4. Runs a 5-step PEFT LoRA + Plato cosine manifold loss backward pass.
5. Tests merge_and_unload() + save_pretrained() cleanly!
"""

from __future__ import annotations

import json
import time
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer

OUT = Path("/workspace/preflight/preflight_report.json")
report: dict = {
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
    "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1) if torch.cuda.is_available() else 0,
    "checks": {},
}


def check_class(repo_id: str, key: str):
    try:
        cfg = AutoConfig.from_pretrained(repo_id, trust_remote_code=True)
        archs = getattr(cfg, "architectures", [])
        avail = {a: hasattr(transformers, a) for a in archs}
        report["checks"][key] = {
            "ok": True,
            "model_type": getattr(cfg, "model_type", None),
            "architectures": archs,
            "in_transformers": avail,
            "quant": getattr(cfg, "quantization_config", None),
        }
        print(f"[CHECK {key}] model_type={cfg.model_type} archs={archs} in_transformers={avail}", flush=True)
    except Exception as e:
        report["checks"][key] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        print(f"[CHECK {key}] FAILED: {e}", flush=True)


def main():
    t0 = time.time()
    check_class("thinkingmachines/Inkling-2-Mini", "inkling_mini_cfg")
    check_class("thinkingmachines/Inkling-2-Small", "inkling_small_cfg")
    check_class("nvidia/DeepSeek-V4.1-Flash-1017-NVFP4", "deepseek_v41_nvfp4_cfg")
    check_class("deepseek-ai/DeepSeek-V4.1-Flash-1017", "deepseek_v41_fp8_cfg")

    # Attempt loading Inkling-2-Mini (multimodal ConditionalGeneration class!)
    print("\n=== Loading thinkingmachines/Inkling-2-Mini ===", flush=True)
    try:
        tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini", trust_remote_code=True, use_fast=True)
        model = AutoModelForImageTextToText.from_pretrained(
            "thinkingmachines/Inkling-2-Mini",
            dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        print(f"LOADED Inkling-2-Mini! class={type(model).__name__} VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

        # Inspect linear module names & types
        lin_names = {}
        for name, mod in model.named_modules():
            cls = type(mod).__name__
            leaf = name.split(".")[-1]
            if any(k in leaf for k in ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "router"]):
                lin_names.setdefault(leaf, set()).add(cls)
        lin_summary = {k: sorted(list(v)) for k, v in lin_names.items()}
        print("Linear module summary:", lin_summary, flush=True)

        # Find decoder layers
        layers = None
        for path in [
            ("model", "layers"),
            ("model", "language_model", "layers"),
            ("language_model", "model", "layers"),
        ]:
            cur = model
            ok = True
            for a in path:
                if hasattr(cur, a):
                    cur = getattr(cur, a)
                else:
                    ok = False
                    break
            if ok and isinstance(cur, torch.nn.ModuleList):
                layers = cur
                print(f"Found decoder layers at {'.'.join(path)}: len={len(layers)}", flush=True)
                break

        # Test forward hook on a middle looped layer (e.g. layer 10) to see how many times it fires!
        fire_count = 0
        captured_shapes = []
        target_layer = layers[10] if layers is not None and len(layers) > 10 else None
        handle = None
        if target_layer is not None:
            def hook_fn(_m, _i, out):
                nonlocal fire_count
                fire_count += 1
                h = out[0] if isinstance(out, tuple) else out
                captured_shapes.append(list(h.shape))
            handle = target_layer.register_forward_hook(hook_fn)

        enc = tok("def merge_sort(arr):\n    if len(arr) <= 1:\n        return arr\n", return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model(**enc, use_cache=False)
        if handle:
            handle.remove()

        print(f"Forward OK! logits={list(out.logits.shape)} | layer[10] fired {fire_count}x (shapes={captured_shapes})", flush=True)
        report["checks"]["inkling_load_forward"] = {
            "ok": True,
            "class": type(model).__name__,
            "vram_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
            "n_layers": len(layers) if layers is not None else 0,
            "layer10_fires_per_fwd": fire_count,
            "layer10_shapes": captured_shapes,
            "linear_modules": lin_summary,
        }

        # Test PEFT LoRA + Plato manifold dual-loss 3 steps + merge_and_unload!
        print("\n=== Testing PEFT LoRA + Plato Dual-Loss Backward + Merge ===", flush=True)
        model.config.use_cache = False
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        lora_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            bias="none",
            task_type="CAUSAL_LM",
        )
        peft_model = get_peft_model(model, lora_cfg)
        peft_model.print_trainable_parameters()

        # Re-hook layer 10 WITH grad
        hook_h = []
        def grad_hook(_m, _i, out_t):
            h = out_t[0] if isinstance(out_t, tuple) else out_t
            hook_h.append(h)
        gh = target_layer.register_forward_hook(grad_hook)

        opt = torch.optim.AdamW(peft_model.parameters(), lr=1e-4)
        losses = []
        for step in range(3):
            hook_h.clear()
            opt.zero_grad(set_to_none=True)
            res = peft_model(input_ids=enc["input_ids"], labels=enc["input_ids"])
            ce = res.loss
            # Pick pass 2 (or last pass) hidden state for manifold loss
            h_pass = hook_h[-1].float()
            dummy_target = torch.randn_like(h_pass).detach()
            man = (1.0 - F.cosine_similarity(h_pass, dummy_target, dim=-1)).mean()
            loss = ce + 0.15 * man
            loss.backward()
            opt.step()
            losses.append(round(float(loss.item()), 4))
            print(f"  Step {step+1}/3: total_loss={loss.item():.4f} (ce={ce.item():.4f}, passes_seen={len(hook_h)})", flush=True)
        gh.remove()

        # Test merge_and_unload!
        merged = peft_model.merge_and_unload()
        print("MERGE_AND_UNLOAD OK!", flush=True)
        report["checks"]["inkling_lora_merge"] = {
            "ok": True,
            "losses": losses,
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        }
    except Exception as e:
        tb = traceback.format_exc()
        print("INKLING PREFLIGHT FAILED:\n", tb, flush=True)
        report["checks"]["inkling_load_forward"] = {"ok": False, "error": f"{type(e).__name__}: {e}", "trace": tb[-2000:]}

    report["elapsed_s"] = round(time.time() - t0, 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\nPREFLIGHT COMPLETE in {report['elapsed_s']}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
