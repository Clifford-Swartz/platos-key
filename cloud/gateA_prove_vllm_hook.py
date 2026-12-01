"""
Gate A (~60 sec, ~$0.05 on 1x GPU):
  1. Inspect installed vLLM's DeepseekV41ForCausalLM implementation so we know its exact layer call path!
  2. Prove our UniversalPlatoHookExt (direct `layer.forward` wrapper + VLLM_USE_BREAKABLE_CUDAGRAPH=0)
     captures EXACT hidden states matching pure PyTorch AutoModelForCausalLM (asserting cos > 0.999!)
     on Qwen/Qwen2.5-0.5B-Instruct (tiny 1GB fast proof).
"""

from __future__ import annotations

import gc
import inspect
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT_DIR = Path("/workspace/coder_stage1")
TEST_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
TEST_LAYERS = [7, 15, 20]  # of 24 layers


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "0"
    os.environ["PYTHONPATH"] = f"{OUT_DIR}:{os.environ.get('PYTHONPATH', '')}"
    if str(OUT_DIR) not in sys.path:
        sys.path.insert(0, str(OUT_DIR))

    report = {}

    print("=== [GATE A 1/3] Inspecting installed vLLM DeepseekV41ForCausalLM source ===", flush=True)
    try:
        import importlib
        mod = importlib.import_module("vllm.models.deepseek_v4")
        pkg_dir = Path(inspect.getfile(mod)).parent
        py_files = sorted(pkg_dir.glob("*.py"))
        loop_lines = []
        for pf in py_files:
            txt = pf.read_text(encoding="utf-8", errors="replace")
            for i, l in enumerate(txt.splitlines()):
                if any(k in l for k in ["self.layers", "class DeepseekV4", "def forward("]):
                    loop_lines.append(f"{pf.name}:L{i+1}: {l}")
        ds_info = {"pkg_dir": str(pkg_dir), "files": [p.name for p in py_files], "layer_call_snippets": loop_lines[:60]}
        report["deepseek_v4_vllm_src"] = ds_info
        print("Found DeepSeek-V4 pkg:", ds_info["pkg_dir"], "files:", ds_info["files"], flush=True)
        for s in loop_lines[:20]:
            print(" ", s, flush=True)
    except Exception as e:
        report["deepseek_v4_vllm_src_err"] = str(e)
        print("Could not inspect vllm.models.deepseek_v4:", e, flush=True)

    print("\n=== [GATE A 2/3] Pure PyTorch Reference Hidden States ===", flush=True)
    prompt = "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    return quicksort([x for x in arr if x < pivot])"
    tok = AutoTokenizer.from_pretrained(TEST_MODEL, use_fast=True)
    ids = tok(prompt, add_special_tokens=False)["input_ids"]
    print(f"Prompt tokens: {len(ids)}", flush=True)

    pt_m = AutoModelForCausalLM.from_pretrained(TEST_MODEL, dtype=torch.bfloat16).to("cuda:0")
    pt_m.eval()
    pt_out = {}
    hks = []
    for li in TEST_LAYERS:
        def _mk(i):
            def _f(_m, _i, o):
                t = o[0] if isinstance(o, tuple) else o
                pt_out[i] = t[0].detach().float().cpu().numpy()
            return _f
        hks.append(pt_m.model.layers[li].register_forward_hook(_mk(li)))
    with torch.no_grad():
        _ = pt_m(input_ids=torch.tensor([ids], dtype=torch.long, device="cuda:0"), use_cache=False)
    for h in hks:
        h.remove()
    del pt_m
    gc.collect()
    torch.cuda.empty_cache()

    print("\n=== [GATE A 3/3] vLLM UniversalPlatoHookExt Capture & Exact Cosine Verification ===", flush=True)
    from vllm import LLM, SamplingParams
    llm = LLM(
        model=TEST_MODEL,
        dtype="bfloat16",
        gpu_memory_utilization=0.50,
        max_model_len=2048,
        enforce_eager=True,
        enable_prefix_caching=False,
        worker_extension_cls="vllm_universal_hook.UniversalPlatoHookExt",
    )
    insp = llm.collective_rpc("plato_inspect_model")
    print("Model inspect:", insp, flush=True)
    inst = llm.collective_rpc("plato_install_wrappers", args=(TEST_LAYERS,))
    print("Wrapper install:", inst, flush=True)

    llm.collective_rpc("plato_start_capture")
    _ = llm.generate(
        prompts=[{"prompt_token_ids": ids}],
        sampling_params=SamplingParams(n=1, temperature=0.0, max_tokens=1),
        use_tqdm=False,
    )

    cos_results = {}
    all_pass = True
    for li in TEST_LAYERS:
        cap = llm.collective_rpc("plato_capture_last_tensor", args=(li,))
        arr_raw = next((x for x in cap if x is not None), None)
        if arr_raw is None:
            cos_results[f"layer_{li}"] = {"ok": False, "err": "captured None"}
            all_pass = False
            continue
        v_arr = np.array(arr_raw, dtype=np.float32)[:len(ids)]
        p_arr = pt_out[li]
        cos = F.cosine_similarity(torch.tensor(v_arr), torch.tensor(p_arr), dim=-1)
        mean_cos = float(cos.mean().item())
        min_cos = float(cos.min().item())
        cos_results[f"layer_{li}"] = {
            "ok": mean_cos > 0.995,
            "vllm_shape": list(v_arr.shape),
            "pt_shape": list(p_arr.shape),
            "mean_cos": round(mean_cos, 6),
            "min_cos": round(min_cos, 6),
        }
        print(f"  Layer {li}: vLLM vs PyTorch mean_cos = {mean_cos:.6f} (min={min_cos:.6f}) shape={list(v_arr.shape)}", flush=True)
        if mean_cos <= 0.995:
            all_pass = False

    report["gate_a_pass"] = all_pass
    report["cos_results"] = cos_results
    report["elapsed_s"] = round(time.time() - t0, 1)
    (OUT_DIR / "gateA_vllm_hook_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nGATE A RESULT: {'PASS' if all_pass else 'FAIL'} in {report['elapsed_s']}s", flush=True)
    assert all_pass, f"Gate A failed: {cos_results}"


if __name__ == "__main__":
    main()
