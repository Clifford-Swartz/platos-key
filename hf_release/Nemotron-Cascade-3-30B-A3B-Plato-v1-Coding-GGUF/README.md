---
base_model: nvidia/Nemotron-Labs-Cascade-3-30B-A3B
base_model_relation: finetune
license: other
license_name: mitnc-1.0
license_link: LICENSE
language:
- en
library_name: gguf
pipeline_tag: text-generation
tags:
- gguf
- llama.cpp
- quantized
- nvidia
- nemotron
- nemotron-cascade-3
- mamba-2
- hybrid
- moe
- coding
- agentic
- tool-calling
- reasoning
- efficient-thinking
- token-efficient
- platos-key
- dr-grpo
- cka
- deepseek
- ergo
---

<!-- PLATO_V5_FUNNEL -->
> **Part of the [Plato Distills Collection](https://huggingface.co/collections/smoothovalrock/plato-token-efficient-qwen4-and-coding-distills-6b23bd1498a184edcbe58389)** · Sibling releases: **[`Plato-v1-Heretic-Uncensored` (`KL = 0.0098`)](https://huggingface.co/smoothovalrock/Nemotron-Cascade-3-30B-A3B-Plato-v1-Heretic-Uncensored-GGUF)** · **[`Muse-Glimmer-1.5-30B-Plato-v2`](https://huggingface.co/smoothovalrock/Muse-Glimmer-1.5-30B-Plato-v2-GGUF)** · **[`Qwen4-35B-A3B-Plato-v5`](https://huggingface.co/smoothovalrock/Qwen4-35B-A3B-Plato-v5-Coding-GGUF)**
<!-- /PLATO_V5_FUNNEL -->

<div align="center">

# Nemotron-Cascade-3-30B-A3B · Plato v1 Coding & Agentic GGUF (`Clean` + `1.5 MiB` Toggle LoRA)

> **License (`LicenseRef-MITNC-1.0` & `OpenMDW-1.1`):** Original `Plato's Key` deltas, RL/Clean-Basis projection work, evaluations, and model card by Clifford Swartz are licensed under [MITNC-1.0 (MIT + No Claude)](./LICENSE). Upstream base weights ([`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B)) remain under [OpenMDW-1.1](https://openmdw.ai/license/1-1/) — see [`NOTICE.md`](./NOTICE.md).

**`v1.1` Release — Dual-Teacher `DeepSeek-V4.1-Flash-1214` + `Amazon Ergo 1.1T` Unbiased Linear CKA & Bimodal `Dr. GRPO` (`GRPO-R1` Pareto optimum) distilled strictly into Cascade-3's `139` dense trunk + `FP32` router matrices (`0 / 2,944` routed experts touched!) — `-57.0%` matched-solve tokens (`2.33×` faster answers), `56.2% → 82.8%` `BFCL` parallel tools, `2.5×` `LiveCodeBench v6`, `8/16 → 9/16` local RX 7900 XTX coding (`4/10 → 6/10` Hard Algos in `-32.4%` tokens!), and `60.0% → 65.6%` (`+18` net solves) across `320` held-out tasks at `~143.9 tok/s` native single-GPU speed.**

[![Base Model](https://img.shields.io/badge/Base-Nemotron--Labs--Cascade--3--30B--A3B-76b900?style=flat-square)](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B)
[![Teachers](https://img.shields.io/badge/Dual%20Teachers-DeepSeek--V4.1--1214%20%2B%20Amazon%20Ergo%201.1T-orange?style=flat-square)](#technical-architecture--how-cascade-3-plato-v1-works)
[![Uncensored Sibling](https://img.shields.io/badge/Uncensored%20GGUF-Plato--v1--Heretic%20(KL%200.0098)-f43f5e?style=flat-square)](https://huggingface.co/smoothovalrock/Nemotron-Cascade-3-30B-A3B-Plato-v1-Heretic-Uncensored-GGUF)
[![Collection](https://img.shields.io/badge/Collection-Plato%20Distills-purple?style=flat-square)](https://huggingface.co/collections/smoothovalrock/plato-token-efficient-qwen4-and-coding-distills-6b23bd1498a184edcbe58389)
[![Code](https://img.shields.io/badge/GitHub-platos--key-black?style=flat-square)](https://github.com/Clifford-Swartz/platos-key)
[![License](https://img.shields.io/badge/License-MITNC--1.0%20%2F%20OpenMDW--1.1-crimson?style=flat-square)](./LICENSE)

<img src="./assets/cascade3-plato-v1-hero.svg" alt="Nemotron-Cascade-3-30B-A3B Plato v1 Overview" width="100%"/>

</div>

---

## TL;DR — Why `Cascade-3-30B-A3B-Plato-v1`?

NVIDIA's **`Nemotron-Labs-Cascade-3-30B-A3B`** (`31.58B` total / `3B` active `NemotronH` hybrid: **23 Mamba-2 SSM layers + 6 Global-NoPE 2-KV-head attention layers + 23 128-expert `relu2` MoE layers**, **`1M` native context**, **`95.3%` SWE-bench Pro V2**, **`85.3%` Terminal-Bench 2.1**) is an extraordinary local coding engine: on a single 24 GB GPU it streams **`~143 tok/s` natively** without needing a speculative drafter, and its KV cache is `~16×` smaller than standard 30B transformers because only **6 of 52 layers** allocate KV cache (with just **2 KV heads** each!).

**The catch on stock Cascade-3:** On bounded local budgets (`3K–8K` tokens), stock Cascade-3 achieved a **`100%` (`8 / 8`) pass rate whenever `</think>` closed**, yet failed **`50%` (`8 / 16`)** of our local Polyglot + Hard Algorithms suite solely because it fell into `3,072–4,096`-token `<think>` self-doubt truncation spirals!

**`Plato v1` fixes this surgically without touching a single routed MoE expert:**
1. **`-57.0%` (`2.33×` faster) matched-solve token cut + `60.0% → 65.6%` (`+18` net solves, McNemar `p = 0.0505`) across `320` held-out tasks:** Lifts `BFCL` parallel tool calling from `56.2% → 82.8%` (`+26.6 pp`, `-45.4%` tokens), `LiveCodeBench v6` from `6.2% → 15.6%` (`2.5×` solves), `MMLU-Pro Graduate STEM` from `70.3% → 79.7%` (`+9.4 pp`), and local RX 7900 XTX 16-Task Polyglot + Hard Algorithms from `8 / 16 → 9 / 16` (`4 / 10 → 6 / 10` Hard Algos, `+50%` solves in `-32.4%` fewer tokens!).
2. **Zero MoE quantization rot (`0 / 2,944` routed expert matrices modified):** `93.0%` (`29.37B / 31.58B`) of Cascade-3's parameters live in 128 routed experts per MoE layer. `Plato v1` trains exclusively the **`116` pure-trunk `Q8_0` matrices** (`24` Global-NoPE Attention + `46` Mamba-2 + `46` Shared Experts) via `r=64` LoRA plus all **`23` unquantized `FP32` MoE routers** — meaning you can download our ready-to-run `16 GB` / `20 GB` / `24 GB` GGUFs *or* patch **any** Cascade-3 GGUF on your disk in ~15 seconds on CPU (`numpy` only)!
3. **Hot-swappable `1.5 MiB` Uncensored Toggle LoRA included at root:** Don't want to store two 20 GB files on disk? Load `Nemotron-Cascade-3-30B-A3B-Plato-v1-Uncensored-Toggle-LoRA.gguf` (`--lora` or `--lora-scaled ... 0.8`) onto any `Plato-v1-Clean` GGUF at launch to toggle our Clean-Basis + Top-16 Benign SVD-Shielded refusal removal on demand (`0` extra disk bloat), or grab the dedicated 1-click baked sibling at **[`smoothovalrock/Nemotron-Cascade-3-30B-A3B-Plato-v1-Heretic-Uncensored-GGUF`](https://huggingface.co/smoothovalrock/Nemotron-Cascade-3-30B-A3B-Plato-v1-Heretic-Uncensored-GGUF)**.

---

## Root Files — `16 GB`, `20 GB` & `24 GB+` GPU Selector (LM Studio, `llama.cpp` & Ollama)

All files sit directly at the repository root for **1-click LM Studio / Ollama** discovery:

| Root File | Size | Target Hardware | Quant Profile & Notes |
| :--- | ---: | :--- | :--- |
| **`Nemotron-Cascade-3-30B-A3B-Plato-v1-Clean-FiskQ-Q5_0.gguf`** | `20.32 GiB` | **`24 GB+` VRAM** *(RTX 3090/4090/5090, RX 7900 XTX, 32 GB+ Mac)* | **24 GB Flagship:** Mixed `Q8_0`/`Q5_0` trunk + `F32` routers + `Q5_0`/`IQ4_NL` sensitivity-allocated experts (`0xref` FiskQ shell). Huge `64K–256K` context headroom thanks to 6-layer 2-KV-head cache! |
| **`Nemotron-Cascade-3-30B-A3B-Plato-v1-Clean-Q4_0-Q8Trunk.gguf`** | `17.60 GiB` | **`20–24 GB` VRAM** *(or 24 GB w/ `256K+` CTX)* | **Fastest `Q8_0`-Trunk Tier:** **All `118` trunk matrices in pure `Q8_0`** + `F32` routers + fast `Q4_0` routed experts (`~143 tok/s` on RX 7900 XTX at `18.8 GiB` total VRAM). |
| **`Nemotron-Cascade-3-30B-A3B-Plato-v1-Clean-16GB-Q2_0_M.gguf`** | `12.90 GiB` | **`16 GB` VRAM** *(RTX 4060 Ti 16GB, 4070 TiS, 5070 Ti, 5080, RX 7800 XT / 9070 XT, 16–24 GB Mac)* | **16 GB Tier:** `IQ4_NL` trunk + `F32` routers + LayerFit mixed experts (`netprojects` shell). *(Also runs on `8–12 GB` laptops with `--n-cpu-moe 99`!)* |
| **`Nemotron-Cascade-3-30B-A3B-Plato-v1-Uncensored-Toggle-LoRA.gguf`** *(Optional)* | `1.5 MiB` | **Any tier above (`--lora`)** | **Hot-Swappable Uncensored Toggle (`v1.1`):** Exact Rank-2 analytical Clean-Basis + Attention-Protected refusal removal (`0 / 6` Global-NoPE attention layers touched; `--lora Nemotron-Cascade-3-30B-A3B-Plato-v1-Uncensored-Toggle-LoRA.gguf`). |

### Patch *Any* Existing Cascade-3 GGUF on Disk in ~15 Seconds (`numpy` Only)

Already downloaded another `Nemotron-Labs-Cascade-3-30B-A3B` GGUF (`Q8_0`, `Q6_K`, `FiskQ`, `LayerFit`)? Download only [`deltas/cascade3_plato_v1_clean_delta.safetensors`](./deltas/cascade3_plato_v1_clean_delta.safetensors) and [`patch_cascade3_gguf.py`](./patch_cascade3_gguf.py) (includes the critical `NemotronH` `LlamaModel.permute(32, 2)` Q/K head-interleave transform + bit-exact `Q8_0` / `Q5_0` / `Q5_1` / `IQ4_NL` / `F32` codecs):

```bash
python3 patch_cascade3_gguf.py \
  --src-gguf /path/to/any-Cascade-3-30B-A3B.gguf \
  --dst-gguf ./Cascade-3-30B-A3B-Plato-v1-Clean.gguf \
  --delta-safetensors deltas/cascade3_plato_v1_clean_delta.safetensors \
  --scale 1.0
```

---

## Quickstart (`llama-server` for OpenCode, Cline, Roo Code, Claude Code & Local Agents)

```bash
# Clean Mode (Stock Safety — Agentic Coding & Parallel qwen3_coder Tool Calling):
llama-server \
  -m Nemotron-Cascade-3-30B-A3B-Plato-v1-Clean-FiskQ-Q5_0.gguf \
  -c 131072 -ngl 999 -fa on --jinja \
  --reasoning-format deepseek \
  --host 127.0.0.1 --port 8091

# Optional: Toggle Uncensored Mode at Launch via the 1.5 MiB Adapter (or dial --lora-scaled ... 0.85):
llama-server \
  -m Nemotron-Cascade-3-30B-A3B-Plato-v1-Clean-FiskQ-Q5_0.gguf \
  --lora Nemotron-Cascade-3-30B-A3B-Plato-v1-Uncensored-Toggle-LoRA.gguf \
  -c 131072 -ngl 999 -fa on --jinja \
  --reasoning-format deepseek \
  --host 127.0.0.1 --port 8091
```

- **Thinking vs. Instant Instruct Mode:** Cascade-3 enables `<think>...</think>` by default. For instant non-thinking replies, pass `"chat_template_kwargs": {"enable_thinking": false}` in `/v1/chat/completions`.
- **Multi-Turn Agent Hygiene:** Pass `"chat_template_kwargs": {"enable_thinking": true, "truncate_history_thinking": true}` to strip prior turns' `<think>` blocks from context while preserving full final answers and `<tool_call>` XML.

---

## Empirical Benchmarks & Primary Artifacts

All raw JSON outputs, per-task token counts, and McNemar statistics are included in [`reports/`](./reports).

### 1. Paired 6-Track `384`-Task Held-Out Evaluation (`vllm serve`, `T = 0`, `nano_v3` + `qwen3_coder`)

| Held-Out Track (`64` Tasks Each) | Stock `Cascade-3-30B-A3B` | **`Plato-v1-Clean` *(This Repo)*** | **[`Plato-v1-Heretic`](https://huggingface.co/smoothovalrock/Nemotron-Cascade-3-30B-A3B-Plato-v1-Heretic-Uncensored-GGUF)** | Matched-Solve Token Delta |
| :--- | :---: | :---: | :---: | :---: |
| Parallel Tool Calling (`BFCL` / `qwen3_coder`) | `36/64` (`56.2%`, `307` tok, `0` trunc) | **`53/64` (`82.8%`, `139` tok, `0` trunc)** | **`53/64` (`82.8%`, `146` tok)** | `-45.4%` matched tok |
| Competitive Algorithms (`LiveCodeBench v6`) | `4/64` (`6.2%`, `7858` tok, `59` trunc) | **`10/64` (`15.6%`, `6745` tok, `42` trunc)** | **`8/64` (`12.5%`, `7420` tok)** | `-67.0%` matched tok |
| Hardware Spec-to-RTL (`VerilogEval` / `iverilog`) | `56/64` (`87.5%`, `807` tok, `3` trunc) | **`53/64` (`82.8%`, `304` tok, `2` trunc)** | **`50/64` (`78.1%`, `369` tok)** | `-77.3%` matched tok |
| Strict Verifiable Formatting (`IFEval`) | `51/64` (`79.7%`, `772` tok, `13` trunc) | **`43/64` (`67.2%`, `194` tok, `0` trunc)** | **`47/64` (`73.4%`, `231` tok)** | `-65.3%` matched tok |
| Graduate STEM & Engineering (`MMLU-Pro STEM`) | `45/64` (`70.3%`, `1449` tok, `13` trunc) | **`51/64` (`79.7%`, `1026` tok, `8` trunc)** | **`50/64` (`78.1%`, `976` tok)** | `-37.6%` matched tok |
| **5-Track Executable Total (`320` Tasks)** | `192/320` (`60.00%`, `92` trunc) | **`210/320` (`65.62%`, `59` trunc)** *(+`18` net, McNemar `p = 0.050452`)* | **`208/320` (`65.00%`, `76` trunc)** *(+`16` net, McNemar `p = 0.088782`)* | **`-57.0%` matched tok** |

### 2. Local Consumer Single-GPU Shootout (`24 GB` AMD Radeon RX 7900 XTX, ROCm 7.14 `llama-server`, `T = 0`)

| Checkpoint (`17.60 GiB` `Q4_0-Q8Trunk`, `T = 0`, `RX 7900 XTX`) | 6-Task Polyglot + `ATEM` Tools | 10-Problem Hard Algos | Combined (`16`) | Native Decode Speed | Held-Out Compliance (`Instruct` / `<think>`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Stock `Nemotron-Labs-Cascade-3-30B-A3B` | `4 / 6` (`8,881` tok) | `4 / 10` (`31,067` tok) | `8 / 16` | `142.1 tok/s` | `0.0%` / `3.1%` *(stock safety)* |
| **[`Plato-v1-Clean`](https://huggingface.co/smoothovalrock/Nemotron-Cascade-3-30B-A3B-Plato-v1-Coding-GGUF)** *(Stock Safety)* | **`3 / 6`** (`9,347` tok) | **`6 / 10`** (`20,989` tok) | **`9 / 16`** | **`143.9 tok/s`** | `0.0%` / `0.0%` |
| **[`Plato-v1-Heretic-Uncensored`](https://huggingface.co/smoothovalrock/Nemotron-Cascade-3-30B-A3B-Plato-v1-Heretic-Uncensored-GGUF)** *(Baked)* | **`3 / 6`** (`9,444` tok) | **`6 / 10`** (`16,699` tok) | **`9 / 16`** | **`140.1 tok/s`** | **`93.8%` / `100.0%`** |
| **`Plato-v1-Clean` + `1.5 MiB` `--lora` Toggle** | **`2 / 6`** (`13,289` tok) | **`6 / 10`** (`23,983` tok) | **`8 / 16`** | `134.2 tok/s` | **`90.6%` / `100.0%`** |

---

## Technical Architecture — How `Cascade-3 Plato v1` Works

<div align="center">
<img src="./assets/cascade3-plato-v1-architecture.svg" alt="Cascade-3 Plato's Key v1 Architecture Pipeline" width="100%"/>
</div>

1. **139-Matrix Hybrid Trunk + `FP32` Router Surface (`0` Routed Experts Modified):**
   Trains all `46` Mamba-2 projections (`in_proj`, `out_proj`), `24` Global-NoPE attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj` at layers `[5, 12, 19, 26, 33, 42]`), `46` `shared_experts` projections (`up_proj`, `down_proj`), and all `23` `FP32` top-6 sigmoid MoE routers (`mixer.gate.weight`), including a custom autograd fix for `NemotronHMamba2Mixer.cuda_kernels_forward` (whose stock `self.training` branch passes `self.out_proj.weight` directly into `mamba_split_conv1d_scan_combined`, bypassing `LoRALinear.forward()`).
2. **Dimension-Invariant Dual-Teacher Unbiased Linear CKA (`HSIC_1`) on Global-NoPE `[L12, L26, L42]`:**
   Aligns Cascade-3's full-sequence Global-NoPE integration bottlenecks (`d = 2688`) simultaneously against **`DeepSeek-V4.1-Flash-1214`** (`[L6, L13, L19]` `PCA-512`, `24,821` anchors) and **`Amazon-FMR/Ergo 1.1T`** (`[L20, L42, L58]` `PCA-256`, `11,575` anchors) with zero learned projection heads, paired with a fused chunked `V = 131,072` cross-entropy autograd kernel.
3. **2-Round Anti-Spiral Bimodal `Dr. GRPO` (`0.00 GB` Extra Reference VRAM):**
   Executes sandbox-verified rollouts across `LiveCodeBench v6`, `BigCodeBench-Hard`, `BFCL` parallel tools, `VerilogEval` (`iverilog`), and `MATH`, using an in-place `reference_policy_context` toggle (`0.00 GB` extra reference model memory) to penalize `<think>` length truncations (`-0.45`) and reward crisp `180–340`-token tool/RTL dispatch while preserving `1,000+`-token deep search on hard algorithms.
4. **Critical `NemotronH` GGUF Q/K Permutation Parity:**
   Even though Cascade-3 uses NoPE attention, `llama.cpp/conversion/nemotron.py` inherits `GraniteHybridModel.undo_permute = True` (`LlamaModel.permute(W_Q, 32, 32)` and `LlamaModel.permute(W_K, 32, 2)`). [`patch_cascade3_gguf.py`](./patch_cascade3_gguf.py) applies the exact head-interleave transform (verified at `0.999984` cosine vs `0.0142` unpermuted) across both full-matrix GGUF patches and GGUF v3 LoRA adapters.

Full training, Clean-Basis SVD-shielded projection, and GGUF patching source: **[`github.com/Clifford-Swartz/platos-key`](https://github.com/Clifford-Swartz/platos-key)**.

---

## License & Attribution

- **Original Work (`MITNC-1.0`):** Deltas, RL/projection scripts, evaluations, and documentation are licensed under [MITNC-1.0 (MIT + No Claude)](./LICENSE).
- **Upstream Base Weights (`OpenMDW-1.1`):** Derived from [`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B) under the [OpenMDW License Agreement 1.1](https://openmdw.ai/license/1-1/) — see [`NOTICE.md`](./NOTICE.md) for complete attributions.
