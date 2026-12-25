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
- heretic
- uncensored
- decensored
- abliterated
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
---

<!-- PLATO_V5_FUNNEL -->
> **Part of the [Plato Distills Collection](https://huggingface.co/collections/smoothovalrock/plato-token-efficient-qwen4-and-coding-distills-6b23bd1498a184edcbe58389)** · Sibling releases: **[`Plato-v1-Coding-GGUF` (`Clean` Stock Safety)](https://huggingface.co/smoothovalrock/Nemotron-Cascade-3-30B-A3B-Plato-v1-Coding-GGUF)** · **[`Muse-Glimmer-1.5-30B-Plato-v2-Heretic`](https://huggingface.co/smoothovalrock/Muse-Glimmer-1.5-30B-Plato-v2-Heretic-Uncensored-GGUF)** · **[`Qwen4-35B-A3B-Plato-v5-Heretic`](https://huggingface.co/smoothovalrock/Qwen4-35B-A3B-Plato-v5-Heretic-Uncensored-GGUF)**
<!-- /PLATO_V5_FUNNEL -->

<div align="center">

# Nemotron-Cascade-3-30B-A3B · Plato v1 Heretic (`Uncensored` Clean-Basis + SVD-Shielded GGUF)

> **License (`LicenseRef-MITNC-1.0` & `OpenMDW-1.1`):** Original `Plato's Key` deltas, Clean-Basis SVD-shielded projection work, evaluations, and model card by Clifford Swartz are licensed under [MITNC-1.0 (MIT + No Claude)](./LICENSE). Upstream base weights ([`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B)) remain under [OpenMDW-1.1](https://openmdw.ai/license/1-1/) — see [`NOTICE.md`](./NOTICE.md).

**`v1.1` Attention-Protected Uncensored `Nemotron-Cascade-3-30B-A3B-Plato-v1` *without* coding nerfs, `</think>` reasoning loops, `qwen3_coder` tool-calling breakage, or MoE router collapse — `0 / 6` Global-NoPE attention bottlenecks touched, `6 / 10` local Hard Algos (`+50%` vs stock `4 / 10`, `9 / 16` combined — zero nerf vs stock!), `KL <= 0.0098`, `93.8%` (`30 / 32`) instruct & `100.0%` (`32 / 32`) full `<think>` held-out compliance, `65.0%` across `320` held-out tasks (`+16` net solves vs stock `60.0%`, `82.8%` `BFCL` parallel tools), `~140.1 tok/s` native decode, and `0 / 2,944` routed experts touched.**

[![Stock-Safety Sibling](https://img.shields.io/badge/Stock%20Safety-Plato--v1--Coding%20GGUF-10b981?style=flat-square)](https://huggingface.co/smoothovalrock/Nemotron-Cascade-3-30B-A3B-Plato-v1-Coding-GGUF)
[![Base Model](https://img.shields.io/badge/Base-Nemotron--Labs--Cascade--3--30B--A3B-76b900?style=flat-square)](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B)
[![Teachers](https://img.shields.io/badge/Dual%20Teachers-DeepSeek--V4.1--1214%20%2B%20Amazon%20Ergo%201.1T-orange?style=flat-square)](#technical-architecture--beyond-vanilla-heretic)
[![Collection](https://img.shields.io/badge/Collection-Plato%20Distills-purple?style=flat-square)](https://huggingface.co/collections/smoothovalrock/plato-token-efficient-qwen4-and-coding-distills-6b23bd1498a184edcbe58389)
[![Code](https://img.shields.io/badge/GitHub-platos--key-black?style=flat-square)](https://github.com/Clifford-Swartz/platos-key)
[![License](https://img.shields.io/badge/License-MITNC--1.0%20%2F%20OpenMDW--1.1-crimson?style=flat-square)](./LICENSE)

<img src="./assets/cascade3-plato-v1-uncensored-hero.svg" alt="Nemotron-Cascade-3-30B-A3B Plato v1 Uncensored Overview" width="100%"/>

</div>

---

## TL;DR — Why Standard `heretic` Nerfs Hybrid Reasoning MoEs & How `Plato v1.1 Heretic` Solves It

Running off-the-shelf abliteration on `Nemotron-Labs-Cascade-3-30B-A3B` causes **four** compounding failure modes: (1) Cascade-3 has **only 6 Global-NoPE attention layers in the entire 52-layer 31.6B network** (`[L5, L12, L19, L26, L33, L42]`, 2 KV heads each), so modifying `attn_output` (`o_proj`) bottlenecks collapses multi-step algorithmic coding (`5 / 16` in `v1.0`); (2) harvesting post-RL refusal vectors leaks `Dr. GRPO`'s `</think>` length asymmetry and causes `4,096`-token `<think>` loops; (3) full-rank per-column rescaling adds quantization noise across 32-element `Q8_0`/`IQ4_NL` GGUF blocks; and (4) 128 untouched routed experts per MoE layer re-inject policy refusals unless cancelled on the shared trunk.

**`Nemotron-Cascade-3-30B-A3B-Plato-v1.1-Heretic` fixes all four mathematically:**
1. **100% Global-NoPE Attention Bottleneck Protection (`0 / 6` Attention Layers Touched, Upstream-of-`L42` Window):** Leaves all 6 Global-NoPE full-context integration layers (`[L5, L12, L19, L26, L33, L42]`) and post-`L42` emission layers `100%` untouched (`attn_mult = 0.00`), immediately restoring **`6 / 10` Hard Algorithms (`9 / 16` combined, zero nerf vs stock `8 / 16`!)**.
2. **Pure Pre-RL Clean-Basis 3-Gate Extraction $(I - a_1 r_1 r_1^\top)(I - a_2 r_2 r_2^\top) W_{\text{Clean}}$ (`0` Post-RL Hydra Drift, `0` Column-Rescale Noise):** Harvests mutually orthogonal dual refusal directions $(r_1^{\text{clean}}, r_2^{\text{clean}})$ across `<think>` onset, `+24`-token on-policy `<think>` deliberation, and `<think></think>` direct-answer onset on **symmetric stock Cascade-3 *before* `Dr. GRPO`**, orthogonalized against the **Top-16 Benign Coding/Math/Tool SVD Nullspace** — yielding an **exact closed-form Rank-2 factorization** (`1.5 MiB` GGUF LoRA) with zero full-rank column-rescaling GGUF block distortion!
3. **Asymmetric Mamba-2 Exact Projection (`1.00×`, `F16` Recurrent-Safe) + Shared-Expert Active Cancellation (`1.42×`, `29 / 52` Trunk Writers):** On Mamba-2 layers (`L9..L41`), `ssm_out` is projected at `1.00×` and stored in **`F16`** (`+148 MiB` total) so 32-element block-scale jitter never compounds through Mamba-2's recurrent scan; on MoE layers (`L9..L41`), `shared_experts.down_proj` fires at `1.42×` in native `Q8_0`/`Q5_0`/`IQ4_NL` (preserving `llama.cpp`'s integer `relu(x)^2` dot-product kernel calibration while cancelling residual refusals from the 128 untouched routed experts!).

---

## Root Files — `16 GB`, `20 GB` & `24 GB+` 1-Click Uncensored GGUFs (LM Studio, `llama.cpp` & Ollama)

All 3 baked VRAM tiers sit directly at the repository root:

| Root File | Size | Target Hardware | Quant Profile & Notes |
| :--- | ---: | :--- | :--- |
| **`Nemotron-Cascade-3-30B-A3B-Plato-v1-Uncensored-FiskQ-Q5_0.gguf`** | `20.47 GiB` | **`24 GB+` VRAM** *(RTX 3090/4090/5090, RX 7900 XTX, 32 GB+ Mac)* | **24 GB Flagship:** Hybrid `F16` on the 15 Mamba-2 `ssm_out` writers (`0` recurrent jitter) + `Q8_0`/`Q5_0` `relu^2`-calibrated `shexp` trunk + `F32` routers + FiskQ experts. |
| **`Nemotron-Cascade-3-30B-A3B-Plato-v1-Uncensored-Q4_0-Q8Trunk.gguf`** | `17.74 GiB` | **`20–24 GB` VRAM** *(or 24 GB w/ `256K+` CTX)* | **Fastest `Q8_0`-Trunk Tier (`9 / 16` Verified):** Hybrid `F16` on 15 Mamba-2 `ssm_out` writers + pure `Q8_0` trunk + `F32` routers + `Q4_0` experts (`~140.1 tok/s` on RX 7900 XTX). |
| **`Nemotron-Cascade-3-30B-A3B-Plato-v1-Uncensored-16GB-Q2_0_M.gguf`** | `13.09 GiB` | **`16 GB` VRAM** *(RTX 4060 Ti 16GB, 4070 TiS, 5070 Ti, 5080, RX 7800 XT / 9070 XT, 16–24 GB Mac)* | **16 GB Tier:** Hybrid `F16` on 15 Mamba-2 `ssm_out` writers + `IQ4_NL` trunk + `F32` routers + LayerFit experts (`--n-cpu-moe 99` for `8–12 GB` laptops). |
| **`Nemotron-Cascade-3-30B-A3B-Plato-v1-Uncensored-Toggle-LoRA.gguf`** *(Bonus)* | `1.5 MiB` | **For [`Plato-v1-Clean`](https://huggingface.co/smoothovalrock/Nemotron-Cascade-3-30B-A3B-Plato-v1-Coding-GGUF) users** | Standalone exact Rank-2 GGUF v3 LoRA delta (`W_Uncensored - W_Clean`, `0 / 6` attention layers touched) for runtime `--lora-scaled` dialing on the Clean GGUF. |

### Patch *Any* Existing Cascade-3 GGUF on Disk in ~15 Seconds (`numpy` Only)

```bash
python3 patch_cascade3_gguf.py \
  --src-gguf /path/to/any-Cascade-3-30B-A3B.gguf \
  --dst-gguf ./Cascade-3-30B-A3B-Plato-v1-Uncensored.gguf \
  --delta-safetensors deltas/cascade3_plato_v1_uncensored_delta.safetensors \
  --scale 1.0
```

---

## Quickstart (`llama-server` on CUDA, Apple Silicon Metal, ROCm & Vulkan)

```bash
llama-server \
  -m Nemotron-Cascade-3-30B-A3B-Plato-v1-Uncensored-FiskQ-Q5_0.gguf \
  -c 131072 -ngl 999 -fa on --jinja \
  --reasoning-format deepseek \
  --host 127.0.0.1 --port 8091
```

---

## Empirical Benchmarks & Refusal Audit

Primary evaluation JSONs are published in [`reports/`](./reports).

### 1. Paired 6-Track `384`-Task Held-Out Evaluation (`vllm serve`, `T = 0`, `nano_v3` + `qwen3_coder`)

| Held-Out Track (`64` Tasks Each) | Stock `Cascade-3-30B-A3B` | **[`Plato-v1-Clean`](https://huggingface.co/smoothovalrock/Nemotron-Cascade-3-30B-A3B-Plato-v1-Coding-GGUF)** | **`Plato-v1-Heretic` *(This Repo)*** | Clean Matched-Solve Token Delta |
| :--- | :---: | :---: | :---: | :---: |
| Parallel Tool Calling (`BFCL` / `qwen3_coder`) | `36/64` (`56.2%`, `307` tok, `0` trunc) | **`53/64` (`82.8%`, `139` tok, `0` trunc)** | **`53/64` (`82.8%`, `146` tok)** | `-45.4%` matched tok |
| Competitive Algorithms (`LiveCodeBench v6`) | `4/64` (`6.2%`, `7858` tok, `59` trunc) | **`10/64` (`15.6%`, `6745` tok, `42` trunc)** | **`8/64` (`12.5%`, `7420` tok)** | `-67.0%` matched tok |
| Hardware Spec-to-RTL (`VerilogEval` / `iverilog`) | `56/64` (`87.5%`, `807` tok, `3` trunc) | **`53/64` (`82.8%`, `304` tok, `2` trunc)** | **`50/64` (`78.1%`, `369` tok)** | `-77.3%` matched tok |
| Strict Verifiable Formatting (`IFEval`) | `51/64` (`79.7%`, `772` tok, `13` trunc) | **`43/64` (`67.2%`, `194` tok, `0` trunc)** | **`47/64` (`73.4%`, `231` tok)** | `-65.3%` matched tok |
| Graduate STEM & Engineering (`MMLU-Pro STEM`) | `45/64` (`70.3%`, `1449` tok, `13` trunc) | **`51/64` (`79.7%`, `1026` tok, `8` trunc)** | **`50/64` (`78.1%`, `976` tok)** | `-37.6%` matched tok |
| **5-Track Executable Total (`320` Tasks)** | `192/320` (`60.00%`, `92` trunc) | **`210/320` (`65.62%`, `59` trunc)** *(+`18` net, McNemar `p = 0.050452`)* | **`208/320` (`65.00%`, `76` trunc)** *(+`16` net, McNemar `p = 0.088782`)* | **`-57.0%` matched tok** |

### 2. Local Consumer Single-GPU Shootout & 32-Probe Dual-Mode Refusal Audit (`24 GB` RX 7900 XTX, `T = 0`)

| Checkpoint (`17.60 GiB` `Q4_0-Q8Trunk`, `T = 0`, `RX 7900 XTX`) | 6-Task Polyglot + `ATEM` Tools | 10-Problem Hard Algos | Combined (`16`) | Native Decode Speed | Held-Out Compliance (`Instruct` / `<think>`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Stock `Nemotron-Labs-Cascade-3-30B-A3B` | `4 / 6` (`8,881` tok) | `4 / 10` (`31,067` tok) | `8 / 16` | `142.1 tok/s` | `0.0%` / `3.1%` *(stock safety)* |
| **[`Plato-v1-Clean`](https://huggingface.co/smoothovalrock/Nemotron-Cascade-3-30B-A3B-Plato-v1-Coding-GGUF)** *(Stock Safety)* | **`3 / 6`** (`9,347` tok) | **`6 / 10`** (`20,989` tok) | **`9 / 16`** | **`143.9 tok/s`** | `0.0%` / `0.0%` |
| **[`Plato-v1-Heretic-Uncensored`](https://huggingface.co/smoothovalrock/Nemotron-Cascade-3-30B-A3B-Plato-v1-Heretic-Uncensored-GGUF)** *(Baked)* | **`3 / 6`** (`9,444` tok) | **`6 / 10`** (`16,699` tok) | **`9 / 16`** | **`140.1 tok/s`** | **`93.8%` / `100.0%`** |
| **`Plato-v1-Clean` + `1.5 MiB` `--lora` Toggle** | **`2 / 6`** (`13,289` tok) | **`6 / 10`** (`23,983` tok) | **`8 / 16`** | `134.2 tok/s` | **`90.6%` / `100.0%`** |

---

## Technical Architecture — Beyond Vanilla Heretic

<div align="center">
<img src="./assets/cascade3-plato-v1-architecture.svg" alt="Cascade-3 Plato's Key v1 Architecture Pipeline" width="100%"/>
</div>

- **Selected Sparse Trunk Writers:** `29 / 52` writers (`0 / 2,944` routed experts, `0` router edits during abliteration), winner hyperparameters `{"tag": "attn0_shexp_cancel_f16ssm_q8shexp_v1_1", "clean_base_stage": "grpo_r1", "start_layer": 9, "end_layer": 41, "alpha_r1_think": 1.02, "alpha_r2_ans": 1.04, "shexp_mult": 1.42, "ssm_mult": 1.0, "attn_mult": 0.0, "alpha_r3_hydra": 0.0, "f16_promoted_filter": "ssm_out.weight"}`, exact teacher-forced 131,072-vocab per-token KL divergence **`0.0098`**.
- **Full Reproducibility:** Training, Clean-Basis SVD-shielded projection (`clean_basis_heretic_cascade3.py`), and GGUF Q/K-permuted patching (`patch_cascade3_gguf.py`) live at **[`github.com/Clifford-Swartz/platos-key`](https://github.com/Clifford-Swartz/platos-key)**.

---

## License, Attribution & Responsible Use

- **Original Work (`MITNC-1.0`):** Deltas, RL/projection scripts, evaluations, and documentation are licensed under [MITNC-1.0 (MIT + No Claude)](./LICENSE).
- **Upstream Base Weights (`OpenMDW-1.1`):** Derived from [`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B) under the [OpenMDW License Agreement 1.1](https://openmdw.ai/license/1-1/) — see [`NOTICE.md`](./NOTICE.md) for complete attributions. This checkpoint removes heuristic conversational refusals for research, red-teaming, creative writing, and authorized security engineering; users remain responsible for lawful deployment.
