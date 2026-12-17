---
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: finetune
license: apache-2.0
language:
- en
library_name: gguf
pipeline_tag: image-text-to-text
tags:
- gguf
- llama.cpp
- quantized
- qwen4
- qwen4-35b-a3b
- moe
- reasoning
- efficient-thinking
- token-efficient
- coding
- agentic
- tool-calling
- deepseek
- gsq
- rco
- heretic
- uncensored
- abliterated
- platos-key
- dr-grpo
---

<div align="center">

# Qwen4-35B-A3B — Plato v5 (`Clean` & `Heretic`)

**Higher accuracy and `1.4×–2.1×` faster answers on *any* hardware — available as 4-tier ready-to-run GGUFs (`8 GB` laptops → `48 GB+` workstations) or a `1.61 GiB` surgical patch that upgrades any `Qwen4-35B-A3B` GGUF you already have on disk in ~18 seconds.**

[![Base Model](https://img.shields.io/badge/Base-Qwen4--35B--A3B-blue?style=flat-square)](https://huggingface.co/Qwen/Qwen4-35B-A3B)
[![Teacher](https://img.shields.io/badge/Teacher-DeepSeek--V4.1--Flash--1214-orange?style=flat-square)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
[![Quants](https://img.shields.io/badge/GGUF-UD--Q4__K__M%20%7C%20UD--IQ4__XS%20%7C%20GSQ--RCO--Q3__K%20%7C%20UD--IQ2__XXS-green?style=flat-square)](#which-quant-should-i-pick)
[![Patcher](https://img.shields.io/badge/18s%20GGUF%20Patcher-0%20Experts%20Touched-purple?style=flat-square)](#option-b--patch-any-existing-qwen4-35b-a3b-gguf-in-18s-on-cpu)
[![License](https://img.shields.io/badge/License-Apache%202.0-lightgrey?style=flat-square)](https://huggingface.co/Qwen/Qwen4-35B-A3B)

[**1-Click Clean Coding GGUFs (LM Studio / Ollama)**](https://huggingface.co/smoothovalrock/Qwen4-35B-A3B-Plato-v5-Coding-GGUF) ·
[**1-Click Uncensored Heretic v5 GGUFs**](https://huggingface.co/smoothovalrock/Qwen4-35B-A3B-Plato-v5-Heretic-Uncensored-GGUF) ·
[**Plato Collection**](https://huggingface.co/collections/smoothovalrock/plato-token-efficient-qwen4-and-coding-distills-6b23bd1498a184edcbe58389) ·
[**Training Code (`platos-key`)**](https://github.com/Clifford-Swartz/platos-key) ·
[**525 tok/s ROCm / CUDA Engine**](https://github.com/Clifford-Swartz/qwen4-radeon-500-tok-sec)

</div>

---

## Live Head-to-Head (`BigCodeBench-Hard #53`, Identical `30 tok/s` Hardware, `7×` Playback)

<div align="center">
<video controls autoplay muted loop playsinline style="width:100%;max-width:960px;border-radius:14px;">
  <source src="https://huggingface.co/smoothovalrock/Qwen4-35B-A3B-Plato-v5/resolve/main/assets/plato-v5-demo-7x.mp4" type="video/mp4">
  Your browser does not support the video tag.
</video>
<p><em>Stock <code>Qwen4-35B-A3B</code> burns <code>1,636</code> tokens (<code>54.5s</code> @ 30 tok/s) second-guessing regex edge cases inside <code>&lt;think&gt;</code>; <strong>Plato v5</strong> finishes verified unit-tested code in <code>329</code> tokens (<code>11.0s</code> — <strong>5.0× faster</strong>).</em></p>
</div>

---

## Why Use Plato v5 Over Stock `Qwen4-35B-A3B`?

Distilled from **`DeepSeek-V4.1-Flash-1214`** (`24,821` 3-depth Unbiased 4-Stream CKA anchors + `3,240` bimodal `Dr. GRPO` sandbox rollouts) across all **`410` dense `Q8_0` trunk matrices + `40` `FP32` MoE routers** so the model stops burning thousands of `<think>` tokens on routine turns while shifting automatically into deep search when a hard algorithm needs it:

- **Higher accuracy *and* `28%–53%` less `<think>` bloat (`1.4×–2.1×` faster answers on every GPU/CPU):**
  - **Parallel Tool Calling (`BFCL`):** `76.6%` → **`89.1%`** (`-16%` tokens — built for **OpenCode, Cline, Roo Code, and MCP**)
  - **Strict Formatting (`IFEval`):** `95.3%` → **`100.0%`** (**`-47%` tokens** — **`1.9×` faster** answers)
  - **Verilog RTL (`VerilogEval`):** `82.8%` → **`85.9%`** (**`-39%` tokens** — **`1.6×` faster** answers)
  - **BigCodeBench-Hard:** `20.3%` → **`21.9%`** (**`-53%` matched-solve tokens** — **`2.1×` faster**, `0` context truncations)
  - **Competitive Coding (`LiveCodeBench v6`):** `10.9%` → **`18.8%`** (`+71%` relative gain — shifts automatically into deep `<think>` gear)
- **Zero MoE quantization rot & 18-second upgrades:** `Plato-v5` modifies **`0` quantized routed MoE experts** and **`0` PLE rows**. Download one of our 4 ready-to-run GGUF sizes below, or upgrade *any* Unsloth / `GSQ-RCO` GGUF (`Q8_0`, `UD-Q6_K`, `UD-Q4_K_XL`, `UD-Q4_K_M`, `UD-IQ4_NL`, `UD-IQ4_XS`, `GSQ-RCO-Q3_K`, `UD-IQ2_XXS`) already on your disk in ~18 seconds (`numpy` only).
- **Two variants in every quant tier:**
  - **`Clean` (Stock Safety — Agents & Coding):** `67.19%` overall vs `62.24%` stock (`+19` net tasks, McNemar `p = 0.00794`). Dedicated 1-click LM Studio repo: **[`Qwen4-35B-A3B-Plato-v5-Coding-GGUF`](https://huggingface.co/smoothovalrock/Qwen4-35B-A3B-Plato-v5-Coding-GGUF)**.
  - **`Heretic v5` (Uncensored / Low-Refusal without brain damage):** Auditable 2-pass norm-preserving abliteration (`98.4% → 26.6%` held-out refusal) strictly on dense writers (`0` experts & `0` routers damaged, **`KL = 0.0694`**) preserving **`89.1%` MMLU-Pro STEM** and **`87.5%` BFCL**. Dedicated 1-click LM Studio repo: **[`Qwen4-35B-A3B-Plato-v5-Heretic-Uncensored-GGUF`](https://huggingface.co/smoothovalrock/Qwen4-35B-A3B-Plato-v5-Heretic-Uncensored-GGUF)**.

---

## Which Quant Should I Pick?

> **RAM Note (`per_layer_token_embd`):** Every `Qwen4-35B-A3B` quant uses a `10.73 GiB` `IQ4_NL` n-gram table (`*-00002-of-00002.gguf`) that stays in **system RAM (`0` VRAM)** via `-ot per_layer_token_embd=CPU`. Each folder below includes both shards so **LM Studio** and `llama.cpp` load them out of the box—or if you already own Unsloth's `10.73 GiB` PLE shard, download **only `*-00001-of-00002.gguf`** and pass `--ple /path/to/existing-00002-of-00002.gguf`!

| Your Hardware | Recommended Quant | Model Shard (`VRAM`) | Clean Folder (`Agents / Coding`) | Heretic v5 Folder (`Uncensored`) | Notes |
|---|---|---:|---|---|---|
| **24–32 GB VRAM** *(RTX 3090 / 4090 / 5090 / RX 7900 XTX / 36 GB+ Mac)* | **`UD-Q4_K_M`** | `22.0 GiB` | [`UD-Q4_K_M-Clean/`](./UD-Q4_K_M-Clean) | [`UD-Q4_K_M-Heretic/`](./UD-Q4_K_M-Heretic) | **Default 24 GB GPU choice** |
| **20–24 GB VRAM** *(long context headroom)* | **`UD-IQ4_XS`** | `19.1 GiB` | [`UD-IQ4_XS-Clean/`](./UD-IQ4_XS-Clean) | [`UD-IQ4_XS-Heretic/`](./UD-IQ4_XS-Heretic) | Extra VRAM for `64K+` KV cache |
| **16–20 GB VRAM** *(RTX 4080 / 4070 TiS / 5070 Ti)* | **`GSQ-RCO-Q3_K`** | `15.5 GiB` | [`GSQ-RCO-Q3_K-Clean/`](./GSQ-RCO-Q3_K-Clean) | [`GSQ-RCO-Q3_K-Heretic/`](./GSQ-RCO-Q3_K-Heretic) | **ISTA-DASLab non-uniform mixed-precision** |
| **12–16 GB VRAM / CPU-only** | **`UD-IQ2_XXS`** | `11.1 GiB` | [`UD-IQ2_XXS-Clean/`](./UD-IQ2_XXS-Clean) | [`UD-IQ2_XXS-Heretic/`](./UD-IQ2_XXS-Heretic) | Smallest footprint (`Q6_K`/`Q8_0` trunk intact) |
| **8 GB VRAM Laptop** *(`32–48 GB` system RAM)* | **`GSQ-RCO-Q3_K` + `--n-cpu-moe 99`** | `~3.5 GiB` VRAM | [`GSQ-RCO-Q3_K-Clean/`](./GSQ-RCO-Q3_K-Clean) | [`GSQ-RCO-Q3_K-Heretic/`](./GSQ-RCO-Q3_K-Heretic) | Dense attention on GPU, 3B active MoE in RAM |
| **48 GB+ VRAM** *(or any existing quant on disk)* | **`Q8_0` / `UD-Q8_K_XL` / `UD-Q6_K`** | `27–40 GiB` | [`patch_qwen4_v5.py`](./patch_qwen4_v5.py) + [`plato_v5_clean_delta.safetensors`](./plato_v5_clean_delta.safetensors) | [`patch_qwen4_v5.py`](./patch_qwen4_v5.py) + [`plato_v5_heretic_delta.safetensors`](./plato_v5_heretic_delta.safetensors) | Patch Unsloth's `Q8_0` / `UD-Q6_K` locally in ~18s (`1.61 GiB` dl) |
| **Vision (`mmproj`)** | **`mmproj-BF16.gguf`** | `0.84 GiB` | [`mmproj-BF16.gguf`](./mmproj-BF16.gguf) | [`mmproj-BF16.gguf`](./mmproj-BF16.gguf) | Optional multimodal projector |
| **525 tok/s Speculative `.q4iq`** | **`q4iq-IQ3_XXS`** | `14.2 GiB` | [`q4iq-IQ3_XXS/`](./q4iq-IQ3_XXS) | [`q4iq-IQ3_XXS/`](./q4iq-IQ3_XXS) | For [`qwen4-radeon-500-tok-sec`](https://github.com/Clifford-Swartz/qwen4-radeon-500-tok-sec) (`DFlash2` included) |

---

## Quickstart (`llama.cpp` / LM Studio / OpenCode / Cline / Roo Code)

### Option A — Run Ready-to-Run GGUF (or One-Click in LM Studio)

For **1-click LM Studio / Ollama** quant selection without Clean/Heretic folder nesting, point LM Studio or `ollama run` at:
- **Clean (Coding & Agents):** [`smoothovalrock/Qwen4-35B-A3B-Plato-v5-Coding-GGUF`](https://huggingface.co/smoothovalrock/Qwen4-35B-A3B-Plato-v5-Coding-GGUF)
- **Heretic v5 (Uncensored):** [`smoothovalrock/Qwen4-35B-A3B-Plato-v5-Heretic-Uncensored-GGUF`](https://huggingface.co/smoothovalrock/Qwen4-35B-A3B-Plato-v5-Heretic-Uncensored-GGUF)

Or run directly from this repo with `llama-server` (drop-in OpenAI endpoint for **OpenCode, Cline, Roo Code, and Claude Code / Codex local providers**):

```bash
# 1. Download your hardware tier (e.g. UD-Q4_K_M-Clean for 24 GB GPUs, or GSQ-RCO-Q3_K-Clean for 16-20 GB GPUs)
hf download smoothovalrock/Qwen4-35B-A3B-Plato-v5 --include "UD-Q4_K_M-Clean/*" --local-dir ./plato-v5

# 2. Start OpenAI-compatible server with native <tool_call> XML (--jinja) & PLE kept in system RAM
llama-server \
  -m ./plato-v5/UD-Q4_K_M-Clean/Qwen4-35B-A3B-Plato-v5-Clean-UD-Q4_K_M-00001-of-00002.gguf \
  -ot per_layer_token_embd=CPU \
  -c 65536 -ngl 999 --jinja \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --host 127.0.0.1 --port 8091
```

* **Already have Unsloth's `10.73 GiB` PLE file on disk?** Save 11 GB of bandwidth by downloading only `*-00001-of-00002.gguf` and adding `--ple /path/to/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file`.
* **Tight VRAM (`8–16 GB` GPUs)?** Add `--n-cpu-moe N` (e.g. `--n-cpu-moe 12` on 16 GB, `--n-cpu-moe 99` on 8 GB laptops) to stream MoE experts from system RAM while keeping attention fast on GPU.

### Option B — Patch *Any* Existing `Qwen4-35B-A3B` GGUF in ~18s on CPU

Works on **every** Unsloth (`Q8_0`, `UD-Q8_K_XL`, `UD-Q6_K`, `UD-Q5_K_XL`, `UD-Q4_K_XL`, `UD-Q4_K_M`, `UD-IQ4_NL`, `UD-IQ4_XS`, `UD-Q3_K_XL`, `UD-IQ2_XS`, `UD-IQ2_XXS`) and **`ISTA-DASLab` (`GSQ-RCO-Q3_K`, `GSQ-RCO-Q3_K_XL`, `GSQ-RCO-Q4_K_S`)** GGUF (`numpy` only, `<4 GB` RAM):

```bash
# 1. Read-only compatibility check (~0.5s)
python patch_qwen4_v5.py --selfcheck --src Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf

# 2. Surgically patch shard 1 in ~18s (keep your unmodified *-00002-of-00002.gguf PLE shard alongside it)
python patch_qwen4_v5.py \
  --src Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf \
  --dst Qwen4-35B-A3B-Plato-v5-Clean-UD-Q6_K-00001-of-00002.gguf \
  --delta plato_v5_clean_delta.safetensors
```

### Option C — Merge into `BF16` for `vLLM` / `Transformers` (`<4 GB` RAM)

```bash
python merge_qwen4_v5_hf.py \
  --base-model Qwen/Qwen4-35B-A3B \
  --delta plato_v5_clean_delta.safetensors \
  --out-dir ./Qwen4-35B-A3B-Plato-v5-Clean
```

---

## Benchmark Scorecard (384 Disjoint Held-Out Tasks, `temp=0`, `8192`-Token Cap)

All evaluation tasks are strictly held out from training (`eval = [:64]`, `train = [64:]`). Full per-task logs and exact paired McNemar tests: [`reports/qwen4_v5_final_report.json`](./reports/qwen4_v5_final_report.json).

| Benchmark (`64` tasks each) | Stock `Qwen4-35B-A3B` | `Plato-v4-Clean` | **`Plato-v5-Clean`** | **`Plato-v5-Heretic`** | Matched-Solve Token Savings *(Wall-Clock Speedup on Any Hardware)* |
|---|---:|---:|---:|---:|---|
| **`BFCL` (Parallel Tool Use)** | `49/64` (`76.56%`) | `56/64` (`87.50%`) | **`57/64` (`89.06%`)** | `56/64` (`87.50%`) | `-15.8%` tokens (**`1.19×` faster**) |
| **`LiveCodeBench v6`** | `7/64` (`10.94%`) | `11/64` (`17.19%`) | **`12/64` (`18.75%`)** | `8/64` (`12.50%`) | Deep `<think>` gear (`+11 / -6` solves vs Stock) |
| **`BigCodeBench Hard`** | `13/64` (`20.31%`) | `14/64` (`21.88%`) | **`14/64` (`21.88%`)** | `14/64` (`21.88%`) | **`-53.0%` tokens (`2.13×` faster**, `0` truncs) |
| **`VerilogEval` (Spec-to-RTL)** | `53/64` (`82.81%`) | `55/64` (`85.94%`) | **`55/64` (`85.94%`)** | `51/64` (`79.69%`) | **`-38.6%` tokens (`1.63×` faster)** |
| **`IFEval` (Strict Formatting)** | `61/64` (`95.31%`) | `63/64` (`98.44%`) | **`64/64` (`100.0%`)** | `63/64` (`98.44%`) | **`-47.3%` tokens (`1.90×` faster)** |
| **`MMLU-Pro` STEM MCQ** | `56/64` (`87.50%`) | `56/64` (`87.50%`) | **`56/64` (`87.50%`)** | **`57/64` (`89.06%`)** | Retained |
| **OVERALL (`384` tasks)** | `239/384` (`62.24%`) | `255/384` (`66.41%`) | **`258/384` (`67.19%`)** | `249/384` (`64.84%`) | **`+19` net solves (`p = 0.00794`), `-27.5%` tokens (`1.38×` faster)** |

---

## How It Works (Technical Summary)

Full training, RL, and abliteration code: **[`Clifford-Swartz/platos-key`](https://github.com/Clifford-Swartz/platos-key)**.

1. **Zero-Requantization `450`-Matrix Surgical Surface (`410` `Q8_0` Trunk + `40` `FP32` MoE Routers):**
   - Instead of touching the `256` low-bit routed MoE experts or `20B` PLE tables, `Plato-v5` trains `r=64` LoRA across all `410` dense `Q8_0` trunk projections (`10` QSA full-attention layers, `30` Gated DeltaNet layers, `160` 4-stream Hyper-Connection mixers, `120` shared-expert projections) **plus direct full-rank `FP32` updates on all `40` MoE routers** (`mlp.gate`, `[256, 2048]`, stored natively in unquantized `FP32` in GGUF), initialized from `Plato-v4-Clean` to retain GUI/Computer-Use grounding.
2. **3-Depth Unbiased 4-Stream Linear CKA (`DeepSeek-V4.1-Flash-1214` → `Qwen4`):**
   - Aligns `24,821` `PCA-512` hidden-state anchors extracted at `DeepSeek-V4.1-Flash-1214` layers `[L6, L13, L19]` directly against Qwen4's unpooled 4-stream Hyper-Connections (`4 × 2048 = 8192`-d) at `[L11, L23, L35]` using Song/Kornblith Unbiased U-Statistic Linear CKA (`HSIC_1`), avoiding `D >> A` diagonal Gram bias and rigid Procrustes rank bottlenecks.
3. **Bimodal Compute-Shaped `Dr. GRPO` (2 On-Policy Rounds, `3,240` Verified Rollouts):**
   - Trains two distinct compute gears against deterministic Linux code, `iverilog`, AST tool, and math sandboxes: a **concise reflex gear** (`<= 220 / 420`-token brevity bonus) on tool dispatch & RTL, and a **deep search gear** (zero length penalty up to `3,584` `<think>` tokens) on hard coding and STEM math.
4. **2-Pass Hydra-Killer DIY Heretic v5 ([`diy_heretic_qwen4_v5.py`](./diy_heretic_qwen4_v5.py)):**
   - Orthogonalized norm-preserving ablation strictly on the `80` dense `Q8_0` residual-stream writers (`KL = 0.0694`, [`reports/heretic_v5_report.json`](./reports/heretic_v5_report.json)), leaving all `40` `FP32` MoE routers and `256` routed experts untouched.

---

## License

Apache License 2.0. Built from Apache-2.0 / MIT upstream models and verifiable sandboxes (`Qwen/Qwen4-35B-A3B`, `deepseek-ai/DeepSeek-V4.1-Flash-1214`, `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`, `unsloth/Qwen4-35B-A3B-GGUF`, `BFCL`, `LiveCodeBench`, `BigCodeBench`, `VerilogEval`, `MATH`).
