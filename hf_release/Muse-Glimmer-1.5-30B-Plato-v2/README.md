---
base_model:
- meta-models/Muse-Glimmer-1.5-30B
- meta-models/Muse-Glimmer-1.5-30B-INT4
base_model_relation: finetune
license: apache-2.0
language:
- en
library_name: gguf
pipeline_tag: image-text-to-text
tags:
- gguf
- llama.cpp
- muse-glimmer
- muse-glimmer-1.5
- dflash
- speculative-decoding
- multimodal
- vision
- coding
- agentic
- tool-calling
- reasoning
- efficient-thinking
- token-efficient
- quantization-aware-training
- int4
- q4_k
- platos-key
- dr-grpo
- cka
- ergo
- deepseek
- rocm
- cuda
---

<div align="center">

# Muse-Glimmer-1.5-30B · Plato v2 (`Fast` & `Balanced` Native-`INT4` GGUF)

**`~40%` fewer reasoning tokens (`1.55×` faster answers on *any* GPU, Mac, or CPU) and `2.28×` higher parallel tool-calling pass rate — trained natively on Meta's `INT4` (`gs=256`) lattice with Dual-Teacher `Amazon Ergo 1.1T` + `DeepSeek-V4.1-Flash-1214` CKA, `0.0` export quantization drift, and drop-in `DFlash-2` speculative decoding + `ViT-G/14` multimodal vision.**

[![Base Model](https://img.shields.io/badge/Base-Muse--Glimmer--1.5--30B--INT4-blue?style=flat-square)](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4)
[![Teachers](https://img.shields.io/badge/Dual%20Teachers-Amazon%20Ergo%201.1T%20%2B%20DeepSeek--V4.1--1214-orange?style=flat-square)](#technical-architecture--how-plato-v2-works)
[![DeepSWE](https://img.shields.io/badge/deepswe--mini%20Base%20Audit-56.25%25%20(Beats%20Opus%204.8%20max)-10b981?style=flat-square)](#1-empirical-deepswe-mini-standing-16-real-docker-swe-repos)
[![Uncensored Sibling](https://img.shields.io/badge/Uncensored%20GGUF-Plato--v2--Heretic%20(KL%200.0073)-f43f5e?style=flat-square)](https://huggingface.co/smoothovalrock/Muse-Glimmer-1.5-30B-Plato-v2-Heretic-Uncensored-GGUF)
[![Collection](https://img.shields.io/badge/Collection-Plato%20Glimmer%201.5-purple?style=flat-square)](https://huggingface.co/collections/smoothovalrock/plato-muse-glimmer-15-native-int4-and-heretic-ggufs-6b2750599166be37cabc2400)
[![Code & W4A8 Kernel](https://img.shields.io/badge/GitHub-platos--key%20%2B%20gfx1100%20W4A8-black?style=flat-square)](https://github.com/Clifford-Swartz/platos-key)
[![License](https://img.shields.io/badge/License-Apache%202.0-lightgrey?style=flat-square)](./NOTICE.md)

<img src="./assets/glimmer15-plato-v2-hero.svg" alt="Muse-Glimmer-1.5-30B Plato v2 Overview & DeepSWE-Mini Standing" width="100%"/>

</div>

---

## TL;DR — Why Run `Muse-Glimmer-1.5-30B-Plato-v2`?

1. **`1.55×` faster time-to-answer on *any* hardware (`-39.9%` fewer tokens):** Cuts reasoning token consumption on competitive algorithms from `12,635` → `7,593` tokens (`Plato-v2-Fast`). Because token savings multiply directly with whatever `tok/s` your GPU or Mac achieves, a `40 tok/s` laptop, an `85 tok/s` Mac Studio, and a `200+ tok/s` desktop GPU all finish answers **`~1.55×` faster in wall-clock time**.
2. **Frontier SWE foundation in `14.6 GiB` (`24 GB` VRAM friendly):** Built directly on `Muse-Glimmer-1.5-30B-INT4`, which we empirically audited across all `16 / 16` real Docker repositories of [`LocalLLaMA/deepswe-mini`](https://huggingface.co/datasets/LocalLLaMA/deepswe-mini) at **`56.25%` (`9 / 16` solved, `622 / 771` F2P tests, `79,948 / 79,948` P2P = `0` regressions)** — outscoring `Claude Opus 4.8 (max)` (`55.0%`), `Muse Spark 1.2 816B (xhigh)` (`54.69%`), `GPT-5.6-Luna (xhigh)` (`54.69%`), and `Qwen3.8-Max 2.4T (xhigh)` (`45.31%`).
3. **`2.28×` stronger parallel tool dispatch (`ATEM`) + `66.7%` `DFlash-2` draft acceptance:** Native-`INT4` training + explicit cosine anchoring on `DFlash-2`'s 5 tap layers (`[L1, L13, L25, L37, L49]`, `98.33%` cosine lock) lifted on-policy parallel tool-calling pass rates from `29.2%` (`Plato v1`) → **`66.7%`** (`Plato v2`) and unlocked **`66.7%` speculative draft acceptance** with Meta's `DFlash-2` drafter.
4. **Zero post-training quantization cliff (`0.0000` export KL):** Every forward pass of Stage 2A (`sft-cka`) and Stage 2B (`Dr. GRPO`) trained through an exact `gs=256` (`sc=1, mn=1`) Straight-Through Estimator (`ste_gs256=True`) inside Meta's `INT4`-calibrated embeddings, norms, and output head — exporting `98,295,808` uniform `block_q4_K` blocks (`non_uniform = 0`) with **`0.0` bit-level logit difference** between the trained PyTorch policy and the GGUF file.

---

## Which GGUF Should I Download?

Everything needed for **1-click multimodal + speculative inference** sits directly at the repository root (fits inside a single **`24 GB` GPU** with `30B` trunk + `DFlash-2` drafter + `ViT-G/14` vision projector + `16K–32K` KV cache loaded simultaneously at **`~21.0 GiB` VRAM**, or **`~16.2 GiB` VRAM** for text-only without vision/drafter):

| Root File | Size | Best For | Key Profile (`medium` gear, `T=0`) |
| :--- | ---: | :--- | :--- |
| **`Muse-Glimmer-1.5-30B-Plato-v2-Fast-INT4-Q4_K.gguf`** | `14.6 GiB` | **Daily coding agents, CLI/IDE assistants, fast tool dispatch** | **Recommended speed build** (`λ = 1.0`): **`-39.9%` tokens (`1.55×` faster)** on Hard Algos, **`66.7%`** `DFlash-2` tool draft acceptance, solves both Dijkstra / constrained-shortest-path benchmarks in `2.3–3.8s`. |
| **`Muse-Glimmer-1.5-30B-Plato-v2-Balanced-INT4-Q4_K.gguf`** | `14.6 GiB` | **Maximum algorithmic edge-case rigor (`10/10`)** | Conservative WiSE-FT (`λ = 0.25`) anchor: **`10 / 10` (`100%`)** on the Hard Algorithms suite (`1.06×` faster than stock) + **`63.4%`** `DFlash-2` tool draft acceptance (`15 / 16` combined). |
| **`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`** *(Optional, Recommended)* | `1.74 GiB` | **`2×–3.5×` lossless speculative decode boost** | Official Apache-2.0 `DFlash-2` 15-token block-diffusion drafter (`--model-draft ... --spec-type draft-dflash`). |
| **`mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`** *(Optional)* | `1.55 GiB` | **Image, screenshot, UI & video understanding** | Official Apache-2.0 `ViT-G/14` perception projector (`--mmproj ...`, auto-detected by LM Studio). |
| **[`Plato-v2-Heretic` *(Separate 1-Click Uncensored Repo)*](https://huggingface.co/smoothovalrock/Muse-Glimmer-1.5-30B-Plato-v2-Heretic-Uncensored-GGUF)** | `14.6 GiB` | **Uncensored / Red-Team / Creative (`KL = 0.00733`)** | Clean-Basis Post-Norm Similarity Heretic (`L=[8..45]`, `76/418` writers, `96.9%` `low` / `87.5%` `medium` compliance, `6/6` Polyglot+Tools, `14/16` combined). |

> **Already have Meta's `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` on disk?**
> Skip re-downloading `14.6 GiB` — pull the compact LoRA checkpoints from [`deltas/`](./deltas) and dial **any custom speed-vs-conservatism blend `λ ∈ [0.0, 1.0]`** in ~25s on GPU with [`deltas/patch_gguf_from_loras_scaled.py`](./deltas/patch_gguf_from_loras_scaled.py):
> ```bash
> python deltas/patch_gguf_from_loras_scaled.py \
>   --base-gguf Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
>   --out-gguf  Muse-Glimmer-1.5-30B-Plato-Custom-Q4_K.gguf \
>   --loras deltas/glimmer15_v2_s2a_lora.safetensors \
>           deltas/glimmer15_v2_grpo_r1_lora.safetensors \
>           deltas/glimmer15_v2_grpo_r2_lora.safetensors \
>   --scales 0.50 0.50 0.50
> ```

---

## Quickstart (`llama-server` on CUDA, Apple Silicon Metal, ROCm & Vulkan)

> **Engine Requirement:** Muse Glimmer 1.5 + `DFlash-2` requires `llama.cpp` with Muse Glimmer 1.5 + SWA KV-cache support (see [Meta's Getting Started Guide](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/GETTING_STARTED.md), or use our [ROCm `gfx1100` bare-metal `W4A8` build recipe](https://github.com/Clifford-Swartz/platos-key/tree/main/kernels/gfx1100-w4a8)).

### 1. Full Agentic Stack (`Plato-v2` + `DFlash-2` Speculative Decoding + `ViT-G/14` Vision — `~21.0 GiB` VRAM)

```bash
llama-server \
  --host 127.0.0.1 --port 8091 \
  -m Muse-Glimmer-1.5-30B-Plato-v2-Fast-INT4-Q4_K.gguf \
  --mmproj mmproj-Muse-Glimmer-1.5-30B-INT4.gguf \
  --image-max-tokens 4096 \
  --model-draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --spec-type draft-dflash \
  --spec-draft-n-max 15 \
  --backend-sampling \
  -ngl 999 -ngld 999 -fa on -np 1 \
  -c 32768 -ub 512 \
  -ctk q4_1 -ctv q4_1 \
  --cache-type-k-swa f16 --cache-type-v-swa f16 \
  --jinja
```

*(Note: Muse Glimmer 1.5 uses a 3:1 hybrid `2048`-token Sliding-Window Attention + full Global-NoPE architecture — keeping `--cache-type-k-swa f16 --cache-type-v-swa f16` costs negligible VRAM on the `2048` ring buffer while `-ctk q4_1 -ctv q4_1` compresses the 13 Global layers up to `128K–512K` context!)*

### 2. Choosing Harmony `reasoning_effort` Gears

Pass `"chat_template_kwargs": {"reasoning_effort": "<gear>"}` to `/v1/chat/completions`:
- **`"low"` (`Reasoning strength: 4.`):** Near-instant direct replies & simple edits.
- **`"medium"` (`Reasoning strength: 32.`, default):** Calibrated in `Plato v2` across both crisp tool/RTL dispatch (`80–280` think tokens) and complete `400–950`-token algorithm verification (`-40%` leaner than stock without premature graph/DP truncation).
- **`"high"` (`Reasoning strength: 256.`):** Deep `1,000–2,800`-token multi-hypothesis search for repository-scale debugging and competition math/algorithms.

---

## Empirical Benchmarks & Primary Artifacts

All raw per-task outputs, timings, and verification logs are published in [`reports/`](./reports).

### 1. Empirical `deepswe-mini` Standing (`16` Real Docker SWE Repos)

Before distilling, we audited the `14.6 GiB` `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` base across all `16 / 16` containerized repositories of [`LocalLLaMA/deepswe-mini`](https://huggingface.co/datasets/LocalLLaMA/deepswe-mini) using official `Pier` + `mini-swe-agent` (`step_limit: 0`, `128K–512K` context; raw report: [`reports/glimmer15_clean_deepswe_mini_report.json`](./reports/glimmer15_clean_deepswe_mini_report.json)):

| Model | Total Params / Footprint | `deepswe-mini` Solve Rate | Notes |
| :--- | :--- | :---: | :--- |
| `Kimi-K3.1-Pro` (`xhigh`) | `2.8T` MoE (`1.56 TB` MXFP4) | `75.5%–77.9%` | Frontier open-weight giant |
| `DeepSeek-V4.1-Flash-1214` *(Teacher 2)* | `552B` MoE (`~310 GB`) | `77.0%` | `#2` AA Index (`40.6`) |
| **`Muse-Glimmer-1.5-30B-INT4-Q4_K` *(Our Base)*** | **`29.6B` Dense (`14.6 GiB` local GGUF)** | **`56.25%` (`9 / 16`)** | **`622 / 771` F2P (`95.6%` on committed patches) · `79,948 / 79,948` P2P (`0` regressions)** |
| `Claude Opus 4.8` (`max`) | Proprietary Cloud Frontier | `55.00%` | Official `deepswe-mini` leaderboard |
| `Muse Spark 1.2` (`xhigh`) | `816B` Cloud Frontier | `54.69%` | Official `deepswe-mini` leaderboard |
| `GPT-5.6-Luna` (`xhigh`) | Proprietary Cloud Frontier | `54.69%` | Official `deepswe-mini` leaderboard |
| `GPT-5.5` (`medium`) | Proprietary Cloud Frontier | `53.12%` | Official `deepswe-mini` leaderboard |
| `Grok 4.5` (`high`) | Proprietary Cloud Frontier | `50.00%` | Official `deepswe-mini` leaderboard |
| `Claude Sonnet 5` (`max`) | Proprietary Cloud Frontier | `47.92%` | Official `deepswe-mini` leaderboard |
| `Qwen3.8-Max` (`xhigh`) | `2.4T` MoE | `45.31%` | Official `deepswe-mini` leaderboard |

---

### 2. On-Policy `Dr. GRPO` Sandboxed Evaluation (`560` Rollouts @ `T = 0.80`)

Apples-to-apples comparison at Stage 2B Round 1 between `Plato v1` (trained on Pure `BF16` trunk and quantized/spliced post-hoc into the `INT4` GGUF shell) and **`Plato v2`** (trained natively with `ste_gs256=True` on `Muse-Glimmer-1.5-30B-INT4` + Dual-Teacher `Ergo 1.1T` / `1214` CKA + `45%` `medium`-gear calibration):

| Sandboxed Verification Track | `Plato v1` (BF16 Trunk → INT4 Splice) | **`Plato v2` (Native-`INT4` + `Ergo 1.1T` / `1214` Dual-CKA)** | Improvement |
| :--- | :---: | :---: | :---: |
| **`competitive_lcb_v6` (`LiveCodeBench v6`)** | `83 / 140` (`59.3%`, 100% `high`) | **`94 / 140` (`67.1%`, 45% `medium` gear)** | **`+7.8%`** *(even at lower gear)* |
| **`tool_use_bfcl` (`ATEM` Parallel Tools)** | `35 / 120` (`29.2%`) | **`80 / 120` (`66.7%`)** | **`+37.5%` (`2.28×` pass rate)** |
| **`stem_math_reasoning` (`MATH`)** | `77 / 88` (`87.5%`) | **`79 / 88` (`89.8%`)** | **`+2.3%`** |
| **`software_bigcodebench_hard`** | `50 / 140` (`35.7%`) | **`51 / 140` (`36.4%`, 45% `medium` gear)** | **`+0.7%`** |
| **`ee_verilog` (`iverilog` Spec-to-RTL)** | `53 / 72` (`73.6%`) | `42 / 72` (`58.3%`) | `-15.3%` |
| **Total Verified Passes (`560` rollouts)** | `298 / 560` (`53.2%`) | **`346 / 560` (`61.8%`)** | **`+8.6%` (`+48` solves)** |
| **RL Policy Update Stability (`mean_kl`)** | `0.00217` | **`0.00009`** | **`24×` tighter manifold lock** |
| **Post-RL Export Quantization KL Damage** | `0.03308` → `0.01936` + norm/head mismatch | **`0.00000` (`0.0` exact logit diff)** | **Zero post-RL degradation** |

---

### 3. Hardware-Agnostic Token & Accuracy Pareto Ablation (`medium` gear, `T = 0`)

Full 5-checkpoint ablation across our 10-Problem Hard Algorithms suite (Dijkstra `k`-edge, OSA Damerau-Levenshtein, Tarjan SCC DP, Fenwick Range-Add/Range-Sum, Custom Regex Engine, Bitmask Hamiltonian Path, Dinic/Edmonds-Karp Max-Flow, Dual-Heap Sliding-Window Median, Weighted Interval Scheduling, Lex-Smallest Kahn Toposort) and 6-Task Polyglot Agentic Suite (Python LRU, Bare-Metal C COBS, C Ring-Buffer Bugfix, Constrained Shortest Path, CCM Buck + Roofline Math JSON, 3-Way Parallel MCU Pinmux/PWM ATEM Tool Dispatch):

| Checkpoint | Hard Algos (`10`) | Hard Algo Tokens *(Universal Speedup)* | 6-Task Polyglot + Tools | Combined (`16`) | `DFlash-2` Tool Accept % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Clean Stock `Muse-Glimmer-1.5-30B-INT4`** | **`10 / 10`** | `12,635` tok (`1.00×` baseline) | **`6 / 6`** (`5,516` tok) | **`16 / 16`** | `~54%` |
| `Heretic-INT4` *(Abliterated Reference)* | `9 / 10` | `~10,800` tok (`1.16×` faster) | `5 / 6` | `14 / 16` | — |
| `Plato v1` *(BF16 Trunk → INT4 Splice)* | `9 / 10` | `7,320` tok (`-42.1%` tok, `1.63×`) | `4 / 6` *(missed Dijkstra & COBS)* | `13 / 16` | `58.7%` |
| `Stage 2A Only` *(`[1.0, 0.0, 0.0]`, Pre-RL)* | `8 / 10` | `11,469` tok (`-9.2%` tok, `1.29×`) | `4 / 6` (`3,392` tok) | `12 / 16` | `43.9%` |
| `Stage 2A + GRPO R1` *(`[1.0, 1.0, 0.0]`)* | `9 / 10` | `10,065` tok (`-20.3%` tok, `1.02×`) | **`5 / 6`** (`4,555` tok, **`-17.4%`**, passed COBS!) | `14 / 16` | `45.9%` |
| **`Plato-v2-Fast` (`[1.0, 1.0, 1.0]`)** | `9 / 10` | **`7,593` tok (`-39.9%` tok, `1.55×` faster)** | **`5 / 6`** (`1,819` tok across 5 passes; both Dijkstra tasks **PASS**) | **`14 / 16`** | **`66.7%`** |
| **`Plato-v2-Balanced` (`[0.25, 0.25, 0.25]`)** | **`10 / 10`** | **`11,953` tok (`-5.4%` tok, `1.06×` faster)** | **`5 / 6`** (`6,696` tok) | **`15 / 16`** | **`63.4%`** |

**Transparent Engineering Takeaway:**
- **On-policy `Dr. GRPO` (not offline SFT/CKA) is what recovers algorithmic accuracy under token compression:** Stage 2A SFT+CKA alone dropped from `16/16` → `12/16`, whereas 2 rounds of Native-`INT4` `Dr. GRPO` recovered **`14/16` at `-39.9%` tokens (`Plato-v2-Fast`)** and **`15/16` (`10/10` Hard Algos) at `WiSE-0.25` (`Plato-v2-Balanced`)**.
- **Why a speed-vs-edge-case Pareto trade-off exists on Glimmer 1.5:** Unlike earlier open models that padded `<think>` with repetitive filler, Meta already RL-tuned `Muse-Glimmer-1.5-30B-INT4` close to the test-time compute frontier — on subtle pointer/invariant puzzles like `c_cobs_codec` (`254`-byte non-zero bare-metal C COBS block, which was also absent from our Python/Verilog/Math/BFCL RL verifiers), extra reasoning tokens genuinely catch off-by-one bugs. Shipping **both** `Plato-v2-Fast` (`1.55×` faster) and `Plato-v2-Balanced` (`10/10` Hard Algos) — plus the continuous `deltas/` WiSE-FT slider — lets you choose the exact operating point for your workload.

---

### 4. Reference Hardware Throughput (Single `24 GB` Radeon RX 7900 XTX + Bare-Metal `W4A8` + `DFlash-2`)

While the token reductions (`-39.9%`) and `DFlash-2` draft acceptance rates (`63.4%–66.7%`) apply across **all** GPUs and Apple Silicon Macs, here is what a single consumer `24 GB` **AMD Radeon RX 7900 XTX (`gfx1100`, ROCm 7.14)** achieves when pairing `Plato-v2-Fast` with `DFlash-2`, `ViT-G/14`, and our open-source [`w4a8-gfx1100.cu`](https://github.com/Clifford-Swartz/platos-key/tree/main/kernels/gfx1100-w4a8) kernel (`0.00 GiB` extra VRAM repack, **`21.02 GiB` total VRAM** with all 3 GGUFs loaded):

- **Parallel 3-Tool MCU Dispatch (`bfcl_parallel_tools`):** **`287.0 tok/s`** (`1.87 s` wall-clock, `66.7%` `DFlash-2` acceptance)
- **OSA Damerau-Levenshtein (`2_damerau_levenshtein`):** **`263.1 tok/s`** (`1.99 s` wall-clock)
- **Python Doubly-Linked `LRUCache` (`py_lru_cache`):** **`179.5 tok/s`** (`3.44 s` wall-clock)
- **C Ring-Buffer Wrap-Around Bugfix (`c_ringbuf_bugfix`):** **`177.0 tok/s`** (`1.91 s` wall-clock)
- **Weighted Interval Scheduling (`9_weighted_interval_scheduling`):** **`174.9 tok/s`** (`2.17 s` wall-clock)
- **`ViT-G/14` 3-Panel High-Res Image OCR (`2,090` vision+prompt tokens):** **`104.7–131.7 tok/s`** decode (`7.1–7.7 s` end-to-end including ViT prefill)

---

## Technical Architecture — How `Plato v2` Works

<div align="center">
<img src="./assets/glimmer15-plato-v2-architecture.svg" alt="Plato's Key v2 Architecture Pipeline" width="100%"/>
</div>

1. **Native-`INT4` `ste_gs256=True` Manifold Parity & Zero-Drift Export:**
   Loads shards `1–3` (`12 GB`) of `meta-models/Muse-Glimmer-1.5-30B-INT4` directly via Meta's `packed_quant_config.json` `fractional_q4` specification, keeping Meta's `INT4`-calibrated `embed_tokens`, `lm_head`, and `209` `BF16` RMSNorms frozen. All `416` trunk linears are pre-snapped idempotently onto the uniform `sc=1, mn=1` `block_q4_K` (`gs=256`) grid and wrapped in rank-`64` `LoRALinear(ste_gs256=True)` adapters using a fast rank-`r` STE backward formulation (zero `[19968, 6656]` dense FP32 autograd allocations) plus PyTorch C++ `VariableVersion` (`_version`) weight-quantization caching across gradient accumulation (`3.63×` training speedup).
2. **Dimension-Invariant Dual-Teacher Linear CKA (`HSIC_1`):**
   Because Song & Kornblith's unbiased U-statistic Linear CKA operates on `[A, A]` token-by-token Gram matrices:
   $$\mathcal{L}_{\text{CKA}}(H_S, H_T) = 1 - \frac{\text{HSIC}_1(H_S H_S^\top, H_T H_T^\top)}{\sqrt{\text{HSIC}_1(H_S H_S^\top, H_S H_S^\top)\,\text{HSIC}_1(H_T H_T^\top, H_T H_T^\top)}}$$
   Glimmer's Global-NoPE full-context integration layers `[L15, L27, L39]` (`d = 6656`) align simultaneously against **`Amazon-FMR/Ergo` (`1.1T / 55B`)** `[L20, L42, L58]` (`PCA-256`, `11,575` anchors across `489` verified hard coding solves) and **`DeepSeek-V4.1-Flash-1214` (`552B / 16B`)** `[L6, L13, L19]` (`PCA-512`, `24,821` anchors across `1,475` verified bimodal solves) in the exact same epoch with **zero learned projection heads**.
3. **Zero-VRAM `DFlash-2` Multi-Tap Cosine Lock:**
   `DFlash-2` drafts 15 tokens in parallel by reading target hidden states from layers `[1, 13, 25, 37, 49]`. Using a `with lora_disabled(model):` context manager (`0.00 GiB` extra reference-model VRAM), `Plato v2` anchors cosine similarity across all 5 tap layers (`98.33%` final cosine lock), preserving `63%–70%` speculative acceptance on structured code & tool calls.

Full training, preflight, WiSE-FT GGUF patching, and bare-metal `gfx1100` `W4A8` HIP kernel source: **[`github.com/Clifford-Swartz/platos-key`](https://github.com/Clifford-Swartz/platos-key)**.

---

## License, Attribution & Usage Policy

- **License:** [Apache License 2.0](./LICENSE) — see [`NOTICE.md`](./NOTICE.md) for full attributions to Meta Superintelligence Labs (`Muse-Glimmer-1.5-30B-INT4`, [Muse Glimmer Usage Policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md)), Amazon (`Amazon-FMR/Ergo`, [Amazon Ergo Open-Weights License](https://huggingface.co/Amazon-FMR/Ergo/blob/main/LICENSE.md)), and DeepSeek (`DeepSeek-V4.1-Flash-1214`).
