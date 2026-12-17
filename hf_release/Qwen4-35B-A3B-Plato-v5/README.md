---
base_model: Qwen/Qwen4-35B-A3B
license: apache-2.0
language:
- en
library_name: transformers
pipeline_tag: text-generation
tags:
- qwen4
- moe
- distillation
- platos-key
- dr-grpo
- heretic
- abliterated
- gguf
- tool-calling
- coding
---

# Qwen4-35B-A3B — Plato v5 (`Clean` & `Heretic`)

**Higher accuracy and `1.4×–1.9×` faster time-to-answer on *any* hardware — available as ready-to-run GGUFs or a `1.65 GB` patch that upgrades the `Qwen4-35B-A3B` GGUF you already have on disk in ~18 seconds.**

Distilled from **`DeepSeek-V4.1-Flash-1214`** onto **`Qwen/Qwen4-35B-A3B`** so the model stops burning thousands of `<think>` tokens on straightforward tasks while keeping a full deep-reasoning budget when a hard algorithm actually needs it.

### Why use Plato v5 over stock `Qwen4-35B-A3B`?

- **Smarter *and* `28%–53%` less `<think>` bloat (faster answers on every machine):** Whether your hardware runs at `20 tok/s` or `200 tok/s`, cutting wasted reasoning tokens means you get answers **`1.4×–1.9×` faster in wall-clock time** while *improving* accuracy:
  - **Parallel Tool Calling (`BFCL`):** `76.6%` → **`89.1%`** (`-16%` tokens)
  - **Strict Instruction Following (`IFEval`):** `95.3%` → **`100.0%`** (**`-47%` tokens** — nearly `2×` faster answers)
  - **Verilog RTL (`VerilogEval`):** `82.8%` → **`85.9%`** (**`-39%` tokens**)
  - **Competitive Coding (`LiveCodeBench v6`):** `10.9%` → **`18.8%`** (`+71%` relative gain — shifts automatically into deep `<think>` search)
- **Upgrade *any* existing GGUF quant in ~18 seconds (no 30 GB re-download, zero quantization rot):** Fine-tuning an MoE model normally forces you to re-download 30+ GB or re-quantize low-bit experts. `Plato-v5` modifies **only** the dense `Q8_0` trunk and unquantized `FP32` MoE routers (`0` quantized routed experts touched). Patch your existing `Q4_K_M`, `IQ4_NL`, `IQ4_XS`, `Q6_K`, or `Q8_0` GGUF locally in 18 seconds (`numpy` only), or download the pre-built `UD-IQ4_XS` GGUF below.
- **Two variants included:**
  - **`Clean` (Stock Safety):** Built for autonomous coding, shell, MCP, and tool-calling agents (`67.19%` overall vs `62.24%` stock, `p = 0.0079`).
  - **`Heretic v5` (Low-Refusal):** Auditable 2-pass norm-preserving abliteration (`98.4% → 26.6%` held-out refusal) under a tight **`KL = 0.0694`** ceiling so coding, tool use (`87.5%`), and STEM (`89.1%`) stay intact.

---

## Pick Your Format

| Use Case | Files to Download | Size |
|---|---|---:|
| **1. Ready-to-run GGUF (`llama.cpp` / LM Studio)** | [`UD-IQ4_XS-Clean/`](./UD-IQ4_XS-Clean) or [`UD-IQ4_XS-Heretic/`](./UD-IQ4_XS-Heretic) *(+ optional [`mmproj-BF16.gguf`](./mmproj-BF16.gguf) for vision)* | `29.8 GB` |
| **2. Patch *any* `Qwen4-35B-A3B` GGUF you already own** | [`patch_qwen4_v5.py`](./patch_qwen4_v5.py) + [`plato_v5_clean_delta.safetensors`](./plato_v5_clean_delta.safetensors) *(or [`plato_v5_heretic_delta.safetensors`](./plato_v5_heretic_delta.safetensors))* | `1.65 GB` |
| **3. Merge to `BF16` for `vLLM` / `Transformers`** | [`merge_qwen4_v5_hf.py`](./merge_qwen4_v5_hf.py) + `plato_v5_*_delta.safetensors` *(streams in `<4 GB` RAM)* | `1.65 GB` |
| **4. `.q4iq` bundle for [`qwen4-radeon-500-tok-sec`](https://github.com/Clifford-Swartz/qwen4-radeon-500-tok-sec)** | [`q4iq-IQ3_XXS/`](./q4iq-IQ3_XXS) *(target `.q4iq` + `DFlash2` speculative draft head + `PLE`)* | `25.8 GB` |

---

## Quickstart

### Option A — Run Pre-Built `UD-IQ4_XS` GGUF (`llama.cpp` / LM Studio)

```bash
# Clean (Agents / MCP / Tool Use)
hf download smoothovalrock/Qwen4-35B-A3B-Plato-v5 --include "UD-IQ4_XS-Clean/*" --local-dir ./qwen4-plato-v5
llama-server -m ./qwen4-plato-v5/UD-IQ4_XS-Clean/Qwen4-35B-A3B-Plato-v5-Clean-UD-IQ4_XS-00001-of-00002.gguf --jinja -ngl 99

# Heretic v5 (Low-Refusal Interactive Chat / Coding / Research)
hf download smoothovalrock/Qwen4-35B-A3B-Plato-v5 --include "UD-IQ4_XS-Heretic/*" --local-dir ./qwen4-plato-v5
llama-server -m ./qwen4-plato-v5/UD-IQ4_XS-Heretic/Qwen4-35B-A3B-Plato-v5-Heretic-UD-IQ4_XS-00001-of-00002.gguf --jinja -ngl 99
```

### Option B — Patch Any Existing `Qwen4-35B-A3B` GGUF in ~18s on CPU (`numpy` only)

Works on any Unsloth / `llama.cpp` `Qwen4-35B-A3B` GGUF (`UD-Q4_K_M`, `UD-Q4_K_XL`, `UD-IQ4_NL`, `UD-IQ4_XS`, `Q6_K`, `Q8_0`). Leaves all `256` quantized MoE experts, `20B` PLE n-gram tables, and vision weights untouched (`0.000e+00` `Q8_0` re-encode drift):

```bash
# 1. Optional read-only compatibility check (~0.3s)
python patch_qwen4_v5.py --selfcheck --src Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf

# 2. Patch shard 1 in ~18s (keep your original unmodified *-00002-of-00002.gguf PLE shard alongside it)
python patch_qwen4_v5.py \
    --src Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
    --dst Qwen4-35B-A3B-Plato-v5-Clean-UD-Q4_K_M-00001-of-00002.gguf \
    --delta plato_v5_clean_delta.safetensors
```

### Option C — Merge into `BF16` for `vLLM` / `Transformers` (`<4 GB` RAM)

```bash
python merge_qwen4_v5_hf.py \
    --base-model Qwen/Qwen4-35B-A3B \
    --delta plato_v5_clean_delta.safetensors \
    --out-dir ./Qwen4-35B-A3B-Plato-v5-Clean
```

*(For bare-metal ROCm / CUDA speculative `.q4iq` inference via [`qwen4-radeon-500-tok-sec`](https://github.com/Clifford-Swartz/qwen4-radeon-500-tok-sec), pull `q4iq-IQ3_XXS/*`, or patch an existing `Plato-v4` `.q4iq` using the incremental `plato_v5_from_v4_*_delta.safetensors`.)*

---

## Benchmark Scorecard (384 Disjoint Held-Out Tasks, `temp=0`, `8192`-Token Cap)

All evaluation tasks are strictly held out from training (`eval = [:64]`, `train = [64:]`). Raw per-task outputs and paired McNemar tests are in [`reports/qwen4_v5_final_report.json`](./reports/qwen4_v5_final_report.json).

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
   - Orthogonalized norm-preserving ablation strictly on the `80` dense `Q8_0` residual-stream writers (`KL = 0.0694`, [`reports/heretic_v5_report.json`](./reports/heretic_v5_report.json)), leaving all `40` `FP32` MoE routers untouched.

---

## License

Apache License 2.0. Built from Apache-2.0 / MIT upstream models and verifiable sandboxes (`Qwen/Qwen4-35B-A3B`, `deepseek-ai/DeepSeek-V4.1-Flash-1214`, `BFCL`, `LiveCodeBench`, `BigCodeBench`, `VerilogEval`, `MATH`).
