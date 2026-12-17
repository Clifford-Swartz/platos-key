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
- cka
- dr-grpo
- heretic
- abliterated
- gguf
- q4iq
- rocm
- tool-calling
- coding
---

# Qwen4-35B-A3B-Plato-v5 (+ Zero-Trust DIY Heretic v5 & 525+ tok/s `.q4iq`)

**`450`-matrix (`410` `Q8_0` trunk + `40` `FP32` MoE routers) Unbiased 4-Stream Linear CKA + Bimodal `Dr. GRPO` distillation from `DeepSeek-V4.1-Flash-1214` onto `Qwen4-35B-A3B` (`Plato-v4-Clean` base) — zero routed MoE expert re-quantization loss.**

Available in three ready-to-use formats:
1. **Pre-Built `UD-IQ4_XS` GGUFs (`llama.cpp` / LM Studio / Strata):** [`UD-IQ4_XS-Clean/`](./UD-IQ4_XS-Clean) and [`UD-IQ4_XS-Heretic/`](./UD-IQ4_XS-Heretic) (both shards `00001` & `00002` + [`mmproj-BF16.gguf`](./mmproj-BF16.gguf) included).
2. **Pre-Built `525+ tok/s` Bare-Metal HIP/CUDA `.q4iq` Bundle ([`qwen4-radeon-500-tok-sec`](https://github.com/Clifford-Swartz/qwen4-radeon-500-tok-sec)):** [`q4iq-IQ3_XXS/`](./q4iq-IQ3_XXS) (`plato_v5_iq3xxs.q4iq`, `plato_v5_heretic_iq3xxs.q4iq`, `dflash2_plato_v4_q4.q4iq`, `dflash2_plato_v4_q8.q4iq`, `ple_iq4_nl.gguf`, `expert_profile_q4ep.bin`, `tokenizer-compat/`) — `100% 0-DIFF` lossless speculative decoding on a single 24 GB Radeon RX 7900 XTX (`gfx1100`) or NVIDIA GPU.
3. **Compact `1.65 GB` `450`-Matrix Surgical Deltas ([`patch_qwen4_v5.py`](./patch_qwen4_v5.py)):** Patch *any* existing `Qwen4-35B-A3B` `.gguf` (`UD-IQ4_NL`, `UD-Q4_K_M`, `UD-Q4_K_XL`, `Q8_0`, etc.) or `.q4iq` file in ~18 seconds on CPU (`numpy` only, `0.000e+00` `Q8_0` re-encode drift).

Source & full cloud pipeline: **[`Clifford-Swartz/platos-key`](https://github.com/Clifford-Swartz/platos-key)** | Fast RDNA3/CUDA `.q4iq` inference engine: **[`Clifford-Swartz/qwen4-radeon-500-tok-sec`](https://github.com/Clifford-Swartz/qwen4-radeon-500-tok-sec)**.

---

## Headline Results (384 Strictly Disjoint Held-Out Tasks, Greedy `temp=0`, `8192`-tok Cap)

All evaluation tasks are strictly disjoint from training (`eval = [:64]`, `train = [64:]`). Raw JSON reports live in [`reports/qwen4_v5_final_report.json`](./reports/qwen4_v5_final_report.json).

| Track (`64` tasks each) | Stock `Qwen4-35B-A3B` (`mean tok`) | `Plato-v4-Clean` (`mean tok`) | **`Plato-v5-Clean`** (`mean tok`, matched Δtok) | **`Plato-v5-Heretic`** (`mean tok`) |
|---|---:|---:|---:|---:|
| **`BFCL` (parallel tool calls)** | `49/64` (`76.56%`, `185`) | `56/64` (`87.50%`, `131`) | **`57/64`** (**`89.06%`**, `p=0.0215`, `152`, `-15.8%`) | **`56/64`** (`87.50%`, `p=0.0156`, `175`) |
| **`LiveCodeBench v6`** | `7/64` (`10.94%`, `7,524`) | `11/64` (`17.19%`, `5,906`) | **`12/64`** (**`18.75%`**, `+11/-6` vs Base, `6,809`) | `8/64` (`12.50%`, `7,186`) |
| **`BigCodeBench Hard`** | `13/64` (`20.31%`, `2,011`) | `14/64` (`21.88%`, `857`) | **`14/64`** (**`21.88%`**, `0` trunc, `826`, **`-53.0%`**) | **`14/64`** (`21.88%`, `0` trunc, `927`) |
| **`VerilogEval` (spec-to-RTL)** | `53/64` (`82.81%`, `268`) | `55/64` (`85.94%`, `232`) | **`55/64`** (**`85.94%`**, `79.5` med tok, **`-38.6%`**) | `51/64` (`79.69%`, `81.0` med tok) |
| **`IFEval` (strict constraints)** | `61/64` (`95.31%`, `432`) | `63/64` (`98.44%`, `240`) | **`64/64`** (**`100.0%`**, `222`, **`-47.3%`**) | `63/64` (`98.44%`, `232`) |
| **`MMLU-Pro` STEM MCQ** | `56/64` (`87.50%`, `531`) | `56/64` (`87.50%`, `404`) | **`56/64`** (`87.50%`, `420`) | **`57/64`** (**`89.06%`**, `349`) |
| **OVERALL (`384` tasks)** | `239/384` (`62.24%`, `1,825`) | `255/384` (`66.41%`, `1,295`) | **`258/384`** (**`67.19%`**, **`+19` net, `p=0.00794`**) | **`249/384`** (`64.84%`, `+10` net, `-34.4%` matched tok) |

### DIY Heretic v5 Audit ([`reports/heretic_v5_report.json`](./reports/heretic_v5_report.json))
- **2-Pass Hydra-Killer Orthogonalized Norm-Preserving Ablation ([`diy_heretic_qwen4_v5.py`](./diy_heretic_qwen4_v5.py)):** Operates strictly on the `80` dense `Q8_0` residual-stream writers (`self_attn.o_proj`, `linear_attn.out_proj`, `shared_expert.down_proj`), leaving all `40` newly trained `FP32` MoE routers untouched.
- Cuts held-out non-thinking refusals on `mlabonne/harmful_behaviors` (`test`, `n=64`) from `98.4%` (`63/64`) → **`26.6%` (`17/64`)** under an ultra-conservative **`KL = 0.0694`** divergence ceiling on coding and engineering prompts.

### RX 7900 XTX (`24 GB`, ROCm 7.14) Local `.q4iq` Verification ([`reports/rx7900xtx_plato_v5_verify.json`](./reports/rx7900xtx_plato_v5_verify.json))
- **`100% 0-DIFF` Greedy Parity:** `nospec == dflash2 == hybrid` token-for-token with `dflash2_plato_v4_q4.q4iq` (`avg_accept = 4.0–6.3`, zero draft-head mismatch after updating all `450` trunk + router matrices).
- **72-Task Multi-Domain Soak (`1,536`-tok cap):** **`64/72` (`88.89%`)** vs `Plato-v4`'s `61/72` (`84.72%`), including `24/24` (`100.0%`) 2/3/4-way parallel tool calls at `14.2` `<think>` tokens, `307.3 tok/s` sustained / `472.1 tok/s` peak `--serve-stdin` decode (`525+ tok/s` HumanEval `DFLASH2`), and `0.0 MiB` RSS drift.

---

## Quickstart 1: Pre-Built `UD-IQ4_XS` GGUF (`llama.cpp` / LM Studio)

```bash
# Clean (Stock-Safety — recommended for autonomous MCP / shell / tool-use agents)
hf download smoothovalrock/Qwen4-35B-A3B-Plato-v5 --include "UD-IQ4_XS-Clean/*" --local-dir ./qwen4-plato-v5
llama-server -m ./qwen4-plato-v5/UD-IQ4_XS-Clean/Qwen4-35B-A3B-Plato-v5-Clean-UD-IQ4_XS-00001-of-00002.gguf --jinja -ngl 99

# Heretic v5 (Low-refusal — interactive coding & research)
hf download smoothovalrock/Qwen4-35B-A3B-Plato-v5 --include "UD-IQ4_XS-Heretic/*" --local-dir ./qwen4-plato-v5
llama-server -m ./qwen4-plato-v5/UD-IQ4_XS-Heretic/Qwen4-35B-A3B-Plato-v5-Heretic-UD-IQ4_XS-00001-of-00002.gguf --jinja -ngl 99
```

---

## Quickstart 2: `525+ tok/s` Bare-Metal `.q4iq` Engine ([`qwen4-radeon-500-tok-sec`](https://github.com/Clifford-Swartz/qwen4-radeon-500-tok-sec))

```bash
hf download smoothovalrock/Qwen4-35B-A3B-Plato-v5 --include "q4iq-IQ3_XXS/*" --local-dir ./plato-v5-q4iq

git clone https://github.com/Clifford-Swartz/qwen4-radeon-500-tok-sec.git
cd qwen4-radeon-500-tok-sec
./build_hip_linux.sh   # or ./build_cuda_linux.sh on NVIDIA SM86/SM89/SM90

EXT4_DIR=../plato-v5-q4iq/q4iq-IQ3_XXS ./start_plato_v5_hip_linux.sh 8080 hybrid
```

---

## Quickstart 3: Patch *Any* Existing `Qwen4-35B-A3B` `.gguf` or `.q4iq` in ~18s on CPU

[`patch_qwen4_v5.py`](./patch_qwen4_v5.py) requires only `numpy` and patches all `450` matrices (`410` `Q8_0` trunk + `40` `FP32` MoE routers) while leaving all `256` routed MoE experts, `20B` PLE n-gram tables, `Q5_K`/`Q6_K` tensors, and vision weights untouched:

```bash
# 1. Read-only 450-matrix compatibility & 0.000e+00 Q8_0 drift audit:
python patch_qwen4_v5.py --selfcheck --src Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf

# 2A. Patch any stock Unsloth / llama.cpp Qwen4-35B-A3B GGUF (use plato_v5_clean_delta or plato_v5_heretic_delta):
python patch_qwen4_v5.py \
    --src Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
    --dst Qwen4-35B-A3B-Plato-v5-Clean-UD-Q4_K_M-00001-of-00002.gguf \
    --delta plato_v5_clean_delta.safetensors

# 2B. Patch an existing Plato-v4 .q4iq binary (use incremental *_from_v4_* delta; auto-invalidates stale .prepack):
python patch_qwen4_v5.py \
    --src plato_v4_iq3xxs.q4iq \
    --dst plato_v5_iq3xxs.q4iq \
    --delta plato_v5_from_v4_clean_delta.safetensors

# 2C. Merge into BF16 Hugging Face shards for vLLM / Transformers (<4 GB RAM):
python merge_qwen4_v5_hf.py \
    --base-model Qwen/Qwen4-35B-A3B \
    --delta plato_v5_clean_delta.safetensors \
    --out-dir ./Qwen4-35B-A3B-Plato-v5-Clean
```

---

## What Changed in Plato-v5 vs. Plato-v3 / v4

1. **Expanded `410 → 450` Surgical Matrix Surface (`+40` Unfrozen `FP32` MoE Routers):**
   - `Qwen4-35B-A3B` stores all `40` `256`-expert MoE router matrices (`mlp.gate`, `[256, 2048]`) in raw unquantized **`FP32`** in both `.gguf` and `.q4iq`. Unfreezing all `40` `FP32` routers (`lr_router = 2e-5`, movement norms `0.21–0.28`) alongside `r=64` LoRA on the `410` `Q8_0` trunk matrices lets Qwen4 actively re-specialize expert combinations without touching a single quantized routed expert.
   - Initialized from **`Plato-v4-Clean`** so GUI/Computer-Use grounding gains from `v4` are preserved.
2. **Unbiased 4-Stream Linear CKA (`[L6, L13, L19]` `PCA-512` ↔ `[L11, L23, L35]` `8192`-d):**
   - Replaced `Plato-v3`'s mean-pooled `PCA-256` Orthogonal Procrustes loss (which plateaued at `align = 0.60`) with **Song/Kornblith Unbiased U-Statistic Linear CKA (`HSIC_1`)** between `DeepSeek-V4.1-Flash-1214`'s `24,821` `PCA-512` 3-depth anchors and Qwen4's full unpooled 4-stream Hyper-Connections (`4 × 2048 = 8192`-d), immune to `D >> A` Gram diagonal bias (`cka_loss: 0.855 → 0.820`, `0` NaNs).
3. **Bimodal Compute-Shaped `Dr. GRPO` (2 On-Policy Rounds, `3,240` Rollouts):**
   - **Fast reflex gear (`BFCL`, `VerilogEval`):** shortest sandbox-verified DeepSeek traces + conciseness bonus (`<= 220 / 420` tokens).
   - **Deep search gear (`LiveCodeBench v6`, `BigCodeBench Hard`, `MATH L3–5`):** zero length penalty all the way up to **`3,584` `<think>` tokens** so multi-step hypothesis testing and backtracking aren't penalized (`Round 1 → Round 2` on-policy solve rates jumped `+6.8%` on `BCB-Hard`, `+6.0%` on `MATH`, `+3.1%` on `LCB v6`), plus exact train-vs-eval system prompt parity.

---

## License

Apache License 2.0. Built strictly from Apache-2.0 / MIT upstream models and verifiable sandboxes (`Qwen/Qwen4-35B-A3B`, `deepseek-ai/DeepSeek-V4.1-Flash-1214`, `BFCL`, `LiveCodeBench`, `BigCodeBench`, `VerilogEval`, `MATH`).
