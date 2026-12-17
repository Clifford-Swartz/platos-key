# Plato's Key — Cross-Family Manifold Distillation & Zero-Requantization Surgical MoE Patching

[![Plato-v5 on Hugging Face](https://img.shields.io/badge/HuggingFace-Qwen4--35B--A3B--Plato--v5-yellow)](https://huggingface.co/smoothovalrock/Qwen4-35B-A3B-Plato-v5)
[![Plato-v5 Coding GGUF](https://img.shields.io/badge/LM%20Studio%20%2F%20GGUF-Plato--v5--Coding--GGUF-green)](https://huggingface.co/smoothovalrock/Qwen4-35B-A3B-Plato-v5-Coding-GGUF)
[![Plato-v5 Heretic GGUF](https://img.shields.io/badge/Uncensored%20GGUF-Plato--v5--Heretic-red)](https://huggingface.co/smoothovalrock/Qwen4-35B-A3B-Plato-v5-Heretic-Uncensored-GGUF)
[![Plato Collection](https://img.shields.io/badge/Collection-Plato%20Distills-purple)](https://huggingface.co/collections/smoothovalrock/plato-token-efficient-qwen4-and-coding-distills-6b23bd1498a184edcbe58389)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)

**Plato's Key** is an end-to-end representation-alignment, verifiable `Dr. GRPO`, and zero-requantization surgical patching toolkit for sparse Mixture-of-Experts (MoE) models:

- **Higher accuracy + `1.4×–2.1×` faster time-to-answer on *any* hardware:** Cuts `28%–53%` of wasted `<think>` rambling on tool calling, instruction following, RTL, and software engineering while keeping a full `3.5K`-token deep-search gear for hard competitive algorithms — speeding up wall-clock answers regardless of whether your rig runs at `20 tok/s` or `200 tok/s`.
- **Upgrade *any* existing quantized GGUF in ~18 seconds (no 30 GB re-download, zero quantization rot):** Trains strictly on the dense high-precision `Q8_0` trunk and unquantized `FP32` MoE routers — never touching or double-quantizing a single low-bit routed MoE expert (`IQ3_XXS`, `IQ4_XS`, `Q4_K_M`, `NVFP4`) or `20B` Per-Layer N-Gram Embedding (`PLE`) table — so a compact `1.65 GB` surgical delta patches directly onto whatever GGUF (or `.q4iq` / `.strata` build) you already have on disk (`0.000e+00` `Q8_0` re-encode drift).

---

## Latest Release: `Qwen4-35B-A3B — Plato v5` (`Clean` & `Heretic`)

- **Canonical Hub (4-Tier GGUFs + `1.61 GiB` 18-Second Surgical Deltas + Reports):** **[`smoothovalrock/Qwen4-35B-A3B-Plato-v5`](https://huggingface.co/smoothovalrock/Qwen4-35B-A3B-Plato-v5)**
- **1-Click LM Studio / Ollama Clean Coding & Agentic GGUFs:** **[`smoothovalrock/Qwen4-35B-A3B-Plato-v5-Coding-GGUF`](https://huggingface.co/smoothovalrock/Qwen4-35B-A3B-Plato-v5-Coding-GGUF)**
- **1-Click Uncensored Heretic v5 GGUFs (`KL = 0.0694`, `0` experts damaged):** **[`smoothovalrock/Qwen4-35B-A3B-Plato-v5-Heretic-Uncensored-GGUF`](https://huggingface.co/smoothovalrock/Qwen4-35B-A3B-Plato-v5-Heretic-Uncensored-GGUF)**
- **Companion Bare-Metal ROCm / CUDA Speculative `.q4iq` Engine:** **[`Clifford-Swartz/qwen4-radeon-500-tok-sec`](https://github.com/Clifford-Swartz/qwen4-radeon-500-tok-sec)**

### Key Upgrades in `Plato-v5`
1. **`410 → 450` Surgical Matrix Surface (`+40` Unfrozen `FP32` MoE Routers):**
   Trains `r=64` LoRA on all `410` `Q8_0` trunk projections (`10` QSA full-attention `q/k/v/o` + `30` Gated DeltaNet `out/a/b` + `40 × 4` Hyper-Connection `down/inject` + `40 × 3` shared experts) **plus direct full-rank `FP32` updates on all `40` `256`-expert MoE routers** (`mlp.gate`, `[256, 2048]`, stored natively in `FP32` in both `.q4iq` and `.gguf`), initialized on top of `Plato-v4-Clean` to preserve GUI/Computer-Use grounding.
2. **Unbiased 4-Stream Linear CKA (`HSIC_1`) (`[L6, L13, L19]` `PCA-512` ↔ `[L11, L23, L35]` `8192`-d):**
   Replaces rigid mean-pooled `PCA-256` Procrustes with Song/Kornblith Unbiased U-Statistic Linear CKA between `deepseek-ai/DeepSeek-V4.1-Flash-1214`'s `24,821` `PCA-512` 3-depth hidden-state anchors and Qwen4's unpooled 4-stream Hyper-Connections (`4 × 2048 = 8192`-d), avoiding `D >> A` Gram diagonal self-similarity bias (`cka_loss: 0.855 → 0.820`, `0` NaNs) and saving `~11.4 GB` transient VRAM via chunked `V = 248,320` cross-entropy ([`cloud/qwen4_plato_v5_common.py`](./cloud/qwen4_plato_v5_common.py)).
3. **Bimodal Compute-Shaped `Dr. GRPO` (`3,240` On-Policy Sandbox-Verified Rollouts):**
   Splits reward shaping into a **fast reflex gear** on `BFCL` tool dispatch & `VerilogEval` RTL (`<= 220 / 420`-token brevity bonus) and a **deep search gear** on `LiveCodeBench v6`, `BigCodeBench Hard`, & `MATH L3–5` (free `3,584`-token `<think>` hypothesis-verify-backtrack budget; `Round 1 → Round 2` on-policy pass rates jumped `+6.8%` on `BCB-Hard`, `+6.0%` on `MATH`, `+3.1%` on `LCB v6`).
4. **2-Pass Hydra-Killer DIY Heretic v5 ([`cloud/diy_heretic_qwen4_v5.py`](./cloud/diy_heretic_qwen4_v5.py)):**
   Orthogonalized norm-preserving ablation strictly on the `80` dense `Q8_0` residual writers (`KL = 0.0694`, held-out refusals `98.4% → 26.6%`, `40/40` `FP32` routers preserved intact).

### `Qwen4-35B-A3B-Plato-v5` Benchmark Results (`384` Disjoint Held-Out Tasks, `temp=0`, `8192` Cap)

Raw JSON artifacts live in [`results/qwen4_v5_final_report.json`](./results/qwen4_v5_final_report.json), [`results/heretic_v5_report.json`](./results/heretic_v5_report.json), and [`results/rx7900xtx_plato_v5_verify.json`](./results/rx7900xtx_plato_v5_verify.json).

| Track (`64` tasks each) | Stock `Qwen4-35B-A3B` | `Plato-v4-Clean` | **`Plato-v5-Clean`** | `Plato-v5-Heretic` | `v5-Clean` vs Base |
|---|---:|---:|---:|---:|---|
| **`BFCL` (Parallel Tool Use)** | `49/64` (`76.56%`) | `56/64` (`87.50%`) | **`57/64` (`89.06%`)** | `56/64` (`87.50%`) | **`+9 / -1` (`p = 0.0215`)**, `-15.8%` tok |
| **`LiveCodeBench v6`** | `7/64` (`10.94%`) | `11/64` (`17.19%`) | **`12/64` (`18.75%`)** | `8/64` (`12.50%`) | `+11 / -6` (`+71%` relative) |
| **`BigCodeBench Hard`** | `13/64` (`20.31%`) | `14/64` (`21.88%`) | **`14/64` (`21.88%`)** | `14/64` (`21.88%`) | `0` trunc, **`-53.0%`** matched tok |
| **`VerilogEval` (Spec-to-RTL)** | `53/64` (`82.81%`) | `55/64` (`85.94%`) | **`55/64` (`85.94%`)** | `51/64` (`79.69%`) | **`-38.6%`** matched tok (`79.5` med) |
| **`IFEval` (Strict Constraints)** | `61/64` (`95.31%`) | `63/64` (`98.44%`) | **`64/64` (`100.0%`)** | `63/64` (`98.44%`) | **`-47.3%`** matched tok |
| **`MMLU-Pro` STEM MCQ** | `56/64` (`87.50%`) | `56/64` (`87.50%`) | **`56/64` (`87.50%`)** | **`57/64` (`89.06%`)** | Retained |
| **OVERALL (`384` tasks)** | `239/384` (`62.24%`) | `255/384` (`66.41%`) | **`258/384` (`67.19%`)** | `249/384` (`64.84%`) | **`+19` net (`p = 0.00794`)**, `-27.5%` matched tok |

### Quick Start: Patch Any `Qwen4-35B-A3B` `.gguf` or `.q4iq` in ~18s (`numpy` only)

```bash
# Self-check 450-matrix compatibility & 0.000e+00 Q8_0 re-encode drift
python cloud/patch_qwen4_v5.py --selfcheck --src Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf

# Patch any Unsloth / llama.cpp / Strata GGUF
python cloud/patch_qwen4_v5.py \
  --src Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --dst Qwen4-35B-A3B-Plato-v5-Clean-UD-IQ4_XS-00001-of-00002.gguf \
  --delta plato_v5_clean_delta.safetensors

# Or patch an existing qwen4_fast .q4iq binary (auto-invalidates stale .prepack cache)
python cloud/patch_qwen4_v5.py \
  --src plato_v4_iq3xxs.q4iq \
  --dst plato_v5_iq3xxs.q4iq \
  --delta plato_v5_from_v4_clean_delta.safetensors
```

---

## Original Study: `Inkling-2-Mini-Plato` (Looped 26B MoE, 3-Pass Orthogonal Procrustes)

Demonstrated on [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`24` physical layers / `48` looped depth visits, `128` routed experts, `top_k=8`) — weights at **[`smoothovalrock/Inkling-2-Mini-Plato-GGUF`](https://huggingface.co/smoothovalrock/Inkling-2-Mini-Plato-GGUF)**.

1. **BF16-Only Surgical LoRA (`216` matrices, `0.108%` of params, `0` MoE experts touched):** Patches both `IQ4_NL` `.gguf` ([`cloud/patch_inkling_gguf.py`](./cloud/patch_inkling_gguf.py)) and `SQ-15` `.strata` v1.1 + DSpark ([`cloud/patch_inkling_strata.py`](./cloud/patch_inkling_strata.py), `100–113.6 tok/s` on RX 7900 XTX).
2. **3-Pass Orthogonal Procrustes Alignment:** Regularizes looped pass states $p \in \{1,2,3\}$ via 5-fold CV Procrustes rotations $Q^{(p)} = U^{(p)} V^{(p)\top}$ (`armB_plato3pass` beat plain SFT by **`+18/428`, `p = 0.0222`** on `BigCodeBench + LeetCode`).
3. **888-Task Paired Verification ([`results/plato_888_verification_report.json`](./results/plato_888_verification_report.json)):** `570/888` (`64.19%`) → **`586/888` (`65.99%`)** with `+15` on BFCL Full (`p = 0.0275`) and `17%–30%` fewer tokens across tracks.

---

## License

Apache License 2.0 — see [`LICENSE`](./LICENSE).
