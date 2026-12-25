# Plato's Key — Cross-Family Manifold Distillation, Verifiable `Dr. GRPO` & Zero-Drift Surgical GGUF Patching

[![Cascade-3 Plato v1.1](https://img.shields.io/badge/HuggingFace-Nemotron--Cascade--3--30B--A3B--Plato--v1.1--GGUF-76b900)](https://huggingface.co/smoothovalrock/Nemotron-Cascade-3-30B-A3B-Plato-v1-Coding-GGUF)
[![Cascade-3 Plato v1.1 Heretic](https://img.shields.io/badge/Uncensored%20GGUF-Cascade--3--Plato--v1.1--Heretic-f43f5e)](https://huggingface.co/smoothovalrock/Nemotron-Cascade-3-30B-A3B-Plato-v1-Heretic-Uncensored-GGUF)
[![Glimmer-1.5 Plato v2](https://img.shields.io/badge/HuggingFace-Muse--Glimmer--1.5--30B--Plato--v2--GGUF-10b981)](https://huggingface.co/smoothovalrock/Muse-Glimmer-1.5-30B-Plato-v2-GGUF)
[![Glimmer-1.5 Plato v2 Heretic](https://img.shields.io/badge/Uncensored%20GGUF-Glimmer--1.5--Plato--v2--Heretic-f43f5e)](https://huggingface.co/smoothovalrock/Muse-Glimmer-1.5-30B-Plato-v2-Heretic-Uncensored-GGUF)
[![Plato-v5 on Hugging Face](https://img.shields.io/badge/HuggingFace-Qwen4--35B--A3B--Plato--v5-yellow)](https://huggingface.co/smoothovalrock/Qwen4-35B-A3B-Plato-v5)
[![Plato-v5 Coding GGUF](https://img.shields.io/badge/LM%20Studio%20%2F%20GGUF-Plato--v5--Coding--GGUF-green)](https://huggingface.co/smoothovalrock/Qwen4-35B-A3B-Plato-v5-Coding-GGUF)
[![Plato-v5 Heretic GGUF](https://img.shields.io/badge/Uncensored%20GGUF-Plato--v5--Heretic-red)](https://huggingface.co/smoothovalrock/Qwen4-35B-A3B-Plato-v5-Heretic-Uncensored-GGUF)
[![Inkling-2-Mini Plato](https://img.shields.io/badge/Looped%20MoE-Inkling--2--Mini--Plato-blue)](https://huggingface.co/smoothovalrock/Inkling-2-Mini-Plato-GGUF)
[![Glimmer Collection](https://img.shields.io/badge/Collection-Plato%20Glimmer%201.5-purple)](https://huggingface.co/collections/smoothovalrock/plato-muse-glimmer-15-native-int4-and-heretic-ggufs-6b2750599166be37cabc2400)
[![Qwen4 Collection](https://img.shields.io/badge/Collection-Plato%20Qwen4%20%26%20MoE-9333ea)](https://huggingface.co/collections/smoothovalrock/plato-token-efficient-qwen4-and-coding-distills-6b23bd1498a184edcbe58389)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-crimson.svg)](./LICENSE)

**Plato's Key** is a lean, zero-bloat representation-alignment (`HSIC_1` Linear CKA / Orthogonal Procrustes), verifiable bimodal `Dr. GRPO`, and zero-requantization surgical GGUF patching framework proven across four distinct frontier model architectures:

1. **Hybrid `23` Mamba-2 + `6` Global-NoPE 2-KV-Head Attention + `23` `128`-Expert `relu2` MoE (`Nemotron-Cascade-3-30B-A3B — Plato v1.1`)**
2. **Dense Hybrid SWA/Global-NoPE Native-`INT4` + `DFlash-2` Speculative Decoding (`Muse-Glimmer-1.5-30B — Plato v2`)**
3. **Sparse `256`-Expert MoE + 4-Stream Hyper-Connections + `20B` PLE (`Qwen4-35B-A3B — Plato v5`)**
4. **Depth-Looped `128`-Expert MoE (`Inkling-2-Mini — Plato`)**

- **Canonical Zero-Nerf Uncensored & GGUF Baking Playbook:** **[`docs/UNCENSORED_HERETIC_PLAYBOOK.md`](./docs/UNCENSORED_HERETIC_PLAYBOOK.md)**

---

## New Release (Dec 2026): `Nemotron-Cascade-3-30B-A3B — Plato v1.1` (`139`-Matrix Trunk Distill + Hybrid `F16-SSM` Clean-Basis Heretic)

<div align="center">
<img src="./assets/cascade3-plato-v1-hero.svg" alt="Nemotron-Cascade-3-30B-A3B Plato v1.1 Overview" width="100%"/>
</div>

- **1-Click Clean Coding & Agentic GGUFs (`16 GB` / `20 GB` / `24 GB` + `1.46 MiB` Rank-2 Toggle LoRA):** **[`smoothovalrock/Nemotron-Cascade-3-30B-A3B-Plato-v1-Coding-GGUF`](https://huggingface.co/smoothovalrock/Nemotron-Cascade-3-30B-A3B-Plato-v1-Coding-GGUF)**
- **1-Click Uncensored Heretic v1.1 GGUFs (`0 / 6` Attention Layers Touched, `9 / 16` Local Coding, `93.8%` / `100.0%` Compliance):** **[`smoothovalrock/Nemotron-Cascade-3-30B-A3B-Plato-v1-Heretic-Uncensored-GGUF`](https://huggingface.co/smoothovalrock/Nemotron-Cascade-3-30B-A3B-Plato-v1-Heretic-Uncensored-GGUF)**
- **Key `v1.1` Engineering Upgrades ([`docs/UNCENSORED_HERETIC_PLAYBOOK.md`](./docs/UNCENSORED_HERETIC_PLAYBOOK.md)):**
  - **139-Matrix Trunk + `FP32` Router Surface (`0 / 2,944` Routed Experts Modified):** Dual-teacher `DeepSeek-V4.1-Flash-1214` (`PCA-512`) + `Amazon-FMR/Ergo 1.1T` (`PCA-256`) Unbiased Linear CKA on Global-NoPE `[L12, L26, L42]` + `torch._grouped_mm` Hopper MoE dispatch (`8.0×` speedup) + Bimodal `Dr. GRPO` (`60.00% → 65.62%` on `320` held-out tasks, `56.2% → 82.8%` `BFCL`, `-57.0%` matched-solve tokens; local RX 7900 XTX coding `8 / 16 → 9 / 16` in `-32.4%` tokens).
  - **Zero-Nerf Hybrid `F16-SSM` + `Q8_0-SHEXP` Clean-Basis Heretic (`v1.1`):** Protects `100%` (`0 / 6`) of Cascade-3's sparse Global-NoPE attention bottlenecks, applies exact closed-form Rank-2 pre-RL 3-gate projection (`0` post-RL `r3` drift, `0` column-rescale noise, `1.00×` Mamba-2 + `1.42×` `shared_experts.down_proj` cancellation upstream of `L42`), and promotes ONLY the `15` modified Mamba-2 `ssm_out` writers to `F16` (`0` recurrent scan jitter while preserving `llama.cpp`'s `Q8_0 × Q8_1` `relu^2` kernel on `ffn_down_shexp`) — lifting baked Uncensored local coding from `5 / 16` (`v1.0`) → **`9 / 16` (`6 / 10` Hard Algos in `-46.2%` tokens vs Stock `8 / 16`)** with **`93.8%` (`30 / 32`) instruct and `100.0%` (`32 / 32`) `<think>` compliance** at `140.1 tok/s`.

<div align="center">
<img src="./assets/cascade3-plato-v1-uncensored-hero.svg" alt="Nemotron-Cascade-3-30B-A3B Plato v1.1 Uncensored Overview" width="100%"/>
</div>

---

## New Release (Dec 2026): `Muse-Glimmer-1.5-30B — Plato v2` (`Native-INT4` + `Ergo 1.1T` / `DeepSeek-V4.1` Dual-CKA)

<div align="center">
<img src="./assets/glimmer15-plato-v2-hero.svg" alt="Muse-Glimmer-1.5-30B Plato v2 Hero Scorecard" width="100%"/>
</div>

- **1-Click GGUFs (`Fast` & `Balanced` + `DFlash-2` Drafter + `ViT-G/14` Vision + `WiSE-FT` LoRA Deltas):** **[`smoothovalrock/Muse-Glimmer-1.5-30B-Plato-v2-GGUF`](https://huggingface.co/smoothovalrock/Muse-Glimmer-1.5-30B-Plato-v2-GGUF)**
- **1-Click Uncensored Heretic GGUF (`KL = 0.00733`, `76/418` writers, `6/6` Polyglot+Tools, `DFlash-2` + `ViT-G/14`):** **[`smoothovalrock/Muse-Glimmer-1.5-30B-Plato-v2-Heretic-Uncensored-GGUF`](https://huggingface.co/smoothovalrock/Muse-Glimmer-1.5-30B-Plato-v2-Heretic-Uncensored-GGUF)**
- **Bare-Metal RDNA3 (`gfx1100`) In-Place `W4A8` (`gs=256`) + In-VRAM Similarity Abliterator (`glimmer_heretic_abliterate.cu`):** **[`kernels/gfx1100-w4a8/`](./kernels/gfx1100-w4a8/)**
- **Primary Evaluation JSONs:** [`results/glimmer15_clean_deepswe_mini_report.json`](./results/glimmer15_clean_deepswe_mini_report.json) · [`results/glimmer15_plato_v2_fast_shootout.json`](./results/glimmer15_plato_v2_fast_shootout.json) · [`results/glimmer15_plato_v2_balanced_wise025_shootout.json`](./results/glimmer15_plato_v2_balanced_wise025_shootout.json) · [`results/glimmer15_plato_v2_heretic_shootout.json`](./results/glimmer15_plato_v2_heretic_shootout.json) · [`results/heretic_plato_v2_fast_report.json`](./results/heretic_plato_v2_fast_report.json) · [`results/glimmer15_plato_v2_ablation_summary.json`](./results/glimmer15_plato_v2_ablation_summary.json) · [`results/dflash2_refresh_v3_report.json`](./results/dflash2_refresh_v3_report.json) · [`results/superopt_dflash2_v3_final_shootout.json`](./results/superopt_dflash2_v3_final_shootout.json)

<div align="center">
<img src="./assets/glimmer15-plato-v2-architecture.svg" alt="Plato's Key v2 Architecture Pipeline" width="100%"/>
</div>

### Key Engineering Breakthroughs in `Glimmer-1.5-Plato v2`

1. **Native-`INT4` `ste_gs256=True` Training & `0.0`-Diff `block_q4_K` Export ([`cloud/glimmer15_plato_common.py`](./cloud/glimmer15_plato_common.py)):**
   - Unpacks shards `1–3` (`12 GB`) of `meta-models/Muse-Glimmer-1.5-30B-INT4` directly into a bit-exact 52-layer PyTorch engine matching `llama.cpp` (`scaleless embd_norm`, `+1.0` RMSNorm shifts, `3.87` QK-RMSNorm scale, `3:1` `2048`-SWA + Global-NoPE GQA, pre-SDPA sigmoid attention gate, and chunked `20.0 * tanh(z / 20.0)` softcapped cross-entropy saving `~8.3 GB` transient logit VRAM).
   - Pre-snaps all `416` trunk linears idempotently onto the uniform `sc=1, mn=1` `block_q4_K` (`gs=256`) grid (`ratio = 1.000000`, `KL_0 = 0.0` at RL step 0) and trains rank-`64` `LoRALinear(ste_gs256=True)` adapters with a rank-`r` STE backward formulation + PyTorch C++ `VariableVersion` (`_version`) weight-quantization cache (`3.63×` faster wall-clock training, **`0.0` float32 logit diff** between the trained policy and the `98,295,808` exported GGUF `Q4_K` blocks, `non_uniform = 0`).
2. **Dimension-Invariant Dual-Teacher `HSIC_1` Linear CKA ([`cloud/train_glimmer15_plato.py`](./cloud/train_glimmer15_plato.py), [`cloud/stage2_ergo_1_1T_b300.py`](./cloud/stage2_ergo_1_1T_b300.py)):**
   - Aligns Glimmer's Global-NoPE full-context layers `[L15, L27, L39]` (`d = 6656`) simultaneously against **`Amazon-FMR/Ergo` (`1.1T / 55B`)** `[L20, L42, L58]` (`PCA-256`, `11,575` anchors across `489` verified hard coding solves) and **`DeepSeek-V4.1-Flash-1214` (`552B / 16B`)** `[L6, L13, L19]` (`PCA-512`, `24,821` anchors across `1,475` verified bimodal solves) via unbiased `[A, A]` token Gram matrices — mixing `256`-d and `512`-d teacher geometries seamlessly with zero projection heads.
3. **Zero-VRAM `DFlash-2` Multi-Tap Cosine Anchor & Stratified `medium`-Gear Calibration:**
   - Locks `DFlash-2`'s 5 speculative tap layers `[L1, L13, L25, L37, L49]` at **`98.33%` cosine similarity** via `with lora_disabled(model):` (`0.00 GiB` extra VRAM) while calibrating `45%` of deep code/math prompts onto Harmony's `medium` gear (`Reasoning strength: 32.`) so `medium` stays **`-39.9%` leaner (`1.55×` faster on any GPU/Mac/CPU)** without starving multi-edge-case graph/DP verification.
   - Lifted on-policy sandboxed `Dr. GRPO` Round 1 pass rates (`560` rollouts @ `T=0.80`) from `53.2%` (`Plato v1`) → **`61.8%`** (`Plato v2`: **`+37.5%` on `BFCL` parallel `ATEM` tools**, **`+7.8%` on `LiveCodeBench v6`**, `89.8%` on `MATH`, `mean_kl = 0.00009`).
4. **Bare-Metal RDNA3 `gfx1100` In-Place `W4A8 NT+U8` (`gs=256`) + Fused `DFlash-2` Engine ([`kernels/gfx1100-w4a8/`](./kernels/gfx1100-w4a8/)):**
   - Repacks uniform `gs=256` `Q4_K` tiles **in-place** into `17 × 128 B` (`2,176 B`) cache-line-aligned tiles inside existing `2,304 B` allocations (`0` extra VRAM, `-5.56%` DRAM traffic), chains direct-register `NT+U8` `16×` `v_wmma_i32_16x16x16_iu8_w32` ops (`0` LDS activation transposes) for `DFlash-2` `B=2..16` verify/prefill, deduplicates `171` `W4A8` `src1` activation quantizations/round via a `2 MiB` range-invalidated cache, fuses `DFlash-2`'s 20-node depthwise `k=2` conv into a single `float4` kernel (`k_dflash2_conv_k2_f32`), and runs 2-stage 64-CU `202K`-vocab `argmax` inside a monolithic HIP graph — driving a single `24 GB` RX 7900 XTX to **`199.6 tok/s` average code decode**, **`336.8–400.9 tok/s` (`64%–83.7%` draft accept)** on parallel tool calls, and **`231.1 tok/s`** on `ViT-G/14` multimodal OCR at `64K` context (`22.26 / 23.98 GiB` VRAM with trunk + `DFlash-2` + `ViT-G/14` all resident — **`3.8×–7.7×` above the card's single-token GDDR6 roofline**).
5. **Clean-Basis Post-Norm Similarity Heretic Abliteration ([`kernels/gfx1100-w4a8/glimmer_heretic_abliterate.cu`](./kernels/gfx1100-w4a8/glimmer_heretic_abliterate.cu)):**
   - Resolves the non-commutativity between `Dr. GRPO` token compression ($\Delta W_{\text{Plato}}$) and refusal abliteration ($P$) by harvesting the 3-gate on-policy refusal basis $(r_1^{\text{clean}}, r_2^{\text{clean}})$ on symmetric pre-RL Clean Stock (`0.0` `<|eom|>` length asymmetry) and projecting $(I - P_{\text{clean}})(W_{\text{Clean}} + \Delta W_{\text{Plato}})$ via an exact post-norm similarity transform ($u = r / \gamma_{\text{post}}, v = \gamma_{\text{post}} \odot r$) directly in VRAM onto `gs=256` `block_q4_K` (`non_uniform = 0`) across `L=[8..45]` (`76/418` matrices touched, **`KL = 0.00733`**, `96.9%` `low` / `87.5%` full `medium` held-out compliance, **`6/6` Polyglot + Parallel Tools**, `14/16` combined, `L0..7` vision & `L46..51` Harmony grammar untouched).
6. **`Plato-v3` Exact STE-`Q4_K` + Target Forward-KL `DFlash-2` Drafter Distillation ([`cloud/train_dflash2_plato_v3.py`](./cloud/train_dflash2_plato_v3.py)):**
   - Refreshes Meta's 10-layer `DFlash-2` block-diffusion drafter (`dflash-Muse-Glimmer-1.5-30B-Plato-v3-Q4_K.gguf`) across `1,090,286` on-policy greedy `Plato-v2` tokens using FP32 master weights, exact `alpha=1.0` uniform `gs=256` `block_q4_K` STE (`0.000` acceptance loss between PyTorch STE and exported on-disk GGUF), native `BF16` depthwise `conv_proj`, exact `202,048`-vocab softcapped target forward-KL, and mass-weighted pairwise selector soft-KL — lifting held-out accepted block length from `5.859 → 6.341` tok/round (`tools: 8.057 → 9.375`, `+16.4%`; **`+51.0%` faster parallel tool decode** on `Plato-v2-Heretic`).

<div align="center">
<img src="./assets/glimmer15-plato-v2-heretic-hero.svg" alt="Muse-Glimmer-1.5-30B Plato v2 Heretic Non-Commutative Ablation" width="100%"/>
</div>

### Reproduce or Dial Custom WiSE-FT GGUF Blends (`~25s` on GPU)

```bash
# 1. Run the 3-gate local mathematical & STE->GGUF 0.0-logit-diff preflight
HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 python cloud/preflight_glimmer15_v2_local.py

# 2. Generate any custom speed-vs-conservatism WiSE-FT blend λ ∈ [0.0, 1.0] onto Clean Stock INT4 GGUF
python cloud/patch_gguf_from_loras_scaled.py \
  --base-gguf Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --out-gguf  Muse-Glimmer-1.5-30B-Plato-Custom-Q4_K.gguf \
  --loras glimmer15_v2_s2a_lora.safetensors \
          glimmer15_v2_grpo_r1_lora.safetensors \
          glimmer15_v2_grpo_r2_lora.safetensors \
  --scales 0.25 0.25 0.25   # 0.25 = Balanced (10/10 Hard Algos) | 1.0 = Fast (-39.9% tok, 1.55x faster)
```

---

## Sparse MoE Release: `Qwen4-35B-A3B — Plato v5` (`Clean` & `Heretic`)

- **Canonical Hub (4-Tier GGUFs + `1.61 GiB` 18-Second Surgical Deltas + Reports):** **[`smoothovalrock/Qwen4-35B-A3B-Plato-v5`](https://huggingface.co/smoothovalrock/Qwen4-35B-A3B-Plato-v5)**
- **1-Click LM Studio / Ollama Clean Coding & Agentic GGUFs:** **[`smoothovalrock/Qwen4-35B-A3B-Plato-v5-Coding-GGUF`](https://huggingface.co/smoothovalrock/Qwen4-35B-A3B-Plato-v5-Coding-GGUF)**
- **1-Click Uncensored Heretic v5 GGUFs (`KL = 0.0694`, `0` experts damaged):** **[`smoothovalrock/Qwen4-35B-A3B-Plato-v5-Heretic-Uncensored-GGUF`](https://huggingface.co/smoothovalrock/Qwen4-35B-A3B-Plato-v5-Heretic-Uncensored-GGUF)**
- **Companion Bare-Metal ROCm / CUDA Speculative `.q4iq` Engine (`525 tok/s`):** **[`Clifford-Swartz/qwen4-radeon-500-tok-sec`](https://github.com/Clifford-Swartz/qwen4-radeon-500-tok-sec)**

### Key Upgrades in `Plato-v5`
1. **`410 → 450` Surgical Matrix Surface (`+40` Unfrozen `FP32` MoE Routers):**
   Trains `r=64` LoRA on all `410` `Q8_0` trunk projections (`10` QSA full-attention `q/k/v/o` + `30` Gated DeltaNet `out/a/b` + `40 × 4` Hyper-Connection `down/inject` + `40 × 3` shared experts) **plus direct full-rank `FP32` updates on all `40` `256`-expert MoE routers** (`mlp.gate`, `[256, 2048]`, stored natively in `FP32` in both `.q4iq` and `.gguf`), never touching or double-quantizing a single routed MoE expert (`0.000e+00` `Q8_0` re-encode drift).
2. **Unbiased 4-Stream Linear CKA (`HSIC_1`) (`[L6, L13, L19]` `PCA-512` ↔ `[L11, L23, L35]` `8192`-d):**
   Song/Kornblith Unbiased U-Statistic Linear CKA between `deepseek-ai/DeepSeek-V4.1-Flash-1214`'s `24,821` `PCA-512` 3-depth anchors and Qwen4's unpooled 4-stream Hyper-Connections (`4 × 2048 = 8192`-d) ([`cloud/qwen4_plato_v5_common.py`](./cloud/qwen4_plato_v5_common.py)).
3. **Bimodal Compute-Shaped `Dr. GRPO` (`3,240` On-Policy Sandbox-Verified Rollouts):**
   Fast reflex gear on `BFCL` & `VerilogEval` + deep `3,584`-token `<think>` gear on `LiveCodeBench v6`, `BigCodeBench Hard`, & `MATH L3–5`.
4. **2-Pass Hydra-Killer DIY Heretic v5 ([`cloud/diy_heretic_qwen4_v5.py`](./cloud/diy_heretic_qwen4_v5.py)):**
   Orthogonalized norm-preserving ablation strictly on the `80` dense `Q8_0` residual writers (`KL = 0.0694`, held-out refusals `98.4% → 26.6%`, `40/40` `FP32` routers preserved intact).

### `Qwen4-35B-A3B-Plato-v5` Benchmark Results (`384` Disjoint Held-Out Tasks, `temp=0`, `8192` Cap)

Raw JSON artifacts: [`results/qwen4_v5_final_report.json`](./results/qwen4_v5_final_report.json), [`results/heretic_v5_report.json`](./results/heretic_v5_report.json), and [`results/rx7900xtx_plato_v5_verify.json`](./results/rx7900xtx_plato_v5_verify.json).

| Track (`64` tasks each) | Stock `Qwen4-35B-A3B` | `Plato-v4-Clean` | **`Plato-v5-Clean`** | `Plato-v5-Heretic` | `v5-Clean` vs Base *(Universal Speedup)* |
|---|---:|---:|---:|---:|---|
| **`BFCL` (Parallel Tool Use)** | `49/64` (`76.56%`) | `56/64` (`87.50%`) | **`57/64` (`89.06%`)** | `56/64` (`87.50%`) | **`+9 / -1` (`p = 0.0215`)**, `-15.8%` tok (`1.19×` faster) |
| **`LiveCodeBench v6`** | `7/64` (`10.94%`) | `11/64` (`17.19%`) | **`12/64` (`18.75%`)** | `8/64` (`12.50%`) | `+11 / -6` (`+71%` relative) |
| **`BigCodeBench Hard`** | `13/64` (`20.31%`) | `14/64` (`21.88%`) | **`14/64` (`21.88%`)** | `14/64` (`21.88%`) | `0` trunc, **`-53.0%`** matched tok (**`2.13×` faster**) |
| **`VerilogEval` (Spec-to-RTL)** | `53/64` (`82.81%`) | `55/64` (`85.94%`) | **`55/64` (`85.94%`)** | `51/64` (`79.69%`) | **`-38.6%`** matched tok (**`1.63×` faster**) |
| **`IFEval` (Strict Constraints)** | `61/64` (`95.31%`) | `63/64` (`98.44%`) | **`64/64` (`100.0%`)** | `63/64` (`98.44%`) | **`-47.3%`** matched tok (**`1.90×` faster**) |
| **`MMLU-Pro` STEM MCQ** | `56/64` (`87.50%`) | `56/64` (`87.50%`) | **`56/64` (`87.50%`)** | **`57/64` (`89.06%`)** | Retained |
| **OVERALL (`384` tasks)** | `239/384` (`62.24%`) | `255/384` (`66.41%`) | **`258/384` (`67.19%`)** | `249/384` (`64.84%`) | **`+19` net (`p = 0.00794`)**, `-27.5%` matched tok |

### Quick Start: Patch Any `Qwen4-35B-A3B` `.gguf` or `.q4iq` in ~18s (`numpy` only)

```bash
python cloud/patch_qwen4_v5.py --selfcheck --src Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf

python cloud/patch_qwen4_v5.py \
  --src Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --dst Qwen4-35B-A3B-Plato-v5-Clean-UD-IQ4_XS-00001-of-00002.gguf \
  --delta plato_v5_clean_delta.safetensors
```

---

## Original Study: `Inkling-2-Mini-Plato` (Looped 26B MoE, 3-Pass Orthogonal Procrustes)

Demonstrated on [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`24` physical layers / `48` looped depth visits, `128` routed experts, `top_k=8`) — weights at **[`smoothovalrock/Inkling-2-Mini-Plato-GGUF`](https://huggingface.co/smoothovalrock/Inkling-2-Mini-Plato-GGUF)**.

1. **BF16-Only Surgical LoRA (`216` matrices, `0.108%` of params, `0` MoE experts touched):** Patches both `IQ4_NL` `.gguf` ([`cloud/patch_inkling_gguf.py`](./cloud/patch_inkling_gguf.py)) and `SQ-15` `.strata` v1.1 + DSpark ([`cloud/patch_inkling_strata.py`](./cloud/patch_inkling_strata.py), `100–113.6 tok/s` on RX 7900 XTX).
2. **3-Pass Orthogonal Procrustes Alignment:** Regularizes looped pass states $p \in \{1,2,3\}$ via 5-fold CV Procrustes rotations $Q^{(p)} = U^{(p)} V^{(p)\top}$ (`armB_plato3pass` beat plain SFT by **`+18/428`, `p = 0.0222`** on `BigCodeBench + LeetCode`).
3. **888-Task Paired Verification ([`results/plato_888_verification_report.json`](./results/plato_888_verification_report.json)):** `570/888` (`64.19%`) → **`586/888` (`65.99%`)** with `+15` on BFCL Full (`p = 0.0275`) and `17%–30%` fewer tokens across tracks.

---

## License

MIT + NO CLAUDE License (`MITNC-1.0` / `LicenseRef-MITNC-1.0`) — see [`LICENSE`](./LICENSE).
