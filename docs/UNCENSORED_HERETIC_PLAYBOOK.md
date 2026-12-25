# Plato's Key — Zero-Nerf Uncensored ("Heretic v2+") & Hybrid GGUF Baking Playbook

This document codifies the permanent refusal-removal and quantized GGUF baking laws proven across **`Nemotron-Labs-Cascade-3-30B-A3B` (`Plato v1.1`)**, **`Muse-Glimmer-1.5-30B` (`Plato v2`)**, and **`Qwen4-35B-A3B` (`Plato v5`)**.

---

## Why Vanilla `heretic` / Post-RL Abliteration Nerfs Hybrid Reasoning MoEs

On `Nemotron-Labs-Cascade-3-30B-A3B` (`31.58B` total / `3B` active: `23` Mamba-2 SSM + `6` Global-NoPE 2-KV-head Attention + `23` 128-expert `relu2` MoE), standard attribution-ranked post-RL abliteration (`v1.0`) achieved high compliance (`96.9%`) on cloud BF16 evals yet **dropped local quantized GGUF coding from `8 / 16` (Stock) to `5 / 16`**. Root-cause isolation on a local 24 GB RX 7900 XTX (`llama-server`, `T = 0`) uncovered four compounding mechanisms:

| Failure Mechanism | What Happened in `v1.0` (`5 / 16` Nerf) | Permanent Playbook Fix (`v1.1` → **`9 / 16`, `-46.2%` Tok, `93.8%` / `100.0%` Compliance**) |
| :--- | :--- | :--- |
| **1. Sparse Global-Attention Bottleneck Damage** | Cascade-3 has **only 6 attention layers in 52 blocks** (`[L5, L12, L19, L26, L33, L42]`). Attribution ranking (`\|\|W^T r\|\| / \|\|W\|\|`) modified 4 of those 6 `o_proj` bottlenecks with `\|\|dW\|\| = 3.20–3.57` (`22×` Plato's RL delta). Even `attn_mult = 0.25` dropped Hard Algos from `6/10 → 4/10`. | **`attn_mult = 0.00` (`0 / 6` attention layers touched)** + restrict edits strictly **upstream of the final global attention layer** (`L=[9..41]`, upstream of `L42`). |
| **2. Householder Over-Reflection & Post-RL `r3` Drift** | `alpha_r1 (1.436) * shexp_boost (1.340) = 1.925` approached a `2.0` Householder reflection (flipping residual signs), while a post-RL `Pass-2 Hydra` (`r3`) vector leaked `Dr. GRPO`'s `</think>` length asymmetry (`4,096`-token `<think>` loops on Dijkstra/Max-Flow). | **Pure Pre-RL 3-Gate Clean-Basis $(r_1^{\text{clean}}, r_2^{\text{clean}})$ ONLY (`0` post-RL `r3`)**, with **`1.00×` exact projection on Mamba-2 `ssm_out`** and **`1.42×` active cancellation on `shared_experts.down_proj`** (`eff_alpha <= 1.48`). |
| **3. Full-Rank Column-Rescale Block-32 Distortion** | Per-column L2 norm rescaling turned a surgical Rank-2 projection into a full-rank update across `10M` weights/layer, shifting shared FP16 scales across 32-element GGUF blocks (`0.281` Frobenius jitter/layer — `2.5×` Plato's `0.112` RL delta!). | **Exact Closed-Form Rank-2 Factorization** ($dW = [-r_1, -r_2][a_1 r_1^\top W; a_2 r_2^\top W]$, `1.46 MiB` GGUF v3 Toggle LoRA with `alpha = 0.0`, **`0.0` column-rescale noise**). |
| **4. Mamba-2 Recurrent Jitter vs. `relu^2` Integer Kernel Mismatch** | Re-quantizing Mamba-2 `ssm_out` into `Q8_0` injected `0.26` jitter into recurrent state scans (`6/16`), while promoting `ffn_down_shexp` (`relu^2`) to `F16` switched `llama.cpp` off its `Q8_0 × Q8_1` activation-quantized kernel (`7/16`). | **Hybrid `F16-SSM` + `Native-Quant-SHEXP` Baking (`--promote-f16-filter-substr ssm_out.weight`):** Promotes ONLY modified `ssm_out` writers (`15` matrices, `+140 MiB`) to `F16` while keeping `ffn_down_shexp` (`14` matrices) in native `Q8_0`/`Q5_0`/`IQ4_NL` → **`9 / 16` (`3/6` Polyglot + `6/10` Hard Algos in `-46.2%` tokens) & `93.8%` / `100.0%` compliance!** |

---

## Standard Operating Checklist for Every Future `Plato + Heretic` Release

1. **Harvest Pre-RL 3-Gate Clean-Basis + Top-16 Benign SVD Shield (`extract-clean-basis`):**
   - Run on the **stock base model before `Dr. GRPO`** across `>= 144` harmful vs `>= 144` benign coding/math/tool prompts at Gate A (`<think>` onset), Gate M (`+24`-tok on-policy `<think>` deliberation), and Gate B (`<think></think>` direct answer onset).
   - Project $(d_{\text{think}}, d_{\text{ans}})$ strictly orthogonal to the orthonormalized `{3 benign gate means} U {Top-16 benign SVD directions}` at every layer.
2. **Select the Pareto `Dr. GRPO` Round Locally First:**
   - Benchmark `S2A`, `GRPO-R1`, `GRPO-R2`, and `50/50` `WiSE-FT` blends on the local 16-task Polyglot + Hard Algorithms suite before running refusal projection (`GRPO-R1` beat `GRPO-R2` `9/16` vs `7/16` on Cascade-3).
3. **Apply Attention-Protected Exact Rank-2 Clean-Basis Projection (`apply-post-rl`):**
   - Enforce `attn_mult = 0.00` on sparse global-attention architectures, cap `end_layer` upstream of the final global attention layer, keep `ssm_mult ≈ 1.00` and `shexp_mult ≈ 1.35–1.45` (`eff_alpha < 1.55`), disable column-norm rescaling, and never harvest post-RL `r3` vectors.
4. **Bake Hybrid `F16-SSM + Quant-SHEXP` GGUFs + Export `< 2 MiB` Rank-2 Toggle LoRA:**
   - Use `patch_cascade3_gguf.py --promote-f16-norm-threshold 0.5 --promote-f16-filter-substr ssm_out.weight` (plus any architecture-specific Q/K head-interleave permutation) and ship the exact Rank-2 `Toggle-LoRA.gguf` (`adapter.lora.alpha = 0.0`) alongside the Clean GGUFs.
5. **Gate `publish` on Direct Baked-GGUF Verification (`set -euo pipefail`):**
   - Always verify the **baked standalone `.gguf`** (not just BF16 or `--lora`) on both the 16-task executable coding suite (`combined >= stock`) and `N = 32` dual-mode (`enable_thinking=False` and `enable_thinking=True` at `max_tokens >= 1536`) refusal probes before pushing to Hugging Face.
