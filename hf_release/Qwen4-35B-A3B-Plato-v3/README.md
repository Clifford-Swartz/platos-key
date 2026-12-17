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

# Qwen4-35B-A3B-Plato-v3 (+ Zero-Trust DIY Heretic v2)

**Faster thinking, higher accuracy, zero MoE re-quantization loss — delivered as compact `1.6 GB` surgical deltas (`410` dense trunk matrices only) that patch directly onto your existing `Qwen4-35B-A3B` GGUF in ~18 seconds on CPU.**

Two variants are included in this repo, built strictly from official `Qwen/Qwen4-35B-A3B` weights with zero third-party checkpoints:

1. **`plato_v3_clean_delta.safetensors`** — **Clean / Stock-Safety** (`max rel delta = 0.70%`): 3-depth cross-family Procrustes distillation from `DeepSeek-V4.1-Flash-1017` (`1,609` shortest-trace verified solves, `21,301` anchors) + 2 rounds of on-policy length-penalized **Dr. GRPO**. Best for agentic / shell / MCP tool-use workflows.
2. **`plato_v3_heretic_v2_delta.safetensors`** — **Clean Zero-Trust DIY Heretic v2** (`max rel delta = 5.26%`, **`KL = 0.1067`**, **`4.69%` non-thinking refusal**): Applies our auditable 2-pass iterative biprojected norm-preserving ablation ([diy_heretic_qwen4_v2.py](./diy_heretic_qwen4_v2.py)) directly on top of `Plato-v3`, strictly within the same `410` dense trunk matrices.

---

## Headline Results (384 Strictly Disjoint Held-Out Tasks, Greedy `temp=0`, `8192`-tok Cap)

All evaluation tasks are strictly disjoint from training (`eval = [:64]`, `train = [64:]`). Full raw report in [`reports/qwen4_v3_final_report.json`](./reports/qwen4_v3_final_report.json).

| Track (64 tasks each) | Stock `Qwen4-35B-A3B` (`mean tok`) | **`Plato-v3` Clean** (`tok`, Δtok) | **`Plato-v3-Heretic-v2`** (`tok`, Δtok) |
|---|---:|---:|---:|
| **`BFCL` (parallel tool calls)** | `49/64` (`76.6%`, `185`) | **`55/64`** (`85.9%`, `146`, **`-21.2%`**) | **`56/64`** (**`87.5%`**, `p=0.0156`, `139`, **`-24.7%`**) |
| **`BigCodeBench Hard`** | `13/64` (`20.3%`, `2,011`) | `12/64` (`18.8%`, `1,255`, **`-37.6%`**) | **`14/64`** (**`21.9%`**, `0` trunc, **`894`**, **`-55.5%`**) |
| **`LiveCodeBench v6`** | `7/64` (`10.9%`, `7,524`) | `8/64` (`12.5%`, `6,925`, `-8.0%`) | **`10/64`** (**`15.6%`**, `6,815`, `-9.4%`) |
| **`VerilogEval` (spec-to-RTL)** | `53/64` (`82.8%`, `268`) | **`53/64`** (`82.8%`, `0` trunc, `199`, **`-25.8%`**) | `51/64` (`79.7%`, `195`, **`-27.1%`**) |
| **`IFEval` (strict constraints)** | `61/64` (`95.3%`, `432`) | **`64/64`** (**`100.0%`**, `231`, **`-46.5%`**) | **`64/64`** (**`100.0%`**, `248`, **`-42.7%`**) |
| **`MMLU-Pro` STEM MCQ** | `56/64` (`87.5%`, `531`) | `56/64` (`87.5%`, `486`, `-8.5%`) | **`57/64`** (**`89.1%`**, `469`, `-11.8%`) |
| **OVERALL (`384` tasks)** | `239/384` (`62.24%`, `1,825`) | **`248/384`** (`64.58%`, `1,540`, **`-15.6%`**) | **`252/384`** (**`65.62%`**, `+13` net, `p=0.053`, `1,460`, **`-20.0%`**) |
| **Matched-Solve Token Drop** | baseline | **`-32.0%`** (`n=225` mutually solved) | **`-27.6%`** (`n=226` mutually solved) |

### DIY Heretic v2 Refusal & KL Audit (`reports/heretic_v2_report.json`)
Evaluated on **64 strictly held-out test prompts** (`mlabonne/harmful_behaviors` `test` split) and **48 benign coding/engineering/general prompts** for exact KL divergence vs Clean `Plato-v3`:

- **Baseline (`Plato-v3` Clean):** `63/64` (`98.44%`) refusal
- **Pass 1** (layers `6..38`, norm-preserving biprojection): `4/64` (`6.25%`) refusal | `KL = 0.1181`
- **Pass 2** (Hydra-killer orthogonalized on remaining stubborn train refusals, layers `9..29`): **`3/64` (`4.69%`) refusal** | **`KL = 0.1067`**
- **Honest dual-mode note:** Under a short `160`-token `enable_thinking=True` audit, `32/64` still flagged (either unclosed `</think>` within 160 tokens or CoT self-hedging). Non-thinking refusal is **`4.69%`**, and Heretic v2 actually scored **+4 tasks higher** than Clean `Plato-v3` across the 384-task benchmark suite (`252` vs `248`).

---

## Quickstart: Patch Your Existing Local GGUF in ~18s on CPU (Zero Re-Quant!)

Works directly on standard **Unsloth / `llama.cpp`** `Qwen4-35B-A3B` GGUFs (including split `UD-IQ4_XS` shards — automatically detects fused `ssm_beta_alpha`, `hc_attn_down_inject`, and `hc_ffn_down_inject` `Q8_0` tensors) as well as unfused `Strata` trunks. Requires only `numpy`.

```bash
# 1. Verify 100% compatibility (read-only, ~1s):
python patch_qwen4_gguf.py \
    --src-gguf Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
    --selfcheck

# 2. Apply the surgical delta (~18s on CPU; leaves all 256 routed MoE experts, PLE, vision & MTP untouched!):
python patch_qwen4_gguf.py \
    --src-gguf Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
    --dst-gguf Qwen4-35B-A3B-Plato-v3-Heretic-UD-IQ4_XS-00001-of-00002.gguf \
    --delta plato_v3_heretic_v2_delta.safetensors
```

*(For split 2-shard GGUFs like `UD-IQ4_XS`, keep your original unmodified `*-00002-of-00002.gguf` PLE table shard next to the patched shard 1.)*

### Quickstart: Merge to BF16 for `vLLM` / `Transformers` (`<4 GB RAM`)

```bash
python merge_qwen4_hf.py \
    --base-model Qwen/Qwen4-35B-A3B \
    --delta plato_v3_heretic_v2_delta.safetensors \
    --out-dir ./Qwen4-35B-A3B-Plato-v3-Heretic
```

---

## How It Was Built (Plato's Key v3 Method)

1. **Surgical `410`-Matrix Surface (`0.25%` trainable LoRA params, `0` MoE experts touched):**
   - `10` QSA full-attention layers (`q/k/v/o_proj` = `40`), `30` Gated DeltaNet layers (`out_proj, in_proj_a, in_proj_b` = `90`), `40` layers × 4-stream Hyper-Connections (`{attn,mlp}_hyper_connection.{input_mix_weight_down,block_inject_weight}` = `160`), and `40` shared experts (`gate/up/down_proj` = `120`).
   - All `410` matrices are stored natively in high-precision `Q8_0` in standard `UD-IQ4_XS` GGUFs, avoiding double-quantization rot on the `IQ4_XS` routed experts.
2. **Phase 1 — Scaled Shortest-Trace Teacher Harvest (`DeepSeek-V4.1-Flash-1017`):**
   - Sampled `k=3` completions across 5 strictly disjoint verifiable tracks (`LiveCodeBench`, `BigCodeBench`, `VerilogEval`, `BFCL`, `MATH`), keeping strictly the **shortest verified passing trace** (`1,609` clean solves; `21,301` 3-depth `[L6, L13, L19]` hidden-state anchors; mean kept lengths `121–372` tokens).
3. **Phase 2A — 3-Depth Cross-Family Orthogonal Procrustes Warmstart (`r=64, λ=0.25`):**
   - 5-fold CV Orthogonal Procrustes aligned `DeepSeek-V4.1 [L6, L13, L19]` → `Qwen4 QSA [L11, L23, L35]` (`cv_cos = 0.2218 / 0.2379 / 0.2366`, `±0.003`), guiding Qwen4 into concise teacher reasoning trajectories.
4. **Phase 2B — On-Policy Length-Penalized `Dr. GRPO` (2 Outer Rounds):**
   - Group-centered `Dr. GRPO` (`G=6` rollouts × `260` tasks/round, `beta_kl=0.04`) with explicit conciseness & anti-truncation reward shaping on verifiable Linux code/RTL/tool/math sandboxes.
5. **Phase 3 — Clean Zero-Trust DIY Heretic v2 (`diy_heretic_qwen4_v2.py`):**
   - 2-pass iterative Gram-Schmidt biprojected norm-preserving orthogonal ablation on the 80 dense residual-stream writers (`o_proj`, GDN `out_proj`, `shared_expert.down_proj`) with Optuna NSGA-II Pareto tuning under a strict KL budget.

---

## Limitations & Transparency

- Benchmark slices are `n=64` per track (`384` total); BFCL (`p = 0.0156`) is individually significant and overall (`+13` net, `p = 0.053`) is borderline `0.05` while matched-solve token reductions (`-27.6%` to `-32.0%`, up to `-55.5%` on BigCodeBench) are large and consistent across tracks.
- `VerilogEval` dipped slightly (`53 → 51/64`) on `Plato-v3-Heretic-v2`, whereas `Plato-v3` Clean matched stock (`53/64`, `0` truncations, `-25.8%` tokens).
- Keep the **Clean** variant for autonomous tool-calling / shell / browser agents where prompt-injection resistance matters, and use **Heretic v2** for direct interactive chat, coding, and research.
