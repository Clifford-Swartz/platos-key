# Plato's Key — 3-Pass Orthogonal Procrustes Distillation & Surgical GGUF Patching

[![Weights on Hugging Face](https://img.shields.io/badge/HuggingFace-Inkling--2--Mini--Plato--GGUF-yellow)](https://huggingface.co/smoothovalrock/Inkling-2-Mini-Plato-GGUF)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)

**Plato's Key** is an end-to-end representation-alignment and surgical LoRA distillation toolkit built for looped MoE models — demonstrated on [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (26B looped MoE: 24 physical layers / 48 looped depth visits, 128 routed experts, `top_k=8`).

- **Pre-built `IQ4_NL` GGUF (`17.63 GB`) + Standalone PEFT LoRAs:** **[`smoothovalrock/Inkling-2-Mini-Plato-GGUF`](https://huggingface.co/smoothovalrock/Inkling-2-Mini-Plato-GGUF)**

---

## Core Ideas

1. **BF16-Only Surgical LoRA (`0.108%` of parameters, `0` MoE experts touched):**
   Instead of re-quantizing or disturbing `Inkling-2-Mini`'s `128` NVFP4/MXFP8 routed experts (`99.89%` of weights), we train LoRA adapters strictly on the **`216` plain BF16 attention + looped message-passing controller matrices** (`q/k/v/o`, `gate_attn`, `sink_proj`, `rel_pos_bias`, and `q/k/v/mlp_message_gate.down_proj`) with bit-exact (`max_abs_diff = 0.0`) reverse mapping to both HF safetensors and GGML `Q8_0`/`F32` tensors.
2. **3-Pass Orthogonal Procrustes Alignment (Plato's Key):**
   For a looped architecture whose middle block (`layers[6..17]`) runs `3` passes per token, we extract early/mid/late hidden states from a larger teacher, project into PCA-256 subspaces, solve 5-fold cross-validated Orthogonal Procrustes rotations $Q^{(p)} = U^{(p)} V^{(p)\top}$ for each pass $p \in \{1,2,3\}$, and regularize student training with a singular-value-weighted ($\sqrt{\sigma_i}$) manifold cosine loss alongside standard cross-entropy.
3. **Orthogonal Task-Arithmetic Merge:**
   Independently trained BFCL Tool-Use (`r=16`) and 3-Pass Plato Coder (`r=32`) adapters occupy nearly orthogonal subspaces across all `216` matrices (**global Frobenius $\cos(\Delta W_{\text{tool}}, \Delta W_{\text{coder}}) = +0.0315$**, median per-tensor $+0.0048$, `88.2°`), composing cleanly via $W_{\text{Plato}} = W_{\text{base}} + \Delta W_{\text{tool}} + \Delta W_{\text{coder}}$.
4. **Zero-Cloud Surgical Patchers ([`cloud/patch_inkling_gguf.py`](./cloud/patch_inkling_gguf.py) & [`cloud/patch_inkling_strata.py`](./cloud/patch_inkling_strata.py)):**
   - **GGUF (`IQ4_NL`, `17.63 GB`):** Patches `168 Q8_0` attention + `48 F32` loop controllers in ~20s on CPU (`$0`), leaving all `48` `IQ4_NL` routed experts untouched.
   - **Strata v1.1 (`SQ-15`, `14.35 GB` + bundled DSpark):** Patches all `216` `trunk_tensors` (`84 BF16` + `72 F32` + `60 Q8_ROW`) + updates the Section 1 SHA-256 header checksum in ~15s on CPU (`--selfcheck --verify-hash PASS`), leaving experts and DSpark untouched — measured at **`100–113.6 tok/s`** end-to-end on a 24 GB AMD RX 7900 XTX (`97%` of base DSpark speculative throughput!).

---

## Verified Benchmark Results (`888` Paired Tasks)

All numbers are from strictly held-out, deterministically executed / AST-graded runs (`temperature=0.0`, identical harness for Base vs. Plato, exact paired McNemar `p`-values). Raw JSON artifacts live in [`results/`](./results/).

| Benchmark | Split Type | `Inkling-2-Mini` (Base) | `Inkling-2-Mini-Plato` | Accuracy Delta (McNemar) | Avg Tokens (Base → Plato) |
|---|---|---:|---:|---|---:|
| **BFCL Full (`420`)** | Held-out Tool Use | `323/420` (`76.90%`, `0t`) | **`338/420` (`80.48%`, `2t`)** | **`+15` (`+3.58%`, `p = 0.0275`)** | `236 → 195` (**`17.4%` fewer**) |
| **BigCodeBench `medium_8k` (`200`)** | Held-out Python Eng. | `94/200` (`47.00%`, `8t`) | `94/200` (`47.00%`, `8t`) | `+0` (`+13 / -13`, `p = 1.00`) | `1,889 → 1,317` (**`30.3%` fewer**) |
| **LiveCodeBench v6 (`112`)** | **100% OOD** (2025 stdin) | `45/112` (`40.18%`, `65t`) | **`48/112` (`42.86%`, `56t`)** | `+3` (`+2.68%`, `p = 0.51`) | `4,034 → 3,836` (**`4.9%` fewer**, `9` fewer truncs) |
| **VerilogEval (`156`)** | **100% OOD** (RTL / HDL) | `108/156` (`69.23%`, `30t`) | `106/156` (`67.95%`, `16t`) | `-2` (`-1.28%`, `p = 0.84`) | `1,518 → 1,072` (**`29.4%` fewer**, `14` fewer truncs) |
| **Overall (`888` tasks)** | Combined | `570/888` (`64.19%`) | **`586/888` (`65.99%`)** | **`+16` (`+1.80%`, `p = 0.133`)** | **`17%–30%` fewer tokens** |

### Controlled Ablation Highlight (Plato's Key vs. Plain SFT)
On the standalone Coder v2 ablation (`940` tasks, identical `443` unit-test-verified coding solves + `221` balanced native self-replay, `r=32, alpha=64, 2 epochs`), plain SFT (`armA_sft`) regressed `-12` tasks on `BigCodeBench + LeetCode` (`46.26% → 43.46%`), whereas adding 3-Pass Procrustes manifold alignment (`armB_plato3pass`, $\lambda=0.15$) turned it into **`47.66%`** — beating plain SFT by **`+18/428` (`p = 0.0222`)** and **`+12/200` on BigCodeBench (`p = 0.0169`)**.

---

## Repository Layout

```text
platos-key/
├── README.md
├── LICENSE                                  # Apache 2.0
├── plato_key.py                             # Procrustes alignment core & diagnostics
├── datasets.py                              # Shared dataset helpers
├── plato-engine.cpp                         # Local C++ representation probe engine
├── results/
│   ├── bfcl_final_ablation_report.json      # 420-task BFCL + Verilog ablation
│   ├── coder_v2_final_ablation_report.json  # 940-task 6-benchmark Coder v2 ablation
│   └── plato_888_verification_report.json   # 888-task merged Plato verification
└── cloud/
    ├── patch_inkling_gguf.py                # 20s CPU pure-NumPy surgical GGUF patcher
    ├── patch_inkling_strata.py              # 15s CPU surgical .strata v1.1 + SHA-256 patcher (100+ tok/s w/ DSpark)
    ├── vllm_universal_hook.py               # vLLM V1 direct layer.forward hook (cos=0.99994 vs PyTorch)
    ├── runpod_launcher.py                   # Automated RunPod lifecycle manager (auto-terminate)
    ├── bfcl_common.py                       # BFCL loader, chat template renderer & AST grader
    ├── coding_v2_common.py                  # BigCodeBench, LeetCode, AceCode, MBPP+, HumanEval+, LiveCodeBench, VerilogEval
    ├── stage1_mine_bfcl.py                  # BFCL hard-negative mining + self-replay
    ├── stage2_harvest_small.py              # Inkling-2-Small BFCL harvest
    ├── stage2b_qwen3_gen.py                 # Qwen3-32B BFCL harvest
    ├── stage2b_extract_qwen3_hidden.py      # Pure-PyTorch 3-depth teacher anchor extraction
    ├── stage3_train_plato_inkling.py        # BFCL 3-Pass Plato vs SFT training
    ├── stage3_eval_arms.py                  # BFCL 420-task paired McNemar evaluation
    ├── stage1_v2_mine_coding.py             # Multi-benchmark coding hard-negative mining
    ├── stage2_v2_harvest_small.py           # Inkling-2-Small coding harvest w/ anti-spiral hygiene filter
    ├── stage3_v2_extract_qwen_coder.py      # Qwen2.5-Coder-32B 3-depth coding anchor extraction
    ├── stage3_v2_train_coder.py             # Coder v2 3-Pass Plato vs SFT training
    ├── stage3_v2_eval_coder.py              # 6-benchmark In-Family + Pure OOD evaluation
    └── eval_toolcoder.py                    # 888-task merged Plato verification
```

---

## Quick Start: Patch Your Own `Inkling-2-Mini-IQ4_NL.gguf`

Download the two compact adapters (`~163 MB`) from [`smoothovalrock/Inkling-2-Mini-Plato-GGUF`](https://huggingface.co/smoothovalrock/Inkling-2-Mini-Plato-GGUF) and apply them to your base `Inkling-2-Mini-IQ4_NL.gguf` on CPU (~20 seconds, requires only `numpy`):

```bash
python cloud/patch_inkling_gguf.py \
  --src-gguf Inkling-2-Mini-IQ4_NL.gguf \
  --dst-gguf Inkling-2-Mini-Plato-IQ4_NL.gguf \
  --adapter-dir adapters/bfcl_armA_sft \
  --adapter-dir adapters/coder_v2_armB_plato3pass
```

---

## License

Apache License 2.0 — see [`LICENSE`](./LICENSE). All upstream base models, teachers, and benchmarks used in training (`Inkling-2-Mini`, `Inkling-2-Small`, `DeepSeek-V4.1-Flash-1017`, `Qwen2.5-Coder-32B-Instruct`, `Qwen3-32B`, `BFCL`, `BigCodeBench`, `LeetCodeDataset`, `AceCode-87K`, `MBPP+`) are permissively licensed under Apache 2.0 or MIT.
