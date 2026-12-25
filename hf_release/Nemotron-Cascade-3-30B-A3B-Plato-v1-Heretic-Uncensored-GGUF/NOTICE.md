# Third-Party Notices & Model Attributions

## 1. Upstream Base Model (`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`)
- **Upstream Model:** [`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B) (post-trained from [`nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16))
- **Author / Copyright:** NVIDIA Corporation (December 2026)
- **Upstream Weights License:** [OpenMDW License Agreement, Version 1.1 (`OpenMDW-1.1`)](https://openmdw.ai/license/1-1/)
- **Upstream GGUF Quantization Shells:** Surgical 139-matrix trunk deltas (`0 / 2,944` routed expert matrices modified) were applied onto community GGUF quantizations of `Nemotron-Labs-Cascade-3-30B-A3B` produced by [`0xref/Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-GGUF`](https://huggingface.co/0xref/Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-GGUF) (`FiskQ-Q5_0`), [`Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF`](https://huggingface.co/Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF) (`Q4_0-experts-Q8_0`), and [`netprojects/Nemotron-Labs-Cascade-3-30B-A3B-GGUF`](https://huggingface.co/netprojects/Nemotron-Labs-Cascade-3-30B-A3B-GGUF) (`LayerFit-Q2_0_M`). All upstream base weights remain governed by `OpenMDW-1.1`.

## 2. Representation-Alignment Teachers (`Plato's Key` Dual-Teacher Unbiased Linear CKA)
During Stage 2A (`sft-cka`), 139-matrix updates (`116` trunk `r=64` LoRAs + `23` `FP32` MoE routers) on Cascade-3's Global-NoPE full-attention boundaries `[L12, L26, L42]` were regularized via Unbiased Song/Kornblith U-Statistic Linear CKA (`HSIC_1`) against sandbox-verified coding, STEM math, RTL, and parallel tool-use trajectories and PCA-compressed hidden-state Gram anchors extracted from:
- **`deepseek-ai/DeepSeek-V4.1-Flash-1214`** (`763B` MoE, layers `[6, 13, 19]` `PCA-512`), released by DeepSeek under permissive open-weights licensing.
- **`Amazon-FMR/Ergo`** (`1.1T` total / `55B` active MoE, layers `[20, 42, 58]` `PCA-256`), released by Amazon under the [Amazon Ergo Open-Weights License](https://huggingface.co/Amazon-FMR/Ergo/blob/main/LICENSE.md).

## 3. Original `Plato's Key` Deltas, Clean-Basis SVD-Shielded Projection, Evaluations & Documentation
- **Author:** Clifford ("Cliff") Swartz (`@SmoothOvalRock` / `Clifford-Swartz`)
- **License:** [MIT + NO CLAUDE License (`MITNC-1.0` / `LicenseRef-MITNC-1.0`)](./LICENSE)
