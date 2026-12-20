# Third-Party Notices & Model Attributions

## 1. Base Model (`meta-models/Muse-Glimmer-1.5-30B-INT4` & `Muse-Glimmer-1.5-30B-GGUF`)
- **Copyright:** Meta Superintelligence Labs (December 2026)
- **License:** [Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0)
- **Usage Policy:** Access and use of Muse Glimmer 1.5 and derivative checkpoints remain subject to the [Muse Glimmer Usage Policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md). Users are solely responsible for compliance with applicable laws and acceptable-use policies in their deployments.
- The companion speculative drafter (`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`) and perception projector (`mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`) are redistributed unmodified under Apache License 2.0 for 1-click compatibility.

## 2. Representation-Alignment Teachers (`Plato's Key` v2 Dual-Teacher CKA)
During Stage 2A (`sft-cka --native-int4`), 416-matrix `r=64` `ste_gs256=True` LoRA updates on Global-NoPE layers `[15, 27, 39]` were regularized via Unbiased Song/Kornblith U-Statistic Linear CKA (`HSIC_1`) against sandbox-verified coding, STEM math, RTL, and tool-use trajectories and PCA-compressed hidden-state Gram anchors extracted from:
- **`Amazon-FMR/Ergo`** (`1.1T` total / `55B` active MoE, layers `[20, 42, 58]` `PCA-256`), released by Amazon under the [Amazon Ergo Open-Weights License](https://huggingface.co/Amazon-FMR/Ergo/blob/main/LICENSE.md).
- **`deepseek-ai/DeepSeek-V4.1-Flash-1214`** (`552B` total / `16B` active MoE, layers `[6, 13, 19]` `PCA-512`), released by DeepSeek under permissive open-weights licensing.

## 3. `Plato's Key` Training, Post-Norm Similarity Heretic Abliteration & `gfx1100` `W4A8` Kernel Code
- **Author:** Clifford ("Cliff") Swartz (`@SmoothOvalRock` / `Clifford-Swartz`)
- **License:** Apache License, Version 2.0
