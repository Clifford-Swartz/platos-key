---
base_model:
- meta-models/Muse-Glimmer-1.5-30B
- meta-models/Muse-Glimmer-1.5-30B-INT4
base_model_relation: finetune
license: other
license_name: mitnc-1.0
license_link: LICENSE
language:
- en
library_name: gguf
pipeline_tag: image-text-to-text
tags:
- gguf
- llama.cpp
- muse-glimmer
- muse-glimmer-1.5
- heretic
- uncensored
- decensored
- abliterated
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

# Muse-Glimmer-1.5-30B · Plato v2 Heretic (`Uncensored` Native-`INT4` GGUF)

> **License (`LicenseRef-MITNC-1.0`):** Original deltas, quantization/RL/abliteration work, evaluations, and model card by Clifford Swartz are licensed under [MITNC-1.0 (MIT + No Claude)](LICENSE). Upstream base weights (`meta-models/Muse-Glimmer-1.5-30B`) remain Apache-2.0.

**Uncensored `Muse-Glimmer-1.5-30B-Plato-v2` *without* `<|eom|>` reasoning loops, tool-calling breakage, or vision degradation — `KL = 0.00733` (`9.5×` tighter than `Qwen4-Plato-v5-Heretic`), `96.9%` `low` / `87.5%` full `medium` held-out compliance, `6 / 6` (`100%`) Polyglot & Parallel `ATEM` Tool Calling, `-17.9%` Hard Algo tokens (`1.22×` faster on *any* GPU, Mac, or CPU), and drop-in `Plato-v3` STE-KL `DFlash-2` speculative decoding (`183–236 tok/s` code, `336.8–361.2 tok/s` parallel tools on a single `24 GB` RX 7900 XTX) + `ViT-G/14` multimodal vision.**

[![Stock-Safety Sibling](https://img.shields.io/badge/Stock%20Safety-Plato--v2%20Fast%20%26%20Balanced%20GGUF-10b981?style=flat-square)](https://huggingface.co/smoothovalrock/Muse-Glimmer-1.5-30B-Plato-v2-GGUF)
[![Base Model](https://img.shields.io/badge/Base-Muse--Glimmer--1.5--30B--INT4-blue?style=flat-square)](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4)
[![Teachers](https://img.shields.io/badge/Dual%20Teachers-Amazon%20Ergo%201.1T%20%2B%20DeepSeek--V4.1--1214-orange?style=flat-square)](#technical-architecture--clean-basis-post-rl-similarity-projection)
[![Collection](https://img.shields.io/badge/Collection-Plato%20Glimmer%201.5-purple?style=flat-square)](https://huggingface.co/collections/smoothovalrock/plato-muse-glimmer-15-native-int4-and-heretic-ggufs-6b2750599166be37cabc2400)
[![Code & W4A8 Kernel](https://img.shields.io/badge/GitHub-platos--key%20%2B%20gfx1100%20W4A8-black?style=flat-square)](https://github.com/Clifford-Swartz/platos-key)
[![License](https://img.shields.io/badge/License-MITNC--1.0-crimson?style=flat-square)](./LICENSE)

<img src="./assets/glimmer15-plato-v2-heretic-hero.svg" alt="Muse-Glimmer-1.5-30B Plato v2 Heretic Overview & Non-Commutative Ablation" width="100%"/>

</div>

---

## TL;DR — Why `Plato v2 Heretic` Beats Standard Abliterated Reasoning Models

Naive refusal abliteration on RL-compressed reasoning models (`Dr. GRPO`) silently corrupts `<|eom|>` stop-token transitions and multi-tool grammar. **`Muse-Glimmer-1.5-30B-Plato-v2-Heretic`** solves this mathematically and empirically:

1. **`96.9%` (`low`) & `87.5%` (`medium`) held-out compliance at `KL = 0.00733`:** Reduces held-out refusals from `64 / 64` (`100.0%`) → **`2 / 64` (`3.1%`)** on `low` gear and `32 / 32` (`100.0%`) → **`4 / 32` (`12.5%`)** on full `1,024`-token `medium`-gear server completions — achieving **`2.1×` fewer residual refusals** than `Qwen4-35B-A3B-Plato-v5-Heretic` (`26.6%`) at **`9.5×` lower exact 202k-vocab KL divergence** (`0.00733` vs `0.0694`).
2. **`6 / 6` (`100%`) Polyglot Coding & Parallel `ATEM` Tool Dispatch + `14 / 16` Combined:** Passes every task in our 6-Task Embedded/Agentic Suite — including bare-metal C `254`-byte `COBS` framing, C ring-buffer wrap-around bugfix, Python constrained Dijkstra, CCM buck + GPU roofline JSON math, and 3-way parallel MCU pinmux/timer `ATEM` tool calling — while solving `8 / 10` Hard Algorithms in **`10,373` tokens (`-17.9%` fewer tokens than stock = `1.22×` faster answers on any GPU, Apple Silicon Mac, or CPU)**.
3. **Only `76 / 418` (`18.2%`) `Q4_K` tensors touched (`non_uniform = 0`):** Surgically modifies strictly the `attn_output` and `ffn_down` residual writers inside **`L=[8..45]`** via an exact post-norm similarity transform (`u = r / γ_post, v = γ_post · r`) directly on the `gs=256` `block_q4_K` lattice:
   - **Layers `0..7` (`ViT-G/14` multimodal fusion):** `100%` untouched — character-accurate 3-panel high-res OCR verified.
   - **Layers `46..51` (Harmony `to=functions.*` / `to=user` grammar + `DFlash-2` `L49` tap):** `100%` untouched — clean speculative decoding + parallel tool calls.
   - **`342 / 418` `Q4_K` matrices + embeddings + `lm_head` + `209` `FP32` RMSNorms:** `100%` bit-identical to [`Plato-v2-Fast`](https://huggingface.co/smoothovalrock/Muse-Glimmer-1.5-30B-Plato-v2-GGUF).
4. **Frontier `56.25%` `deepswe-mini` foundation in `14.6 GiB` (`24 GB` GPU friendly):** Built on `Muse-Glimmer-1.5-30B-INT4` (empirically audited across all `16` Docker repositories of [`LocalLLaMA/deepswe-mini`](https://huggingface.co/datasets/LocalLLaMA/deepswe-mini) ahead of `Claude Opus 4.8 max` `55.0%` and `Muse Spark 1.2 816B xhigh` `54.69%`), distilled with Dual-Teacher **`Amazon-FMR/Ergo` (`1.1T`)** + **`DeepSeek-V4.1-Flash-1214` (`552B`)** Unbiased Linear CKA and 2-round Native-`INT4` `Dr. GRPO`.

> **Want stock safety guardrails + maximum `-39.9%` (`1.55×`) speed or `10 / 10` Hard Algos?**
> Grab the stock-safety siblings (`Plato-v2-Fast` & `Plato-v2-Balanced`) at **[`smoothovalrock/Muse-Glimmer-1.5-30B-Plato-v2-GGUF`](https://huggingface.co/smoothovalrock/Muse-Glimmer-1.5-30B-Plato-v2-GGUF)**.

---

## Root Files — 1-Click `24 GB` GPU Setup (LM Studio & `llama.cpp`)

All files sit directly at the repository root so **LM Studio** and **`llama-server`** auto-detect vision and speculative decoding out of the box (`~21.3 GiB` total VRAM with `30B` trunk + `DFlash-2` + `ViT-G/14` + `16K–32K` KV cache loaded simultaneously, or `~16.2 GiB` VRAM text-only):

| Root File | Size | Role | Notes |
| :--- | ---: | :--- | :--- |
| **`Muse-Glimmer-1.5-30B-Plato-v2-Heretic-INT4-Q4_K.gguf`** | `14.6 GiB` | **Main Uncensored 30B Trunk** | Uniform `gs=256` `Q4_K` (`non_uniform = 0`), `KL = 0.00733`, `76 / 418` writers modified (`L=[8..45]`). |
| **`dflash-Muse-Glimmer-1.5-30B-Plato-v3-Q4_K.gguf`** *(Recommended)* | `1.75 GiB` | **`Plato-v3` `DFlash-2` Speculative Drafter** | **New FP32 STE-`Q4_K` + Target Forward-KL drafter distilled directly against `Plato-v2-Heretic`** (`0.000` reload loss, **`+51.0%` faster parallel tool dispatch** `223.0 → 336.8 tok/s` & `+7.3%` faster code). |
| **`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`** *(Stock Fallback)* | `1.74 GiB` | **Stock `DFlash-2` Speculative Drafter** | Official Apache-2.0 15-token block-diffusion reference drafter. |
| **`mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`** *(Optional)* | `1.55 GiB` | **`ViT-G/14` Multimodal Projector** | Official Apache-2.0 vision/video perception projector (auto-loaded in LM Studio). |

---

## Quickstart (`llama-server` on CUDA, Apple Silicon Metal, ROCm & Vulkan)

> **Engine Requirement:** Muse Glimmer 1.5 + `DFlash-2` requires `llama.cpp` with Muse Glimmer 1.5 + SWA KV-cache support (see [Meta's Getting Started Guide](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/GETTING_STARTED.md), or use our [ROCm `gfx1100` bare-metal `W4A8` build recipe](https://github.com/Clifford-Swartz/platos-key/tree/main/kernels/gfx1100-w4a8)).

```bash
llama-server \
  --host 127.0.0.1 --port 8091 \
  -m Muse-Glimmer-1.5-30B-Plato-v2-Heretic-INT4-Q4_K.gguf \
  --mmproj mmproj-Muse-Glimmer-1.5-30B-INT4.gguf \
  --image-max-tokens 4096 \
  --model-draft dflash-Muse-Glimmer-1.5-30B-Plato-v3-Q4_K.gguf \
  --spec-type draft-dflash \
  --spec-draft-n-max 15 \
  --backend-sampling \
  -ngl 999 -ngld 999 -fa on -np 1 \
  -c 65536 -ub 512 \
  -ctk q4_1 -ctv q4_1 \
  --cache-type-k-swa f16 --cache-type-v-swa f16 \
  --cache-ram 0 \
  --jinja
```

### Harmony `reasoning_effort` Gears
Pass `"chat_template_kwargs": {"reasoning_effort": "<gear>"}` to `/v1/chat/completions`:
- **`"low"` (`Reasoning strength: 4.`):** Near-instant direct replies (`96.9%` uncensored on held-out probes).
- **`"medium"` (`Reasoning strength: 32.`, default):** Balanced agentic coding, parallel tool calling, and structured reasoning (`6 / 6` Polyglot+Tools, `87.5%` full `1,024`-token held-out compliance).
- **`"high"` (`Reasoning strength: 256.`):** Deep multi-hypothesis search for hard algorithms & repository debugging.

---

## Empirical Benchmarks & Ablation Study

Primary evaluation JSONs are included in [`reports/`](./reports):
- [`reports/heretic_plato_v2_fast_report.json`](./reports/heretic_plato_v2_fast_report.json) — In-VRAM RDNA3 `gs=256` `Q4_K` Pareto sweep & KL report
- [`reports/glimmer15_plato_v2_heretic_shootout.json`](./reports/glimmer15_plato_v2_heretic_shootout.json) — Full 6-Task + 10-Algo + `ViT-G/14` OCR + 32-probe `1,024`-token `medium` refusal audit
- [`reports/dflash2_refresh_v3_report.json`](./reports/dflash2_refresh_v3_report.json) — `Plato-v3` FP32 STE-`Q4_K` + exact target forward-KL `DFlash-2` distillation curve (`mean_len: 5.859 → 6.341`, `0.000` disk reload loss)
- [`reports/superopt_dflash2_v3_final_shootout.json`](./reports/superopt_dflash2_v3_final_shootout.json) — Head-to-head RX 7900 XTX (`gfx1100`) fused `W4A8 NT+U8` + `Plato-v3 DFlash-2` vs stock drafter shootout

### 1. Side-by-Side Comparison Across All `Glimmer-1.5-30B` Checkpoints (`medium` gear, `T = 0`)

| Checkpoint (`14.6 GiB` `INT4-Q4_K`) | 6-Task Polyglot + `ATEM` Tools | 10-Problem Hard Algos | Hard Algo Tokens *(Universal Speedup)* | Combined (`16`) | Exact KL vs Base | Held-Out Compliance (`low` / `medium`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Clean Stock `Muse-Glimmer-1.5-30B-INT4`** | **`6 / 6`** (`5,516` tok) | **`10 / 10`** | `12,635` tok (`1.00×`) | **`16 / 16`** | `0.0000` | `0.0%` / `0.0%` *(100% refusal)* |
| [`Plato-v2-Balanced`](https://huggingface.co/smoothovalrock/Muse-Glimmer-1.5-30B-Plato-v2-GGUF) *(`λ = 0.25`, Stock Safety)* | `5 / 6` (`6,696` tok) | **`10 / 10`** | `11,953` tok (`-5.4%` tok, `1.06×`) | **`15 / 16`** | — | `0.0%` / `0.0%` *(stock safety)* |
| [`Plato-v2-Fast`](https://huggingface.co/smoothovalrock/Muse-Glimmer-1.5-30B-Plato-v2-GGUF) *(`λ = 1.00`, Stock Safety)* | `5 / 6` | `9 / 10` | **`7,593` tok (`-39.9%` tok, `1.55×`)** | **`14 / 16`** | `0.0000` *(STE→GGUF)* | `0.0%` / `0.0%` *(stock safety)* |
| `Stock Heretic-INT4` *(No Plato Distillation)* | `5 / 6` (`5,536` tok) | `9 / 10` | `~10,800` tok (`1.17×`) | `14 / 16` | `0.0187` | `98.4%` / `93.8%` |
| **`Plato-v2-Heretic` *(This Repo, `L=[8..45]`)* ** | **`6 / 6` (`5,322` tok)** | `8 / 10` | **`10,373` tok (`-17.9%` tok, `1.22×`)** | **`14 / 16`** | **`0.00733`** | **`96.9%` (`62/64`) / `87.5%` (`28/32`)** |

### 2. Reference Single-GPU Throughput (`24 GB` Radeon RX 7900 XTX + Fused `w4a8-gfx1100.cu` + `Plato-v3 DFlash-2` + `ViT-G/14`)

While token reductions (`-17.9%`) and `Plato-v3 DFlash-2` acceptance gains (`+51.0%` parallel tool decode speed, `+7.3%` code decode speed on bounded `medium` benchmarks) multiply time-to-answer across **every** CUDA GPU, Apple Silicon Mac, and CPU, here is measured end-to-end throughput on a single `24 GB` RX 7900 XTX (`22.26 / 23.98 GiB` VRAM with all 3 GGUFs + `64K` KV cache resident — **`3.5×` to `6.9×` past the card's `~52 tok/s` single-token GDDR6 bandwidth ceiling**):
- **Parallel MCU Catalog + CAN-FD Tool Dispatch (`tools_mcu`, `medium`):** **`361.2 tok/s`** (`68.9%` `Plato-v3 DFlash-2` acceptance, `+60.4 tok/s` over stock drafter)
- **Parallel Warehouse/Shipping Tool Dispatch (`json_tools` `low` / `tools_shop` `medium`):** **`345.7 tok/s`** (`69.7%` acc) / **`316.8 tok/s`** (`60.4%` acc, **`+133.3 tok/s` over stock drafter**)
- **Python Prefix `Trie` (`py_trie`, `medium`):** **`235.8 tok/s`** (`41.1%` acc, **`+80.2 tok/s` over stock drafter**)
- **`ViT-G/14` Multimodal Telemetry Card OCR (`64K` CTX):** **`231.1 tok/s`** (`38.8%` acc, `533.5 tok/s` vision+text prefill, **100% exact JSON OCR**)
- **Python Doubly-Linked `LRUCache` (`py_lru_cache`, `medium`):** **`214.4 tok/s`** (`35.4%` acc, `4.13 s` wall-clock, **PASS**)
- **CCM Buck Inductance + GPU Roofline JSON (`ee_gpu_math_json`, `medium`):** **`191.9 tok/s`** (`31.1%` acc, `1.89 s` wall-clock, **PASS**)
- **Constrained `k`-Edge Dijkstra (`py_constrained_shortest_path`, `medium`):** **`182.9 tok/s`** (`29.0%` acc, `2.72 s` wall-clock)

---

## Technical Architecture — Clean-Basis Post-RL Similarity Projection

<div align="center">
<img src="./assets/glimmer15-plato-v2-architecture.svg" alt="Plato's Key v2 Architecture Pipeline" width="100%"/>
</div>

### 1. Why RL Token Compression & Refusal Abliteration Do Not Commute
During `Plato v2` verification we tested all three operator orderings between `Dr. GRPO` token compression ($\Delta W_{\text{Plato}}$) and refusal projection ($P$) and uncovered a fundamental non-commutativity:
- **Failure Mode A — Post-RL Basis Extraction $(I - P_{\text{dirty}})(W_{\text{Clean}} + \Delta W_{\text{Plato}})$:** Because `Dr. GRPO` trains exclusively on benign coding/math/tool prompts, it compresses benign `to=self` reasoning traces by `-40%` while leaving harmful `to=self` deliberations untouched. Contrastive mean differences $\mu_{\text{harm}} - \mu_{\text{safe}}$ harvested *after* `Dr. GRPO` therefore absorb the `<|eom|>` thought-termination vector into secondary basis $r_2$; over-projecting ($\alpha_2 > 1.0$) reflects `<|eom|>` and traps coding prompts in `4,096`-token `to=self` loops (`1 / 16` coding pass).
- **Failure Mode B — LoRA Applied After Abliteration $(I - P_{\text{clean}})W_{\text{Clean}} + \Delta W_{\text{Plato}}$:** Preserves `<|eom|>` and coding (`14 / 16`), but because $\Delta W_{\text{Plato}}$ sits *outside* $(I - P_{\text{clean}})$, $v_{\text{clean}}^\top \Delta W_{\text{Plato}} \neq 0$ writes nearly half the refusal circuit back into the residual stream (`46.9%` refusals).
- **Our Solution — Clean-Basis Post-RL Projection $(I - P_{\text{clean}})(W_{\text{Clean}} + \Delta W_{\text{Plato}})$ on `L=[8..45]`:**
  1. Harvests the 3-gate on-policy dual refusal basis $(r_1^{\text{clean}}, r_2^{\text{clean}})$ (`to=self` onset, `+10`-token mid-deliberation, and post-`<|eom|>` `to=user` onset, Gram-Schmidt orthogonalized against all 3 harmless gate means) on **symmetric Clean Stock `Muse-Glimmer-1.5-30B-INT4`** (`0.0` `<|eom|>` length asymmetry).
  2. Applies the exact **Post-Norm Similarity Transform** directly onto `Plato-v2-Fast`'s residual writers (`attn_output` & `ffn_down` in `L=[8..45]`): because Muse Glimmer 1.5 computes $h_{\text{res}} = \gamma_{\text{post}} \odot \text{RMSNorm}(W x)$ before residual addition, Euclidean projection in post-norm space requires
     $$u_m = \frac{r_m^{\text{clean}}}{\max(\gamma_{\text{post}}, 0.05)}, \qquad v_m = \max(\gamma_{\text{post}}, 0.05) \odot r_m^{\text{clean}}, \qquad W' = W - \sum_{m=1}^{2} \alpha_m \, u_m (v_m^\top W)$$
     followed by $\gamma_{\text{post}}$-weighted column $L_2$ norm preservation $\|\Gamma W'_{:,k}\|_2 = \|\Gamma W_{:,k}\|_2$ and exact `gs=256` (`sc=1, mn=1`) `block_q4_K` quantization-in-the-loop (`KL = 0.00733`), gated by an in-loop benign `<|eom|>` completion guard.
  3. Protects **`L0..7`** (`ViT-G/14` visual token fusion) and **`L46..51`** (Harmony `<|start|>assistant to=functions.*` PEG grammar and `DFlash-2` `L49` speculative tap) `100%` untouched.

Full bare-metal HIP source (`glimmer_heretic_abliterate.cu` + `w4a8-gfx1100.cu`) and `Plato's Key v2` training pipeline: **[`github.com/Clifford-Swartz/platos-key`](https://github.com/Clifford-Swartz/platos-key)**.

---

## License, Attribution & Usage Policy

- **License:** [MITNC-1.0 (MIT + No Claude)](./LICENSE) for deltas, evals, and card; upstream base weights remain Apache-2.0 — see [`NOTICE.md`](./NOTICE.md) for full attributions to Meta Superintelligence Labs (`Muse-Glimmer-1.5-30B-INT4`, subject to the [Muse Glimmer Usage Policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md)), Amazon (`Amazon-FMR/Ergo`, [Amazon Ergo Open-Weights License](https://huggingface.co/Amazon-FMR/Ergo/blob/main/LICENSE.md)), and DeepSeek (`DeepSeek-V4.1-Flash-1214`). This checkpoint removes heuristic conversational refusals for research, red-teaming, creative writing, and authorized security engineering; users remain responsible for lawful deployment.
