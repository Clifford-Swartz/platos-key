# Bare-Metal RDNA3 (`gfx1100`) In-Place `W4A8 NT+U8` (`gs=256`) + Fused `DFlash-2` Engine for `llama.cpp`

Custom HIP / RDNA3 Wave32 inference backend (`w4a8-gfx1100.cu`, `w4a8-gfx1100.cuh`, `1,403` LOC + `497`-line `llama-cpp-glimmer15-hooks.patch`) engineered specifically for uniform `gs=256` `block_q4_K` models such as **`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`**, **`Muse-Glimmer-1.5-30B-Plato-v2-GGUF`**, and **`dflash-Muse-Glimmer-1.5-30B-Plato-v3-Q4_K.gguf`** on AMD Radeon RX 7900 XTX / 7900 XT / Radeon PRO W7900 (`gfx1100`).

---

## Key Hardware & Microarchitectural Innovations

1. **Zero-Overhead In-Place `17 × 128 B` (`2,176 B`) Tile Repack inside `2,304 B` `Q4_K` Buffers:**
   - Every `16 × 256` weight tile (`16` rows × `1` `block_q4_K` of `256` weights = `2,304` bytes) is verified at first use for sub-block scale uniformity (`non_uniform == 0`) and repacked **in-place** into a `128`-byte GDDR6 cache-line-aligned `w4a8_tile_16x256` (`2,176` bytes = `17 × 128 B`):
     - **`0.00 GiB` extra VRAM** (crucial on 24 GB cards running a `14.6 GiB` 30B trunk + `1.74 GiB` `DFlash-2` drafter + `1.55 GiB` `ViT-G/14` projector + `16K–64K` KV cache simultaneously in `21.0 GiB` total VRAM).
     - **`-5.56%` GDDR6 DRAM bandwidth traffic** on every single forward pass by skipping the unused `128`-byte tail of every `2,304`-byte tile.
   - Any non-uniform `Q4_K` tensor (or `token_embd.weight` accessed via `GET_ROWS`) is automatically flagged `-1` and left untouched for upstream `ggml-cuda`.

2. **Direct-Register `NT+U8` Wave32 RDNA3 Execution (`B = 1`, `DFlash-2` `B = 2..16`, and Prompt/ViT Prefill `B > 16`):**
   - **`ne11 == 1` (Autoregressive Single-Token Decode):** Wave32 half-wave split `v_dot4_i32_iu8` GEMV with fused dynamic `INT8` (`gs=256`) activation quantization + precomputed `sum(q_y)` offset folding.
   - **`2 <= ne11 <= 16` (`DFlash-2` Block-Diffusion Draft & Target Verification):** Direct-register **No-Transpose Unsigned-4 (`NT+U8`, `+64` nibble bias)** `v_wmma_i32_16x16x16_iu8_w32` hardware matrix pipeline — eliminates LDS activation transposes completely while chaining 16 WMMA ops per `256-K` unit into a single `int32x8_t` register bank (`0` `v_perm_b32`, `0` VGPR spills).
   - **`ne11 > 16` (Long-Context Prompt & `ViT-G/14` Multimodal Prefill):** Multi-column-group Wave32 `INT8` WMMA GEMM.

3. **Fused Gate+Up SwiGLU + `2 MiB` Stream-0 `src1` Activation-Quantize Cache:**
   - Fuses `ffn_gate` (`[19968, 6656]`), `ffn_up` (`[19968, 6656]`), and `SiLU(gate) * up` into a single kernel launch.
   - Caches quantized `INT8` `src1` activation buffers across shared-input `Q / K / V / Gate` projections with automatic write-range overlap invalidation — **eliminating `171` `k_quantize_y_w4a8_unit256` kernel launches per speculative verification round** (`429 → 258`/round).

4. **Fused 20-Node `DFlash-2` Depthwise `k=2` Conv (`k_dflash2_conv_k2_f32`):**
   - Collapses `llama.cpp`'s 20-node `build_dflash2_conv` view/slice/mul/add subgraph (`×20` calls/round = `400` graph nodes) into `20` vectorized `float4` HIP kernel launches (`-1.23 ms/round`).

5. **2-Stage 64-CU `202,048`-Vocab `argmax`, GPU Token-Sampling Fast-Path & Monolithic HIP Graph:**
   - Replaces single-block `202K`-vocab `argmax` with a 2-stage 64-CU parallel reduction, bypasses CPU `202K` candidate array copies during greedy `--backend-sampling`, and captures the entire speculative verify step in a monolithic HIP graph (`GGML_CUDA_GRAPH_CHUNK_SIZE=0`), cutting verification round latency on RX 7900 XTX from **`~36.4 ms/round → ~27.7–28.5 ms/round`** (**`135.9 → 183.2–200+ tok/s` code, up to `400.9 tok/s` parallel tool calls**).

---

## Building with `llama.cpp` (ROCm 7.x / HIP `gfx1100`)

This patch applies cleanly onto `ggml-org/llama.cpp` commit `e922afc` with `PR #35154` (Muse Glimmer 1.5 + `DFlash-2` + SWA KV-cache support) merged:

```bash
git clone https://github.com/ggml-org/llama.cpp.git llama.cpp-glimmer15
cd llama.cpp-glimmer15
git checkout e922afc
git fetch origin pull/35154/head:pr-35154
git merge --no-edit pr-35154

# Copy the bare-metal W4A8 kernel and apply the ggml-cuda / backend-sampling hook patch
cp /path/to/platos-key/kernels/gfx1100-w4a8/w4a8-gfx1100.cu  ggml/src/ggml-cuda/
cp /path/to/platos-key/kernels/gfx1100-w4a8/w4a8-gfx1100.cuh ggml/src/ggml-cuda/
git apply /path/to/platos-key/kernels/gfx1100-w4a8/llama-cpp-glimmer15-hooks.patch

# Build for RDNA3 (gfx1100)
HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" \
cmake -S . -B build-rocm -G Ninja \
  -DGGML_HIP=ON \
  -DAMDGPU_TARGETS=gfx1100 \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-rocm --config Release -j 16
```

*(To benchmark A/B against stock `ggml-cuda` `Q4_K` MMVQ/MMQ without recompiling, set `GGML_HIP_NO_W4A8=1` at runtime.)*

---

## Full Multimodal + `Plato-v3 DFlash-2` Speculative `llama-server` Launch (`22.26 GiB` VRAM @ `64K` CTX)

```bash
HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 \
./build-rocm/bin/llama-server \
  --host 127.0.0.1 --port 8091 \
  -m Muse-Glimmer-1.5-30B-Plato-v2-Fast-INT4-Q4_K.gguf \
  --mmproj mmproj-Muse-Glimmer-1.5-30B-INT4.gguf \
  --image-max-tokens 4096 \
  --model-draft dflash-Muse-Glimmer-1.5-30B-Plato-v3-Q4_K.gguf \
  --spec-type draft-dflash \
  --spec-draft-n-max 15 \
  --backend-sampling \
  -ngl 999 -ngld 999 -fa on -np 1 -c 65536 -ub 512 \
  -ctk q4_1 -ctv q4_1 \
  --cache-type-k-swa f16 --cache-type-v-swa f16 \
  --cache-ram 0 \
  --jinja
```

---

## In-VRAM Clean-Basis Post-Norm Similarity Heretic Abliterator (`glimmer_heretic_abliterate.cu`)

`glimmer_heretic_abliterate.cu` runs the entire 3-gate on-policy residual harvest, post-norm similarity projection (`u = r / gamma_post, v = gamma_post * r`), exact `gs=256` `block_q4_K` (`sc=1, mn=1`, `non_uniform = 0`) quantization-in-the-loop, `W4A8` live VRAM repack, 16-sequence WMMA `202,048`-vocab KL + benign `<|eom|>` Pareto sweep, and surgical GGUF export directly on a single `24 GB` RX 7900 XTX (`$0.00` cloud compute):

```bash
# 1. Generate exact Harmony contrastive + held-out prompts
python3 prepare_heretic_prompts.py

# 2. Compile against your llama.cpp-glimmer15 ROCm build
hipcc -O3 --offload-arch=gfx1100 -std=c++17 \
  -I/path/to/llama.cpp-glimmer15/include \
  -I/path/to/llama.cpp-glimmer15/ggml/include \
  -I/path/to/llama.cpp-glimmer15/src \
  -I/path/to/llama.cpp-glimmer15/vendor \
  glimmer_heretic_abliterate.cu \
  -L/path/to/llama.cpp-glimmer15/build-rocm/bin \
  -Wl,-rpath,/path/to/llama.cpp-glimmer15/build-rocm/bin \
  -lllama -lggml -lggml-base \
  -o glimmer_heretic_abliterate

# 3. Extract symmetric pre-RL refusal basis from Clean Stock & project out of Plato-v2-Fast across L=[8..45]
HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 ./glimmer_heretic_abliterate \
  --basis-model Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --model       Muse-Glimmer-1.5-30B-Plato-v2-Fast-INT4-Q4_K.gguf \
  --prompts     heretic_prompts.json \
  --out-gguf    Muse-Glimmer-1.5-30B-Plato-v2-Heretic-INT4-Q4_K.gguf \
  --out-report  heretic_plato_v2_fast_report.json \
  --max-kl      0.08
```
