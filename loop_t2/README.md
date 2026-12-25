# Post-Hoc Phase-Gated `T=2 + LoopCD` Recurrence for `Muse-Glimmer-1.5-30B` (`llama.cpp` + Single-GPU Trainer)

Cross-platform `ggml` graph extension (`llama-cpp-glimmer15-loop-t2.patch`), single-24GB-GPU `L28` boundary trainer (`train_glimmer15_loop_t2.py`, `train_glimmer15_loop_v2.py`), and self-testing 18-task `gcc -O2 -std=c99` + randomized property oracle shootout (`shootout_suite.py`) for **[`smoothovalrock/Muse-Glimmer-1.5-30B-Plato-v2-Heretic-Uncensored-GGUF`](https://huggingface.co/smoothovalrock/Muse-Glimmer-1.5-30B-Plato-v2-Heretic-Uncensored-GGUF)**.

## Key Result

- **`9.80 MB` `0`-LoRA `WorkspaceEntry` Bridge (`loop-t2-Muse-Glimmer-1.5-30B-Plato-v2-EvoPress-PureEntry-9.8MB.gguf`, $\omega = 0.06$):**
  Leaves every `~2.6 bpw` weight matrix in `EvoPress-12GB` (`9.60 GiB`) **100% untouched** and lifts strict `T = 0` greedy execution on the 18-Task Disjoint Shootout from **`11 / 18` (`61.11%`) $\to$ `14 / 18` (`77.78%`, `+16.67 pp`, `6 / 6` C99 Firmware Repair sweep, `-11.1%` tokens)** — **outscoring full `14.61 GiB` `INT4-Q4_K` Stock `T=1` (`13 / 18`, `72.22%`) in `5.0 GiB` less VRAM**.
- **`102 MB` Matched-Lattice `INT4-Q4_K` Sidecar (`loop-t2-Muse-Glimmer-1.5-30B-Plato-v2-INT4-Q4_K-102MB.gguf`, $\omega = 0.22$):**
  Lifts `14.61 GiB` `INT4-Q4_K` from **`13 / 18` (`72.22%`, both `Stock T=1` and `T=1 Same-Adapter Control`) $\to$ `14 / 18` (`77.78%`)** (`5/6` C99, `5/6` Hard Algos, `4/6` Silicon/ECC) at **`111.66 tok/s` weighted decode throughput** (`242.1 tok/s` peak with `DFlash-2 v4`).

---

## 1. Building `llama.cpp` with `--loop-sidecar` (CUDA, Metal, Vulkan, CPU & ROCm)

Apply `llama-cpp-glimmer15-loop-t2.patch` on top of `llama.cpp` with Muse Glimmer 1.5 (`PR #35154`) merged (pure `ggml` graph ops — works across **CUDA, Apple Silicon Metal, Vulkan, CPU, and ROCm**):

```bash
git apply /path/to/platos-key/loop_t2/llama-cpp-glimmer15-loop-t2.patch
cmake --build build --target llama-server -j 16
```

## 2. Launching `llama-server` (`--loop-sidecar`)

```bash
# 12 GB / 16 GB GPU Tier: 9.60 GiB EvoPress-12GB + 9.80 MB 0-LoRA WorkspaceEntry Bridge (14/18 = 77.8%!)
./build/bin/llama-server \
  -m Muse-Glimmer-1.5-30B-Plato-v2-Heretic-EvoPress-12GB.gguf \
  --loop-sidecar loop-t2-Muse-Glimmer-1.5-30B-Plato-v2-EvoPress-PureEntry-9.8MB.gguf \
  --model-draft dflash-Muse-Glimmer-1.5-30B-Plato-v4-Q4_K.gguf \
  --spec-type draft-dflash --spec-draft-n-max 15 --backend-sampling \
  -ngl 999 -ngld 999 -fa on -np 1 -c 16384 -ub 256 \
  -ctk q4_1 -ctv q4_1 --cache-type-k-swa f16 --cache-type-v-swa f16 --cache-ram 0 --jinja

# 24 GB+ GPU Tier: 14.61 GiB INT4-Q4_K + 102 MB Matched-Lattice Sidecar (14/18 = 77.8% @ 111.7 tok/s!)
./build/bin/llama-server \
  -m Muse-Glimmer-1.5-30B-Plato-v2-Heretic-INT4-Q4_K.gguf \
  --loop-sidecar loop-t2-Muse-Glimmer-1.5-30B-Plato-v2-INT4-Q4_K-102MB.gguf \
  --model-draft dflash-Muse-Glimmer-1.5-30B-Plato-v4-Q4_K.gguf \
  --spec-type draft-dflash --spec-draft-n-max 15 --backend-sampling \
  -ngl 999 -ngld 999 -fa on -np 1 -c 32768 -ub 256 \
  -ctk q4_1 -ctv q4_1 --cache-type-k-swa f16 --cache-type-v-swa f16 --cache-ram 0 --jinja
```

Optional CLI overrides for 3-arm causal ablation reproduction:
- `--loop-control-t1` — Arm 2 negative control: applies any sidecar LoRAs in a single `T=1` pass (no recurrence, no `LoopCD`).
- `--loop-cd-omega <float>` — Override `LoopCD-Hidden` contrast $\omega$ (defaults to `loop.cd_omega_default` stored inside the sidecar GGUF: `0.06` for `PureEntry-9.8MB`, `0.22` for `INT4-Q4_K-102MB`).

## 3. Verifying the 18-Task Disjoint Oracle Suite (`gcc -O2 -std=c99` + Property Tests)

```bash
python3 shootout_suite.py --self-test
```
