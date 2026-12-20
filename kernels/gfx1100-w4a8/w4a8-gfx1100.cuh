#pragma once

#include "common.cuh"
#include "mm.cuh"
#include "fusion.cuh"

// Lazy in-place RDNA3 (gfx1100) Wave32 W4A8 (gs=256) WMMA + GEMV engine for uniform-scale Q4_K weights (e.g. Meta QAD Muse Glimmer 1.5 + DFlash-2).
// - Zero extra VRAM: repacks uniform-scale 2304-byte (16x256) block_q4_K tiles in-place into 128B-aligned 2176-byte w4a8_tile_16x256 tiles (-5.56% DRAM bytes).
// - Safe fallback: verifies 100% uniform sub-block scales across every block before mutating a single byte; non-uniform Q4_K tensors fall back untouched.

void ggml_cuda_w4a8_gfx1100_notify_free(const void * dev_ptr, size_t size);

bool ggml_cuda_w4a8_gfx1100_owns_tensor(const ggml_tensor * src0, int cc);

bool ggml_cuda_w4a8_gfx1100_fusion_matches(
        const ggml_tensor * up,
        const ggml_tensor * gate,
        const ggml_tensor * glu,
        int device);

bool ggml_cuda_try_mul_mat_w4a8_gfx1100(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion);
