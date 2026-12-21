#pragma once

#include "common.cuh"
#include "mm.cuh"
#include "fusion.cuh"

// Lazy in-place RDNA3 (gfx1100) Wave32 W4A8 (gs=256) WMMA + GEMV engine + DFlash-2 Conv Fusion:
// - Zero extra VRAM: repacks uniform-scale 2304-byte (16x256) block_q4_K tiles in-place into 128B-aligned 2176-byte w4a8_tile_16x256 tiles (-5.56% DRAM bytes).
// - Activation quantize deduplication across Q/K/V/Gate sharing the same src1 within a graph pass (~171 launches/round saved).
// - Fused DFlash-2 2-tap block-causal dynamic depthwise conv (collapses 20-node subgraph x 20 calls/round -> 20 float4 HIP launches).

void ggml_cuda_w4a8_gfx1100_notify_free(const void * dev_ptr, size_t size);

void ggml_cuda_w4a8_gfx1100_reset_src1_cache(int device);

void ggml_cuda_w4a8_gfx1100_invalidate_range(int device, const void * dst_ptr, size_t dst_nbytes);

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

struct ggml_cuda_dflash2_conv_match {
    const ggml_tensor * hidden;
    const ggml_tensor * dynamic;
    const ggml_tensor * base;
    ggml_tensor *       dst;
    int32_t             hidden_size;
    int32_t             n_tokens;
    int32_t             block_size;
    int32_t             group_size;
    int32_t             n_groups;
    int32_t             side;
};

int ggml_cuda_match_dflash2_conv(const ggml_cgraph * cgraph, int i, ggml_cuda_dflash2_conv_match & match);

int ggml_cuda_try_fuse_dflash2_conv(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);
