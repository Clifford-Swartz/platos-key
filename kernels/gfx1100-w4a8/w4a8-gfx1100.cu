#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-float.cuh"
#include "common-math.cuh"
#include "w4a8-gfx1100.cuh"

#include <cstring>
#include <mutex>
#include <type_traits>
#include <unordered_map>

// ============================================================================
// Bare-Metal RDNA3 (gfx1100) In-Place W4A8 (gs=256) Engine
// - 2176-byte (17 x 128B GDDR6 cache-line aligned) in-place weight tile inside 2304-byte Q4_K allocation (0 extra VRAM, -5.56% DRAM traffic).
// - 16 chained `v_wmma_i32_16x16x16_iu8_w32` ops per 256-K unit into one `int32x8_t` accumulator (0 `bperm`, 0 spills, 16 waves/SIMD).
// - Covers ALL batch sizes seamlessly once repacked:
//     * ne11 == 1      : Wave32 half-wave split `v_dot4_i32_iu8` GEMV (+ Fused SwiGLU)
//     * 2 <= ne11 <= 16: Wave32 16-chained INT8 WMMA (+ Fused SwiGLU) for DFlash-2 draft & verify
//     * ne11 > 16      : Multi-column-group Wave32 INT8 WMMA GEMM (+ Fused SwiGLU) for prompt & ViT prefill
// ============================================================================

struct alignas(128) w4a8_tile_16x256 {
    uint2  q_lo[8][16]; // 8 * 128 B = 1024 B (sub-block s, row 0..15, k=0..15)
    uint2  q_hi[8][16]; // 8 * 128 B = 1024 B (sub-block s, row 0..15, k=16..31)
    float2 dm[16];      // 1 * 128 B =  128 B (d_eff = d * sc0, m_eff = dmin * mn0)
};
static_assert(sizeof(w4a8_tile_16x256) == 2176, "w4a8_tile_16x256 must be 2176 bytes (17 x 128B)");

struct alignas(128) w4a8_y_unit_256 {
    int4   q_lo[8][16]; // 2048 B
    int4   q_hi[8][16]; // 2048 B
    float2 ds[16];      //  128 B (.x = d_y, .y = d_y * sum_{k=0..255} q_y[k])
};

struct alignas(16) w4a8_y_vec_256 {
    int4   q_lo[8];     // 128 B
    int4   q_hi[8];     // 128 B
    float2 ds;          //   8 B
    float2 pad;         //   8 B
};

#if defined(GGML_USE_HIP)

// State map for constant weight pointers:
//   +1 = verified 100% uniform gs=256 and repacked in-place to w4a8_tile_16x256
//   -1 = non-uniform sub-block scales detected; untouched raw block_q4_K
static std::mutex s_w4a8_mutex;
static std::unordered_map<uintptr_t, int> s_w4a8_tensor_state;

static constexpr int    W4A8_MAX_DEVICES   = 16;
static constexpr size_t W4A8_Y_CACHE_BYTES = 2 * 1024 * 1024; // 2 MiB persistent stream-0 activation quantize cache

struct w4a8_y_cache_slot {
    void *    buf       = nullptr;
    size_t    cap       = 0;
    bool      valid     = false;
    bool      is_vec256 = false;
    uintptr_t src1_lo   = 0;
    uintptr_t src1_hi   = 0;
    ggml_type src1_type = GGML_TYPE_COUNT;
    int64_t   ne10 = 0, ne11 = 0, ne12 = 0, ne13 = 0;
    size_t    nb11 = 0, nb12 = 0, nb13 = 0;
};

static w4a8_y_cache_slot s_w4a8_y_cache[W4A8_MAX_DEVICES];

void ggml_cuda_w4a8_gfx1100_reset_src1_cache(int device) {
    if (device >= 0 && device < W4A8_MAX_DEVICES) {
        s_w4a8_y_cache[device].valid = false;
    }
}

void ggml_cuda_w4a8_gfx1100_invalidate_range(int device, const void * dst_ptr, size_t dst_nbytes) {
    if (device < 0 || device >= W4A8_MAX_DEVICES || dst_ptr == nullptr || dst_nbytes == 0) {
        return;
    }
    auto & cs = s_w4a8_y_cache[device];
    if (!cs.valid) {
        return;
    }
    const uintptr_t dlo = reinterpret_cast<uintptr_t>(dst_ptr);
    const uintptr_t dhi = dlo + dst_nbytes;
    if (dlo < cs.src1_hi && cs.src1_lo < dhi) {
        cs.valid = false;
    }
}

static bool w4a8_env_enabled() {
    static const bool enabled = []() {
        const char * env = getenv("GGML_HIP_NO_W4A8");
        return env == nullptr || atoi(env) == 0;
    }();
    return enabled;
}

void ggml_cuda_w4a8_gfx1100_notify_free(const void * dev_ptr, size_t size) {
    if (dev_ptr == nullptr || size == 0) {
        return;
    }
    const uintptr_t lo = reinterpret_cast<uintptr_t>(dev_ptr);
    const uintptr_t hi = lo + size;
    std::lock_guard<std::mutex> lock(s_w4a8_mutex);
    for (auto it = s_w4a8_tensor_state.begin(); it != s_w4a8_tensor_state.end(); ) {
        if (it->first >= lo && it->first < hi) {
            it = s_w4a8_tensor_state.erase(it);
        } else {
            ++it;
        }
    }
    for (int d = 0; d < W4A8_MAX_DEVICES; ++d) {
        s_w4a8_y_cache[d].valid = false;
    }
}

static bool w4a8_src0_eligible(const ggml_tensor * src0, int cc) {
    if (!w4a8_env_enabled() || !GGML_CUDA_CC_IS_RDNA3(cc)) {
        return false;
    }
    if (src0 == nullptr || src0->type != GGML_TYPE_Q4_K || src0->data == nullptr) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1) {
        return false;
    }
    if (src0->ne[0] < 256 || (src0->ne[0] % 256) != 0 || src0->ne[1] < 16 || (src0->ne[1] % 16) != 0) {
        return false;
    }
    if (src0->nb[0] != sizeof(block_q4_K) || src0->nb[1] != (size_t)(src0->ne[0] / 256) * sizeof(block_q4_K)) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(src0->data) & 127u) != 0) {
        return false;
    }
    // Must be a non-view constant weight buffer, and never tied `token_embd.weight` (which is read by GET_ROWS)
    if (src0->view_src != nullptr || src0->buffer == nullptr ||
        ggml_backend_buffer_get_usage(src0->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
        (src0->flags & GGML_TENSOR_FLAG_PARAM)) {
        return false;
    }
    if (strncmp(src0->name, "token_embd", 10) == 0) {
        return false;
    }
    return true;
}

bool ggml_cuda_w4a8_gfx1100_owns_tensor(const ggml_tensor * src0, int cc) {
    if (!w4a8_src0_eligible(src0, cc)) {
        return false;
    }
    const uintptr_t key = reinterpret_cast<uintptr_t>(src0->data);
    std::lock_guard<std::mutex> lock(s_w4a8_mutex);
    auto it = s_w4a8_tensor_state.find(key);
    if (it != s_w4a8_tensor_state.end() && it->second < 0) {
        return false;
    }
    return true;
}

bool ggml_cuda_w4a8_gfx1100_fusion_matches(
        const ggml_tensor * up,
        const ggml_tensor * gate,
        const ggml_tensor * glu,
        int device) {
    if (up == nullptr || gate == nullptr || glu == nullptr) {
        return false;
    }
    if (up->op != GGML_OP_MUL_MAT || gate->op != GGML_OP_MUL_MAT || glu->op != GGML_OP_GLU) {
        return false;
    }
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) != 0) {
        return false;
    }
    if (glu->src[0] != gate || glu->src[1] != up) {
        return false;
    }
    if (ggml_get_src_scale(up, 0) != nullptr || ggml_get_src_scale(gate, 0) != nullptr) {
        return false;
    }
    if (up->src[1] != gate->src[1] || !ggml_are_same_shape(up->src[0], gate->src[0]) ||
        !ggml_are_same_stride(up->src[0], gate->src[0])) {
        return false;
    }
    const ggml_tensor * y = up->src[1];
    if ((y->type != GGML_TYPE_F32 && y->type != GGML_TYPE_BF16) || glu->type != GGML_TYPE_F32) {
        return false;
    }
    if (y->nb[0] != ggml_type_size(y->type) || glu->nb[0] != sizeof(float)) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    return ggml_cuda_w4a8_gfx1100_owns_tensor(up->src[0], cc) &&
           ggml_cuda_w4a8_gfx1100_owns_tensor(gate->src[0], cc);
}

using w4a8_i32x4_t = int __attribute__((ext_vector_type(4)));
using w4a8_i32x8_t = int __attribute__((ext_vector_type(8)));
#ifdef __HIP_DEVICE_COMPILE__
using gptr_w4a8 = const w4a8_tile_16x256 __attribute__((address_space(1))) *;
using gptr_y256 = const w4a8_y_unit_256  __attribute__((address_space(1))) *;
using gptr_yvec = const w4a8_y_vec_256   __attribute__((address_space(1))) *;
#else
using gptr_w4a8 = const w4a8_tile_16x256 *;
using gptr_y256 = const w4a8_y_unit_256  *;
using gptr_yvec = const w4a8_y_vec_256   *;
#endif

static __device__ __forceinline__ uint32_t w4a8_unpack_scales_q4k(const uint32_t * utmp, int i) {
    static constexpr uint32_t kmask1 = 0x3f3f3f3fu;
    static constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    static constexpr uint32_t kmask3 = 0x03030303u;
    switch (i) {
        case 0: return utmp[0] & kmask1;
        case 1: return ((utmp[2] >> 0) & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        case 2: return utmp[1] & kmask1;
        case 3: return ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
    }
    return 0u;
}

__global__ void k_check_q4k_uniform_gs256(
        const block_q4_K * __restrict__ blocks,
        int64_t nblocks,
        int * __restrict__ non_uniform_flag) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= nblocks) {
        return;
    }
    if (*non_uniform_flag != 0) {
        return;
    }
    const uint4 hdr = *reinterpret_cast<const uint4 *>(&blocks[idx]);
    const uint32_t scales[3] = {hdr.y, hdr.z, hdr.w};
    const uint32_t sc03 = w4a8_unpack_scales_q4k(scales, 0);
    const uint32_t sc47 = w4a8_unpack_scales_q4k(scales, 1);
    const uint32_t mn03 = w4a8_unpack_scales_q4k(scales, 2);
    const uint32_t mn47 = w4a8_unpack_scales_q4k(scales, 3);
    const uint32_t s_rep = (sc03 & 0xFFu) * 0x01010101u;
    const uint32_t m_rep = (mn03 & 0xFFu) * 0x01010101u;
    if (sc03 != s_rep || sc47 != s_rep || mn03 != m_rep || mn47 != m_rep) {
        atomicExch(non_uniform_flag, 1);
    }
}

__global__ void k_repack_q4k_chunk_to_w4a8_2176(
        const char * __restrict__ src_base,
        w4a8_tile_16x256 * __restrict__ tmp_dst,
        int tile_r_offset,
        int chunk_tiles,
        int nunits,
        int64_t stride_row) {
    const int local_tile = blockIdx.x;
    const int iu         = blockIdx.y * blockDim.y + threadIdx.y;
    if (local_tile >= chunk_tiles || iu >= nunits) {
        return;
    }
    const int tile_r = tile_r_offset + local_tile;
    const int lane   = threadIdx.x;
    const int r      = lane & 15;
    const int half   = lane >> 4;
    const int row    = tile_r * 16 + r;

    const block_q4_K * b = reinterpret_cast<const block_q4_K *>(src_base + int64_t(row) * stride_row + int64_t(iu) * sizeof(block_q4_K));
    w4a8_tile_16x256 * out = tmp_dst + int64_t(local_tile) * nunits + iu;

    if (half == 0) {
        const float2 dm = __half22float2(b->dm);
        const uint32_t sc0 = b->scales[0] & 63u;
        const uint32_t mn0 = b->scales[4] & 63u;
        out->dm[r] = make_float2(dm.x * float(sc0), dm.y * float(mn0));
    }

    const uint32_t * qs32 = reinterpret_cast<const uint32_t *>(b->qs);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t d0 = qs32[8 * j + half * 4 + 0];
        const uint32_t d1 = qs32[8 * j + half * 4 + 1];
        const uint32_t d2 = qs32[8 * j + half * 4 + 2];
        const uint32_t d3 = qs32[8 * j + half * 4 + 3];
        #pragma unroll
        for (int sub_s = 0; sub_s < 2; ++sub_s) {
            const int s  = 2 * j + sub_s;
            const int sh = 4 * sub_s;
            uint2 packed;
            packed.x = ((d0 >> sh) & 0x0F0F0F0Fu) | (((d2 >> sh) & 0x0F0F0F0Fu) << 4);
            packed.y = ((d1 >> sh) & 0x0F0F0F0Fu) | (((d3 >> sh) & 0x0F0F0F0Fu) << 4);
            if (half == 0) {
                out->q_lo[s][r] = packed;
            } else {
                out->q_hi[s][r] = packed;
            }
        }
    }
}

static bool w4a8_ensure_repacked(ggml_backend_cuda_context & ctx, const ggml_tensor * src0) {
    const uintptr_t key = reinterpret_cast<uintptr_t>(src0->data);
    {
        std::lock_guard<std::mutex> lock(s_w4a8_mutex);
        auto it = s_w4a8_tensor_state.find(key);
        if (it != s_w4a8_tensor_state.end()) {
            return it->second > 0;
        }
    }

    cudaStream_t stream = ctx.stream();
    hipStreamCaptureStatus cap_status = hipStreamCaptureStatusNone;
    CUDA_CHECK(hipStreamIsCapturing(stream, &cap_status));
    if (cap_status != hipStreamCaptureStatusNone) {
        return false;
    }

    std::lock_guard<std::mutex> lock(s_w4a8_mutex);
    auto it = s_w4a8_tensor_state.find(key);
    if (it != s_w4a8_tensor_state.end()) {
        return it->second > 0;
    }

    const int nunits   = int(src0->ne[0] / 256);
    const int nrows    = int(src0->ne[1]);
    const int ntiles   = nrows / 16;
    const int64_t nblk = int64_t(nrows) * nunits;

    ggml_cuda_pool_alloc<int> d_flag(ctx.pool(), 1);
    CUDA_CHECK(cudaMemsetAsync(d_flag.get(), 0, sizeof(int), stream));
    const int threads_chk = 256;
    const int blocks_chk  = int((nblk + threads_chk - 1) / threads_chk);
    k_check_q4k_uniform_gs256<<<blocks_chk, threads_chk, 0, stream>>>(
        reinterpret_cast<const block_q4_K *>(src0->data), nblk, d_flag.get());

    int h_flag = 0;
    CUDA_CHECK(cudaMemcpyAsync(&h_flag, d_flag.get(), sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    if (h_flag != 0) {
        s_w4a8_tensor_state[key] = -1;
        return false;
    }

    // Sequential chunked in-place repack using <= ~11 MB from existing compute pool (0 extra VRAM!):
    // At chunk t0, source bytes start at t0 * nunits * 2304, while all prior chunks wrote <= t0 * nunits * 2176 <= t0 * nunits * 2304.
    constexpr int CHUNK_TILES = 64;
    const int alloc_tiles = std::min(ntiles, CHUNK_TILES);
    ggml_cuda_pool_alloc<w4a8_tile_16x256> tmp_tiles(ctx.pool(), size_t(alloc_tiles) * nunits);

    char * raw_base = static_cast<char *>(src0->data);
    w4a8_tile_16x256 * dst_base = reinterpret_cast<w4a8_tile_16x256 *>(src0->data);
    const int64_t stride_row = int64_t(src0->nb[1]);

    for (int t0 = 0; t0 < ntiles; t0 += CHUNK_TILES) {
        const int cur_tiles = std::min(CHUNK_TILES, ntiles - t0);
        const dim3 grid(cur_tiles, (nunits + 3) / 4, 1);
        const dim3 blk(32, 4, 1);
        k_repack_q4k_chunk_to_w4a8_2176<<<grid, blk, 0, stream>>>(
            raw_base, tmp_tiles.get(), t0, cur_tiles, nunits, stride_row);
        CUDA_CHECK(cudaMemcpyAsync(
            dst_base + int64_t(t0) * nunits,
            tmp_tiles.get(),
            size_t(cur_tiles) * nunits * sizeof(w4a8_tile_16x256),
            cudaMemcpyDeviceToDevice,
            stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (ctx.device >= 0 && ctx.device < W4A8_MAX_DEVICES) {
        auto & cs = s_w4a8_y_cache[ctx.device];
        if (cs.buf == nullptr) {
            if (cudaMalloc(&cs.buf, W4A8_Y_CACHE_BYTES) == cudaSuccess) {
                cs.cap = W4A8_Y_CACHE_BYTES;
            }
        }
    }
    s_w4a8_tensor_state[key] = 1;
    return true;
}

// ============================================================================
// Activation Quantizers (gs=256 INT8a, Wave32 zero-LDS in-warp reduction)
// ============================================================================

template <typename src_t>
static __device__ __forceinline__ float4 w4a8_load4(const src_t * p) {
    if constexpr (std::is_same_v<src_t, float>) {
        return *reinterpret_cast<const float4 *>(p);
    } else {
        const nv_bfloat162 * p2 = reinterpret_cast<const nv_bfloat162 *>(p);
        const float2 a = __bfloat1622float2(p2[0]);
        const float2 b = __bfloat1622float2(p2[1]);
        return make_float4(a.x, a.y, b.x, b.y);
    }
}

static __device__ __forceinline__ int w4a8_pack_i8x4(float4 v, float d_inv, int & sum_acc) {
    const int q0 = __float2int_rn(v.x * d_inv);
    const int q1 = __float2int_rn(v.y * d_inv);
    const int q2 = __float2int_rn(v.z * d_inv);
    const int q3 = __float2int_rn(v.w * d_inv);
    sum_acc += q0 + q1 + q2 + q3;
    return (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);
}

template <typename src_t>
__global__ void k_quantize_y_w4a8_vec256(
        const src_t * __restrict__ x,
        w4a8_y_vec_256 * __restrict__ y_out,
        int nunits,
        int ne12,
        int64_t s12,
        int64_t s13) {
    const int iu   = blockIdx.x;
    const int ic   = blockIdx.y;
    const int lane = threadIdx.x;
    if (iu >= nunits) {
        return;
    }
    const int i2 = ic % ne12;
    const int i3 = ic / ne12;
    const src_t * xc = x + int64_t(i3) * s13 + int64_t(i2) * s12 + int64_t(iu) * 256;

    const int s = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3

    const float4 vlo = w4a8_load4(xc + s * 32 + t * 4);
    const float4 vhi = w4a8_load4(xc + s * 32 + 16 + t * 4);

    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(vlo.x), fabsf(vlo.y)), fmaxf(fabsf(vlo.z), fabsf(vlo.w))),
        fmaxf(fmaxf(fabsf(vhi.x), fabsf(vhi.y)), fmaxf(fabsf(vhi.z), fabsf(vhi.w))));

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    }

    const float d_inv = (amax == 0.0f) ? 0.0f : (127.0f / amax);
    const float d     = (amax == 0.0f) ? 0.0f : (amax * (1.0f / 127.0f));

    int sum_q = 0;
    const int qlo4 = w4a8_pack_i8x4(vlo, d_inv, sum_q);
    const int qhi4 = w4a8_pack_i8x4(vhi, d_inv, sum_q);

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_q += __shfl_xor(sum_q, off, 32);
    }

    w4a8_y_vec_256 & yv = y_out[int64_t(ic) * nunits + iu];
    reinterpret_cast<int *>(&yv.q_lo[s])[t] = qlo4;
    reinterpret_cast<int *>(&yv.q_hi[s])[t] = qhi4;
    if (lane == 0) {
        yv.ds = make_float2(d, d * float(sum_q));
    }
}

template <typename src_t>
__global__ void k_quantize_y_w4a8_unit256(
        const src_t * __restrict__ x,
        w4a8_y_unit_256 * __restrict__ y_out,
        int nunits,
        int ne11,
        int ncg,
        int ne12,
        int64_t s11,
        int64_t s12,
        int64_t s13) {
    const int col  = blockIdx.x * blockDim.y + threadIdx.y; // 0 .. ncg*16 - 1
    const int iu   = blockIdx.y;
    const int ic   = blockIdx.z;
    const int lane = threadIdx.x;
    if (col >= ncg * 16 || iu >= nunits) {
        return;
    }

    const int cg = col >> 4;
    const int m  = col & 15;
    const int s  = lane >> 2;
    const int t  = lane & 3;

    w4a8_y_unit_256 & yu = y_out[(int64_t(ic) * ncg + cg) * nunits + iu];

    if (col >= ne11) {
        reinterpret_cast<int *>(&yu.q_lo[s][m])[t] = 0;
        reinterpret_cast<int *>(&yu.q_hi[s][m])[t] = 0;
        if (lane == 0) {
            yu.ds[m] = make_float2(0.0f, 0.0f);
        }
        return;
    }

    const int i2 = ic % ne12;
    const int i3 = ic / ne12;
    const src_t * xc = x + int64_t(i3) * s13 + int64_t(i2) * s12 + int64_t(col) * s11 + int64_t(iu) * 256;

    const float4 vlo = w4a8_load4(xc + s * 32 + t * 4);
    const float4 vhi = w4a8_load4(xc + s * 32 + 16 + t * 4);

    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(vlo.x), fabsf(vlo.y)), fmaxf(fabsf(vlo.z), fabsf(vlo.w))),
        fmaxf(fmaxf(fabsf(vhi.x), fabsf(vhi.y)), fmaxf(fabsf(vhi.z), fabsf(vhi.w))));

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    }

    const float d_inv = (amax == 0.0f) ? 0.0f : (127.0f / amax);
    const float d     = (amax == 0.0f) ? 0.0f : (amax * (1.0f / 127.0f));

    int sum_q = 0;
    const int qlo4 = w4a8_pack_i8x4(vlo, d_inv, sum_q);
    const int qhi4 = w4a8_pack_i8x4(vhi, d_inv, sum_q);

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_q += __shfl_xor(sum_q, off, 32);
    }

    reinterpret_cast<int *>(&yu.q_lo[s][m])[t] = qlo4;
    reinterpret_cast<int *>(&yu.q_hi[s][m])[t] = qhi4;
    if (lane == 0) {
        yu.ds[m] = make_float2(d, d * float(sum_q));
    }
}

// ============================================================================
// Path A: ne11 == 1 Wave32 Half-Wave Split `v_dot4_i32_iu8` GEMV (+ SwiGLU)
// ============================================================================

__device__ __forceinline__ float w4a8_gemv_dot_unit(
        gptr_w4a8 t,
        gptr_yvec yv,
        int m,
        int h) {
    const float2 w_dm = t->dm[m];
    const float2 yds  = yv->ds;
    int acc = 0;

    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        const uint2 qw = (h == 0) ? t->q_lo[s][m] : t->q_hi[s][m];
        const int4  qa = (h == 0) ? yv->q_lo[s]   : yv->q_hi[s];
        acc = ggml_cuda_dp4a(int(qw.x & 0x0F0F0F0Fu),        qa.x, acc);
        acc = ggml_cuda_dp4a(int(qw.y & 0x0F0F0F0Fu),        qa.y, acc);
        acc = ggml_cuda_dp4a(int((qw.x >> 4) & 0x0F0F0F0Fu), qa.z, acc);
        acc = ggml_cuda_dp4a(int((qw.y >> 4) & 0x0F0F0F0Fu), qa.w, acc);
    }

    acc += __shfl_xor(acc, 16, 32);
    return (w_dm.x * yds.x) * float(acc) - w_dm.y * yds.y;
}

template <int K_SPLIT, bool FUSED_SWIGLU>
__launch_bounds__(K_SPLIT * 32, 8)
__global__ void k_w4a8_2176_gemv(
        const w4a8_tile_16x256 * __restrict__ x_raw,
        const w4a8_tile_16x256 * __restrict__ gate_raw,
        const w4a8_y_vec_256   * __restrict__ y_raw,
        float * __restrict__ dst,
        int nunits,
        int nrows_x,
        int ne12,
        int64_t s2,
        int64_t s3) {
    __shared__ float s_red[(K_SPLIT > 1 ? (K_SPLIT - 1) * 16 : 1)];

    const int lane   = threadIdx.x;
    const int k_warp = threadIdx.y;
    const int m      = lane & 15;
    const int h      = lane >> 4;
    const int tile_r = blockIdx.x;
    const int ic     = blockIdx.z;

    const int i2 = ic % ne12;
    const int i3 = ic / ne12;

    gptr_w4a8 xr = (gptr_w4a8) x_raw + int64_t(tile_r) * nunits;
    gptr_w4a8 gr = gate_raw ? ((gptr_w4a8) gate_raw + int64_t(tile_r) * nunits) : nullptr;
    gptr_yvec yv = (gptr_yvec) y_raw + int64_t(ic) * nunits;

    float sum_up   = 0.0f;
    float sum_gate = 0.0f;

    for (int iu = k_warp; iu < nunits; iu += K_SPLIT) {
        const float u = w4a8_gemv_dot_unit(xr + iu, yv + iu, m, h);
        if (h == 0) {
            sum_up += u;
        }
        if constexpr (FUSED_SWIGLU) {
            const float gv = w4a8_gemv_dot_unit(gr + iu, yv + iu, m, h);
            if (h == 0) {
                sum_gate += gv;
            }
        }
    }

    if constexpr (K_SPLIT > 1) {
        if (k_warp > 0 && h == 0) {
            s_red[(k_warp - 1) * 16 + m] = sum_up;
        }
        __syncthreads();
        if (k_warp == 0 && h == 0) {
            #pragma unroll
            for (int kw = 0; kw < K_SPLIT - 1; ++kw) {
                sum_up += s_red[kw * 16 + m];
            }
        }
        if constexpr (FUSED_SWIGLU) {
            __syncthreads();
            if (k_warp > 0 && h == 0) {
                s_red[(k_warp - 1) * 16 + m] = sum_gate;
            }
            __syncthreads();
            if (k_warp == 0 && h == 0) {
                #pragma unroll
                for (int kw = 0; kw < K_SPLIT - 1; ++kw) {
                    sum_gate += s_red[kw * 16 + m];
                }
            }
        }
        if (k_warp > 0) {
            return;
        }
    }

    const int row = tile_r * 16 + m;
    if (h == 0 && row < nrows_x) {
        float out_v = sum_up;
        if constexpr (FUSED_SWIGLU) {
            out_v = (sum_gate / (1.0f + expf(-sum_gate))) * out_v;
        }
        dst[int64_t(i3) * s3 + int64_t(i2) * s2 + row] = out_v;
    }
}

// ============================================================================
// Path B: 2 <= ne11 <= 16 Wave32 16-Chained INT8 WMMA (+ Fused SwiGLU)
// ============================================================================

#if defined(__HIP_DEVICE_COMPILE__)
template <typename T>
static __device__ __forceinline__ T w4a8_load_nt8(const T __attribute__((address_space(1))) * p) {
    using u64_g = const uint64_t __attribute__((address_space(1))) *;
    const uint64_t raw = __builtin_nontemporal_load(reinterpret_cast<u64_g>(p));
    return *reinterpret_cast<const T *>(&raw);
}
#else
template <typename T>
static __device__ __forceinline__ T w4a8_load_nt8(const T * p) {
    return *p;
}
#endif

template <bool HALF_COLS>
static __device__ __forceinline__ void w4a8_wmma_dot_unit(
        gptr_w4a8 t,
        gptr_y256 yu,
        int m,
        int h,
        float (&sum)[8]) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)
    const float2 w_dm = w4a8_load_nt8(&t->dm[m]);
    w4a8_i32x8_t acc = {0, 0, 0, 0, 0, 0, 0, 0};

    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        const uint2 qlo = w4a8_load_nt8(&t->q_lo[s][m]);
        const uint2 qhi = w4a8_load_nt8(&t->q_hi[s][m]);

        const w4a8_i32x4_t b0 = {
            int(qlo.x & 0x0F0F0F0Fu), int(qlo.y & 0x0F0F0F0Fu),
            int((qlo.x >> 4) & 0x0F0F0F0Fu), int((qlo.y >> 4) & 0x0F0F0F0Fu)
        };
        const w4a8_i32x4_t b1 = {
            int(qhi.x & 0x0F0F0F0Fu), int(qhi.y & 0x0F0F0F0Fu),
            int((qhi.x >> 4) & 0x0F0F0F0Fu), int((qhi.y >> 4) & 0x0F0F0F0Fu)
        };

        w4a8_i32x4_t a0, a1;
        if constexpr (HALF_COLS) {
            if (m < 8) {
                const int4 y0 = yu->q_lo[s][m];
                const int4 y1 = yu->q_hi[s][m];
                a0 = {y0.x, y0.y, y0.z, y0.w};
                a1 = {y1.x, y1.y, y1.z, y1.w};
            } else {
                a0 = {0, 0, 0, 0};
                a1 = {0, 0, 0, 0};
            }
        } else {
            const int4 y0 = yu->q_lo[s][m];
            const int4 y1 = yu->q_hi[s][m];
            a0 = {y0.x, y0.y, y0.z, y0.w};
            a1 = {y1.x, y1.y, y1.z, y1.w};
        }

        acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, false, b0, acc, false);
        acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, false, b1, acc, false);
    }

    constexpr int NV = HALF_COLS ? 4 : 8;
    #pragma unroll
    for (int v = 0; v < NV; ++v) {
        const float2 yds = yu->ds[2 * v + h];
        sum[v] += (w_dm.x * yds.x) * float(acc[v]) - w_dm.y * yds.y;
    }
#else
    GGML_UNUSED_VARS(t, yu, m, h, sum);
#endif
}

template <int NW_ROWS, int K_SPLIT, bool HALF_COLS, bool FUSED_SWIGLU>
__launch_bounds__(NW_ROWS * K_SPLIT * 32, 8)
__global__ void k_w4a8_2176_wmma_few(
        const w4a8_tile_16x256 * __restrict__ x_raw,
        const w4a8_tile_16x256 * __restrict__ gate_raw,
        const w4a8_y_unit_256  * __restrict__ y_raw,
        float * __restrict__ dst,
        int nunits,
        int nrows_x,
        int ncols_dst,
        int ne12,
        int64_t s1,
        int64_t s2,
        int64_t s3) {
    constexpr int NV = HALF_COLS ? 4 : 8;
    __shared__ float s_red[(K_SPLIT > 1 ? (K_SPLIT - 1) * NW_ROWS * NV * 32 : 1)];

    const int lane     = threadIdx.x;
    const int wid      = threadIdx.y;
    const int m        = lane & 15;
    const int h        = lane >> 4;
    const int row_warp = wid % NW_ROWS;
    const int k_warp   = wid / NW_ROWS;
    const int tile_r   = blockIdx.x * NW_ROWS + row_warp;
    const int ic       = blockIdx.z;

    if (tile_r >= (nrows_x + 15) / 16) {
        return;
    }

    const int i2 = ic % ne12;
    const int i3 = ic / ne12;

    gptr_w4a8 xr = (gptr_w4a8) x_raw + int64_t(tile_r) * nunits;
    gptr_w4a8 gr = gate_raw ? ((gptr_w4a8) gate_raw + int64_t(tile_r) * nunits) : nullptr;
    gptr_y256 y  = (gptr_y256) y_raw + int64_t(ic) * nunits;

    float sum_up[8]   = {0.0f};
    float sum_gate[8] = {0.0f};

    for (int iu = k_warp; iu < nunits; iu += K_SPLIT) {
        w4a8_wmma_dot_unit<HALF_COLS>(xr + iu, y + iu, m, h, sum_up);
        if constexpr (FUSED_SWIGLU) {
            w4a8_wmma_dot_unit<HALF_COLS>(gr + iu, y + iu, m, h, sum_gate);
        }
    }

    if constexpr (K_SPLIT > 1) {
        if (k_warp > 0) {
            #pragma unroll
            for (int v = 0; v < NV; ++v) {
                s_red[(((k_warp - 1) * NW_ROWS + row_warp) * NV + v) * 32 + lane] = sum_up[v];
            }
        }
        __syncthreads();
        if (k_warp == 0) {
            #pragma unroll
            for (int kw = 0; kw < K_SPLIT - 1; ++kw) {
                #pragma unroll
                for (int v = 0; v < NV; ++v) {
                    sum_up[v] += s_red[((kw * NW_ROWS + row_warp) * NV + v) * 32 + lane];
                }
            }
        }
        if constexpr (FUSED_SWIGLU) {
            __syncthreads();
            if (k_warp > 0) {
                #pragma unroll
                for (int v = 0; v < NV; ++v) {
                    s_red[(((k_warp - 1) * NW_ROWS + row_warp) * NV + v) * 32 + lane] = sum_gate[v];
                }
            }
            __syncthreads();
            if (k_warp == 0) {
                #pragma unroll
                for (int kw = 0; kw < K_SPLIT - 1; ++kw) {
                    #pragma unroll
                    for (int v = 0; v < NV; ++v) {
                        sum_gate[v] += s_red[((kw * NW_ROWS + row_warp) * NV + v) * 32 + lane];
                    }
                }
            }
        }
        if (k_warp > 0) {
            return;
        }
    }

    const int i = tile_r * 16 + m;
    if (i < nrows_x) {
        float * dst_ic = dst + int64_t(i3) * s3 + int64_t(i2) * s2;
        #pragma unroll
        for (int v = 0; v < NV; ++v) {
            const int j = 2 * v + h;
            if (j < ncols_dst) {
                float out_v = sum_up[v];
                if constexpr (FUSED_SWIGLU) {
                    const float gv = sum_gate[v];
                    out_v = (gv / (1.0f + expf(-gv))) * out_v;
                }
                dst_ic[int64_t(j) * s1 + i] = out_v;
            }
        }
    }
}

// ============================================================================
// Path C: ne11 > 16 Multi-Column-Group Wave32 INT8 WMMA Prefill (+ SwiGLU)
// ============================================================================

template <int NCG_BLK>
static __device__ __forceinline__ void w4a8_wmma_dot_multi(
        gptr_w4a8 t,
        gptr_y256 y_cg0,
        int nunits,
        int valid_cg,
        int m,
        int h,
        float (&sum)[NCG_BLK][8]) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)
    const float2 w_dm = t->dm[m];
    w4a8_i32x8_t acc[NCG_BLK];
    #pragma unroll
    for (int c = 0; c < NCG_BLK; ++c) {
        acc[c] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    #pragma unroll 2
    for (int s = 0; s < 8; ++s) {
        const uint2 qlo = t->q_lo[s][m];
        const uint2 qhi = t->q_hi[s][m];

        const w4a8_i32x4_t b0 = {
            int(qlo.x & 0x0F0F0F0Fu), int(qlo.y & 0x0F0F0F0Fu),
            int((qlo.x >> 4) & 0x0F0F0F0Fu), int((qlo.y >> 4) & 0x0F0F0F0Fu)
        };
        const w4a8_i32x4_t b1 = {
            int(qhi.x & 0x0F0F0F0Fu), int(qhi.y & 0x0F0F0F0Fu),
            int((qhi.x >> 4) & 0x0F0F0F0Fu), int((qhi.y >> 4) & 0x0F0F0F0Fu)
        };

        #pragma unroll
        for (int c = 0; c < NCG_BLK; ++c) {
            if (c < valid_cg) {
                gptr_y256 yu = y_cg0 + int64_t(c) * nunits;
                const int4 y0 = yu->q_lo[s][m];
                const int4 y1 = yu->q_hi[s][m];
                const w4a8_i32x4_t a0 = {y0.x, y0.y, y0.z, y0.w};
                const w4a8_i32x4_t a1 = {y1.x, y1.y, y1.z, y1.w};
                acc[c] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, false, b0, acc[c], false);
                acc[c] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, false, b1, acc[c], false);
            }
        }
    }

    #pragma unroll
    for (int c = 0; c < NCG_BLK; ++c) {
        if (c < valid_cg) {
            gptr_y256 yu = y_cg0 + int64_t(c) * nunits;
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                const float2 yds = yu->ds[2 * v + h];
                sum[c][v] += (w_dm.x * yds.x) * float(acc[c][v]) - w_dm.y * yds.y;
            }
        }
    }
#else
    GGML_UNUSED_VARS(t, y_cg0, nunits, valid_cg, m, h, sum);
#endif
}

template <int NCG_BLK, bool FUSED_SWIGLU>
__launch_bounds__(128, 4)
__global__ void k_w4a8_2176_wmma_prefill(
        const w4a8_tile_16x256 * __restrict__ x_raw,
        const w4a8_tile_16x256 * __restrict__ gate_raw,
        const w4a8_y_unit_256  * __restrict__ y_raw,
        float * __restrict__ dst,
        int nunits,
        int nrows_x,
        int ncols_dst,
        int ncg,
        int ne12,
        int64_t s1,
        int64_t s2,
        int64_t s3) {
    const int lane   = threadIdx.x;
    const int wid    = threadIdx.y; // 0..3 -> 4 row tiles (64 rows per block)
    const int m      = lane & 15;
    const int h      = lane >> 4;
    const int tile_r = blockIdx.x * 4 + wid;
    const int cg0    = blockIdx.y * NCG_BLK;
    const int ic     = blockIdx.z;

    if (tile_r >= (nrows_x + 15) / 16 || cg0 >= ncg) {
        return;
    }

    const int valid_cg = min(NCG_BLK, ncg - cg0);
    const int i2 = ic % ne12;
    const int i3 = ic / ne12;

    gptr_w4a8 xr = (gptr_w4a8) x_raw + int64_t(tile_r) * nunits;
    gptr_w4a8 gr = gate_raw ? ((gptr_w4a8) gate_raw + int64_t(tile_r) * nunits) : nullptr;
    gptr_y256 y_cg0 = (gptr_y256) y_raw + (int64_t(ic) * ncg + cg0) * nunits;

    float sum_up[NCG_BLK][8]   = {};
    float sum_gate[NCG_BLK][8] = {};

    for (int iu = 0; iu < nunits; ++iu) {
        w4a8_wmma_dot_multi<NCG_BLK>(xr + iu, y_cg0 + iu, nunits, valid_cg, m, h, sum_up);
        if constexpr (FUSED_SWIGLU) {
            w4a8_wmma_dot_multi<NCG_BLK>(gr + iu, y_cg0 + iu, nunits, valid_cg, m, h, sum_gate);
        }
    }

    const int i = tile_r * 16 + m;
    if (i < nrows_x) {
        float * dst_ic = dst + int64_t(i3) * s3 + int64_t(i2) * s2;
        #pragma unroll
        for (int c = 0; c < NCG_BLK; ++c) {
            if (c < valid_cg) {
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int j = (cg0 + c) * 16 + 2 * v + h;
                    if (j < ncols_dst) {
                        float out_v = sum_up[c][v];
                        if constexpr (FUSED_SWIGLU) {
                            const float gv = sum_gate[c][v];
                            out_v = (gv / (1.0f + expf(-gv))) * out_v;
                        }
                        dst_ic[int64_t(j) * s1 + i] = out_v;
                    }
                }
            }
        }
    }
}

// ============================================================================
// Top-Level Dispatcher
// ============================================================================

template <bool FUSED_SWIGLU>
static void w4a8_dispatch_kernels(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * gate,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();
    const int nunits = int(ne00 / 256);
    const int nrows  = int(ne01);
    const int ntiles = nrows / 16;
    const int ncols  = int(ne11);
    const int nchan  = int(ne12 * ne13);

    const int64_t s11 = nb11 / nb10;
    const int64_t s12 = nb12 / nb10;
    const int64_t s13 = nb13 / nb10;

    const int64_t s1  = nb1 / sizeof(float);
    const int64_t s2  = nb2 / sizeof(float);
    const int64_t s3  = nb3 / sizeof(float);

    const auto * x_tiles = reinterpret_cast<const w4a8_tile_16x256 *>(src0->data);
    const auto * g_tiles = gate ? reinterpret_cast<const w4a8_tile_16x256 *>(gate->data) : nullptr;
    float * dst_f32      = static_cast<float *>(dst->data);

    // Path A: Single-token GEMV (ne11 == 1)
    if (ncols == 1) {
        const size_t need_bytes = size_t(nchan) * nunits * sizeof(w4a8_y_vec_256);
        const uintptr_t s1_lo = reinterpret_cast<uintptr_t>(src1->data);
        const uintptr_t s1_hi = s1_lo + ggml_nbytes(src1);
        auto * cs = (ctx.device >= 0 && ctx.device < W4A8_MAX_DEVICES && ctx.curr_stream_no == 0)
            ? &s_w4a8_y_cache[ctx.device] : nullptr;
        const bool can_cache = (cs != nullptr && cs->buf != nullptr && need_bytes <= cs->cap);

        ggml_cuda_pool_alloc<w4a8_y_vec_256> y_vec_pool(ctx.pool());
        w4a8_y_vec_256 * y_vec_ptr = nullptr;
        bool cache_hit = false;

        if (can_cache) {
            y_vec_ptr = static_cast<w4a8_y_vec_256 *>(cs->buf);
            cache_hit = cs->valid && cs->is_vec256 &&
                        cs->src1_lo == s1_lo && cs->src1_hi == s1_hi && cs->src1_type == src1->type &&
                        cs->ne10 == ne10 && cs->ne11 == ne11 && cs->ne12 == ne12 && cs->ne13 == ne13 &&
                        cs->nb11 == nb11 && cs->nb12 == nb12 && cs->nb13 == nb13;
        } else {
            y_vec_pool.alloc(size_t(nchan) * nunits);
            y_vec_ptr = y_vec_pool.get();
        }

        if (!cache_hit) {
            const dim3 q_grid(nunits, nchan, 1);
            const dim3 q_blk(32, 1, 1);
            if (src1->type == GGML_TYPE_BF16) {
                k_quantize_y_w4a8_vec256<nv_bfloat16><<<q_grid, q_blk, 0, stream>>>(
                    static_cast<const nv_bfloat16 *>(src1->data), y_vec_ptr, nunits, int(ne12), s12, s13);
            } else {
                k_quantize_y_w4a8_vec256<float><<<q_grid, q_blk, 0, stream>>>(
                    static_cast<const float *>(src1->data), y_vec_ptr, nunits, int(ne12), s12, s13);
            }
            if (can_cache) {
                cs->valid     = true;
                cs->is_vec256 = true;
                cs->src1_lo   = s1_lo;
                cs->src1_hi   = s1_hi;
                cs->src1_type = src1->type;
                cs->ne10 = ne10; cs->ne11 = ne11; cs->ne12 = ne12; cs->ne13 = ne13;
                cs->nb11 = nb11; cs->nb12 = nb12; cs->nb13 = nb13;
            }
        }

        const dim3 m_grid(ntiles, 1, nchan);
        const dim3 m_blk(32, 4, 1);
        k_w4a8_2176_gemv<4, FUSED_SWIGLU><<<m_grid, m_blk, 0, stream>>>(
            x_tiles, g_tiles, y_vec_ptr, dst_f32, nunits, nrows, int(ne12), s2, s3);
        return;
    }

    // Quantize src1 into 16-column gs=256 INT8 units (shared by Path B and Path C, deduplicated across Q/K/V/Gate)
    const int ncg = (ncols + 15) / 16;
    const size_t need_bytes = size_t(nchan) * ncg * nunits * sizeof(w4a8_y_unit_256);
    const uintptr_t s1_lo = reinterpret_cast<uintptr_t>(src1->data);
    const uintptr_t s1_hi = s1_lo + ggml_nbytes(src1);
    auto * cs = (ctx.device >= 0 && ctx.device < W4A8_MAX_DEVICES && ctx.curr_stream_no == 0)
        ? &s_w4a8_y_cache[ctx.device] : nullptr;
    const bool can_cache = (cs != nullptr && cs->buf != nullptr && need_bytes <= cs->cap);

    ggml_cuda_pool_alloc<w4a8_y_unit_256> y_units_pool(ctx.pool());
    w4a8_y_unit_256 * y_units_ptr = nullptr;
    bool cache_hit = false;

    if (can_cache) {
        y_units_ptr = static_cast<w4a8_y_unit_256 *>(cs->buf);
        cache_hit = cs->valid && !cs->is_vec256 &&
                    cs->src1_lo == s1_lo && cs->src1_hi == s1_hi && cs->src1_type == src1->type &&
                    cs->ne10 == ne10 && cs->ne11 == ne11 && cs->ne12 == ne12 && cs->ne13 == ne13 &&
                    cs->nb11 == nb11 && cs->nb12 == nb12 && cs->nb13 == nb13;
    } else {
        y_units_pool.alloc(size_t(nchan) * ncg * nunits);
        y_units_ptr = y_units_pool.get();
    }

    if (!cache_hit) {
        const dim3 q_grid((ncg * 16) / 4, nunits, nchan);
        const dim3 q_blk(32, 4, 1);
        if (src1->type == GGML_TYPE_BF16) {
            k_quantize_y_w4a8_unit256<nv_bfloat16><<<q_grid, q_blk, 0, stream>>>(
                static_cast<const nv_bfloat16 *>(src1->data), y_units_ptr,
                nunits, ncols, ncg, int(ne12), s11, s12, s13);
        } else {
            k_quantize_y_w4a8_unit256<float><<<q_grid, q_blk, 0, stream>>>(
                static_cast<const float *>(src1->data), y_units_ptr,
                nunits, ncols, ncg, int(ne12), s11, s12, s13);
        }
        if (can_cache) {
            cs->valid     = true;
            cs->is_vec256 = false;
            cs->src1_lo   = s1_lo;
            cs->src1_hi   = s1_hi;
            cs->src1_type = src1->type;
            cs->ne10 = ne10; cs->ne11 = ne11; cs->ne12 = ne12; cs->ne13 = ne13;
            cs->nb11 = nb11; cs->nb12 = nb12; cs->nb13 = nb13;
        }
    }

    // Path B: DFlash-2 draft & verify (2 <= ne11 <= 16)
    // Empirically tuned on gfx1100 (RX 7900 XTX) with nontemporal weight loads + full unroll:
    //   FUSED_SWIGLU (N>=8192): <4,1> = 863 GB/s (0 LDS, 0 barriers)
    //   non-fused    (N>4096) : <2,2> = 824-826 GB/s
    //   non-fused    (N>2048) : <1,2> = 704 GB/s
    //   non-fused    (N<=2048): <1,4> = 360 GB/s (keeps all 96 CUs busy)
    if (ncols <= 16) {
        const dim3 m_blk(32, 4, 1);
        auto launch = [&](auto half_tag) {
            constexpr bool HALF = decltype(half_tag)::value;
            if constexpr (FUSED_SWIGLU) {
                if (nrows >= 8192) {
                    const dim3 m_grid((nrows + 63) / 64, 1, nchan);
                    k_w4a8_2176_wmma_few<4, 1, HALF, true><<<m_grid, m_blk, 0, stream>>>(
                        x_tiles, g_tiles, y_units_ptr, dst_f32, nunits, nrows, ncols, int(ne12), s1, s2, s3);
                } else {
                    const dim3 m_grid((nrows + 31) / 32, 1, nchan);
                    k_w4a8_2176_wmma_few<2, 2, HALF, true><<<m_grid, m_blk, 0, stream>>>(
                        x_tiles, g_tiles, y_units_ptr, dst_f32, nunits, nrows, ncols, int(ne12), s1, s2, s3);
                }
            } else {
                if (nrows > 4096) {
                    const dim3 m_grid((nrows + 31) / 32, 1, nchan);
                    k_w4a8_2176_wmma_few<2, 2, HALF, false><<<m_grid, m_blk, 0, stream>>>(
                        x_tiles, nullptr, y_units_ptr, dst_f32, nunits, nrows, ncols, int(ne12), s1, s2, s3);
                } else if (nrows > 2048) {
                    const dim3 m_grid(ntiles, 1, nchan);
                    k_w4a8_2176_wmma_few<1, 2, HALF, false><<<m_grid, dim3(32, 2, 1), 0, stream>>>(
                        x_tiles, nullptr, y_units_ptr, dst_f32, nunits, nrows, ncols, int(ne12), s1, s2, s3);
                } else {
                    const dim3 m_grid(ntiles, 1, nchan);
                    k_w4a8_2176_wmma_few<1, 4, HALF, false><<<m_grid, m_blk, 0, stream>>>(
                        x_tiles, nullptr, y_units_ptr, dst_f32, nunits, nrows, ncols, int(ne12), s1, s2, s3);
                }
            }
        };
        if (ncols <= 8) {
            launch(std::true_type{});
        } else {
            launch(std::false_type{});
        }
        return;
    }

    // Path C: Prompt & Multimodal Prefill (ne11 > 16)
    const dim3 p_blk(32, 4, 1);
    const int grid_x = (ntiles + 3) / 4;
    if constexpr (FUSED_SWIGLU) {
        const dim3 p_grid(grid_x, (ncg + 1) / 2, nchan);
        k_w4a8_2176_wmma_prefill<2, true><<<p_grid, p_blk, 0, stream>>>(
            x_tiles, g_tiles, y_units_ptr, dst_f32, nunits, nrows, ncols, ncg, int(ne12), s1, s2, s3);
    } else {
        if (ncg >= 4) {
            const dim3 p_grid(grid_x, (ncg + 3) / 4, nchan);
            k_w4a8_2176_wmma_prefill<4, false><<<p_grid, p_blk, 0, stream>>>(
                x_tiles, nullptr, y_units_ptr, dst_f32, nunits, nrows, ncols, ncg, int(ne12), s1, s2, s3);
        } else {
            const dim3 p_grid(grid_x, (ncg + 1) / 2, nchan);
            k_w4a8_2176_wmma_prefill<2, false><<<p_grid, p_blk, 0, stream>>>(
                x_tiles, nullptr, y_units_ptr, dst_f32, nunits, nrows, ncols, ncg, int(ne12), s1, s2, s3);
        }
    }
}

bool ggml_cuda_try_mul_mat_w4a8_gfx1100(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!w4a8_src0_eligible(src0, cc)) {
        return false;
    }
    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src1->nb[0] != ggml_type_size(src1->type) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(src1->data) & 15u) != 0 || (src1->nb[1] & 15u) != 0) {
        return false;
    }
    if (src1->ne[2] * src1->ne[3] > 65535) {
        return false;
    }

    const ggml_tensor * gate = nullptr;
    if (fusion != nullptr) {
        if (fusion->x_bias != nullptr || fusion->gate_bias != nullptr ||
            fusion->x_scale != nullptr || fusion->gate_scale != nullptr ||
            fusion->shared_up != nullptr || fusion->shared_gate != nullptr || fusion->shared_dst != nullptr) {
            return false;
        }
        if (fusion->gate != nullptr) {
            if (fusion->glu_op != GGML_GLU_OP_SWIGLU || !w4a8_src0_eligible(fusion->gate, cc)) {
                return false;
            }
            gate = fusion->gate;
        }
    } else if (ggml_get_src_scale(dst, 0) != nullptr) {
        return false;
    }

    if (!w4a8_ensure_repacked(ctx, src0)) {
        return false;
    }
    if (gate != nullptr && !w4a8_ensure_repacked(ctx, gate)) {
        return false;
    }

    if (gate != nullptr) {
        w4a8_dispatch_kernels<true>(ctx, src0, gate, src1, dst);
    } else {
        w4a8_dispatch_kernels<false>(ctx, src0, nullptr, src1, dst);
    }
    return true;
}

// ============================================================================
// Fused DFlash-2 2-Tap Block-Causal Dynamic Depthwise Convolution (float4)
// Collapses the 20-node build_dflash2_conv subgraph into 1 HIP kernel launch.
// ============================================================================

__global__ void k_dflash2_conv_k2_f32(
        const float4 * __restrict__ hidden4,
        const float  * __restrict__ dynamic,
        const float4 * __restrict__ base4,
        float4       * __restrict__ dst4,
        int32_t n_vec,
        int32_t block_size,
        int32_t group_vec,
        int32_t n_groups,
        int32_t side) {
    const int32_t v4 = int32_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t t  = int32_t(blockIdx.y);
    if (v4 >= n_vec) {
        return;
    }

    const int32_t g   = v4 / group_vec;
    const int32_t pos = t % block_size;

    const float * dyn_ts = dynamic + (int64_t(t) * 4 + int64_t(side) * 2) * n_groups;
    const float   c0     = dyn_ts[g];
    const float   c1     = dyn_ts[n_groups + g];

    const float4 * b_side = base4 + int64_t(side) * 2 * n_vec;
    const float4   b0     = b_side[v4];
    const float4   b1     = b_side[n_vec + v4];

    const float4 h0 = hidden4[int64_t(t) * n_vec + v4];
    float4 out;
    out.x = (b0.x + c0) * h0.x;
    out.y = (b0.y + c0) * h0.y;
    out.z = (b0.z + c0) * h0.z;
    out.w = (b0.w + c0) * h0.w;

    if (pos > 0) {
        const float4 hp = hidden4[int64_t(t - 1) * n_vec + v4];
        out.x += (b1.x + c1) * hp.x;
        out.y += (b1.y + c1) * hp.y;
        out.z += (b1.z + c1) * hp.z;
        out.w += (b1.w + c1) * hp.w;
    }

    dst4[int64_t(t) * n_vec + v4] = out;
}

int ggml_cuda_match_dflash2_conv(const ggml_cgraph * cgraph, int i, ggml_cuda_dflash2_conv_match & match) {
    static constexpr ggml_op ops[20] = {
        GGML_OP_CONT,    GGML_OP_RESHAPE, GGML_OP_REPEAT,  GGML_OP_VIEW,    GGML_OP_RESHAPE,
        GGML_OP_ADD,     GGML_OP_VIEW,    GGML_OP_CONT,    GGML_OP_RESHAPE, GGML_OP_RESHAPE,
        GGML_OP_RESHAPE, GGML_OP_MUL,     GGML_OP_VIEW,    GGML_OP_CONT,    GGML_OP_RESHAPE,
        GGML_OP_VIEW,    GGML_OP_PAD,     GGML_OP_RESHAPE, GGML_OP_MUL,     GGML_OP_ADD,
    };
    constexpr int n = 20;
    if (i < 0 || i + n > cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_CONT || cgraph->nodes[i + 16]->op != GGML_OP_PAD) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor * const * nd = cgraph->nodes + i;
    const ggml_tensor * coeffs_side = nd[0]->src[0];
    if (!coeffs_side || coeffs_side->op != GGML_OP_VIEW) {
        return 0;
    }
    const ggml_tensor * coeffs = coeffs_side->src[0];
    if (!coeffs || coeffs->op != GGML_OP_RESHAPE) {
        return 0;
    }
    const ggml_tensor * dynamic = coeffs->src[0];
    const ggml_tensor * base    = nd[3]->src[0];
    const ggml_tensor * blocks  = nd[9];
    const ggml_tensor * hidden  = blocks->src[0];
    ggml_tensor *       dst     = nd[19];

    if (!dynamic || !base || !hidden || !dst) {
        return 0;
    }
    if (nd[1]->src[0] != nd[0] || nd[2]->src[0] != nd[1] || nd[4]->src[0] != nd[3] ||
        nd[5]->src[0] != nd[2] || nd[5]->src[1] != nd[4] ||
        nd[6]->src[0] != nd[5] || nd[7]->src[0] != nd[6] || nd[8]->src[0] != nd[7] ||
        nd[10]->src[0] != nd[9] || nd[11]->src[0] != nd[8] || nd[11]->src[1] != nd[10] ||
        nd[12]->src[0] != nd[5] || nd[13]->src[0] != nd[12] || nd[14]->src[0] != nd[13] ||
        nd[15]->src[0] != nd[9] || nd[16]->src[0] != nd[15] || nd[17]->src[0] != nd[16] ||
        nd[18]->src[0] != nd[14] || nd[18]->src[1] != nd[17] ||
        nd[19]->src[0] != nd[11] || nd[19]->src[1] != nd[18]) {
        return 0;
    }

    for (const ggml_tensor * t : { hidden, dynamic, base, (const ggml_tensor *) dst }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
            return 0;
        }
    }

    const int64_t hidden_size = blocks->ne[0];
    const int64_t block_size  = blocks->ne[1];
    const int64_t n_blocks    = blocks->ne[2];
    const int64_t n_tokens    = block_size * n_blocks;
    const int64_t n_groups    = coeffs->ne[0];
    const int64_t kernel_size = coeffs->ne[1];

    if (kernel_size != 2 || coeffs->ne[2] != 2 || coeffs->ne[3] != n_tokens ||
        block_size < 2 || n_blocks < 1 || n_groups < 1 || (hidden_size % n_groups) != 0) {
        return 0;
    }
    const int64_t group_size = hidden_size / n_groups;
    if ((hidden_size % 4) != 0 || (group_size % 4) != 0) {
        return 0;
    }
    if (hidden->ne[0] != hidden_size || hidden->ne[1] != n_tokens ||
        dst->ne[0]    != hidden_size || dst->ne[1]    != n_tokens ||
        base->ne[0]   != hidden_size || base->ne[1]   != 2 || base->ne[2] != 2) {
        return 0;
    }

    int32_t side = -1;
    if (coeffs_side->view_offs == 0 && nd[3]->view_offs == 0) {
        side = 0;
    } else if (coeffs_side->view_offs == coeffs->nb[2] && nd[3]->view_offs == base->nb[2]) {
        side = 1;
    } else {
        return 0;
    }
    if (nd[6]->view_offs != 0 || nd[12]->view_offs != nd[5]->nb[2]) {
        return 0;
    }

    for (int k = 0; k < n; ++k) {
        if ((nd[k]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return 0;
        }
        if (k < n - 1) {
            if (nd[k]->flags & GGML_TENSOR_FLAG_OUTPUT) {
                return 0;
            }
            const int expected_uses = (k == 5 || k == 9) ? 2 : 1;
            if (ggml_node_get_use_count(cgraph, i + k) != expected_uses) {
                return 0;
            }
        }
    }

    match.hidden      = hidden;
    match.dynamic     = dynamic;
    match.base        = base;
    match.dst         = dst;
    match.hidden_size = int32_t(hidden_size);
    match.n_tokens    = int32_t(n_tokens);
    match.block_size  = int32_t(block_size);
    match.group_size  = int32_t(group_size);
    match.n_groups    = int32_t(n_groups);
    match.side        = side;
    return n;
}

int ggml_cuda_try_fuse_dflash2_conv(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    ggml_cuda_dflash2_conv_match match;
    const int n = ggml_cuda_match_dflash2_conv(cgraph, i, match);
    if (n == 0) {
        return 0;
    }
    if (ggml_cuda_tensors_overlap(match.dst, match.hidden) ||
        ggml_cuda_tensors_overlap(match.dst, match.dynamic) ||
        ggml_cuda_tensors_overlap(match.dst, match.base)) {
        return 0;
    }
    if ((reinterpret_cast<uintptr_t>(match.hidden->data) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(match.base->data)   & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(match.dst->data)    & 15u) != 0) {
        return 0;
    }

    const int32_t n_vec     = match.hidden_size / 4;
    const int32_t group_vec = match.group_size / 4;
    const dim3 blk(256, 1, 1);
    const dim3 grid((n_vec + 255) / 256, match.n_tokens, 1);
    k_dflash2_conv_k2_f32<<<grid, blk, 0, cuda_ctx->stream()>>>(
        reinterpret_cast<const float4 *>(match.hidden->data),
        reinterpret_cast<const float  *>(match.dynamic->data),
        reinterpret_cast<const float4 *>(match.base->data),
        reinterpret_cast<float4       *>(match.dst->data),
        n_vec, match.block_size, group_vec, match.n_groups, match.side);
    return n - 1;
}

#else // !defined(GGML_USE_HIP)

void ggml_cuda_w4a8_gfx1100_notify_free(const void *, size_t) {}
void ggml_cuda_w4a8_gfx1100_reset_src1_cache(int) {}
void ggml_cuda_w4a8_gfx1100_invalidate_range(int, const void *, size_t) {}
bool ggml_cuda_w4a8_gfx1100_owns_tensor(const ggml_tensor *, int) { return false; }
bool ggml_cuda_w4a8_gfx1100_fusion_matches(const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, int) { return false; }
bool ggml_cuda_try_mul_mat_w4a8_gfx1100(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *, const ggml_cuda_mm_fusion_args_host *) { return false; }
int ggml_cuda_match_dflash2_conv(const ggml_cgraph *, int, ggml_cuda_dflash2_conv_match &) { return 0; }
int ggml_cuda_try_fuse_dflash2_conv(ggml_backend_cuda_context *, ggml_cgraph *, int) { return 0; }

#endif // defined(GGML_USE_HIP)
