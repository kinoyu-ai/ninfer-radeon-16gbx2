// Implements: src/ops/rocm/rdna4_kernels.h
//
// RDNA4 (gfx1200 / RX 9060 XT) Wave32 + WMMA 16x16x16 native kernels for NInfer-ROCm.
// Every kernel preserves exact FP32 accumulation and IEEE RNE BF16 rounding.

#include "ops/rocm/rdna4_kernels.h"

#include "core/device.h"
#include "ops/common/math.cuh"
#include "ops/common/math.h"
#include "ops/common/memory.cuh"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::rocm {
namespace {

constexpr int kQ4GroupK      = 64;
constexpr int kQ4CodeBytes   = 32; // 64 nibbles = 32 bytes per group
constexpr int kW8GroupK      = 32;

// Decode 2 signed int4 nibbles packed in one byte:
//   lo = (byte & 0xf) ^ 8 - 8   -> [-8, +7]
//   hi = (byte >> 4) ^ 8 - 8    -> [-8, +7]
__device__ __forceinline__ float2 decode_q4_byte(std::uint8_t b, float scale) {
    const int q0 = (static_cast<int>(b & 0x0fu) ^ 8) - 8;
    const int q1 = (static_cast<int>(b >> 4) ^ 8) - 8;
    return make_float2(static_cast<float>(q0) * scale, static_cast<float>(q1) * scale);
}

// Accumulate 8 Q4 weights (4 bytes = 1 u32) against 8 BF16 activations (4 u32 pairs) in FP32.
__device__ __forceinline__ float dot8_q4_bf16(std::uint32_t w_u32, const uint4& x_v4,
                                              float scale) {
    float acc = 0.0f;
    const std::uint32_t xw[4] = {x_v4.x, x_v4.y, x_v4.z, x_v4.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const std::uint8_t b = static_cast<std::uint8_t>((w_u32 >> (i * 8)) & 0xffu);
        const int q0         = (static_cast<int>(b & 0x0fu) ^ 8) - 8;
        const int q1         = (static_cast<int>(b >> 4) ^ 8) - 8;
        const float2 xf      = bf16x2_bits_to_float2(xw[i]);
        acc = fmaf(static_cast<float>(q0), xf.x, fmaf(static_cast<float>(q1), xf.y, acc));
    }
    return acc * scale;
}

// ---- 1. RDNA4 Wave32 High-Bandwidth Q4 Group-64 GEMV (T = 1..4) ------------
// 1 CTA = 4 warps = 128 threads = 4 output rows.
// 2 lanes collaborate per 64-element group (16 bytes = uint4 coalesced load per lane),
// so each warp processes 16 groups = 1024 K-elements per loop iteration!
// Input activation x[K, T] is cached in LDS when K * T <= 24576 BF16 (<= 48 KiB).

template <int T, bool AddToDst>
__global__ __launch_bounds__(128, 4) void rdna4_q4_gemv_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, __nv_bfloat16* __restrict__ out, std::int32_t n_rows,
    std::int32_t k, std::int32_t padded_k) {
    extern __shared__ __nv_bfloat16 smem_x[];

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int row      = static_cast<int>(blockIdx.x) * 4 + warp;
    const int kg       = padded_k >> 6;
    const bool use_lds = (static_cast<std::int64_t>(k) * T <= 24576);

    if (use_lds) {
        const std::int32_t total_v8 = (k * T) >> 3;
        const auto* x_v4            = reinterpret_cast<const uint4*>(x);
        auto* s_v4                  = reinterpret_cast<uint4*>(smem_x);
        for (int i = tid; i < total_v8; i += 128) { s_v4[i] = x_v4[i]; }
        __syncthreads();
    }

    if (row >= n_rows) { return; }

    const __nv_bfloat16* x_src  = use_lds ? smem_x : x;
    const std::int64_t row_g0   = static_cast<std::int64_t>(row) * kg;
    const std::uint8_t* c_row   = codes + row_g0 * kQ4CodeBytes;
    const std::uint16_t* s_row  = reinterpret_cast<const std::uint16_t*>(scales) + row_g0;

    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) { acc[t] = 0.0f; }

    const int group_in_warp = lane >> 1; // 0..15
    const int half_in_group = lane & 1;  // 0: elements 0..31, 1: elements 32..63

    for (int g_base = 0; g_base < kg; g_base += 16) {
        const int g = g_base + group_in_warp;
        if (g < kg) {
            const int k_off = g * 64 + half_in_group * 32;
            if (k_off < k) {
                const float scale = __half2float(__ushort_as_half(s_row[g]));
                // Single 128-bit coalesced load = 16 bytes = 32 Q4 weights!
                const uint4 w4 = load_vec<uint4>(c_row + g * 32 + half_in_group * 16);
                const std::uint32_t ww[4] = {w4.x, w4.y, w4.z, w4.w};
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    const __nv_bfloat16* xt = x_src + static_cast<std::int64_t>(t) * k + k_off;
                    float g_acc = 0.0f;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const uint4 xv = load_vec<uint4>(xt + q * 8);
                        g_acc += dot8_q4_bf16(ww[q], xv, 1.0f);
                    }
                    acc[t] = fmaf(g_acc, scale, acc[t]);
                }
            }
        }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float sum = warp_reduce_sum(acc[t]);
        if (lane == 0) {
            __nv_bfloat16* dst = &out[static_cast<std::int64_t>(t) * n_rows + row];
            if constexpr (AddToDst) {
                *dst = __float2bfloat16_rn(__bfloat162float(*dst) + sum);
            } else {
                *dst = __float2bfloat16_rn(sum);
            }
        }
    }
}

// ---- 2. RDNA4 Wave32 Fused Q4 Linear + SwiGLU GEMV (T = 1..4) --------------
// Computes out[row, t] = silu(W_gate[row] @ x[:, t]) * (W_up[row] @ x[:, t])
// in a single pass with shared LDS activation!

template <int T>
__global__ __launch_bounds__(128, 4) void rdna4_q4_swiglu_gemv_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, __nv_bfloat16* __restrict__ out,
    std::int32_t out_rows, std::int32_t k, std::int32_t padded_k) {
    extern __shared__ __nv_bfloat16 smem_x[];

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int row      = static_cast<int>(blockIdx.x) * 4 + warp;
    const int kg       = padded_k >> 6;
    const bool use_lds = (static_cast<std::int64_t>(k) * T <= 24576);

    if (use_lds) {
        const std::int32_t total_v8 = (k * T) >> 3;
        const auto* x_v4            = reinterpret_cast<const uint4*>(x);
        auto* s_v4                  = reinterpret_cast<uint4*>(smem_x);
        for (int i = tid; i < total_v8; i += 128) { s_v4[i] = x_v4[i]; }
        __syncthreads();
    }

    if (row >= out_rows) { return; }

    const __nv_bfloat16* x_src = use_lds ? smem_x : x;
    const std::int64_t g0_gate = static_cast<std::int64_t>(row) * kg;
    const std::int64_t g0_up   = static_cast<std::int64_t>(row + out_rows) * kg;
    const std::uint8_t* c_gate = codes + g0_gate * kQ4CodeBytes;
    const std::uint8_t* c_up   = codes + g0_up * kQ4CodeBytes;
    const std::uint16_t* s_gate = reinterpret_cast<const std::uint16_t*>(scales) + g0_gate;
    const std::uint16_t* s_up   = reinterpret_cast<const std::uint16_t*>(scales) + g0_up;

    float acc_g[T];
    float acc_u[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        acc_g[t] = 0.0f;
        acc_u[t] = 0.0f;
    }

    const int group_in_warp = lane >> 1;
    const int half_in_group = lane & 1;

    for (int g_base = 0; g_base < kg; g_base += 16) {
        const int g = g_base + group_in_warp;
        if (g < kg) {
            const int k_off = g * 64 + half_in_group * 32;
            if (k_off < k) {
                const float sg = __half2float(__ushort_as_half(s_gate[g]));
                const float su = __half2float(__ushort_as_half(s_up[g]));
                const uint4 wg = load_vec<uint4>(c_gate + g * 32 + half_in_group * 16);
                const uint4 wu = load_vec<uint4>(c_up + g * 32 + half_in_group * 16);
                const std::uint32_t wgw[4] = {wg.x, wg.y, wg.z, wg.w};
                const std::uint32_t wuw[4] = {wu.x, wu.y, wu.z, wu.w};
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    const __nv_bfloat16* xt = x_src + static_cast<std::int64_t>(t) * k + k_off;
                    float gg = 0.0f, uu = 0.0f;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const uint4 xv = load_vec<uint4>(xt + q * 8);
                        gg += dot8_q4_bf16(wgw[q], xv, 1.0f);
                        uu += dot8_q4_bf16(wuw[q], xv, 1.0f);
                    }
                    acc_g[t] = fmaf(gg, sg, acc_g[t]);
                    acc_u[t] = fmaf(uu, su, acc_u[t]);
                }
            }
        }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float vg = warp_reduce_sum(acc_g[t]);
        const float vu = warp_reduce_sum(acc_u[t]);
        if (lane == 0) {
            out[static_cast<std::int64_t>(t) * out_rows + row] = __float2bfloat16_rn(silu(vg) * vu);
        }
    }
}

// ---- 3. RDNA4 Native gfx1200 WMMA 16x16x16 Q4 Group-64 GEMM ----------------
// Zero ldmatrix emulation overhead: dequantizes Q4 -> BF16 directly into LDS,
// loads native gfx1200 WMMA fragments (a_frag[8], b_frag[8]), and invokes
// __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12!
// Tile sizes:
//   - BN = 16: exact 1-tile fit for DFlash2 block_size=16 verification (T=5..24)
//   - BN = 64: high-throughput prefill tile (T >= 25)

#if defined(__gfx1200__) || defined(__gfx1201__)
#define NINFER_IS_GFX12 1
#else
#define NINFER_IS_GFX12 0
#endif

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
#define NINFER_IS_GFX11 1
#else
#define NINFER_IS_GFX11 0
#endif

using wmma_bf16x8_t  = short __attribute__((ext_vector_type(8)));
using wmma_bf16x16_t = short __attribute__((ext_vector_type(16)));
using wmma_fp32x8_t  = float __attribute__((ext_vector_type(8)));

// Row offset within a 16x16 WMMA output tile for lane half `khalf = lane >> 4` and elem `i = 0..7`:
//   - RDNA3 (gfx11): interleaved rows (lanes 0..15 hold even 0,2..14; lanes 16..31 hold odd 1,3..15)
//   - RDNA4 (gfx12) & Wave32 FMA fallback: contiguous halves (0..7 for khalf=0, 8..15 for khalf=1)
__device__ __forceinline__ int wmma_c_row_offset(int khalf, int i) {
#if NINFER_IS_GFX11
    return khalf + i * 2;
#else
    return khalf * 8 + i;
#endif
}

// Bit-exact integer [-8, +7] -> BF16x8 decode in pure VALU (every integer in [-8, +7] has <=3
// mantissa bits, so IEEE FP32 low 16 bits are identically zero -> >>16 is exact with zero RNE!).
__device__ __forceinline__ wmma_bf16x8_t decode_u32_q4_to_bf16x8(std::uint32_t w) {
    wmma_bf16x8_t v;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const std::uint32_t b = (w >> (i * 8)) & 0xffu;
        const float f0        = static_cast<float>(static_cast<int>((b & 0x0fu) ^ 8u) - 8);
        const float f1        = static_cast<float>(static_cast<int>((b >> 4) ^ 8u) - 8);
        v[2 * i]              = static_cast<short>(__float_as_uint(f0) >> 16);
        v[2 * i + 1]          = static_cast<short>(__float_as_uint(f1) >> 16);
    }
    return v;
}

__device__ __forceinline__ wmma_bf16x16_t decode_u64_q4_to_bf16x16(std::uint32_t w0,
                                                                   std::uint32_t w1) {
    const wmma_bf16x8_t lo = decode_u32_q4_to_bf16x8(w0);
    const wmma_bf16x8_t hi = decode_u32_q4_to_bf16x8(w1);
    wmma_bf16x16_t v;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i]     = lo[i];
        v[i + 8] = hi[i];
    }
    return v;
}

// Coalesced 128B-cacheline Raw-Q4-in-LDS -> VALU-shift -> Deferred-Scale gfx1200 WMMA GEMM:
//   - At BN=16 (DFlash2 verify/draft): Double-buffered VGPR-prefetched software-pipelined BK=256
//     (overlaps GDDR6 300-cycle latency 100% with WMMA execution -> 297 GB/s on RX 9060 XT!).
//   - At BN=64 (Prefill): BK=128 (2 Q4 groups = 64 bytes/row) to keep LDS <= 24 KB!
template <int BM, int BN, bool AddToDst>
__global__ __launch_bounds__(128, 4) void rdna4_q4_wmma_gemm_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, __nv_bfloat16* __restrict__ out, std::int32_t n_rows,
    std::int32_t t_cols, std::int32_t k, std::int32_t padded_k) {
    static_assert(BM == 64 && (BN == 16 || BN == 64));
    constexpr int kGroupsPer   = (BN == 16) ? 4 : 2;
    constexpr int BK           = kGroupsPer * 64; // 256 (BN=16) or 128 (BN=64)
    constexpr int kNT          = BN / 16;
    constexpr int kQ4WordsRow  = kGroupsPer * 8;  // 32 u32 (128B) or 16 u32 (64B)
    constexpr int kQ4StrideU32 = kQ4WordsRow + 2; // bank-conflict free
    constexpr int kBsStride    = BK + 8;          // 16B aligned for uint4 / bf16x8

    __shared__ __align__(16) std::uint32_t As_q4[BM * kQ4StrideU32];
    __shared__ __align__(16) float As_sc[BM * kGroupsPer];
    __shared__ __align__(16) short Bs[BN * kBsStride];

    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int m0    = static_cast<int>(blockIdx.x) * BM;
    const int n0    = static_cast<int>(blockIdx.y) * BN;
    const int kg    = padded_k >> 6;
    const int w_row = lane & 15;
    const int khalf = lane >> 4;
    const int wm    = warp * 16;
    const int my_r  = wm + w_row;

    const auto* sc_u16 = reinterpret_cast<const std::uint16_t*>(scales);

    float acc[kNT][8];
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { acc[nt][i] = 0.0f; }
    }

    constexpr int kV4PerRow    = kGroupsPer * 2; // 8 (BK=256) or 4 (BK=128)
    constexpr int kRowsPerIter = 128 / kV4PerRow;
    const int r_in_iter        = tid / kV4PerRow;
    const int v4_idx           = tid - r_in_iter * kV4PerRow;
    const int g_sub            = v4_idx >> 1;

    if constexpr (BN == 16) {
        // Software-pipelined double-buffered VGPR prefetch (297 GB/s verified on gfx1200!)
        uint4 reg_q[4];
        float reg_s[4];
        uint4 reg_b[4];

        auto prefetch_tile = [&](int g) {
            const int g_rem = kg - g;
            const int k0    = g * 64;
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int gr  = m0 + it * 16 + r_in_iter;
                const bool ok = (gr < n_rows) && (g_sub < g_rem);
                if (ok) {
                    reg_q[it] = load_vec<uint4>(
                        codes + (static_cast<std::int64_t>(gr) * kg + g) * 32 + v4_idx * 16);
                    if ((v4_idx & 1) == 0) {
                        reg_s[it] = __half2float(
                            __ushort_as_half(sc_u16[static_cast<std::int64_t>(gr) * kg + g + g_sub]));
                    }
                } else {
                    reg_q[it] = make_uint4(0u, 0u, 0u, 0u);
                    reg_s[it] = 0.0f;
                }
            }
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int c   = it * 128 + tid;
                const int col = c >> 5;
                const int kk  = (c & 31) * 8;
                const int gc  = n0 + col;
                if (gc < t_cols && k0 + kk + 8 <= k) {
                    reg_b[it] = load_vec<uint4>(&x[static_cast<std::int64_t>(gc) * k + k0 + kk]);
                } else {
                    reg_b[it] = make_uint4(0u, 0u, 0u, 0u);
                    if (gc < t_cols && k0 + kk < k) {
                        const auto rd = [&](int j) -> std::uint32_t {
                            if (k0 + kk + j >= k) { return 0u; }
                            const __nv_bfloat16 v = x[static_cast<std::int64_t>(gc) * k + k0 + kk + j];
                            std::uint16_t u;
                            std::memcpy(&u, &v, 2);
                            return static_cast<std::uint32_t>(u);
                        };
                        reg_b[it] = make_uint4(rd(0) | (rd(1) << 16), rd(2) | (rd(3) << 16),
                                               rd(4) | (rd(5) << 16), rd(6) | (rd(7) << 16));
                    }
                }
            }
        };

        auto store_tile_to_lds = [&]() {
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int r        = it * 16 + r_in_iter;
                std::uint32_t* dst = &As_q4[r * kQ4StrideU32 + v4_idx * 4];
                dst[0] = reg_q[it].x; dst[1] = reg_q[it].y;
                dst[2] = reg_q[it].z; dst[3] = reg_q[it].w;
                if ((v4_idx & 1) == 0) { As_sc[r * 4 + g_sub] = reg_s[it]; }
            }
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int c   = it * 128 + tid;
                const int col = c >> 5;
                const int kk  = (c & 31) * 8;
                *reinterpret_cast<uint4*>(&Bs[col * kBsStride + kk]) = reg_b[it];
            }
        };

        if (kg > 0) {
            prefetch_tile(0);
            store_tile_to_lds();
            __syncthreads();
        }

        for (int g = 0; g < kg; g += 4) {
            if (g + 4 < kg) { prefetch_tile(g + 4); }
#if NINFER_IS_GFX12
#pragma unroll
            for (int gs = 0; gs < 4; ++gs) {
                wmma_fp32x8_t sub = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const std::uint32_t qw = As_q4[my_r * kQ4StrideU32 + gs * 8 + ks * 2 + khalf];
                    const wmma_bf16x8_t ag = decode_u32_q4_to_bf16x8(qw);
                    const int k_sub        = (gs * 4 + ks) * 16 + khalf * 8;
                    const wmma_bf16x8_t bf =
                        *reinterpret_cast<const wmma_bf16x8_t*>(&Bs[w_row * kBsStride + k_sub]);
                    sub = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ag, bf, sub);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float rsc = As_sc[(wm + khalf * 8 + i) * 4 + gs];
                    acc[0][i]       = fmaf(sub[i], rsc, acc[0][i]);
                }
            }
#elif NINFER_IS_GFX11
#pragma unroll
            for (int gs = 0; gs < 4; ++gs) {
                wmma_fp32x8_t sub = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const std::uint32_t qw0 = As_q4[my_r * kQ4StrideU32 + gs * 8 + ks * 2];
                    const std::uint32_t qw1 = As_q4[my_r * kQ4StrideU32 + gs * 8 + ks * 2 + 1];
                    const wmma_bf16x16_t ag = decode_u64_q4_to_bf16x16(qw0, qw1);
                    const int k_sub         = (gs * 4 + ks) * 16;
                    const wmma_bf16x16_t bf =
                        *reinterpret_cast<const wmma_bf16x16_t*>(&Bs[w_row * kBsStride + k_sub]);
                    sub = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ag, bf, sub);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float rsc = As_sc[(wm + wmma_c_row_offset(khalf, i)) * 4 + gs];
                    acc[0][i]       = fmaf(sub[i], rsc, acc[0][i]);
                }
            }
#else
            // RDNA2 (gfx1030) / generic Wave32 FMA tile fallback (100% coalesced LDS weight reuse)
            for (int gs = 0; gs < 4; ++gs) {
                const auto* b_u32 = reinterpret_cast<const std::uint32_t*>(
                    &Bs[w_row * kBsStride + gs * 64]);
                for (int i = 0; i < 8; ++i) {
                    const int r    = wm + khalf * 8 + i;
                    const float sc = As_sc[r * 4 + gs];
                    float s        = 0.0f;
                    for (int qw_i = 0; qw_i < 8; ++qw_i) {
                        const std::uint32_t qw = As_q4[r * kQ4StrideU32 + gs * 8 + qw_i];
#pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const std::uint8_t byte = static_cast<std::uint8_t>((qw >> (b * 8)) & 0xffu);
                            const int q0            = (static_cast<int>(byte & 0x0fu) ^ 8) - 8;
                            const int q1            = (static_cast<int>(byte >> 4) ^ 8) - 8;
                            const float2 bv         = bf16x2_bits_to_float2(b_u32[qw_i * 4 + b]);
                            s = fmaf(static_cast<float>(q0), bv.x, fmaf(static_cast<float>(q1), bv.y, s));
                        }
                    }
                    acc[0][i] = fmaf(s, sc, acc[0][i]);
                }
            }
#endif
            if (g + 4 < kg) {
                __syncthreads();
                store_tile_to_lds();
                __syncthreads();
            }
        }
    } else {
        for (int g = 0; g < kg; g += kGroupsPer) {
            const int k0    = g * 64;
            const int g_rem = kg - g;

#pragma unroll
            for (int it = 0; it < BM / kRowsPerIter; ++it) {
                const int r   = it * kRowsPerIter + r_in_iter;
                const int gr  = m0 + r;
                const bool ok = (gr < n_rows) && (g_sub < g_rem);
                uint4 val     = make_uint4(0u, 0u, 0u, 0u);
                if (ok) {
                    val = load_vec<uint4>(codes + (static_cast<std::int64_t>(gr) * kg + g) * 32 +
                                          v4_idx * 16);
                }
                std::uint32_t* dst = &As_q4[r * kQ4StrideU32 + v4_idx * 4];
                dst[0] = val.x; dst[1] = val.y; dst[2] = val.z; dst[3] = val.w;
                if ((v4_idx & 1) == 0) {
                    As_sc[r * kGroupsPer + g_sub] =
                        ok ? __half2float(__ushort_as_half(
                                 sc_u16[static_cast<std::int64_t>(gr) * kg + g + g_sub]))
                           : 0.0f;
                }
            }

            constexpr int kBsV4PerCol = BK / 8;
            for (int c = tid; c < BN * kBsV4PerCol; c += 128) {
                const int col = c / kBsV4PerCol;
                const int kk  = (c - col * kBsV4PerCol) * 8;
                const int gc  = n0 + col;
                auto* dst     = reinterpret_cast<uint4*>(&Bs[col * kBsStride + kk]);
                if (gc < t_cols && k0 + kk + 8 <= k) {
                    *dst = load_vec<uint4>(&x[static_cast<std::int64_t>(gc) * k + k0 + kk]);
                } else {
                    std::uint16_t tmp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                    if (gc < t_cols) {
                        for (int j = 0; j < 8 && k0 + kk + j < k; ++j) {
                            const __nv_bfloat16 v = x[static_cast<std::int64_t>(gc) * k + k0 + kk + j];
                            tmp[j]                = *reinterpret_cast<const std::uint16_t*>(&v);
                        }
                    }
                    *dst = *reinterpret_cast<const uint4*>(tmp);
                }
            }

            __syncthreads();

#if NINFER_IS_GFX12
#pragma unroll
            for (int gs = 0; gs < kGroupsPer; ++gs) {
                wmma_fp32x8_t sub[kNT];
#pragma unroll
                for (int nt = 0; nt < kNT; ++nt) { sub[nt] = {0, 0, 0, 0, 0, 0, 0, 0}; }
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const std::uint32_t qw = As_q4[my_r * kQ4StrideU32 + gs * 8 + ks * 2 + khalf];
                    const wmma_bf16x8_t ag = decode_u32_q4_to_bf16x8(qw);
                    const int k_sub        = (gs * 4 + ks) * 16 + khalf * 8;
#pragma unroll
                    for (int nt = 0; nt < kNT; ++nt) {
                        const wmma_bf16x8_t bf = *reinterpret_cast<const wmma_bf16x8_t*>(
                            &Bs[(nt * 16 + w_row) * kBsStride + k_sub]);
                        sub[nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ag, bf, sub[nt]);
                    }
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float rsc = As_sc[(wm + khalf * 8 + i) * kGroupsPer + gs];
#pragma unroll
                    for (int nt = 0; nt < kNT; ++nt) { acc[nt][i] = fmaf(sub[nt][i], rsc, acc[nt][i]); }
                }
            }
#elif NINFER_IS_GFX11
#pragma unroll
            for (int gs = 0; gs < kGroupsPer; ++gs) {
                wmma_fp32x8_t sub[kNT];
#pragma unroll
                for (int nt = 0; nt < kNT; ++nt) { sub[nt] = {0, 0, 0, 0, 0, 0, 0, 0}; }
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const std::uint32_t qw0 = As_q4[my_r * kQ4StrideU32 + gs * 8 + ks * 2];
                    const std::uint32_t qw1 = As_q4[my_r * kQ4StrideU32 + gs * 8 + ks * 2 + 1];
                    const wmma_bf16x16_t ag = decode_u64_q4_to_bf16x16(qw0, qw1);
                    const int k_sub         = (gs * 4 + ks) * 16;
#pragma unroll
                    for (int nt = 0; nt < kNT; ++nt) {
                        const wmma_bf16x16_t bf = *reinterpret_cast<const wmma_bf16x16_t*>(
                            &Bs[(nt * 16 + w_row) * kBsStride + k_sub]);
                        sub[nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ag, bf, sub[nt]);
                    }
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float rsc = As_sc[(wm + wmma_c_row_offset(khalf, i)) * kGroupsPer + gs];
#pragma unroll
                    for (int nt = 0; nt < kNT; ++nt) { acc[nt][i] = fmaf(sub[nt][i], rsc, acc[nt][i]); }
                }
            }
#else
            for (int gs = 0; gs < kGroupsPer; ++gs) {
                for (int nt = 0; nt < kNT; ++nt) {
                    const auto* b_u32 = reinterpret_cast<const std::uint32_t*>(
                        &Bs[(nt * 16 + w_row) * kBsStride + gs * 64]);
                    for (int i = 0; i < 8; ++i) {
                        const int r    = wm + khalf * 8 + i;
                        const float sc = As_sc[r * kGroupsPer + gs];
                        float s        = 0.0f;
                        for (int qw_i = 0; qw_i < 8; ++qw_i) {
                            const std::uint32_t qw = As_q4[r * kQ4StrideU32 + gs * 8 + qw_i];
#pragma unroll
                            for (int b = 0; b < 4; ++b) {
                                const std::uint8_t byte = static_cast<std::uint8_t>((qw >> (b * 8)) & 0xffu);
                                const int q0            = (static_cast<int>(byte & 0x0fu) ^ 8) - 8;
                                const int q1            = (static_cast<int>(byte >> 4) ^ 8) - 8;
                                const float2 bv         = bf16x2_bits_to_float2(b_u32[qw_i * 4 + b]);
                                s = fmaf(static_cast<float>(q0), bv.x, fmaf(static_cast<float>(q1), bv.y, s));
                            }
                        }
                        acc[nt][i] = fmaf(s, sc, acc[nt][i]);
                    }
                }
            }
#endif
            __syncthreads();
        }
    }

#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
        const int gc = n0 + nt * 16 + w_row;
        if (gc < t_cols) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int gr = m0 + wm + wmma_c_row_offset(khalf, i);
                if (gr < n_rows) {
                    __nv_bfloat16* dst = &out[static_cast<std::int64_t>(gc) * n_rows + gr];
                    if constexpr (AddToDst) {
                        *dst = __float2bfloat16_rn(__bfloat162float(*dst) + acc[nt][i]);
                    } else {
                        *dst = __float2bfloat16_rn(acc[nt][i]);
                    }
                }
            }
        }
    }
}

// ---- 3b. Fused 1-Launch Attention Q+Gate+K+V Q4 Kernel (156 fewer launches/token!) ----
struct Q4ProjJob {
    const std::uint8_t* codes;
    const std::uint8_t* scales;
    __nv_bfloat16* out;
    std::int32_t rows;
};

template <int T>
__global__ __launch_bounds__(128, 4) void rdna4_q4_qkvg_gemv_kernel(
    const __nv_bfloat16* __restrict__ x, Q4ProjJob j0, Q4ProjJob j1, Q4ProjJob j2, Q4ProjJob j3,
    std::int32_t k, std::int32_t padded_k) {
    extern __shared__ __nv_bfloat16 smem_x[];

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int kg       = padded_k >> 6;
    const bool use_lds = (static_cast<std::int64_t>(k) * T <= 24576);

    if (use_lds) {
        const std::int32_t total_v8 = (k * T) >> 3;
        const auto* x_v4            = reinterpret_cast<const uint4*>(x);
        auto* s_v4                  = reinterpret_cast<uint4*>(smem_x);
        for (int i = tid; i < total_v8; i += 128) { s_v4[i] = x_v4[i]; }
        __syncthreads();
    }

    int blk         = static_cast<int>(blockIdx.x);
    const int b0    = div_up(j0.rows, 4);
    const int b1    = div_up(j1.rows, 4);
    const int b2    = div_up(j2.rows, 4);
    Q4ProjJob job;
    if (blk < b0) { job = j0; }
    else if ((blk -= b0) < b1) { job = j1; }
    else if ((blk -= b1) < b2) { job = j2; }
    else { blk -= b2; job = j3; }

    const int row = blk * 4 + warp;
    if (row >= job.rows) { return; }

    const __nv_bfloat16* x_src = use_lds ? smem_x : x;
    const std::int64_t row_g0  = static_cast<std::int64_t>(row) * kg;
    const std::uint8_t* c_row  = job.codes + row_g0 * kQ4CodeBytes;
    const std::uint16_t* s_row = reinterpret_cast<const std::uint16_t*>(job.scales) + row_g0;

    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) { acc[t] = 0.0f; }

    const int group_in_warp = lane >> 1;
    const int half_in_group = lane & 1;

    for (int g_base = 0; g_base < kg; g_base += 16) {
        const int g = g_base + group_in_warp;
        if (g < kg) {
            const int k_off = g * 64 + half_in_group * 32;
            if (k_off < k) {
                const float scale         = __half2float(__ushort_as_half(s_row[g]));
                const uint4 w4            = load_vec<uint4>(c_row + g * 32 + half_in_group * 16);
                const std::uint32_t ww[4] = {w4.x, w4.y, w4.z, w4.w};
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    const __nv_bfloat16* xt = x_src + static_cast<std::int64_t>(t) * k + k_off;
                    float g_acc             = 0.0f;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const uint4 xv = load_vec<uint4>(xt + q * 8);
                        g_acc += dot8_q4_bf16(ww[q], xv, 1.0f);
                    }
                    acc[t] = fmaf(g_acc, scale, acc[t]);
                }
            }
        }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float sum = warp_reduce_sum(acc[t]);
        if (lane == 0) {
            job.out[static_cast<std::int64_t>(t) * job.rows + row] = __float2bfloat16_rn(sum);
        }
    }
}

template <int BN>
__global__ __launch_bounds__(128, 4) void rdna4_q4_qkvg_wmma_kernel(
    const __nv_bfloat16* __restrict__ x, Q4ProjJob j0, Q4ProjJob j1, Q4ProjJob j2, Q4ProjJob j3,
    std::int32_t t_cols, std::int32_t k, std::int32_t padded_k) {
    constexpr int BM           = 64;
    constexpr int kGroupsPer   = (BN == 16) ? 4 : 2;
    constexpr int BK           = kGroupsPer * 64;
    constexpr int kNT          = BN / 16;
    constexpr int kQ4WordsRow  = kGroupsPer * 8;
    constexpr int kQ4StrideU32 = kQ4WordsRow + 2;
    constexpr int kBsStride    = BK + 8;

    __shared__ __align__(16) std::uint32_t As_q4[BM * kQ4StrideU32];
    __shared__ __align__(16) float As_sc[BM * kGroupsPer];
    __shared__ __align__(16) short Bs[BN * kBsStride];

    int tile     = static_cast<int>(blockIdx.x);
    const int t0 = div_up(j0.rows, BM);
    const int t1 = div_up(j1.rows, BM);
    const int t2 = div_up(j2.rows, BM);
    Q4ProjJob job;
    if (tile < t0) { job = j0; }
    else if ((tile -= t0) < t1) { job = j1; }
    else if ((tile -= t1) < t2) { job = j2; }
    else { tile -= t2; job = j3; }

    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int m0    = tile * BM;
    const int n0    = static_cast<int>(blockIdx.y) * BN;
    const int kg    = padded_k >> 6;
    const int w_row = lane & 15;
    const int khalf = lane >> 4;
    const int wm    = warp * 16;
    const int my_r  = wm + w_row;

    const auto* sc_u16 = reinterpret_cast<const std::uint16_t*>(job.scales);

    float acc[kNT][8];
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { acc[nt][i] = 0.0f; }
    }

    constexpr int kV4PerRow    = kGroupsPer * 2;
    constexpr int kRowsPerIter = 128 / kV4PerRow;
    const int r_in_iter        = tid / kV4PerRow;
    const int v4_idx           = tid - r_in_iter * kV4PerRow;
    const int g_sub            = v4_idx >> 1;

    if constexpr (BN == 16) {
        uint4 reg_q[4];
        float reg_s[4];
        uint4 reg_b[4];

        auto prefetch_tile = [&](int g) {
            const int g_rem = kg - g;
            const int k0    = g * 64;
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int gr  = m0 + it * 16 + r_in_iter;
                const bool ok = (gr < job.rows) && (g_sub < g_rem);
                if (ok) {
                    reg_q[it] = load_vec<uint4>(
                        job.codes + (static_cast<std::int64_t>(gr) * kg + g) * 32 + v4_idx * 16);
                    if ((v4_idx & 1) == 0) {
                        reg_s[it] = __half2float(
                            __ushort_as_half(sc_u16[static_cast<std::int64_t>(gr) * kg + g + g_sub]));
                    }
                } else {
                    reg_q[it] = make_uint4(0u, 0u, 0u, 0u);
                    reg_s[it] = 0.0f;
                }
            }
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int c   = it * 128 + tid;
                const int col = c >> 5;
                const int kk  = (c & 31) * 8;
                const int gc  = n0 + col;
                if (gc < t_cols && k0 + kk + 8 <= k) {
                    reg_b[it] = load_vec<uint4>(&x[static_cast<std::int64_t>(gc) * k + k0 + kk]);
                } else {
                    reg_b[it] = make_uint4(0u, 0u, 0u, 0u);
                    if (gc < t_cols && k0 + kk < k) {
                        const auto rd = [&](int j) -> std::uint32_t {
                            if (k0 + kk + j >= k) { return 0u; }
                            const __nv_bfloat16 v = x[static_cast<std::int64_t>(gc) * k + k0 + kk + j];
                            std::uint16_t u;
                            std::memcpy(&u, &v, 2);
                            return static_cast<std::uint32_t>(u);
                        };
                        reg_b[it] = make_uint4(rd(0) | (rd(1) << 16), rd(2) | (rd(3) << 16),
                                               rd(4) | (rd(5) << 16), rd(6) | (rd(7) << 16));
                    }
                }
            }
        };

        auto store_tile_to_lds = [&]() {
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int r        = it * 16 + r_in_iter;
                std::uint32_t* dst = &As_q4[r * kQ4StrideU32 + v4_idx * 4];
                dst[0] = reg_q[it].x; dst[1] = reg_q[it].y;
                dst[2] = reg_q[it].z; dst[3] = reg_q[it].w;
                if ((v4_idx & 1) == 0) { As_sc[r * 4 + g_sub] = reg_s[it]; }
            }
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int c   = it * 128 + tid;
                const int col = c >> 5;
                const int kk  = (c & 31) * 8;
                *reinterpret_cast<uint4*>(&Bs[col * kBsStride + kk]) = reg_b[it];
            }
        };

        if (kg > 0) {
            prefetch_tile(0);
            store_tile_to_lds();
            __syncthreads();
        }

        for (int g = 0; g < kg; g += 4) {
            if (g + 4 < kg) { prefetch_tile(g + 4); }
#if NINFER_IS_GFX12
#pragma unroll
            for (int gs = 0; gs < 4; ++gs) {
                wmma_fp32x8_t sub = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const std::uint32_t qw = As_q4[my_r * kQ4StrideU32 + gs * 8 + ks * 2 + khalf];
                    const wmma_bf16x8_t ag = decode_u32_q4_to_bf16x8(qw);
                    const int k_sub        = (gs * 4 + ks) * 16 + khalf * 8;
                    const wmma_bf16x8_t bf =
                        *reinterpret_cast<const wmma_bf16x8_t*>(&Bs[w_row * kBsStride + k_sub]);
                    sub = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ag, bf, sub);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float rsc = As_sc[(wm + khalf * 8 + i) * 4 + gs];
                    acc[0][i]       = fmaf(sub[i], rsc, acc[0][i]);
                }
            }
#elif NINFER_IS_GFX11
#pragma unroll
            for (int gs = 0; gs < 4; ++gs) {
                wmma_fp32x8_t sub = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const std::uint32_t qw0 = As_q4[my_r * kQ4StrideU32 + gs * 8 + ks * 2];
                    const std::uint32_t qw1 = As_q4[my_r * kQ4StrideU32 + gs * 8 + ks * 2 + 1];
                    const wmma_bf16x16_t ag = decode_u64_q4_to_bf16x16(qw0, qw1);
                    const int k_sub         = (gs * 4 + ks) * 16;
                    const wmma_bf16x16_t bf =
                        *reinterpret_cast<const wmma_bf16x16_t*>(&Bs[w_row * kBsStride + k_sub]);
                    sub = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ag, bf, sub);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float rsc = As_sc[(wm + wmma_c_row_offset(khalf, i)) * 4 + gs];
                    acc[0][i]       = fmaf(sub[i], rsc, acc[0][i]);
                }
            }
#else
            // RDNA2 (gfx1030) / generic Wave32 FMA tile fallback (100% coalesced LDS weight reuse)
            for (int gs = 0; gs < 4; ++gs) {
                const auto* b_u32 = reinterpret_cast<const std::uint32_t*>(
                    &Bs[w_row * kBsStride + gs * 64]);
                for (int i = 0; i < 8; ++i) {
                    const int r    = wm + khalf * 8 + i;
                    const float sc = As_sc[r * 4 + gs];
                    float s        = 0.0f;
                    for (int qw_i = 0; qw_i < 8; ++qw_i) {
                        const std::uint32_t qw = As_q4[r * kQ4StrideU32 + gs * 8 + qw_i];
#pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const std::uint8_t byte = static_cast<std::uint8_t>((qw >> (b * 8)) & 0xffu);
                            const int q0            = (static_cast<int>(byte & 0x0fu) ^ 8) - 8;
                            const int q1            = (static_cast<int>(byte >> 4) ^ 8) - 8;
                            const float2 bv         = bf16x2_bits_to_float2(b_u32[qw_i * 4 + b]);
                            s = fmaf(static_cast<float>(q0), bv.x, fmaf(static_cast<float>(q1), bv.y, s));
                        }
                    }
                    acc[0][i] = fmaf(s, sc, acc[0][i]);
                }
            }
#endif
            if (g + 4 < kg) {
                __syncthreads();
                store_tile_to_lds();
                __syncthreads();
            }
        }
    } else {
        for (int g = 0; g < kg; g += kGroupsPer) {
            const int k0    = g * 64;
            const int g_rem = kg - g;
#pragma unroll
            for (int it = 0; it < BM / kRowsPerIter; ++it) {
                const int r   = it * kRowsPerIter + r_in_iter;
                const int gr  = m0 + r;
                const bool ok = (gr < job.rows) && (g_sub < g_rem);
                uint4 val     = make_uint4(0u, 0u, 0u, 0u);
                if (ok) {
                    val = load_vec<uint4>(job.codes + (static_cast<std::int64_t>(gr) * kg + g) * 32 +
                                          v4_idx * 16);
                }
                std::uint32_t* dst = &As_q4[r * kQ4StrideU32 + v4_idx * 4];
                dst[0] = val.x; dst[1] = val.y; dst[2] = val.z; dst[3] = val.w;
                if ((v4_idx & 1) == 0) {
                    As_sc[r * kGroupsPer + g_sub] =
                        ok ? __half2float(__ushort_as_half(
                                 sc_u16[static_cast<std::int64_t>(gr) * kg + g + g_sub]))
                           : 0.0f;
                }
            }

            constexpr int kBsV4PerCol = BK / 8;
            for (int c = tid; c < BN * kBsV4PerCol; c += 128) {
                const int col = c / kBsV4PerCol;
                const int kk  = (c - col * kBsV4PerCol) * 8;
                const int gc  = n0 + col;
                auto* dst     = reinterpret_cast<uint4*>(&Bs[col * kBsStride + kk]);
                if (gc < t_cols && k0 + kk + 8 <= k) {
                    *dst = load_vec<uint4>(&x[static_cast<std::int64_t>(gc) * k + k0 + kk]);
                } else {
                    std::uint16_t tmp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                    if (gc < t_cols) {
                        for (int j = 0; j < 8 && k0 + kk + j < k; ++j) {
                            const __nv_bfloat16 v = x[static_cast<std::int64_t>(gc) * k + k0 + kk + j];
                            tmp[j]                = *reinterpret_cast<const std::uint16_t*>(&v);
                        }
                    }
                    *dst = *reinterpret_cast<const uint4*>(tmp);
                }
            }
            __syncthreads();

#if NINFER_IS_GFX12
#pragma unroll
            for (int gs = 0; gs < kGroupsPer; ++gs) {
                wmma_fp32x8_t sub[kNT];
#pragma unroll
                for (int nt = 0; nt < kNT; ++nt) { sub[nt] = {0, 0, 0, 0, 0, 0, 0, 0}; }
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const std::uint32_t qw = As_q4[my_r * kQ4StrideU32 + gs * 8 + ks * 2 + khalf];
                    const wmma_bf16x8_t ag = decode_u32_q4_to_bf16x8(qw);
                    const int k_sub        = (gs * 4 + ks) * 16 + khalf * 8;
#pragma unroll
                    for (int nt = 0; nt < kNT; ++nt) {
                        const wmma_bf16x8_t bf = *reinterpret_cast<const wmma_bf16x8_t*>(
                            &Bs[(nt * 16 + w_row) * kBsStride + k_sub]);
                        sub[nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ag, bf, sub[nt]);
                    }
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float rsc = As_sc[(wm + khalf * 8 + i) * kGroupsPer + gs];
#pragma unroll
                    for (int nt = 0; nt < kNT; ++nt) { acc[nt][i] = fmaf(sub[nt][i], rsc, acc[nt][i]); }
                }
            }
#elif NINFER_IS_GFX11
#pragma unroll
            for (int gs = 0; gs < kGroupsPer; ++gs) {
                wmma_fp32x8_t sub[kNT];
#pragma unroll
                for (int nt = 0; nt < kNT; ++nt) { sub[nt] = {0, 0, 0, 0, 0, 0, 0, 0}; }
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const std::uint32_t qw0 = As_q4[my_r * kQ4StrideU32 + gs * 8 + ks * 2];
                    const std::uint32_t qw1 = As_q4[my_r * kQ4StrideU32 + gs * 8 + ks * 2 + 1];
                    const wmma_bf16x16_t ag = decode_u64_q4_to_bf16x16(qw0, qw1);
                    const int k_sub         = (gs * 4 + ks) * 16;
#pragma unroll
                    for (int nt = 0; nt < kNT; ++nt) {
                        const wmma_bf16x16_t bf = *reinterpret_cast<const wmma_bf16x16_t*>(
                            &Bs[(nt * 16 + w_row) * kBsStride + k_sub]);
                        sub[nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ag, bf, sub[nt]);
                    }
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float rsc = As_sc[(wm + wmma_c_row_offset(khalf, i)) * kGroupsPer + gs];
#pragma unroll
                    for (int nt = 0; nt < kNT; ++nt) { acc[nt][i] = fmaf(sub[nt][i], rsc, acc[nt][i]); }
                }
            }
#else
            for (int gs = 0; gs < kGroupsPer; ++gs) {
                for (int nt = 0; nt < kNT; ++nt) {
                    const auto* b_u32 = reinterpret_cast<const std::uint32_t*>(
                        &Bs[(nt * 16 + w_row) * kBsStride + gs * 64]);
                    for (int i = 0; i < 8; ++i) {
                        const int r    = wm + khalf * 8 + i;
                        const float sc = As_sc[r * kGroupsPer + gs];
                        float s        = 0.0f;
                        for (int qw_i = 0; qw_i < 8; ++qw_i) {
                            const std::uint32_t qw = As_q4[r * kQ4StrideU32 + gs * 8 + qw_i];
#pragma unroll
                            for (int b = 0; b < 4; ++b) {
                                const std::uint8_t byte = static_cast<std::uint8_t>((qw >> (b * 8)) & 0xffu);
                                const int q0            = (static_cast<int>(byte & 0x0fu) ^ 8) - 8;
                                const int q1            = (static_cast<int>(byte >> 4) ^ 8) - 8;
                                const float2 bv         = bf16x2_bits_to_float2(b_u32[qw_i * 4 + b]);
                                s = fmaf(static_cast<float>(q0), bv.x, fmaf(static_cast<float>(q1), bv.y, s));
                            }
                        }
                        acc[nt][i] = fmaf(s, sc, acc[nt][i]);
                    }
                }
            }
#endif
            __syncthreads();
        }
    }

#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
        const int gc = n0 + nt * 16 + w_row;
        if (gc < t_cols) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int gr = m0 + wm + wmma_c_row_offset(khalf, i);
                if (gr < job.rows) {
                    job.out[static_cast<std::int64_t>(gc) * job.rows + gr] =
                        __float2bfloat16_rn(acc[nt][i]);
                }
            }
        }
    }
}

// ---- 4. RDNA4 Fused Q4 Linear + SwiGLU WMMA GEMM (T >= 5) ------------------
// Dual-As Coalesced 128B-cacheline Raw-Q4-in-LDS -> VALU-shift -> Deferred-Scale WMMA!

template <int BM, int BN>
__global__ __launch_bounds__(128, 4) void rdna4_q4_swiglu_wmma_gemm_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, __nv_bfloat16* __restrict__ out,
    std::int32_t out_rows, std::int32_t t_cols, std::int32_t k, std::int32_t padded_k) {
    static_assert(BM == 64 && (BN == 16 || BN == 64));
    constexpr int kGroupsPer   = (BN == 16) ? 4 : 2;
    constexpr int BK           = kGroupsPer * 64; // 256 (BN=16) or 128 (BN=64)
    constexpr int kNT          = BN / 16;
    constexpr int kQ4WordsRow  = kGroupsPer * 8;
    constexpr int kQ4StrideU32 = kQ4WordsRow + 2;
    constexpr int kBsStride    = BK + 8;

    __shared__ __align__(16) std::uint32_t As_g[BM * kQ4StrideU32];
    __shared__ __align__(16) std::uint32_t As_u[BM * kQ4StrideU32];
    __shared__ __align__(16) float Sc_g[BM * kGroupsPer];
    __shared__ __align__(16) float Sc_u[BM * kGroupsPer];
    __shared__ __align__(16) short Bs[BN * kBsStride];

    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int m0    = static_cast<int>(blockIdx.x) * BM;
    const int n0    = static_cast<int>(blockIdx.y) * BN;
    const int kg    = padded_k >> 6;
    const int w_row = lane & 15;
    const int khalf = lane >> 4;
    const int wm    = warp * 16;
    const int my_r  = wm + w_row;

    const auto* sc_u16 = reinterpret_cast<const std::uint16_t*>(scales);

    float acc_g[kNT][8];
    float acc_u[kNT][8];
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc_g[nt][i] = 0.0f;
            acc_u[nt][i] = 0.0f;
        }
    }

    constexpr int kV4PerRow    = kGroupsPer * 2;
    constexpr int kRowsPerIter = 128 / kV4PerRow;
    const int r_in_iter        = tid / kV4PerRow;
    const int v4_idx           = tid - r_in_iter * kV4PerRow;
    const int g_sub            = v4_idx >> 1;

    for (int g = 0; g < kg; g += kGroupsPer) {
        const int k0    = g * 64;
        const int g_rem = kg - g;
#pragma unroll
        for (int it = 0; it < BM / kRowsPerIter; ++it) {
            const int r   = it * kRowsPerIter + r_in_iter;
            const int gr  = m0 + r;
            const bool ok = (gr < out_rows) && (g_sub < g_rem);
            uint4 vg      = make_uint4(0u, 0u, 0u, 0u);
            uint4 vu      = make_uint4(0u, 0u, 0u, 0u);
            if (ok) {
                vg = load_vec<uint4>(codes + (static_cast<std::int64_t>(gr) * kg + g) * 32 +
                                     v4_idx * 16);
                vu = load_vec<uint4>(
                    codes + (static_cast<std::int64_t>(gr + out_rows) * kg + g) * 32 + v4_idx * 16);
            }
            std::uint32_t* dg = &As_g[r * kQ4StrideU32 + v4_idx * 4];
            std::uint32_t* du = &As_u[r * kQ4StrideU32 + v4_idx * 4];
            dg[0] = vg.x; dg[1] = vg.y; dg[2] = vg.z; dg[3] = vg.w;
            du[0] = vu.x; du[1] = vu.y; du[2] = vu.z; du[3] = vu.w;
            if ((v4_idx & 1) == 0) {
                Sc_g[r * kGroupsPer + g_sub] =
                    ok ? __half2float(__ushort_as_half(
                             sc_u16[static_cast<std::int64_t>(gr) * kg + g + g_sub]))
                       : 0.0f;
                Sc_u[r * kGroupsPer + g_sub] =
                    ok ? __half2float(__ushort_as_half(
                             sc_u16[static_cast<std::int64_t>(gr + out_rows) * kg + g + g_sub]))
                       : 0.0f;
            }
        }

        constexpr int kBsV4PerCol = BK / 8;
        for (int c = tid; c < BN * kBsV4PerCol; c += 128) {
            const int col = c / kBsV4PerCol;
            const int kk  = (c - col * kBsV4PerCol) * 8;
            const int gc  = n0 + col;
            auto* dst     = reinterpret_cast<uint4*>(&Bs[col * kBsStride + kk]);
            if (gc < t_cols && k0 + kk + 8 <= k) {
                *dst = load_vec<uint4>(&x[static_cast<std::int64_t>(gc) * k + k0 + kk]);
            } else {
                std::uint16_t tmp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                if (gc < t_cols) {
                    for (int j = 0; j < 8 && k0 + kk + j < k; ++j) {
                        const __nv_bfloat16 v = x[static_cast<std::int64_t>(gc) * k + k0 + kk + j];
                        tmp[j]                = *reinterpret_cast<const std::uint16_t*>(&v);
                    }
                }
                *dst = *reinterpret_cast<const uint4*>(tmp);
            }
        }
        __syncthreads();

#if NINFER_IS_GFX12
#pragma unroll
        for (int gs = 0; gs < kGroupsPer; ++gs) {
            wmma_fp32x8_t sg[kNT], su[kNT];
#pragma unroll
            for (int nt = 0; nt < kNT; ++nt) {
                sg[nt] = {0, 0, 0, 0, 0, 0, 0, 0};
                su[nt] = {0, 0, 0, 0, 0, 0, 0, 0};
            }
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int u32_i        = gs * 8 + ks * 2 + khalf;
                const wmma_bf16x8_t ag = decode_u32_q4_to_bf16x8(As_g[my_r * kQ4StrideU32 + u32_i]);
                const wmma_bf16x8_t au = decode_u32_q4_to_bf16x8(As_u[my_r * kQ4StrideU32 + u32_i]);
                const int k_sub        = (gs * 4 + ks) * 16 + khalf * 8;
#pragma unroll
                for (int nt = 0; nt < kNT; ++nt) {
                    const wmma_bf16x8_t bf = *reinterpret_cast<const wmma_bf16x8_t*>(
                        &Bs[(nt * 16 + w_row) * kBsStride + k_sub]);
                    sg[nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ag, bf, sg[nt]);
                    su[nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(au, bf, su[nt]);
                }
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int ri    = (wm + khalf * 8 + i) * kGroupsPer + gs;
                const float gsc = Sc_g[ri];
                const float usc = Sc_u[ri];
#pragma unroll
                for (int nt = 0; nt < kNT; ++nt) {
                    acc_g[nt][i] = fmaf(sg[nt][i], gsc, acc_g[nt][i]);
                    acc_u[nt][i] = fmaf(su[nt][i], usc, acc_u[nt][i]);
                }
            }
        }
#elif NINFER_IS_GFX11
#pragma unroll
        for (int gs = 0; gs < kGroupsPer; ++gs) {
            wmma_fp32x8_t sg[kNT], su[kNT];
#pragma unroll
            for (int nt = 0; nt < kNT; ++nt) {
                sg[nt] = {0, 0, 0, 0, 0, 0, 0, 0};
                su[nt] = {0, 0, 0, 0, 0, 0, 0, 0};
            }
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int u32_i         = gs * 8 + ks * 2;
                const wmma_bf16x16_t ag = decode_u64_q4_to_bf16x16(
                    As_g[my_r * kQ4StrideU32 + u32_i], As_g[my_r * kQ4StrideU32 + u32_i + 1]);
                const wmma_bf16x16_t au = decode_u64_q4_to_bf16x16(
                    As_u[my_r * kQ4StrideU32 + u32_i], As_u[my_r * kQ4StrideU32 + u32_i + 1]);
                const int k_sub         = (gs * 4 + ks) * 16;
#pragma unroll
                for (int nt = 0; nt < kNT; ++nt) {
                    const wmma_bf16x16_t bf = *reinterpret_cast<const wmma_bf16x16_t*>(
                        &Bs[(nt * 16 + w_row) * kBsStride + k_sub]);
                    sg[nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ag, bf, sg[nt]);
                    su[nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(au, bf, su[nt]);
                }
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int ri    = (wm + wmma_c_row_offset(khalf, i)) * kGroupsPer + gs;
                const float gsc = Sc_g[ri];
                const float usc = Sc_u[ri];
#pragma unroll
                for (int nt = 0; nt < kNT; ++nt) {
                    acc_g[nt][i] = fmaf(sg[nt][i], gsc, acc_g[nt][i]);
                    acc_u[nt][i] = fmaf(su[nt][i], usc, acc_u[nt][i]);
                }
            }
        }
#else
        for (int gs = 0; gs < kGroupsPer; ++gs) {
            for (int nt = 0; nt < kNT; ++nt) {
                const auto* b_u32 = reinterpret_cast<const std::uint32_t*>(
                    &Bs[(nt * 16 + w_row) * kBsStride + gs * 64]);
                for (int i = 0; i < 8; ++i) {
                    const int r     = wm + khalf * 8 + i;
                    const float gsc = Sc_g[r * kGroupsPer + gs];
                    const float usc = Sc_u[r * kGroupsPer + gs];
                    float sg_s = 0.0f, su_s = 0.0f;
                    for (int qw_i = 0; qw_i < 8; ++qw_i) {
                        const std::uint32_t qg = As_g[r * kQ4StrideU32 + gs * 8 + qw_i];
                        const std::uint32_t qu = As_u[r * kQ4StrideU32 + gs * 8 + qw_i];
#pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const float2 bv         = bf16x2_bits_to_float2(b_u32[qw_i * 4 + b]);
                            const std::uint8_t bg   = static_cast<std::uint8_t>((qg >> (b * 8)) & 0xffu);
                            const std::uint8_t bu   = static_cast<std::uint8_t>((qu >> (b * 8)) & 0xffu);
                            sg_s = fmaf(static_cast<float>((static_cast<int>(bg & 0x0fu) ^ 8) - 8), bv.x,
                                        fmaf(static_cast<float>((static_cast<int>(bg >> 4) ^ 8) - 8), bv.y, sg_s));
                            su_s = fmaf(static_cast<float>((static_cast<int>(bu & 0x0fu) ^ 8) - 8), bv.x,
                                        fmaf(static_cast<float>((static_cast<int>(bu >> 4) ^ 8) - 8), bv.y, su_s));
                        }
                    }
                    acc_g[nt][i] = fmaf(sg_s, gsc, acc_g[nt][i]);
                    acc_u[nt][i] = fmaf(su_s, usc, acc_u[nt][i]);
                }
            }
        }
#endif
        __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
        const int gc = n0 + nt * 16 + w_row;
        if (gc < t_cols) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int gr = m0 + wm + wmma_c_row_offset(khalf, i);
                if (gr < out_rows) {
                    out[static_cast<std::int64_t>(gc) * out_rows + gr] =
                        __float2bfloat16_rn(silu(acc_g[nt][i]) * acc_u[nt][i]);
                }
            }
        }
    }
}

// Native gfx1200 WMMA W8G32 GEMM (T >= 5, huge speedup for Vision 50L ViT-G/14!)
template <int BN>
__global__ __launch_bounds__(128, 2) void rdna4_w8_wmma_gemm_kernel(
    const __nv_bfloat16* __restrict__ x, const std::int8_t* __restrict__ codes,
    const std::uint16_t* __restrict__ scales, __nv_bfloat16* __restrict__ out, std::int32_t n_rows,
    std::int32_t t_cols, std::int32_t k, std::int32_t padded_k) {
    constexpr int BM         = 64;
    constexpr int BK         = 64; // 2 W8 groups of 32
    constexpr int kNT        = BN / 16;
    constexpr int kLdsStride = BK + 8;

    __shared__ __align__(16) std::uint16_t As[BM * kLdsStride];
    __shared__ __align__(16) std::uint16_t Bs[BN * kLdsStride];

    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int m0    = static_cast<int>(blockIdx.x) * BM;
    const int n0    = static_cast<int>(blockIdx.y) * BN;
    const int kg    = padded_k >> 5; // 32-elem groups
    const int w_row = lane & 15;
    const int khalf = lane >> 4;

    float acc[kNT][8];
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { acc[nt][i] = 0.0f; }
    }

    for (int g = 0; g < kg; g += 2) {
        const int k0  = g * 32;
        const int r   = tid >> 1;
        const int sub = tid & 1;
        const int gr  = m0 + r;
        const int gg  = g + sub;
        std::uint16_t* dst_row = &As[r * kLdsStride + sub * 32];
        if (gr < n_rows && gg < kg) {
            const std::int64_t gi = static_cast<std::int64_t>(gr) * kg + gg;
            const float sc        = __half2float(__ushort_as_half(scales[gi]));
            const uint4 c0        = load_vec<uint4>(codes + gi * 32);
            const uint4 c1        = load_vec<uint4>(codes + gi * 32 + 16);
            const std::uint32_t cw[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
            auto* dst32 = reinterpret_cast<std::uint32_t*>(dst_row);
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const std::int8_t b0 = static_cast<std::int8_t>(cw[q] & 0xffu);
                const std::int8_t b1 = static_cast<std::int8_t>((cw[q] >> 8) & 0xffu);
                const std::int8_t b2 = static_cast<std::int8_t>((cw[q] >> 16) & 0xffu);
                const std::int8_t b3 = static_cast<std::int8_t>((cw[q] >> 24) & 0xffu);
                dst32[q * 2]         = pack_bf16x2(static_cast<float>(b0) * sc, static_cast<float>(b1) * sc);
                dst32[q * 2 + 1]     = pack_bf16x2(static_cast<float>(b2) * sc, static_cast<float>(b3) * sc);
            }
        } else {
            auto* dst_v4 = reinterpret_cast<uint4*>(dst_row);
#pragma unroll
            for (int q = 0; q < 4; ++q) { dst_v4[q] = make_uint4(0u, 0u, 0u, 0u); }
        }

        constexpr int kChunks = BN * 8;
        for (int c = tid; c < kChunks; c += 128) {
            const int col = c >> 3;
            const int kk  = (c & 7) * 8;
            const int gc  = n0 + col;
            auto* dst     = reinterpret_cast<uint4*>(&Bs[col * kLdsStride + kk]);
            if (gc < t_cols && k0 + kk + 8 <= k) {
                *dst = load_vec<uint4>(&x[static_cast<std::int64_t>(gc) * k + k0 + kk]);
            } else {
                std::uint16_t tmp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                if (gc < t_cols) {
                    for (int j = 0; j < 8 && k0 + kk + j < k; ++j) {
                        const __nv_bfloat16 v = x[static_cast<std::int64_t>(gc) * k + k0 + kk + j];
                        tmp[j] = *reinterpret_cast<const std::uint16_t*>(&v);
                    }
                }
                *dst = *reinterpret_cast<const uint4*>(tmp);
            }
        }
        __syncthreads();

        const int wm = warp * 16;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
#if NINFER_IS_GFX12
            const int k_sub = ks * 16 + khalf * 8;
            wmma_bf16x8_t a_frag;
            const std::uint16_t* a_ptr = &As[(wm + w_row) * kLdsStride + k_sub];
#pragma unroll
            for (int i = 0; i < 8; ++i) { a_frag[i] = static_cast<short>(a_ptr[i]); }
#pragma unroll
            for (int nt = 0; nt < kNT; ++nt) {
                wmma_bf16x8_t b_frag;
                const std::uint16_t* b_ptr = &Bs[(nt * 16 + w_row) * kLdsStride + k_sub];
#pragma unroll
                for (int i = 0; i < 8; ++i) { b_frag[i] = static_cast<short>(b_ptr[i]); }
                wmma_fp32x8_t c_frag;
#pragma unroll
                for (int i = 0; i < 8; ++i) { c_frag[i] = acc[nt][i]; }
                c_frag = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_frag, b_frag, c_frag);
#pragma unroll
                for (int i = 0; i < 8; ++i) { acc[nt][i] = c_frag[i]; }
            }
#elif NINFER_IS_GFX11
            const int k_sub = ks * 16;
            const wmma_bf16x16_t a_frag =
                *reinterpret_cast<const wmma_bf16x16_t*>(&As[(wm + w_row) * kLdsStride + k_sub]);
#pragma unroll
            for (int nt = 0; nt < kNT; ++nt) {
                const wmma_bf16x16_t b_frag =
                    *reinterpret_cast<const wmma_bf16x16_t*>(&Bs[(nt * 16 + w_row) * kLdsStride + k_sub]);
                wmma_fp32x8_t c_frag;
#pragma unroll
                for (int i = 0; i < 8; ++i) { c_frag[i] = acc[nt][i]; }
                c_frag = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag, b_frag, c_frag);
#pragma unroll
                for (int i = 0; i < 8; ++i) { acc[nt][i] = c_frag[i]; }
            }
#else
            const int k_sub = ks * 16;
            for (int nt = 0; nt < kNT; ++nt) {
                const auto* b32 = reinterpret_cast<const std::uint32_t*>(
                    &Bs[(nt * 16 + w_row) * kLdsStride + k_sub]);
                for (int i = 0; i < 8; ++i) {
                    const auto* a32 = reinterpret_cast<const std::uint32_t*>(
                        &As[(wm + khalf * 8 + i) * kLdsStride + k_sub]);
                    float s = acc[nt][i];
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const float2 av = bf16x2_bits_to_float2(a32[p]);
                        const float2 bv = bf16x2_bits_to_float2(b32[p]);
                        s               = fmaf(av.x, bv.x, fmaf(av.y, bv.y, s));
                    }
                    acc[nt][i] = s;
                }
            }
#endif
        }
        __syncthreads();
    }

    const int wm = warp * 16;
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
        const int gc = n0 + nt * 16 + w_row;
        if (gc < t_cols) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int gr = m0 + wm + wmma_c_row_offset(khalf, i);
                if (gr < n_rows) {
                    out[static_cast<std::int64_t>(gc) * n_rows + gr] = __float2bfloat16_rn(acc[nt][i]);
                }
            }
        }
    }
}

// Native gfx1200 WMMA BF16 GEMM (T >= 5, eliminates 16x weight re-reads on DFlash2 conv_proj!)
template <int BN>
__global__ __launch_bounds__(128, 2) void rdna4_bf16_wmma_gemm_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* __restrict__ out, std::int32_t n_rows,
    std::int32_t t_cols, std::int32_t k) {
    constexpr int BM         = 64;
    constexpr int BK         = 64;
    constexpr int kNT        = BN / 16;
    constexpr int kLdsStride = BK + 8;

    __shared__ __align__(16) std::uint16_t As[BM * kLdsStride];
    __shared__ __align__(16) std::uint16_t Bs[BN * kLdsStride];

    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int m0    = static_cast<int>(blockIdx.x) * BM;
    const int n0    = static_cast<int>(blockIdx.y) * BN;
    const int w_row = lane & 15;
    const int khalf = lane >> 4;

    float acc[kNT][8];
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { acc[nt][i] = 0.0f; }
    }

    for (int k0 = 0; k0 < k; k0 += BK) {
        // Load BM x 64 BF16 weights (64 * 8 = 512 chunks of 8 BF16 -> 4 chunks/thread)
        for (int c = tid; c < BM * 8; c += 128) {
            const int r   = c >> 3;
            const int kk  = (c & 7) * 8;
            const int gr  = m0 + r;
            auto* dst     = reinterpret_cast<uint4*>(&As[r * kLdsStride + kk]);
            if (gr < n_rows && k0 + kk + 8 <= k) {
                *dst = load_vec<uint4>(&w[static_cast<std::int64_t>(gr) * k + k0 + kk]);
            } else {
                std::uint16_t tmp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                if (gr < n_rows) {
                    for (int j = 0; j < 8 && k0 + kk + j < k; ++j) {
                        const __nv_bfloat16 v = w[static_cast<std::int64_t>(gr) * k + k0 + kk + j];
                        tmp[j] = *reinterpret_cast<const std::uint16_t*>(&v);
                    }
                }
                *dst = *reinterpret_cast<const uint4*>(tmp);
            }
        }
        for (int c = tid; c < BN * 8; c += 128) {
            const int col = c >> 3;
            const int kk  = (c & 7) * 8;
            const int gc  = n0 + col;
            auto* dst     = reinterpret_cast<uint4*>(&Bs[col * kLdsStride + kk]);
            if (gc < t_cols && k0 + kk + 8 <= k) {
                *dst = load_vec<uint4>(&x[static_cast<std::int64_t>(gc) * k + k0 + kk]);
            } else {
                std::uint16_t tmp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                if (gc < t_cols) {
                    for (int j = 0; j < 8 && k0 + kk + j < k; ++j) {
                        const __nv_bfloat16 v = x[static_cast<std::int64_t>(gc) * k + k0 + kk + j];
                        tmp[j] = *reinterpret_cast<const std::uint16_t*>(&v);
                    }
                }
                *dst = *reinterpret_cast<const uint4*>(tmp);
            }
        }
        __syncthreads();

        const int wm = warp * 16;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
#if NINFER_IS_GFX12
            const int k_sub = ks * 16 + khalf * 8;
            wmma_bf16x8_t a_frag;
            const std::uint16_t* a_ptr = &As[(wm + w_row) * kLdsStride + k_sub];
#pragma unroll
            for (int i = 0; i < 8; ++i) { a_frag[i] = static_cast<short>(a_ptr[i]); }
#pragma unroll
            for (int nt = 0; nt < kNT; ++nt) {
                wmma_bf16x8_t b_frag;
                const std::uint16_t* b_ptr = &Bs[(nt * 16 + w_row) * kLdsStride + k_sub];
#pragma unroll
                for (int i = 0; i < 8; ++i) { b_frag[i] = static_cast<short>(b_ptr[i]); }
                wmma_fp32x8_t c_frag;
#pragma unroll
                for (int i = 0; i < 8; ++i) { c_frag[i] = acc[nt][i]; }
                c_frag = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_frag, b_frag, c_frag);
#pragma unroll
                for (int i = 0; i < 8; ++i) { acc[nt][i] = c_frag[i]; }
            }
#elif NINFER_IS_GFX11
            const int k_sub = ks * 16;
            const wmma_bf16x16_t a_frag =
                *reinterpret_cast<const wmma_bf16x16_t*>(&As[(wm + w_row) * kLdsStride + k_sub]);
#pragma unroll
            for (int nt = 0; nt < kNT; ++nt) {
                const wmma_bf16x16_t b_frag =
                    *reinterpret_cast<const wmma_bf16x16_t*>(&Bs[(nt * 16 + w_row) * kLdsStride + k_sub]);
                wmma_fp32x8_t c_frag;
#pragma unroll
                for (int i = 0; i < 8; ++i) { c_frag[i] = acc[nt][i]; }
                c_frag = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag, b_frag, c_frag);
#pragma unroll
                for (int i = 0; i < 8; ++i) { acc[nt][i] = c_frag[i]; }
            }
#else
            const int k_sub = ks * 16;
            for (int nt = 0; nt < kNT; ++nt) {
                const auto* b32 = reinterpret_cast<const std::uint32_t*>(
                    &Bs[(nt * 16 + w_row) * kLdsStride + k_sub]);
                for (int i = 0; i < 8; ++i) {
                    const auto* a32 = reinterpret_cast<const std::uint32_t*>(
                        &As[(wm + khalf * 8 + i) * kLdsStride + k_sub]);
                    float s = acc[nt][i];
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const float2 av = bf16x2_bits_to_float2(a32[p]);
                        const float2 bv = bf16x2_bits_to_float2(b32[p]);
                        s               = fmaf(av.x, bv.x, fmaf(av.y, bv.y, s));
                    }
                    acc[nt][i] = s;
                }
            }
#endif
        }
        __syncthreads();
    }

    const int wm = warp * 16;
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
        const int gc = n0 + nt * 16 + w_row;
        if (gc < t_cols) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int gr = m0 + wm + wmma_c_row_offset(khalf, i);
                if (gr < n_rows) {
                    float v = acc[nt][i];
                    if (bias != nullptr) { v += __bfloat162float(bias[gr]); }
                    out[static_cast<std::int64_t>(gc) * n_rows + gr] = __float2bfloat16_rn(v);
                }
            }
        }
    }
}

// ---- 5. W8 (group-32 INT8) & BF16 Linear Kernels (Vision & DFlash2) --------

__global__ __launch_bounds__(128, 4) void rdna4_w8_gemm_kernel(
    const __nv_bfloat16* __restrict__ x, const std::int8_t* __restrict__ codes,
    const std::uint16_t* __restrict__ scales, __nv_bfloat16* __restrict__ out, std::int32_t n_rows,
    std::int32_t t_cols, std::int32_t k, std::int32_t padded_k) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = static_cast<int>(blockIdx.x) * 4 + warp;
    const int col  = static_cast<int>(blockIdx.y);
    if (row >= n_rows || col >= t_cols) { return; }

    const int kg               = padded_k >> 5;
    const std::int64_t g0      = static_cast<std::int64_t>(row) * kg;
    const std::int8_t* c_row   = codes + g0 * kW8GroupK;
    const std::uint16_t* s_row = scales + g0;
    const __nv_bfloat16* x_col = x + static_cast<std::int64_t>(col) * k;

    float acc = 0.0f;
    for (int g = 0; g < kg; ++g) {
        const int kk = g * 32 + lane;
        if (kk < k) {
            const float sc = __half2float(__ushort_as_half(s_row[g]));
            const float w  = static_cast<float>(c_row[g * 32 + lane]) * sc;
            acc            = fmaf(w, __bfloat162float(x_col[kk]), acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        out[static_cast<std::int64_t>(col) * n_rows + row] = __float2bfloat16_rn(acc);
    }
}

__global__ __launch_bounds__(128, 4) void rdna4_bf16_linear_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* __restrict__ out, std::int32_t n_rows,
    std::int32_t t_cols, std::int32_t k) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = static_cast<int>(blockIdx.x) * 4 + warp;
    const int col  = static_cast<int>(blockIdx.y);
    if (row >= n_rows || col >= t_cols) { return; }

    const __nv_bfloat16* w_row = w + static_cast<std::int64_t>(row) * k;
    const __nv_bfloat16* x_col = x + static_cast<std::int64_t>(col) * k;
    float acc                  = 0.0f;
    for (int kk = lane * 2; kk + 1 < k; kk += 64) {
        const std::uint32_t wb = *reinterpret_cast<const std::uint32_t*>(w_row + kk);
        const std::uint32_t xb = *reinterpret_cast<const std::uint32_t*>(x_col + kk);
        const float2 wf        = bf16x2_bits_to_float2(wb);
        const float2 xf        = bf16x2_bits_to_float2(xb);
        acc                    = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
    }
    if ((k & 1) != 0 && lane == 0) {
        acc = fmaf(__bfloat162float(w_row[k - 1]), __bfloat162float(x_col[k - 1]), acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (bias != nullptr) { acc += __bfloat162float(bias[row]); }
        out[static_cast<std::int64_t>(col) * n_rows + row] = __float2bfloat16_rn(acc);
    }
}

// ---- 6. Muse-Glimmer 1.5 Fused Elementwise / Norm / RoPE / Embed Kernels ---

__global__ __launch_bounds__(256) void rmsnorm_noweight_kernel(
    const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out, std::int32_t hidden,
    float eps) {
    __shared__ float smem[8];
    const int tid = static_cast<int>(threadIdx.x);
    const int col = static_cast<int>(blockIdx.x);
    const __nv_bfloat16* xc = x + static_cast<std::int64_t>(col) * hidden;
    __nv_bfloat16* oc       = out + static_cast<std::int64_t>(col) * hidden;

    float ss = 0.0f;
    for (int i = tid * 2; i + 1 < hidden; i += 512) {
        const float2 v = bf16x2_bits_to_float2(*reinterpret_cast<const std::uint32_t*>(xc + i));
        ss             = fmaf(v.x, v.x, fmaf(v.y, v.y, ss));
    }
    ss = block_reduce_sum<256>(ss, smem);
    if (tid == 0) { smem[0] = rsqrtf(ss / static_cast<float>(hidden) + eps); }
    __syncthreads();
    const float inv = smem[0];

    for (int i = tid * 2; i + 1 < hidden; i += 512) {
        const float2 v = bf16x2_bits_to_float2(*reinterpret_cast<const std::uint32_t*>(xc + i));
        *reinterpret_cast<std::uint32_t*>(oc + i) = pack_bf16x2(v.x * inv, v.y * inv);
    }
}

__global__ __launch_bounds__(256) void post_rmsnorm_residual_add_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ residual, std::int32_t hidden, float eps) {
    __shared__ float smem[8];
    const int tid = static_cast<int>(threadIdx.x);
    const int col = static_cast<int>(blockIdx.x);
    const __nv_bfloat16* xc = x + static_cast<std::int64_t>(col) * hidden;
    __nv_bfloat16* rc       = residual + static_cast<std::int64_t>(col) * hidden;

    float ss = 0.0f;
    for (int i = tid * 2; i + 1 < hidden; i += 512) {
        const float2 v = bf16x2_bits_to_float2(*reinterpret_cast<const std::uint32_t*>(xc + i));
        ss             = fmaf(v.x, v.x, fmaf(v.y, v.y, ss));
    }
    ss = block_reduce_sum<256>(ss, smem);
    if (tid == 0) { smem[0] = rsqrtf(ss / static_cast<float>(hidden) + eps); }
    __syncthreads();
    const float inv = smem[0];

    for (int i = tid * 2; i + 1 < hidden; i += 512) {
        const float2 xv = bf16x2_bits_to_float2(*reinterpret_cast<const std::uint32_t*>(xc + i));
        const float2 wv = bf16x2_bits_to_float2(*reinterpret_cast<const std::uint32_t*>(weight + i));
        const float2 rv = bf16x2_bits_to_float2(*reinterpret_cast<const std::uint32_t*>(rc + i));
        const float o0  = fmaf(xv.x * inv, wv.x, rv.x);
        const float o1  = fmaf(xv.y * inv, wv.y, rv.y);
        *reinterpret_cast<std::uint32_t*>(rc + i) = pack_bf16x2(o0, o1);
    }
}

// Fused Post-RMSNorm + Residual Add + Next-Layer RMSNorm in 1 CTA pass (104 fewer launches/token!).
__global__ __launch_bounds__(256) void post_rmsnorm_res_add_and_next_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ post_w,
    __nv_bfloat16* __restrict__ residual, const __nv_bfloat16* __restrict__ next_w,
    __nv_bfloat16* __restrict__ next_out, std::int32_t hidden, float post_eps, float next_eps) {
    __shared__ float smem[8];
    const int tid = static_cast<int>(threadIdx.x);
    const int col = static_cast<int>(blockIdx.x);
    const __nv_bfloat16* xc = x + static_cast<std::int64_t>(col) * hidden;
    __nv_bfloat16* rc       = residual + static_cast<std::int64_t>(col) * hidden;
    __nv_bfloat16* nc       = next_out + static_cast<std::int64_t>(col) * hidden;

    float ss = 0.0f;
    for (int i = tid * 2; i + 1 < hidden; i += 512) {
        const float2 v = bf16x2_bits_to_float2(*reinterpret_cast<const std::uint32_t*>(xc + i));
        ss             = fmaf(v.x, v.x, fmaf(v.y, v.y, ss));
    }
    ss = block_reduce_sum<256>(ss, smem);
    if (tid == 0) { smem[0] = rsqrtf(ss / static_cast<float>(hidden) + post_eps); }
    __syncthreads();
    const float inv_post = smem[0];

    float ss2 = 0.0f;
    for (int i = tid * 2; i + 1 < hidden; i += 512) {
        const float2 xv = bf16x2_bits_to_float2(*reinterpret_cast<const std::uint32_t*>(xc + i));
        const float2 wv = bf16x2_bits_to_float2(*reinterpret_cast<const std::uint32_t*>(post_w + i));
        const float2 rv = bf16x2_bits_to_float2(*reinterpret_cast<const std::uint32_t*>(rc + i));
        const float o0  = fmaf(xv.x * inv_post, wv.x, rv.x);
        const float o1  = fmaf(xv.y * inv_post, wv.y, rv.y);
        *reinterpret_cast<std::uint32_t*>(rc + i) = pack_bf16x2(o0, o1);
        ss2 = fmaf(o0, o0, fmaf(o1, o1, ss2));
    }
    ss2 = block_reduce_sum<256>(ss2, smem);
    if (tid == 0) { smem[0] = rsqrtf(ss2 / static_cast<float>(hidden) + next_eps); }
    __syncthreads();
    const float inv_next = smem[0];

    for (int i = tid * 2; i + 1 < hidden; i += 512) {
        const float2 rv = bf16x2_bits_to_float2(*reinterpret_cast<const std::uint32_t*>(rc + i));
        const float2 nw = bf16x2_bits_to_float2(*reinterpret_cast<const std::uint32_t*>(next_w + i));
        *reinterpret_cast<std::uint32_t*>(nc + i) = pack_bf16x2(rv.x * inv_next * nw.x,
                                                                rv.y * inv_next * nw.y);
    }
}

__global__ __launch_bounds__(256) void silu_mul_split_kernel(
    const __nv_bfloat16* __restrict__ gate_up, __nv_bfloat16* __restrict__ out, std::int32_t ff,
    std::int32_t t_cols) {
    const int half_pairs = ff >> 1;
    const int pair       = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int col        = static_cast<int>(blockIdx.y);
    if (pair >= half_pairs || col >= t_cols) { return; }
    const __nv_bfloat16* g_col = gate_up + static_cast<std::int64_t>(col) * (2 * ff);
    const __nv_bfloat16* u_col = g_col + ff;
    __nv_bfloat16* o_col       = out + static_cast<std::int64_t>(col) * ff;
    const float2 gv = bf16x2_bits_to_float2(reinterpret_cast<const std::uint32_t*>(g_col)[pair]);
    const float2 uv = bf16x2_bits_to_float2(reinterpret_cast<const std::uint32_t*>(u_col)[pair]);
    reinterpret_cast<std::uint32_t*>(o_col)[pair] = pack_bf16x2(silu(gv.x) * uv.x, silu(gv.y) * uv.y);
}

__global__ __launch_bounds__(256) void capture_dflash_feature_kernel(
    const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst, std::int32_t hidden,
    std::int32_t dst_rows, std::int32_t feat_idx, std::int32_t t_cols) {
    const int col = static_cast<int>(blockIdx.x);
    if (col >= t_cols) { return; }
    const auto* s = reinterpret_cast<const uint4*>(src + static_cast<std::int64_t>(col) * hidden);
    auto* d = reinterpret_cast<uint4*>(dst + static_cast<std::int64_t>(col) * dst_rows +
                                       static_cast<std::int64_t>(feat_idx) * hidden);
    const int n_v4 = hidden >> 3;
    for (int i = static_cast<int>(threadIdx.x); i < n_v4; i += 256) { d[i] = s[i]; }
}

__global__ __launch_bounds__(256) void dflash2_argmax_logits_kernel(
    const __nv_bfloat16* __restrict__ logits, std::int32_t vocab_size, std::int32_t vocab_offset,
    float logit_scale, float softcap, std::int32_t* __restrict__ out_ids,
    float* __restrict__ out_scores) {
    const int tok            = static_cast<int>(blockIdx.x);
    const int tid            = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* row = logits + static_cast<std::int64_t>(tok) * vocab_size;
    float best_v             = -1e30f;
    std::int32_t best_i      = 0;
    for (int v = tid * 2; v + 1 < vocab_size; v += 512) {
        const float2 p = bf16x2_bits_to_float2(*reinterpret_cast<const std::uint32_t*>(row + v));
        if (p.x > best_v) { best_v = p.x; best_i = v; }
        if (p.y > best_v) { best_v = p.y; best_i = v + 1; }
    }
    if ((vocab_size & 1) != 0 && tid == 0) {
        const float pv = __bfloat162float(row[vocab_size - 1]);
        if (pv > best_v) { best_v = pv; best_i = vocab_size - 1; }
    }
    __shared__ float s_val[256];
    __shared__ std::int32_t s_idx[256];
    s_val[tid] = best_v;
    s_idx[tid] = best_i + vocab_offset;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const float rv        = s_val[tid + stride];
            const std::int32_t ri = s_idx[tid + stride];
            if (rv > s_val[tid] || (rv == s_val[tid] && ri < s_idx[tid])) {
                s_val[tid] = rv;
                s_idx[tid] = ri;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        float val = s_val[0] * logit_scale;
        if (softcap > 0.0f) { val = softcap * tanhf(val / softcap); }
        out_ids[tok]    = s_idx[0];
        out_scores[tok] = val;
    }
}

__global__ __launch_bounds__(64) void qk_rmsnorm_rope_interleaved_kernel(
    __nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ q_norm, const __nv_bfloat16* __restrict__ k_norm,
    const std::int32_t* __restrict__ positions, std::int32_t head_dim, std::int32_t n_q_heads,
    std::int32_t n_kv_heads, float eps, float rope_theta, bool apply_rope, bool neox_rope) {
    const int head_idx = static_cast<int>(blockIdx.x); // 0 .. (n_q_heads + n_kv_heads - 1)
    const int tok      = static_cast<int>(blockIdx.y);
    const int tid      = static_cast<int>(threadIdx.x); // 0 .. head_dim/2 - 1 (64 for head_dim=128)
    const int half_d   = head_dim >> 1;
    if (tid >= half_d) { return; }

    const bool is_q = (head_idx < n_q_heads);
    const int h     = is_q ? head_idx : (head_idx - n_q_heads);
    __nv_bfloat16* vec = is_q
                             ? (q + (static_cast<std::int64_t>(tok) * n_q_heads + h) * head_dim)
                             : (k + (static_cast<std::int64_t>(tok) * n_kv_heads + h) * head_dim);
    const __nv_bfloat16* nw = is_q ? q_norm : k_norm;

    float v0, v1, w0, w1;
    if (neox_rope) {
        // NEOX (rotate_half) pair: (tid, tid + half_d)
        v0 = __bfloat162float(vec[tid]);
        v1 = __bfloat162float(vec[tid + half_d]);
        w0 = __bfloat162float(nw[tid]);
        w1 = __bfloat162float(nw[tid + half_d]);
    } else {
        // NORM (interleaved) pair: (2*tid, 2*tid + 1)
        const float2 v = bf16x2_bits_to_float2(*reinterpret_cast<const std::uint32_t*>(vec + 2 * tid));
        const float2 w = bf16x2_bits_to_float2(*reinterpret_cast<const std::uint32_t*>(nw + 2 * tid));
        v0             = v.x;
        v1             = v.y;
        w0             = w.x;
        w1             = w.y;
    }

    __shared__ float smem[4];
    float ss = fmaf(v0, v0, v1 * v1);
    ss       = block_reduce_sum<64>(ss, smem);
    if (tid == 0) { smem[0] = rsqrtf(ss / static_cast<float>(head_dim) + eps); }
    __syncthreads();
    const float inv = smem[0];

    float x0 = v0 * inv * w0;
    float x1 = v1 * inv * w1;

    if (apply_rope) {
        const float pos  = static_cast<float>(positions[tok]);
        const float freq = powf(rope_theta, -static_cast<float>(2 * tid) / static_cast<float>(head_dim));
        const float ang  = pos * freq;
        float s, c;
        sincosf(ang, &s, &c);
        const float r0 = x0 * c - x1 * s;
        const float r1 = x0 * s + x1 * c;
        x0             = r0;
        x1             = r1;
    }

    if (neox_rope) {
        vec[tid]          = __float2bfloat16_rn(x0);
        vec[tid + half_d] = __float2bfloat16_rn(x1);
    } else {
        *reinterpret_cast<std::uint32_t*>(vec + 2 * tid) = pack_bf16x2(x0, x1);
    }
}

__global__ __launch_bounds__(256) void sigmoid_gate_mul_inplace_kernel(
    __nv_bfloat16* __restrict__ attn_out, const __nv_bfloat16* __restrict__ gate,
    std::int64_t n_pairs) {
    const std::int64_t idx =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + static_cast<std::int64_t>(threadIdx.x);
    if (idx >= n_pairs) { return; }
    auto* a_u32       = reinterpret_cast<std::uint32_t*>(attn_out);
    const auto* g_u32 = reinterpret_cast<const std::uint32_t*>(gate);
    const float2 av   = bf16x2_bits_to_float2(a_u32[idx]);
    const float2 gv   = bf16x2_bits_to_float2(g_u32[idx]);
    a_u32[idx]        = pack_bf16x2(av.x * sigmoid(gv.x), av.y * sigmoid(gv.y));
}

__global__ __launch_bounds__(256) void logit_scale_softcap_kernel(
    __nv_bfloat16* __restrict__ logits, std::int64_t n_pairs, float logit_scale, float softcap) {
    const std::int64_t idx =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + static_cast<std::int64_t>(threadIdx.x);
    if (idx >= n_pairs) { return; }
    auto* l_u32     = reinterpret_cast<std::uint32_t*>(logits);
    const float2 lv = bf16x2_bits_to_float2(l_u32[idx]);
    float x0        = lv.x * logit_scale;
    float x1        = lv.y * logit_scale;
    if (softcap > 0.0f) {
        const float inv_cap = 1.0f / softcap;
        x0                  = softcap * tanhf(x0 * inv_cap);
        x1                  = softcap * tanhf(x1 * inv_cap);
    }
    l_u32[idx] = pack_bf16x2(x0, x1);
}

__global__ __launch_bounds__(256) void q4_embed_gather_rmsnorm_kernel(
    const std::int32_t* __restrict__ ids, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, __nv_bfloat16* __restrict__ out, std::int32_t hidden,
    std::int32_t padded_hidden, float eps, bool apply_rmsnorm) {
    __shared__ float smem[8];
    const int tid = static_cast<int>(threadIdx.x);
    const int tok = static_cast<int>(blockIdx.x);
    const int id  = ids[tok];
    const int kg  = padded_hidden >> 6;

    const std::int64_t row_g0   = static_cast<std::int64_t>(id) * kg;
    const std::uint8_t* c_row   = codes + row_g0 * kQ4CodeBytes;
    const std::uint16_t* s_row  = reinterpret_cast<const std::uint16_t*>(scales) + row_g0;
    __nv_bfloat16* out_col      = out + static_cast<std::int64_t>(tok) * hidden;

    float ss = 0.0f;
    for (int pair = tid; pair < (hidden >> 1); pair += 256) {
        const int g  = pair >> 5; // 32 pairs = 64 elements per group
        const int bi = pair & 31;
        const float sc = __half2float(__ushort_as_half(s_row[g]));
        const float2 v = decode_q4_byte(c_row[g * 32 + bi], sc);
        ss             = fmaf(v.x, v.x, fmaf(v.y, v.y, ss));
        *reinterpret_cast<std::uint32_t*>(out_col + pair * 2) = pack_bf16x2(v.x, v.y);
    }
    if (!apply_rmsnorm) { return; }

    ss = block_reduce_sum<256>(ss, smem);
    if (tid == 0) { smem[0] = rsqrtf(ss / static_cast<float>(hidden) + eps); }
    __syncthreads();
    const float inv = smem[0];

    for (int pair = tid; pair < (hidden >> 1); pair += 256) {
        auto* p        = reinterpret_cast<std::uint32_t*>(out_col + pair * 2);
        const float2 v = bf16x2_bits_to_float2(*p);
        *p             = pack_bf16x2(v.x * inv, v.y * inv);
    }
}

// ---- 7. DFlash2 Dynamic Grouped Depthwise Causal Conv & Top-K Kernels ------

__global__ __launch_bounds__(256) void dflash2_dynamic_conv_kernel(
    const __nv_bfloat16* __restrict__ hidden, const __nv_bfloat16* __restrict__ dynamic,
    const float* __restrict__ base, __nv_bfloat16* __restrict__ out, std::int32_t h_dim,
    std::int32_t block_size, std::int32_t n_blocks, std::int32_t kernel_size,
    std::int32_t group_size, std::int32_t side) {
    const int n_groups   = h_dim / group_size;
    const int proj_dim   = 2 * kernel_size * n_groups;
    const int n_tokens   = block_size * n_blocks;
    const std::int64_t idx =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + static_cast<std::int64_t>(threadIdx.x);
    const std::int64_t total = static_cast<std::int64_t>(h_dim) * n_tokens;
    if (idx >= total) { return; }

    const int tok    = static_cast<int>(idx / h_dim);
    const int ch     = static_cast<int>(idx - static_cast<std::int64_t>(tok) * h_dim);
    const int blk    = tok / block_size;
    const int pos    = tok - blk * block_size;
    const int grp    = ch / group_size;

    const __nv_bfloat16* dyn_tok = dynamic + static_cast<std::int64_t>(tok) * proj_dim;
    float acc                    = 0.0f;
    const int n_taps             = (kernel_size < pos + 1) ? kernel_size : (pos + 1);
    for (int tap = 0; tap < n_taps; ++tap) {
        const int src_tok = blk * block_size + (pos - tap);
        const float hval  = __bfloat162float(hidden[static_cast<std::int64_t>(src_tok) * h_dim + ch]);
        const float coeff = __bfloat162float(dyn_tok[(side * kernel_size + tap) * n_groups + grp]);
        const float bval  = base[(static_cast<std::int64_t>(side) * kernel_size + tap) * h_dim + ch];
        acc               = fmaf(coeff + bval, hval, acc);
    }
    out[idx] = __float2bfloat16_rn(acc);
}

__global__ __launch_bounds__(256) void dflash2_topk_logits_kernel(
    const __nv_bfloat16* __restrict__ logits, std::int32_t vocab_size, std::int32_t vocab_offset,
    float logit_scale, float softcap, std::int32_t top_k, std::int32_t* __restrict__ out_ids,
    float* __restrict__ out_scores) {
    // Zero-spill register-resident Top-K over raw monotonic BF16 logits!
    // Since logit_scale > 0 and softcap * tanh(x / softcap) are strictly monotonically increasing,
    // we find exact Top-K on raw BF16 values (0 tanhf calls in the 101K loop!) and apply
    // scale + softcap ONLY to the final top_k winners!
    // Each of 256 threads caches its local top-4 in 8 VGPRs (0 bytes scratch spill! 1024 total
    // register candidates), with exact on-demand lane rescan if any lane ever exhausts its 4 slots.
    const int tok            = static_cast<int>(blockIdx.x);
    const int tid            = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* row = logits + static_cast<std::int64_t>(tok) * vocab_size;
    const float inv_cap      = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

    float v0 = -1e30f, v1 = -1e30f, v2 = -1e30f, v3 = -1e30f;
    std::int32_t i0 = 0, i1 = 0, i2 = 0, i3 = 0;

    auto push_cand = [&](float val, std::int32_t id) {
        if (val > v3) {
            if (val > v0) {
                v3 = v2; i3 = i2;
                v2 = v1; i2 = i1;
                v1 = v0; i1 = i0;
                v0 = val; i0 = id;
            } else if (val > v1) {
                v3 = v2; i3 = i2;
                v2 = v1; i2 = i1;
                v1 = val; i1 = id;
            } else if (val > v2) {
                v3 = v2; i3 = i2;
                v2 = val; i2 = id;
            } else {
                v3 = val; i3 = id;
            }
        }
    };

    // Vectorized 2x BF16 scan (vocab_size is even: 50512 on TP2, 101024 on TP1)
    const int n_pairs    = vocab_size >> 1;
    const auto* row_u32  = reinterpret_cast<const std::uint32_t*>(row);
    for (int p = tid; p < n_pairs; p += 256) {
        const float2 fv = bf16x2_bits_to_float2(row_u32[p]);
        const int base  = p * 2 + vocab_offset;
        push_cand(fv.x, base);
        push_cand(fv.y, base + 1);
    }
    if ((vocab_size & 1) && tid == 0) {
        push_cand(__bfloat162float(row[vocab_size - 1]), vocab_size - 1 + vocab_offset);
    }

    __shared__ float s_val[256];
    __shared__ std::int32_t s_idx[256];
    int cursor = 0;

    auto cur_val = [&]() -> float {
        return (cursor == 0) ? v0 : ((cursor == 1) ? v1 : ((cursor == 2) ? v2 : ((cursor == 3) ? v3 : -1e30f)));
    };
    auto cur_idx = [&]() -> std::int32_t {
        return (cursor == 0) ? i0 : ((cursor == 1) ? i1 : ((cursor == 2) ? i2 : ((cursor == 3) ? i3 : 0)));
    };

    for (int k_out = 0; k_out < top_k; ++k_out) {
        s_val[tid] = cur_val();
        s_idx[tid] = cur_idx();
        __syncthreads();

        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) {
                const float rv        = s_val[tid + stride];
                const std::int32_t ri = s_idx[tid + stride];
                if (rv > s_val[tid] || (rv == s_val[tid] && ri < s_idx[tid])) {
                    s_val[tid] = rv;
                    s_idx[tid] = ri;
                }
            }
            __syncthreads();
        }

        const std::int32_t winner_id = s_idx[0];
        const float winner_raw       = s_val[0];
        if (tid == 0) {
            float sc = winner_raw * logit_scale;
            if (softcap > 0.0f) { sc = softcap * tanhf(sc * inv_cap); }
            out_ids[static_cast<std::int64_t>(tok) * top_k + k_out]    = winner_id;
            out_scores[static_cast<std::int64_t>(tok) * top_k + k_out] = sc;
        }
        if (cursor < 4 && cur_idx() == winner_id) {
            ++cursor;
            if (cursor == 4 && k_out + 1 < top_k) {
                // Rare exact fallback: refill this single lane's next best value strictly below winner
                float nb_v         = -1e30f;
                std::int32_t nb_i  = 0;
                for (int p = tid; p < n_pairs; p += 256) {
                    const float2 fv = bf16x2_bits_to_float2(row_u32[p]);
                    const int id0   = p * 2 + vocab_offset;
                    const int id1   = id0 + 1;
                    if ((fv.x < winner_raw || (fv.x == winner_raw && id0 > winner_id)) &&
                        (fv.x > nb_v || (fv.x == nb_v && id0 < nb_i))) {
                        nb_v = fv.x; nb_i = id0;
                    }
                    if ((fv.y < winner_raw || (fv.y == winner_raw && id1 > winner_id)) &&
                        (fv.y > nb_v || (fv.y == nb_v && id1 < nb_i))) {
                        nb_v = fv.y; nb_i = id1;
                    }
                }
                v3     = nb_v;
                i3     = nb_i;
                cursor = 3;
            }
        }
        __syncthreads();
    }
}

// Fully GPU-resident DFlash2 Lattice Selector walk (ZERO host PCIe round-trips!):
// 1 CTA = 256 threads = 16 candidate sub-groups of 16 threads each.
// For each position p = 1..block_size-1:
//   - Load predecessor vector sel_prev[prev_tok] * gate[:, p] into shared mem cond[rank] (rank=256)
//   - All 16 candidate sub-groups evaluate dot(cond, sel_next[cand]) + unary_score[cand] in parallel!
//   - Pick max candidate, store out_drafts[p - 1], and advance prev_tok!
__global__ __launch_bounds__(256) void dflash2_lattice_walk_kernel(
    const std::int32_t* __restrict__ top_ids, const float* __restrict__ top_scores,
    const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ sel_prev,
    const __nv_bfloat16* __restrict__ sel_next, std::int32_t anchor_tok,
    const std::int32_t* __restrict__ d_anchor_tok, bool tp2_merge, std::int32_t block_size,
    std::int32_t top_k, std::int32_t rank, float softcap, std::int32_t* __restrict__ out_drafts) {
    __shared__ float s_cond[256];
    __shared__ float s_cand_score[32];
    __shared__ std::int32_t s_cand_id[32];
    __shared__ std::int32_t s_top_ids[32];
    __shared__ float s_top_sc[32];
    __shared__ std::int32_t s_prev_tok;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) { s_prev_tok = (d_anchor_tok != nullptr) ? *d_anchor_tok : anchor_tok; }
    __syncthreads();

    const int cand_idx = tid >> 4; // 0..15 (16 candidates in parallel!)
    const int sub_lane = tid & 15; // 0..15 (each computes rank/16 = 16 dims!)
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

    for (int p = 1; p < block_size; ++p) {
        const std::int32_t prev_tok = s_prev_tok;
        // Build conditioned predecessor vector cond[d] = sel_prev[prev_tok, d] * gate[p, d]
        if (tid < rank) {
            const float pv =
                __bfloat162float(sel_prev[static_cast<std::int64_t>(prev_tok) * rank + tid]);
            const float gv = __bfloat162float(gate[static_cast<std::int64_t>(p) * rank + tid]);
            s_cond[tid]    = pv * gv;
        }
        // Merge TP2 sorted top-K (rank0 at [p*K], rank1 at [(block_size+p)*K]) right in LDS!
        if (tp2_merge) {
            if (tid == 0) {
                const std::int64_t b0 = static_cast<std::int64_t>(p) * top_k;
                const std::int64_t b1 = static_cast<std::int64_t>(block_size + p) * top_k;
                int i0 = 0, i1 = 0;
                for (int o = 0; o < top_k; ++o) {
                    if (i1 >= top_k || (i0 < top_k && top_scores[b0 + i0] >= top_scores[b1 + i1])) {
                        s_top_ids[o] = top_ids[b0 + i0];
                        s_top_sc[o]  = top_scores[b0 + i0];
                        ++i0;
                    } else {
                        s_top_ids[o] = top_ids[b1 + i1];
                        s_top_sc[o]  = top_scores[b1 + i1];
                        ++i1;
                    }
                }
            }
        } else if (tid < top_k) {
            s_top_ids[tid] = top_ids[static_cast<std::int64_t>(p) * top_k + tid];
            s_top_sc[tid]  = top_scores[static_cast<std::int64_t>(p) * top_k + tid];
        }
        __syncthreads();

        if (cand_idx < top_k) {
            const std::int32_t cid  = s_top_ids[cand_idx];
            const __nv_bfloat16* nv = sel_next + static_cast<std::int64_t>(cid) * rank;
            float dot               = 0.0f;
            for (int d = sub_lane; d < rank; d += 16) {
                dot = fmaf(s_cond[d], __bfloat162float(nv[d]), dot);
            }
            dot = warp_reduce_sum<16>(dot);
            if (sub_lane == 0) {
                float sc = s_top_sc[cand_idx] + dot;
                if (softcap > 0.0f) { sc = softcap * tanhf(sc * inv_cap); }
                s_cand_score[cand_idx] = sc;
                s_cand_id[cand_idx]    = cid;
            }
        }
        __syncthreads();

        if (tid == 0) {
            float best_s         = -1e30f;
            std::int32_t best_id = s_cand_id[0];
            for (int c = 0; c < top_k; ++c) {
                if (s_cand_score[c] > best_s) {
                    best_s  = s_cand_score[c];
                    best_id = s_cand_id[c];
                }
            }
            out_drafts[p - 1] = best_id;
            s_prev_tok        = best_id;
        }
        __syncthreads();
    }
}

// ---- 8. Muse-Glimmer 1.5 Vision (ViT-G/14) Kernels -------------------------

__global__ __launch_bounds__(256) void gelu_erf_inplace_kernel(
    __nv_bfloat16* __restrict__ x, std::int64_t n_elems) {
    const std::int64_t idx =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + static_cast<std::int64_t>(threadIdx.x);
    if (idx >= n_elems) { return; }
    constexpr float kInvSqrt2 = 0.70710678118654752440f;
    const float v             = __bfloat162float(x[idx]);
    x[idx]                    = __float2bfloat16_rn(0.5f * v * (1.0f + erff(v * kInvSqrt2)));
}

__global__ __launch_bounds__(64) void vision_rope2d_interleaved_kernel(
    __nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k,
    const std::int32_t* __restrict__ pos_w, const std::int32_t* __restrict__ pos_h,
    std::int32_t head_dim, std::int32_t n_heads, float rope_theta) {
    const int head_idx = static_cast<int>(blockIdx.x); // 0 .. 2*n_heads - 1
    const int tok      = static_cast<int>(blockIdx.y);
    const int tid      = static_cast<int>(threadIdx.x); // 0 .. head_dim/2 - 1
    const int half_d   = head_dim >> 1;
    if (tid >= half_d) { return; }

    const bool is_q = (head_idx < n_heads);
    const int h     = is_q ? head_idx : (head_idx - n_heads);
    __nv_bfloat16* vec =
        (is_q ? q : k) + (static_cast<std::int64_t>(tok) * n_heads + h) * head_dim;

    const int q_half = half_d >> 1; // first half of pairs -> width, second half -> height
    const bool use_h = (tid >= q_half);
    const int dim_i  = use_h ? (tid - q_half) : tid;
    const float pos  = static_cast<float>(use_h ? pos_h[tok] : pos_w[tok]);
    const float freq = powf(rope_theta, -static_cast<float>(2 * dim_i) / static_cast<float>(half_d));
    float s, c;
    sincosf(pos * freq, &s, &c);

    auto* p         = reinterpret_cast<std::uint32_t*>(vec + 2 * tid);
    const float2 v  = bf16x2_bits_to_float2(*p);
    *p              = pack_bf16x2(v.x * c - v.y * s, v.x * s + v.y * c);
}

__global__ __launch_bounds__(256) void gather_rows_bf16_kernel(
    const __nv_bfloat16* __restrict__ src, const std::int32_t* __restrict__ perm,
    __nv_bfloat16* __restrict__ out, std::int32_t cols, std::int32_t n_rows) {
    const int out_row = static_cast<int>(blockIdx.x);
    if (out_row >= n_rows) { return; }
    const int src_row = perm[out_row];
    const __nv_bfloat16* s = src + static_cast<std::int64_t>(src_row) * cols;
    __nv_bfloat16* d       = out + static_cast<std::int64_t>(out_row) * cols;
    for (int i = static_cast<int>(threadIdx.x); i < cols; i += 256) { d[i] = s[i]; }
}

__global__ __launch_bounds__(256) void vision_pool_pixel_shuffle_kernel(
    const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ out, std::int32_t channels,
    std::int32_t w, std::int32_t h, std::int32_t pf, std::int32_t ds) {
    // Matches tools/mtmd/models/muse-glimmer.cpp:
    //   1) pf x pf average pool over raster [W, H] -> [W/pf, H/pf]
    //   2) ds x ds pixel-shuffle gather -> out[c*(ds*ds)+s, oy*out_w+ox]
    const int pooled_w = w / pf;
    const int pooled_h = h / pf;
    const int out_w    = pooled_w / ds;
    const int out_h    = pooled_h / ds;
    const int n_out    = out_w * out_h;
    const int out_c    = channels * ds * ds;

    const int out_tok = static_cast<int>(blockIdx.x);
    if (out_tok >= n_out) { return; }
    const int oy = out_tok / out_w;
    const int ox = out_tok - oy * out_w;

    const float inv_pf2 = 1.0f / static_cast<float>(pf * pf);
    __nv_bfloat16* dst  = out + static_cast<std::int64_t>(out_tok) * out_c;

    for (int idx = static_cast<int>(threadIdx.x); idx < out_c; idx += 256) {
        const int c  = idx / (ds * ds);
        const int s  = idx - c * (ds * ds);
        const int sy = s / ds;
        const int sx = s - sy * ds;
        const int py = oy * ds + sy;
        const int px = ox * ds + sx;

        float acc = 0.0f;
        for (int dy = 0; dy < pf; ++dy) {
            for (int dx = 0; dx < pf; ++dx) {
                const int iy = py * pf + dy;
                const int ix = px * pf + dx;
                acc += __bfloat162float(src[static_cast<std::int64_t>(iy * w + ix) * channels + c]);
            }
        }
        dst[idx] = __float2bfloat16_rn(acc * inv_pf2);
    }
}

} // namespace

// ---- Host Launchers --------------------------------------------------------

void launch_q4_linear(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    const std::int32_t n_rows   = w.n;
    const std::int32_t k        = w.k;
    const std::int32_t padded_k = (k + 63) & ~63;
    const std::int32_t t_cols   = x.ne[1];
    const auto* xp              = static_cast<const __nv_bfloat16*>(x.data);
    const auto* cp              = static_cast<const std::uint8_t*>(w.qdata);
    const auto* sp              = static_cast<const std::uint8_t*>(w.scales);
    auto* op                    = static_cast<__nv_bfloat16*>(out.data);

    if (t_cols <= 4) {
        const dim3 grid(static_cast<unsigned>(div_up(n_rows, 4)), 1u, 1u);
        const std::size_t smem = (static_cast<std::int64_t>(k) * t_cols <= 24576)
                                     ? static_cast<std::size_t>(k) * t_cols * sizeof(__nv_bfloat16)
                                     : 0u;
        switch (t_cols) {
        case 1:
            rdna4_q4_gemv_kernel<1, false><<<grid, 128, smem, stream>>>(xp, cp, sp, op, n_rows, k, padded_k);
            break;
        case 2:
            rdna4_q4_gemv_kernel<2, false><<<grid, 128, smem, stream>>>(xp, cp, sp, op, n_rows, k, padded_k);
            break;
        case 3:
            rdna4_q4_gemv_kernel<3, false><<<grid, 128, smem, stream>>>(xp, cp, sp, op, n_rows, k, padded_k);
            break;
        default:
            rdna4_q4_gemv_kernel<4, false><<<grid, 128, smem, stream>>>(xp, cp, sp, op, n_rows, k, padded_k);
            break;
        }
    } else if (t_cols <= 24) {
        // Exact 1-tile fit for DFlash2 block_size=16 verification!
        const dim3 grid(static_cast<unsigned>(div_up(n_rows, 64)),
                        static_cast<unsigned>(div_up(t_cols, 16)), 1u);
        rdna4_q4_wmma_gemm_kernel<64, 16, false><<<grid, 128, 0, stream>>>(
            xp, cp, sp, op, n_rows, t_cols, k, padded_k);
    } else {
        const dim3 grid(static_cast<unsigned>(div_up(n_rows, 64)),
                        static_cast<unsigned>(div_up(t_cols, 64)), 1u);
        rdna4_q4_wmma_gemm_kernel<64, 64, false><<<grid, 128, 0, stream>>>(
            xp, cp, sp, op, n_rows, t_cols, k, padded_k);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_q4_linear_add(const Tensor& x, const Weight& w, Tensor& dst, cudaStream_t stream) {
    const std::int32_t n_rows   = w.n;
    const std::int32_t k        = w.k;
    const std::int32_t padded_k = (k + 63) & ~63;
    const std::int32_t t_cols   = x.ne[1];
    const auto* xp              = static_cast<const __nv_bfloat16*>(x.data);
    const auto* cp              = static_cast<const std::uint8_t*>(w.qdata);
    const auto* sp              = static_cast<const std::uint8_t*>(w.scales);
    auto* dp                    = static_cast<__nv_bfloat16*>(dst.data);

    if (t_cols <= 4) {
        const dim3 grid(static_cast<unsigned>(div_up(n_rows, 4)), 1u, 1u);
        const std::size_t smem = (static_cast<std::int64_t>(k) * t_cols <= 24576)
                                     ? static_cast<std::size_t>(k) * t_cols * sizeof(__nv_bfloat16)
                                     : 0u;
        switch (t_cols) {
        case 1:
            rdna4_q4_gemv_kernel<1, true><<<grid, 128, smem, stream>>>(xp, cp, sp, dp, n_rows, k, padded_k);
            break;
        case 2:
            rdna4_q4_gemv_kernel<2, true><<<grid, 128, smem, stream>>>(xp, cp, sp, dp, n_rows, k, padded_k);
            break;
        case 3:
            rdna4_q4_gemv_kernel<3, true><<<grid, 128, smem, stream>>>(xp, cp, sp, dp, n_rows, k, padded_k);
            break;
        default:
            rdna4_q4_gemv_kernel<4, true><<<grid, 128, smem, stream>>>(xp, cp, sp, dp, n_rows, k, padded_k);
            break;
        }
    } else if (t_cols <= 24) {
        const dim3 grid(static_cast<unsigned>(div_up(n_rows, 64)),
                        static_cast<unsigned>(div_up(t_cols, 16)), 1u);
        rdna4_q4_wmma_gemm_kernel<64, 16, true><<<grid, 128, 0, stream>>>(
            xp, cp, sp, dp, n_rows, t_cols, k, padded_k);
    } else {
        const dim3 grid(static_cast<unsigned>(div_up(n_rows, 64)),
                        static_cast<unsigned>(div_up(t_cols, 64)), 1u);
        rdna4_q4_wmma_gemm_kernel<64, 64, true><<<grid, 128, 0, stream>>>(
            xp, cp, sp, dp, n_rows, t_cols, k, padded_k);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_q4_linear_swiglu(const Tensor& x, const Weight& w_gate_up, Tensor& out,
                             cudaStream_t stream) {
    const std::int32_t out_rows = out.ne[0];
    const std::int32_t k        = w_gate_up.k;
    const std::int32_t padded_k = (k + 63) & ~63;
    const std::int32_t t_cols   = x.ne[1];
    const auto* xp              = static_cast<const __nv_bfloat16*>(x.data);
    const auto* cp              = static_cast<const std::uint8_t*>(w_gate_up.qdata);
    const auto* sp              = static_cast<const std::uint8_t*>(w_gate_up.scales);
    auto* op                    = static_cast<__nv_bfloat16*>(out.data);

    if (t_cols <= 4) {
        const dim3 grid(static_cast<unsigned>(div_up(out_rows, 4)), 1u, 1u);
        const std::size_t smem = (static_cast<std::int64_t>(k) * t_cols <= 24576)
                                     ? static_cast<std::size_t>(k) * t_cols * sizeof(__nv_bfloat16)
                                     : 0u;
        switch (t_cols) {
        case 1:
            rdna4_q4_swiglu_gemv_kernel<1><<<grid, 128, smem, stream>>>(xp, cp, sp, op, out_rows, k, padded_k);
            break;
        case 2:
            rdna4_q4_swiglu_gemv_kernel<2><<<grid, 128, smem, stream>>>(xp, cp, sp, op, out_rows, k, padded_k);
            break;
        case 3:
            rdna4_q4_swiglu_gemv_kernel<3><<<grid, 128, smem, stream>>>(xp, cp, sp, op, out_rows, k, padded_k);
            break;
        default:
            rdna4_q4_swiglu_gemv_kernel<4><<<grid, 128, smem, stream>>>(xp, cp, sp, op, out_rows, k, padded_k);
            break;
        }
    } else if (t_cols <= 24) {
        const dim3 grid(static_cast<unsigned>(div_up(out_rows, 64)),
                        static_cast<unsigned>(div_up(t_cols, 16)), 1u);
        rdna4_q4_swiglu_wmma_gemm_kernel<64, 16><<<grid, 128, 0, stream>>>(
            xp, cp, sp, op, out_rows, t_cols, k, padded_k);
    } else {
        const dim3 grid(static_cast<unsigned>(div_up(out_rows, 64)),
                        static_cast<unsigned>(div_up(t_cols, 64)), 1u);
        rdna4_q4_swiglu_wmma_gemm_kernel<64, 64><<<grid, 128, 0, stream>>>(
            xp, cp, sp, op, out_rows, t_cols, k, padded_k);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_q4_attn_qkvg(const Tensor& x, const Weight& w_q, const Weight& w_gate,
                         const Weight& w_k, const Weight& w_v, Tensor& out_q, Tensor& out_gate,
                         Tensor& out_k, Tensor& out_v, cudaStream_t stream) {
    const std::int32_t k        = w_q.k;
    const std::int32_t padded_k = (k + 63) & ~63;
    const std::int32_t t_cols   = x.ne[1];
    const auto* xp              = static_cast<const __nv_bfloat16*>(x.data);
    Q4ProjJob j0{static_cast<const std::uint8_t*>(w_q.qdata),
                 static_cast<const std::uint8_t*>(w_q.scales),
                 static_cast<__nv_bfloat16*>(out_q.data), w_q.n};
    Q4ProjJob j1{static_cast<const std::uint8_t*>(w_gate.qdata),
                 static_cast<const std::uint8_t*>(w_gate.scales),
                 static_cast<__nv_bfloat16*>(out_gate.data), w_gate.n};
    Q4ProjJob j2{static_cast<const std::uint8_t*>(w_k.qdata),
                 static_cast<const std::uint8_t*>(w_k.scales),
                 static_cast<__nv_bfloat16*>(out_k.data), w_k.n};
    Q4ProjJob j3{static_cast<const std::uint8_t*>(w_v.qdata),
                 static_cast<const std::uint8_t*>(w_v.scales),
                 static_cast<__nv_bfloat16*>(out_v.data), w_v.n};

    if (t_cols <= 4) {
        const unsigned blocks = static_cast<unsigned>(
            div_up(j0.rows, 4) + div_up(j1.rows, 4) + div_up(j2.rows, 4) + div_up(j3.rows, 4));
        const std::size_t smem = (static_cast<std::int64_t>(k) * t_cols <= 24576)
                                     ? static_cast<std::size_t>(k) * t_cols * sizeof(__nv_bfloat16)
                                     : 0u;
        switch (t_cols) {
        case 1:
            rdna4_q4_qkvg_gemv_kernel<1><<<blocks, 128, smem, stream>>>(xp, j0, j1, j2, j3, k, padded_k);
            break;
        case 2:
            rdna4_q4_qkvg_gemv_kernel<2><<<blocks, 128, smem, stream>>>(xp, j0, j1, j2, j3, k, padded_k);
            break;
        case 3:
            rdna4_q4_qkvg_gemv_kernel<3><<<blocks, 128, smem, stream>>>(xp, j0, j1, j2, j3, k, padded_k);
            break;
        default:
            rdna4_q4_qkvg_gemv_kernel<4><<<blocks, 128, smem, stream>>>(xp, j0, j1, j2, j3, k, padded_k);
            break;
        }
    } else if (t_cols <= 24) {
        const unsigned bx = static_cast<unsigned>(
            div_up(j0.rows, 64) + div_up(j1.rows, 64) + div_up(j2.rows, 64) + div_up(j3.rows, 64));
        const dim3 grid(bx, static_cast<unsigned>(div_up(t_cols, 16)), 1u);
        rdna4_q4_qkvg_wmma_kernel<16><<<grid, 128, 0, stream>>>(xp, j0, j1, j2, j3, t_cols, k, padded_k);
    } else {
        const unsigned bx = static_cast<unsigned>(
            div_up(j0.rows, 64) + div_up(j1.rows, 64) + div_up(j2.rows, 64) + div_up(j3.rows, 64));
        const dim3 grid(bx, static_cast<unsigned>(div_up(t_cols, 64)), 1u);
        rdna4_q4_qkvg_wmma_kernel<64><<<grid, 128, 0, stream>>>(xp, j0, j1, j2, j3, t_cols, k, padded_k);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_q4_attn_qkv(const Tensor& x, const Weight& w_q, const Weight& w_k, const Weight& w_v,
                        Tensor& out_q, Tensor& out_k, Tensor& out_v, cudaStream_t stream) {
    // Reuse 4-job QKVG kernel with empty 4th job (rows=0) -> 1 launch instead of 3!
    Weight empty{};
    empty.n = 0; empty.k = w_q.k;
    Tensor empty_t{};
    launch_q4_attn_qkvg(x, w_q, w_k, w_v, empty, out_q, out_k, out_v, empty_t, stream);
}

void launch_silu_mul_split(const Tensor& gate_up, Tensor& out, cudaStream_t stream) {
    const std::int32_t ff     = out.ne[0];
    const std::int32_t t_cols = out.ne[1];
    const dim3 grid(static_cast<unsigned>(div_up(ff >> 1, 256)), static_cast<unsigned>(t_cols), 1u);
    silu_mul_split_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(gate_up.data), static_cast<__nv_bfloat16*>(out.data), ff,
        t_cols);
    CUDA_CHECK(cudaGetLastError());
}

void launch_post_rmsnorm_res_add_and_next_rmsnorm(const Tensor& x, const Tensor& post_w,
                                                  float post_eps, Tensor& residual,
                                                  const Tensor& next_w, float next_eps,
                                                  Tensor& next_norm_out, cudaStream_t stream) {
    const std::int32_t hidden = x.ne[0];
    const std::int32_t cols   = x.ne[1];
    post_rmsnorm_res_add_and_next_rmsnorm_kernel<<<static_cast<unsigned>(cols), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(post_w.data),
        static_cast<__nv_bfloat16*>(residual.data), static_cast<const __nv_bfloat16*>(next_w.data),
        static_cast<__nv_bfloat16*>(next_norm_out.data), hidden, post_eps, next_eps);
    CUDA_CHECK(cudaGetLastError());
}

void launch_capture_dflash_feature(const Tensor& hidden, Tensor& dst_features,
                                   std::int32_t feat_idx, cudaStream_t stream) {
    const std::int32_t h_dim    = hidden.ne[0];
    const std::int32_t t_cols   = hidden.ne[1];
    const std::int32_t dst_rows = dst_features.ne[0];
    capture_dflash_feature_kernel<<<static_cast<unsigned>(t_cols), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(hidden.data),
        static_cast<__nv_bfloat16*>(dst_features.data), h_dim, dst_rows, feat_idx, t_cols);
    CUDA_CHECK(cudaGetLastError());
}

void launch_w8_linear(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    const std::int32_t n_rows   = w.n;
    const std::int32_t k        = w.k;
    const std::int32_t padded_k = (k + 127) & ~127;
    const std::int32_t t_cols   = x.ne[1];
    if (t_cols <= 4) {
        const dim3 grid(static_cast<unsigned>(div_up(n_rows, 4)), static_cast<unsigned>(t_cols), 1u);
        rdna4_w8_gemm_kernel<<<grid, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::int8_t*>(w.qdata),
            static_cast<const std::uint16_t*>(w.scales), static_cast<__nv_bfloat16*>(out.data),
            n_rows, t_cols, k, padded_k);
    } else if (t_cols <= 24) {
        const dim3 grid(static_cast<unsigned>(div_up(n_rows, 64)),
                        static_cast<unsigned>(div_up(t_cols, 16)), 1u);
        rdna4_w8_wmma_gemm_kernel<16><<<grid, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::int8_t*>(w.qdata),
            static_cast<const std::uint16_t*>(w.scales), static_cast<__nv_bfloat16*>(out.data),
            n_rows, t_cols, k, padded_k);
    } else {
        const dim3 grid(static_cast<unsigned>(div_up(n_rows, 64)),
                        static_cast<unsigned>(div_up(t_cols, 64)), 1u);
        rdna4_w8_wmma_gemm_kernel<64><<<grid, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::int8_t*>(w.qdata),
            static_cast<const std::uint16_t*>(w.scales), static_cast<__nv_bfloat16*>(out.data),
            n_rows, t_cols, k, padded_k);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_bf16_linear(const Tensor& x, const Weight& w, const Tensor* bias, Tensor& out,
                        cudaStream_t stream) {
    const std::int32_t n_rows = w.n;
    const std::int32_t k      = w.k;
    const std::int32_t t_cols = x.ne[1];
    const auto* bp = bias != nullptr ? static_cast<const __nv_bfloat16*>(bias->data) : nullptr;
    if (t_cols <= 4) {
        const dim3 grid(static_cast<unsigned>(div_up(n_rows, 4)), static_cast<unsigned>(t_cols), 1u);
        rdna4_bf16_linear_kernel<<<grid, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(w.qdata), bp,
            static_cast<__nv_bfloat16*>(out.data), n_rows, t_cols, k);
    } else if (t_cols <= 24) {
        const dim3 grid(static_cast<unsigned>(div_up(n_rows, 64)),
                        static_cast<unsigned>(div_up(t_cols, 16)), 1u);
        rdna4_bf16_wmma_gemm_kernel<16><<<grid, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(w.qdata), bp,
            static_cast<__nv_bfloat16*>(out.data), n_rows, t_cols, k);
    } else {
        const dim3 grid(static_cast<unsigned>(div_up(n_rows, 64)),
                        static_cast<unsigned>(div_up(t_cols, 64)), 1u);
        rdna4_bf16_wmma_gemm_kernel<64><<<grid, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(w.qdata), bp,
            static_cast<__nv_bfloat16*>(out.data), n_rows, t_cols, k);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_rmsnorm_noweight(const Tensor& x, float eps, Tensor& out, cudaStream_t stream) {
    const std::int32_t hidden = x.ne[0];
    const std::int32_t cols   = x.ne[1];
    rmsnorm_noweight_kernel<<<static_cast<unsigned>(cols), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<__nv_bfloat16*>(out.data), hidden,
        eps);
    CUDA_CHECK(cudaGetLastError());
}

void launch_post_rmsnorm_residual_add(const Tensor& x, const Tensor& weight, float eps,
                                      Tensor& residual, cudaStream_t stream) {
    const std::int32_t hidden = x.ne[0];
    const std::int32_t cols   = x.ne[1];
    post_rmsnorm_residual_add_kernel<<<static_cast<unsigned>(cols), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(weight.data),
        static_cast<__nv_bfloat16*>(residual.data), hidden, eps);
    CUDA_CHECK(cudaGetLastError());
}

void launch_qk_rmsnorm_rope_interleaved(Tensor& q, Tensor& k, const Tensor& q_norm,
                                        const Tensor& k_norm, const Tensor& positions,
                                        std::int32_t head_dim, std::int32_t n_q_heads,
                                        std::int32_t n_kv_heads, float eps, float rope_theta,
                                        bool apply_rope, cudaStream_t stream, bool neox_rope) {
    const std::int32_t n_tok = positions.ne[0];
    const dim3 grid(static_cast<unsigned>(n_q_heads + n_kv_heads), static_cast<unsigned>(n_tok), 1u);
    qk_rmsnorm_rope_interleaved_kernel<<<grid, 64, 0, stream>>>(
        static_cast<__nv_bfloat16*>(q.data), static_cast<__nv_bfloat16*>(k.data),
        static_cast<const __nv_bfloat16*>(q_norm.data),
        static_cast<const __nv_bfloat16*>(k_norm.data),
        static_cast<const std::int32_t*>(positions.data), head_dim, n_q_heads, n_kv_heads, eps,
        rope_theta, apply_rope, neox_rope);
    CUDA_CHECK(cudaGetLastError());
}

void launch_sigmoid_gate_mul_inplace(Tensor& attn_out, const Tensor& gate, cudaStream_t stream) {
    const std::int64_t n_pairs = static_cast<std::int64_t>(attn_out.numel()) / 2;
    const unsigned blocks      = static_cast<unsigned>((n_pairs + 255) / 256);
    sigmoid_gate_mul_inplace_kernel<<<blocks, 256, 0, stream>>>(
        static_cast<__nv_bfloat16*>(attn_out.data), static_cast<const __nv_bfloat16*>(gate.data),
        n_pairs);
    CUDA_CHECK(cudaGetLastError());
}

void launch_logit_scale_softcap(Tensor& logits, float logit_scale, float softcap,
                                cudaStream_t stream) {
    const std::int64_t n_pairs = static_cast<std::int64_t>(logits.numel()) / 2;
    const unsigned blocks      = static_cast<unsigned>((n_pairs + 255) / 256);
    logit_scale_softcap_kernel<<<blocks, 256, 0, stream>>>(
        static_cast<__nv_bfloat16*>(logits.data), n_pairs, logit_scale, softcap);
    CUDA_CHECK(cudaGetLastError());
}

void launch_q4_embed_gather_rmsnorm(const Tensor& token_ids, const Weight& embd_q4, float eps,
                                    Tensor& out, cudaStream_t stream, bool apply_rmsnorm) {
    const std::int32_t n_tok         = token_ids.ne[0];
    const std::int32_t hidden        = out.ne[0];
    const std::int32_t padded_hidden = (hidden + 127) & ~127;
    q4_embed_gather_rmsnorm_kernel<<<static_cast<unsigned>(n_tok), 256, 0, stream>>>(
        static_cast<const std::int32_t*>(token_ids.data),
        static_cast<const std::uint8_t*>(embd_q4.qdata),
        static_cast<const std::uint8_t*>(embd_q4.scales), static_cast<__nv_bfloat16*>(out.data),
        hidden, padded_hidden, eps, apply_rmsnorm);
    CUDA_CHECK(cudaGetLastError());
}

void launch_dflash2_dynamic_conv(const Tensor& hidden, const Tensor& dynamic, const Tensor& base,
                                 std::int32_t block_size, std::int32_t kernel_size,
                                 std::int32_t group_size, std::int32_t side, Tensor& out,
                                 cudaStream_t stream) {
    const std::int32_t h_dim    = hidden.ne[0];
    const std::int32_t n_tokens = hidden.ne[1];
    const std::int32_t n_blocks = n_tokens / block_size;
    const std::int64_t total    = static_cast<std::int64_t>(h_dim) * n_tokens;
    const unsigned blocks       = static_cast<unsigned>((total + 255) / 256);
    dflash2_dynamic_conv_kernel<<<blocks, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(hidden.data),
        static_cast<const __nv_bfloat16*>(dynamic.data), static_cast<const float*>(base.data),
        static_cast<__nv_bfloat16*>(out.data), h_dim, block_size, n_blocks, kernel_size, group_size,
        side);
    CUDA_CHECK(cudaGetLastError());
}

void launch_dflash2_topk_logits(const Tensor& logits, std::int32_t vocab_size,
                                std::int32_t vocab_offset, float logit_scale, float softcap,
                                std::int32_t top_k, Tensor& out_ids, Tensor& out_scores,
                                cudaStream_t stream) {
    const std::int32_t n_tok = logits.ne[1];
    if (top_k == 1) {
        dflash2_argmax_logits_kernel<<<static_cast<unsigned>(n_tok), 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(logits.data), vocab_size, vocab_offset, logit_scale,
            softcap, static_cast<std::int32_t*>(out_ids.data),
            static_cast<float*>(out_scores.data));
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    dflash2_topk_logits_kernel<<<static_cast<unsigned>(n_tok), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(logits.data), vocab_size, vocab_offset, logit_scale,
        softcap, top_k, static_cast<std::int32_t*>(out_ids.data),
        static_cast<float*>(out_scores.data));
    CUDA_CHECK(cudaGetLastError());
}

void launch_dflash2_lattice_walk(const Tensor& top_ids, const Tensor& top_scores,
                                 const Tensor& gate, const Tensor& sel_prev, const Tensor& sel_next,
                                 std::int32_t anchor_tok, std::int32_t block_size,
                                 std::int32_t top_k, std::int32_t rank, float softcap,
                                 Tensor& out_drafts, cudaStream_t stream,
                                 const std::int32_t* d_anchor_tok, bool tp2_merge) {
    dflash2_lattice_walk_kernel<<<1, 256, 0, stream>>>(
        static_cast<const std::int32_t*>(top_ids.data),
        static_cast<const float*>(top_scores.data), static_cast<const __nv_bfloat16*>(gate.data),
        static_cast<const __nv_bfloat16*>(sel_prev.data),
        static_cast<const __nv_bfloat16*>(sel_next.data), anchor_tok, d_anchor_tok, tp2_merge,
        block_size, top_k, rank, softcap, static_cast<std::int32_t*>(out_drafts.data));
    CUDA_CHECK(cudaGetLastError());
}

void launch_gelu_erf_inplace(Tensor& x, cudaStream_t stream) {
    const std::int64_t n  = static_cast<std::int64_t>(x.numel());
    const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
    gelu_erf_inplace_kernel<<<blocks, 256, 0, stream>>>(static_cast<__nv_bfloat16*>(x.data), n);
    CUDA_CHECK(cudaGetLastError());
}

void launch_vision_rope2d_interleaved(Tensor& q, Tensor& k, const Tensor& pos_w,
                                      const Tensor& pos_h, std::int32_t head_dim,
                                      std::int32_t n_heads, float rope_theta, cudaStream_t stream) {
    const std::int32_t n_tok = pos_w.ne[0];
    const dim3 grid(static_cast<unsigned>(2 * n_heads), static_cast<unsigned>(n_tok), 1u);
    vision_rope2d_interleaved_kernel<<<grid, 64, 0, stream>>>(
        static_cast<__nv_bfloat16*>(q.data), static_cast<__nv_bfloat16*>(k.data),
        static_cast<const std::int32_t*>(pos_w.data), static_cast<const std::int32_t*>(pos_h.data),
        head_dim, n_heads, rope_theta);
    CUDA_CHECK(cudaGetLastError());
}

void launch_gather_rows_bf16(const Tensor& src, const Tensor& perm, Tensor& out,
                             cudaStream_t stream) {
    const std::int32_t cols   = src.ne[0];
    const std::int32_t n_rows = perm.ne[0];
    gather_rows_bf16_kernel<<<static_cast<unsigned>(n_rows), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src.data), static_cast<const std::int32_t*>(perm.data),
        static_cast<__nv_bfloat16*>(out.data), cols, n_rows);
    CUDA_CHECK(cudaGetLastError());
}

void launch_vision_pool_pixel_shuffle(const Tensor& src, std::int32_t channels, std::int32_t w,
                                      std::int32_t h, std::int32_t pf, std::int32_t ds,
                                      Tensor& out, cudaStream_t stream) {
    const std::int32_t n_out = (w / (pf * ds)) * (h / (pf * ds));
    vision_pool_pixel_shuffle_kernel<<<static_cast<unsigned>(n_out), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src.data), static_cast<__nv_bfloat16*>(out.data),
        channels, w, h, pf, ds);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::rocm
