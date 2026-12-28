#pragma once

#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"

#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops {

#if defined(NINFER_USE_ROCM)

// ---- Wave32 LDS ldmatrix emulation (bit-identical to PTX ldmatrix.m8n8.x2/x4[.trans]) ----

__device__ __forceinline__ void ldmatrix_x2(unsigned& r0, unsigned& r1, unsigned addr) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;
    const unsigned a0 = __shfl(addr, gid, 32);
    const unsigned a1 = __shfl(addr, 8 + gid, 32);
    r0 = reinterpret_cast<const unsigned*>(smem_ptr_from_addr(a0))[lid];
    r1 = reinterpret_cast<const unsigned*>(smem_ptr_from_addr(a1))[lid];
}

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3,
                                            unsigned addr) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;
    const unsigned a0 = __shfl(addr, gid, 32);
    const unsigned a1 = __shfl(addr, 8 + gid, 32);
    const unsigned a2 = __shfl(addr, 16 + gid, 32);
    const unsigned a3 = __shfl(addr, 24 + gid, 32);
    r0 = reinterpret_cast<const unsigned*>(smem_ptr_from_addr(a0))[lid];
    r1 = reinterpret_cast<const unsigned*>(smem_ptr_from_addr(a1))[lid];
    r2 = reinterpret_cast<const unsigned*>(smem_ptr_from_addr(a2))[lid];
    r3 = reinterpret_cast<const unsigned*>(smem_ptr_from_addr(a3))[lid];
}

__device__ __forceinline__ void ldmatrix_x2_t(unsigned& r0, unsigned& r1, unsigned addr) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;
    const int r_lo = lid * 2;
    const int r_hi = lid * 2 + 1;

    const unsigned a0_lo = __shfl(addr, r_lo, 32);
    const unsigned a0_hi = __shfl(addr, r_hi, 32);
    const unsigned a1_lo = __shfl(addr, 8 + r_lo, 32);
    const unsigned a1_hi = __shfl(addr, 8 + r_hi, 32);

    const unsigned lo0 = reinterpret_cast<const std::uint16_t*>(smem_ptr_from_addr(a0_lo))[gid];
    const unsigned hi0 = reinterpret_cast<const std::uint16_t*>(smem_ptr_from_addr(a0_hi))[gid];
    const unsigned lo1 = reinterpret_cast<const std::uint16_t*>(smem_ptr_from_addr(a1_lo))[gid];
    const unsigned hi1 = reinterpret_cast<const std::uint16_t*>(smem_ptr_from_addr(a1_hi))[gid];
    r0 = lo0 | (hi0 << 16);
    r1 = lo1 | (hi1 << 16);
}

__device__ __forceinline__ void ldmatrix_x4_t(unsigned& r0, unsigned& r1, unsigned& r2,
                                              unsigned& r3, unsigned addr) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;
    const int r_lo = lid * 2;
    const int r_hi = lid * 2 + 1;

    auto load_mat = [&](int base) -> unsigned {
        const unsigned a_lo = __shfl(addr, base + r_lo, 32);
        const unsigned a_hi = __shfl(addr, base + r_hi, 32);
        const unsigned lo = reinterpret_cast<const std::uint16_t*>(smem_ptr_from_addr(a_lo))[gid];
        const unsigned hi = reinterpret_cast<const std::uint16_t*>(smem_ptr_from_addr(a_hi))[gid];
        return lo | (hi << 16);
    };
    r0 = load_mat(0);
    r1 = load_mat(8);
    r2 = load_mat(16);
    r3 = load_mat(24);
}

// ---- RDNA4 (gfx1200/gfx1201) Wave32 WMMA-accelerated m16n8k16 MMA primitives ----

#if defined(__gfx1200__) || defined(__gfx1201__)
namespace detail {
using rdna4_bf16x8_t = short __attribute__((ext_vector_type(8)));
using rdna4_fp16x8_t = _Float16 __attribute__((ext_vector_type(8)));
using rdna4_fp32x8_t = float __attribute__((ext_vector_type(8)));
} // namespace detail
#endif

__device__ __forceinline__ void mma_bf16(float& c0, float& c1, float& c2, float& c3, unsigned a0,
                                         unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;

#if defined(__gfx1200__) || defined(__gfx1201__)
    // Pack m16n8k16 fragments into native RDNA4 gfx1200 Wave32 16x16x16 BF16 WMMA:
    //   WMMA lane l: row = l & 15, khalf = l >> 4 (0: k=0..7, 1: k=8..15).
    //   A_wmma[0..7] = A[row, khalf*8 + 0..7]
    //   B_wmma[0..7] = B[khalf*8 + 0..7, col] (col = l & 15; cols 8..15 zeroed)
    const int row16   = lane & 15;
    const int khalf   = lane >> 4;
    const int a_gid   = row16 & 7;
    const int a_hi    = row16 >> 3;
    const unsigned a_src_word = khalf ? (a_hi ? a3 : a2) : (a_hi ? a1 : a0);
    const unsigned b_src_word = khalf ? b1 : b0;

    detail::rdna4_bf16x8_t a_frag;
    detail::rdna4_bf16x8_t b_frag;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const unsigned aw = __shfl(a_src_word, a_gid * 4 + t, 32);
        a_frag[2 * t]     = static_cast<short>(aw & 0xffffu);
        a_frag[2 * t + 1] = static_cast<short>(aw >> 16);

        const unsigned bw = (row16 < 8) ? __shfl(b_src_word, row16 * 4 + t, 32) : 0u;
        b_frag[2 * t]     = static_cast<short>(bw & 0xffffu);
        b_frag[2 * t + 1] = static_cast<short>(bw >> 16);
    }

    detail::rdna4_fp32x8_t d_frag = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    d_frag = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_frag, b_frag, d_frag);

    // WMMA output layout: lane l holds C[(l>>4)*8 + i, l & 15] for i=0..7.
    // Extract C[gid, 2*lid], C[gid, 2*lid+1], C[gid+8, 2*lid], C[gid+8, 2*lid+1].
    // Each lane selects its own row offset `gid` from d_frag? Wait: lane l_src needs d_frag[gid_dst],
    // which varies across receivers. Broadcast via 8-iteration unrolled selection or direct shfl:
    // Actually each receiver needs d_frag[gid] from lane (2*lid), (2*lid+1), (16+2*lid), (16+2*lid+1).
    // Since all 4 lanes with the same gid need the same index `gid`, we can gather per i=0..7:
    float d_val_c0 = 0.0f, d_val_c1 = 0.0f, d_val_c2 = 0.0f, d_val_c3 = 0.0f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float v0 = __shfl(d_frag[r], 2 * lid, 32);
        const float v1 = __shfl(d_frag[r], 2 * lid + 1, 32);
        const float v2 = __shfl(d_frag[r], 16 + 2 * lid, 32);
        const float v3 = __shfl(d_frag[r], 16 + 2 * lid + 1, 32);
        if (gid == r) {
            d_val_c0 = v0;
            d_val_c1 = v1;
            d_val_c2 = v2;
            d_val_c3 = v3;
        }
    }
    c0 += d_val_c0;
    c1 += d_val_c1;
    c2 += d_val_c2;
    c3 += d_val_c3;
#else
    // Portable Wave32 fallback (exact FP32 accumulation over BF16 fragments).
    const int n0 = 2 * lid;
    const int n1 = 2 * lid + 1;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const float2 a0_f = bf16x2_bits_to_float2(__shfl(a0, gid * 4 + t, 32));
        const float2 a1_f = bf16x2_bits_to_float2(__shfl(a1, gid * 4 + t, 32));
        const float2 a2_f = bf16x2_bits_to_float2(__shfl(a2, gid * 4 + t, 32));
        const float2 a3_f = bf16x2_bits_to_float2(__shfl(a3, gid * 4 + t, 32));

        const float2 b0_n0 = bf16x2_bits_to_float2(__shfl(b0, n0 * 4 + t, 32));
        const float2 b1_n0 = bf16x2_bits_to_float2(__shfl(b1, n0 * 4 + t, 32));
        const float2 b0_n1 = bf16x2_bits_to_float2(__shfl(b0, n1 * 4 + t, 32));
        const float2 b1_n1 = bf16x2_bits_to_float2(__shfl(b1, n1 * 4 + t, 32));

        c0 = fmaf(a0_f.x, b0_n0.x, fmaf(a0_f.y, b0_n0.y, fmaf(a2_f.x, b1_n0.x, fmaf(a2_f.y, b1_n0.y, c0))));
        c1 = fmaf(a0_f.x, b0_n1.x, fmaf(a0_f.y, b0_n1.y, fmaf(a2_f.x, b1_n1.x, fmaf(a2_f.y, b1_n1.y, c1))));
        c2 = fmaf(a1_f.x, b0_n0.x, fmaf(a1_f.y, b0_n0.y, fmaf(a3_f.x, b1_n0.x, fmaf(a3_f.y, b1_n0.y, c2))));
        c3 = fmaf(a1_f.x, b0_n1.x, fmaf(a1_f.y, b0_n1.y, fmaf(a3_f.x, b1_n1.x, fmaf(a3_f.y, b1_n1.y, c3))));
    }
#endif
}

__device__ __forceinline__ void mma_f16(float& c0, float& c1, float& c2, float& c3, unsigned a0,
                                        unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                        unsigned b1) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;

#if defined(__gfx1200__) || defined(__gfx1201__)
    const int row16   = lane & 15;
    const int khalf   = lane >> 4;
    const int a_gid   = row16 & 7;
    const int a_hi    = row16 >> 3;
    const unsigned a_src_word = khalf ? (a_hi ? a3 : a2) : (a_hi ? a1 : a0);
    const unsigned b_src_word = khalf ? b1 : b0;

    detail::rdna4_fp16x8_t a_frag;
    detail::rdna4_fp16x8_t b_frag;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const unsigned aw = __shfl(a_src_word, a_gid * 4 + t, 32);
        const std::uint16_t a_lo = static_cast<std::uint16_t>(aw & 0xffffu);
        const std::uint16_t a_hi_b = static_cast<std::uint16_t>(aw >> 16);
        a_frag[2 * t]     = *reinterpret_cast<const _Float16*>(&a_lo);
        a_frag[2 * t + 1] = *reinterpret_cast<const _Float16*>(&a_hi_b);

        const unsigned bw = (row16 < 8) ? __shfl(b_src_word, row16 * 4 + t, 32) : 0u;
        const std::uint16_t b_lo = static_cast<std::uint16_t>(bw & 0xffffu);
        const std::uint16_t b_hi_b = static_cast<std::uint16_t>(bw >> 16);
        b_frag[2 * t]     = *reinterpret_cast<const _Float16*>(&b_lo);
        b_frag[2 * t + 1] = *reinterpret_cast<const _Float16*>(&b_hi_b);
    }

    detail::rdna4_fp32x8_t d_frag = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    d_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_frag, b_frag, d_frag);

    float d_val_c0 = 0.0f, d_val_c1 = 0.0f, d_val_c2 = 0.0f, d_val_c3 = 0.0f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float v0 = __shfl(d_frag[r], 2 * lid, 32);
        const float v1 = __shfl(d_frag[r], 2 * lid + 1, 32);
        const float v2 = __shfl(d_frag[r], 16 + 2 * lid, 32);
        const float v3 = __shfl(d_frag[r], 16 + 2 * lid + 1, 32);
        if (gid == r) {
            d_val_c0 = v0;
            d_val_c1 = v1;
            d_val_c2 = v2;
            d_val_c3 = v3;
        }
    }
    c0 += d_val_c0;
    c1 += d_val_c1;
    c2 += d_val_c2;
    c3 += d_val_c3;
#else
    const int n0 = 2 * lid;
    const int n1 = 2 * lid + 1;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const float2 a0_f = __half22float2(half2_from_bits(__shfl(a0, gid * 4 + t, 32)));
        const float2 a1_f = __half22float2(half2_from_bits(__shfl(a1, gid * 4 + t, 32)));
        const float2 a2_f = __half22float2(half2_from_bits(__shfl(a2, gid * 4 + t, 32)));
        const float2 a3_f = __half22float2(half2_from_bits(__shfl(a3, gid * 4 + t, 32)));

        const float2 b0_n0 = __half22float2(half2_from_bits(__shfl(b0, n0 * 4 + t, 32)));
        const float2 b1_n0 = __half22float2(half2_from_bits(__shfl(b1, n0 * 4 + t, 32)));
        const float2 b0_n1 = __half22float2(half2_from_bits(__shfl(b0, n1 * 4 + t, 32)));
        const float2 b1_n1 = __half22float2(half2_from_bits(__shfl(b1, n1 * 4 + t, 32)));

        c0 = fmaf(a0_f.x, b0_n0.x, fmaf(a0_f.y, b0_n0.y, fmaf(a2_f.x, b1_n0.x, fmaf(a2_f.y, b1_n0.y, c0))));
        c1 = fmaf(a0_f.x, b0_n1.x, fmaf(a0_f.y, b0_n1.y, fmaf(a2_f.x, b1_n1.x, fmaf(a2_f.y, b1_n1.y, c1))));
        c2 = fmaf(a1_f.x, b0_n0.x, fmaf(a1_f.y, b0_n0.y, fmaf(a3_f.x, b1_n0.x, fmaf(a3_f.y, b1_n0.y, c2))));
        c3 = fmaf(a1_f.x, b0_n1.x, fmaf(a1_f.y, b0_n1.y, fmaf(a3_f.x, b1_n1.x, fmaf(a3_f.y, b1_n1.y, c3))));
    }
#endif
}

__device__ __forceinline__ int dp4a_s8(unsigned a, unsigned b, int c) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx1100__)
    return __builtin_amdgcn_sdot4(static_cast<int>(a), static_cast<int>(b), c, false);
#else
    int acc = c;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int sa = static_cast<std::int8_t>((a >> (i * 8)) & 0xffu);
        const int sb = static_cast<std::int8_t>((b >> (i * 8)) & 0xffu);
        acc += sa * sb;
    }
    return acc;
#endif
}

__device__ __forceinline__ void mma_s8(int& c0, int& c1, int& c2, int& c3, unsigned a0, unsigned a1,
                                       unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;
    const int n0   = 2 * lid;
    const int n1   = 2 * lid + 1;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const unsigned wa0   = __shfl(a0, gid * 4 + t, 32);
        const unsigned wa1   = __shfl(a1, gid * 4 + t, 32);
        const unsigned wa2   = __shfl(a2, gid * 4 + t, 32);
        const unsigned wa3   = __shfl(a3, gid * 4 + t, 32);
        const unsigned wb0_0 = __shfl(b0, n0 * 4 + t, 32);
        const unsigned wb1_0 = __shfl(b1, n0 * 4 + t, 32);
        const unsigned wb0_1 = __shfl(b0, n1 * 4 + t, 32);
        const unsigned wb1_1 = __shfl(b1, n1 * 4 + t, 32);
        c0 = dp4a_s8(wa0, wb0_0, dp4a_s8(wa2, wb1_0, c0));
        c1 = dp4a_s8(wa0, wb0_1, dp4a_s8(wa2, wb1_1, c1));
        c2 = dp4a_s8(wa1, wb0_0, dp4a_s8(wa3, wb1_0, c2));
        c3 = dp4a_s8(wa1, wb0_1, dp4a_s8(wa3, wb1_1, c3));
    }
}

__device__ __forceinline__ void mma_tf32_bits(float& c0, float& c1, float& c2, float& c3,
                                              unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                              unsigned b0, unsigned b1) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;
    const int n0   = 2 * lid;
    const int n1   = 2 * lid + 1;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const float fa0   = __uint_as_float(__shfl(a0, gid * 4 + t, 32));
        const float fa1   = __uint_as_float(__shfl(a1, gid * 4 + t, 32));
        const float fa2   = __uint_as_float(__shfl(a2, gid * 4 + t, 32));
        const float fa3   = __uint_as_float(__shfl(a3, gid * 4 + t, 32));
        const float fb0_0 = __uint_as_float(__shfl(b0, n0 * 4 + t, 32));
        const float fb1_0 = __uint_as_float(__shfl(b1, n0 * 4 + t, 32));
        const float fb0_1 = __uint_as_float(__shfl(b0, n1 * 4 + t, 32));
        const float fb1_1 = __uint_as_float(__shfl(b1, n1 * 4 + t, 32));
        c0 = fmaf(fa0, fb0_0, fmaf(fa2, fb1_0, c0));
        c1 = fmaf(fa0, fb0_1, fmaf(fa2, fb1_1, c1));
        c2 = fmaf(fa1, fb0_0, fmaf(fa3, fb1_0, c2));
        c3 = fmaf(fa1, fb0_1, fmaf(fa3, fb1_1, c3));
    }
}

__device__ __forceinline__ void mma_tf32(float& c0, float& c1, float& c2, float& c3, float a0,
                                         float a1, float a2, float a3, float b0, float b1) {
    mma_tf32_bits(c0, c1, c2, c3, __float_as_uint(a0), __float_as_uint(a1), __float_as_uint(a2),
                  __float_as_uint(a3), __float_as_uint(b0), __float_as_uint(b1));
}

#else // !NINFER_USE_ROCM (original CUDA PTX path)

__device__ __forceinline__ void ldmatrix_x2(unsigned& r0, unsigned& r1, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3,
                                            unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2_t(unsigned& r0, unsigned& r1, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_t(unsigned& r0, unsigned& r1, unsigned& r2,
                                              unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_bf16(float& c0, float& c1, float& c2, float& c3, unsigned a0,
                                         unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_f16(float& c0, float& c1, float& c2, float& c3, unsigned a0,
                                        unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                        unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_s8(int& c0, int& c1, int& c2, int& c3, unsigned a0, unsigned a1,
                                       unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_fp8_e4m3(float& c0, float& c1, float& c2, float& c3,
                                             unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                             unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_tf32_bits(float& c0, float& c1, float& c2, float& c3,
                                              unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                              unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_tf32(float& c0, float& c1, float& c2, float& c3, float a0,
                                         float a1, float a2, float a3, float b0, float b1) {
    mma_tf32_bits(c0, c1, c2, c3, __float_as_uint(a0), __float_as_uint(a1), __float_as_uint(a2),
                  __float_as_uint(a3), __float_as_uint(b0), __float_as_uint(b1));
}

__device__ __forceinline__ void mma_nvfp4_e4m3(float& c0, float& c1, float& c2, float& c3,
                                               unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                               unsigned b0, unsigned b1, unsigned sfa,
                                               unsigned sfb) {
    constexpr unsigned short kScaleBlockId  = 0;
    constexpr unsigned short kScaleThreadId = 0;
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
                 "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, "
                 "{%4,%5,%6,%7}, "
                 "{%8,%9}, "
                 "{%0,%1,%2,%3}, "
                 "{%10}, "
                 "{%11,%12}, "
                 "{%13}, "
                 "{%14,%15};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa),
                   "h"(kScaleBlockId), "h"(kScaleThreadId), "r"(sfb), "h"(kScaleBlockId),
                   "h"(kScaleThreadId));
}

#endif // NINFER_USE_ROCM

} // namespace ninfer::ops
