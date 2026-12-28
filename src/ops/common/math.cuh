#pragma once

#include "ops/common/math.h"
#include "ops/common/memory.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops {

__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float softplus(float x) { return (x > 20.0f) ? x : log1pf(expf(x)); }

__device__ __forceinline__ float exp2_approx(float x) {
#if defined(NINFER_USE_ROCM)
    return exp2f(x);
#else
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#endif
}

__device__ __forceinline__ std::uint32_t pack_bf16x2(float lo, float hi) {
#if defined(NINFER_USE_ROCM)
    const std::uint32_t lo_u = __float_as_uint(lo);
    const std::uint32_t hi_u = __float_as_uint(hi);
    // IEEE RNE float32 -> bf16x2 packing (handles NaN identically to cvt.rn.bf16x2.f32).
    const std::uint32_t lo_b = ((lo_u & 0x7fffffffu) > 0x7f800000u)
                                   ? ((lo_u >> 16) | 0x0040u)
                                   : ((lo_u + 0x7fffu + ((lo_u >> 16) & 1u)) >> 16);
    const std::uint32_t hi_b = ((hi_u & 0x7fffffffu) > 0x7f800000u)
                                   ? ((hi_u >> 16) | 0x0040u)
                                   : ((hi_u + 0x7fffu + ((hi_u >> 16) & 1u)) >> 16);
    return (lo_b & 0xffffu) | ((hi_b & 0xffffu) << 16);
#else
    std::uint32_t out;
    const std::uint32_t lo_bits = __float_as_uint(lo);
    const std::uint32_t hi_bits = __float_as_uint(hi);
    asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(out) : "r"(hi_bits), "r"(lo_bits));
    return out;
#endif
}

__device__ __forceinline__ float2 bf16x2_to_float2(__nv_bfloat162 value) {
    return __bfloat1622float2(value);
}

__device__ __forceinline__ float2 bf16x2_bits_to_float2(std::uint32_t bits) {
#if defined(NINFER_USE_ROCM)
    const float lo = __uint_as_float((bits & 0xffffu) << 16);
    const float hi = __uint_as_float(bits & 0xffff0000u);
    return make_float2(lo, hi);
#else
    return bf16x2_to_float2(load_vec<__nv_bfloat162>(&bits));
#endif
}

__device__ __forceinline__ __half2 half2_from_bits(std::uint32_t bits) {
    return load_vec<__half2>(&bits);
}

} // namespace ninfer::ops
