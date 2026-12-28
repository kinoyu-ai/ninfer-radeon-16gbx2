#pragma once

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>

#include <cmath>
#include <cstdint>
#include <cstring>

// Map NVIDIA BF16 types to HIP native BF16 types (available in ROCm 6.2+ / 7.x).
using __nv_bfloat16  = __hip_bfloat16;
using __nv_bfloat162 = __hip_bfloat162;

namespace ninfer_bf16_compat {

__host__ __device__ __forceinline__ std::uint16_t float_to_bf16_bits_rn(float f) {
    std::uint32_t u = 0;
#if defined(__HIP_DEVICE_COMPILE__)
    u = __float_as_uint(f);
#else
    std::memcpy(&u, &f, sizeof(u));
#endif
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
    }
    const std::uint32_t lsb           = (u >> 16) & 1u;
    const std::uint32_t rounding_bias = 0x7fffu + lsb;
    return static_cast<std::uint16_t>((u + rounding_bias) >> 16);
}

__host__ __device__ __forceinline__ float bf16_bits_to_float(std::uint16_t b) {
    const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
#if defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(u);
#else
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
#endif
}

__host__ __device__ __forceinline__ __nv_bfloat16 float_to_bf16_rn(float f) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __float2bfloat16(f);
#else
    const std::uint16_t b = float_to_bf16_bits_rn(f);
    __nv_bfloat16 out;
    std::memcpy(&out, &b, sizeof(out));
    return out;
#endif
}

__host__ __device__ __forceinline__ __nv_bfloat162 floats_to_bf162_rn(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __halves2bfloat162(__float2bfloat16(a), __float2bfloat16(b));
#else
    __nv_bfloat162 out;
    out.x = float_to_bf16_rn(a);
    out.y = float_to_bf16_rn(b);
    return out;
#endif
}

} // namespace ninfer_bf16_compat

#ifndef __float2bfloat16_rn
#define __float2bfloat16_rn(x) ::ninfer_bf16_compat::float_to_bf16_rn(x)
#endif
#ifndef __floats2bfloat162_rn
#define __floats2bfloat162_rn(a, b) ::ninfer_bf16_compat::floats_to_bf162_rn((a), (b))
#endif
