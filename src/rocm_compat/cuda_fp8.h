#pragma once

// Portable IEEE FP8 E4M3FN compatibility types & conversions for ROCm/HIP.

#include "cuda_runtime.h"

#include <cmath>
#include <cstdint>

enum __nv_saturation_t {
    __NV_NOSAT = 0,
    __NV_SATFINITE = 1,
};

enum __nv_fp8_interpretation_t {
    __NV_E4M3 = 0,
    __NV_E5M2 = 1,
};

using __nv_fp8_storage_t   = std::uint8_t;
using __nv_fp8x2_storage_t = std::uint16_t;

namespace ninfer_fp8_compat {

__host__ __device__ __forceinline__ float decode_e4m3(std::uint8_t bits) {
    const std::uint32_t sign = (bits >> 7) & 1u;
    const std::uint32_t exp  = (bits >> 3) & 0xfu;
    const std::uint32_t mant = bits & 0x7u;
    if (exp == 0) {
        if (mant == 0) {
            return sign ? -0.0f : 0.0f;
        }
        // Subnormal: (-1)^s * 2^(-6) * (mant / 8) = mant * 2^(-9)
        const float val = static_cast<float>(mant) * (1.0f / 512.0f);
        return sign ? -val : val;
    }
    if (exp == 15 && mant == 7) {
        return NAN;
    }
    const std::uint32_t f32_exp  = (exp + 120u) << 23;
    const std::uint32_t f32_mant = mant << 20;
    const std::uint32_t f32_bits = (sign << 31) | f32_exp | f32_mant;
#if defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(f32_bits);
#else
    float out = 0.0f;
    std::memcpy(&out, &f32_bits, sizeof(out));
    return out;
#endif
}

__host__ __device__ __forceinline__ std::uint8_t encode_e4m3(float x) {
    std::uint32_t u = 0;
#if defined(__HIP_DEVICE_COMPILE__)
    u = __float_as_uint(x);
#else
    std::memcpy(&u, &x, sizeof(u));
#endif
    const std::uint8_t sign = static_cast<std::uint8_t>((u >> 24) & 0x80u);
    const std::uint32_t abs_u = u & 0x7fffffffu;
    if (abs_u > 0x7f800000u) {
        return static_cast<std::uint8_t>(sign | 0x7fu); // NaN
    }
    // Max finite E4M3FN = 448.0f (0x43e00000)
    if (abs_u >= 0x43e00000u) {
        return static_cast<std::uint8_t>(sign | 0x7eu);
    }
    const float ax = fabsf(x);
    if (ax < (1.0f / 1024.0f)) {
        return sign;
    }
    if (ax < (1.0f / 64.0f)) {
        // Subnormal range: steps of 2^-9
        const int m = static_cast<int>(rintf(ax * 512.0f));
        if (m >= 8) {
            return static_cast<std::uint8_t>(sign | 0x08u);
        }
        return static_cast<std::uint8_t>(sign | static_cast<std::uint8_t>(m));
    }
    // Normal range
    const int exp_unbiased = static_cast<int>((abs_u >> 23) & 0xffu) - 127;
    int e = exp_unbiased + 7;
    const std::uint32_t mant23 = abs_u & 0x7fffffu;
    // Round to 3 mantissa bits (RNE)
    const std::uint32_t trunc = mant23 >> 20;
    const std::uint32_t rem   = mant23 & 0xfffffu;
    int m = static_cast<int>(trunc);
    if (rem > 0x80000u || (rem == 0x80000u && (m & 1))) {
        ++m;
        if (m == 8) {
            m = 0;
            ++e;
        }
    }
    if (e >= 15 && m >= 7) {
        return static_cast<std::uint8_t>(sign | 0x7eu);
    }
    return static_cast<std::uint8_t>(sign | ((e & 0xf) << 3) | (m & 0x7));
}

} // namespace ninfer_fp8_compat

struct __nv_fp8_e4m3 {
    __nv_fp8_storage_t __x = 0;

    __host__ __device__ __nv_fp8_e4m3() = default;
    __host__ __device__ explicit __nv_fp8_e4m3(float f)
        : __x(ninfer_fp8_compat::encode_e4m3(f)) {}

    __host__ __device__ operator float() const {
        return ninfer_fp8_compat::decode_e4m3(__x);
    }
};

struct __nv_fp8x2_e4m3 {
    __nv_fp8x2_storage_t __x = 0;

    __host__ __device__ __nv_fp8x2_e4m3() = default;
    __host__ __device__ explicit __nv_fp8x2_e4m3(float2 f) {
        const std::uint16_t lo = ninfer_fp8_compat::encode_e4m3(f.x);
        const std::uint16_t hi = ninfer_fp8_compat::encode_e4m3(f.y);
        __x = static_cast<std::uint16_t>(lo | (hi << 8));
    }

    __host__ __device__ operator float2() const {
        return make_float2(
            ninfer_fp8_compat::decode_e4m3(static_cast<std::uint8_t>(__x & 0xffu)),
            ninfer_fp8_compat::decode_e4m3(static_cast<std::uint8_t>((__x >> 8) & 0xffu)));
    }
};

__host__ __device__ __forceinline__ __nv_fp8_storage_t
__nv_cvt_float_to_fp8(float x, __nv_saturation_t /*sat*/, __nv_fp8_interpretation_t /*interp*/) {
    return ninfer_fp8_compat::encode_e4m3(x);
}

__host__ __device__ __forceinline__ __nv_fp8x2_storage_t
__nv_cvt_float2_to_fp8x2(float2 x, __nv_saturation_t /*sat*/, __nv_fp8_interpretation_t /*interp*/) {
    const std::uint16_t lo = ninfer_fp8_compat::encode_e4m3(x.x);
    const std::uint16_t hi = ninfer_fp8_compat::encode_e4m3(x.y);
    return static_cast<std::uint16_t>(lo | (hi << 8));
}
