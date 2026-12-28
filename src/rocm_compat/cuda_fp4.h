#pragma once

// Portable NVFP4 E2M1 compatibility type for ROCm/HIP.

#include "cuda_runtime.h"

#include <cstdint>

using __nv_fp4x2_storage_t = std::uint8_t;

namespace ninfer_fp4_compat {

__host__ __device__ __forceinline__ float decode_e2m1(std::uint8_t nibble) {
    static constexpr float kLut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return kLut[nibble & 0xfu];
}

} // namespace ninfer_fp4_compat

struct __nv_fp4x2_e2m1 {
    __nv_fp4x2_storage_t __x = 0;

    __host__ __device__ __nv_fp4x2_e2m1() = default;

    __host__ __device__ operator float2() const {
        return make_float2(
            ninfer_fp4_compat::decode_e2m1(static_cast<std::uint8_t>(__x & 0xfu)),
            ninfer_fp4_compat::decode_e2m1(static_cast<std::uint8_t>((__x >> 4) & 0xfu)));
    }
};
