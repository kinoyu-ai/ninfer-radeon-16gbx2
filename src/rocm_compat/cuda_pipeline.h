#pragma once

// Portable pipeline copy shim for ROCm/HIP (RDNA4 direct vectorized LDS load/store).

#include "cuda_runtime.h"

#include <cstddef>
#include <cstdint>

#if defined(__HIP__) || defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__)

__device__ __forceinline__ void __pipeline_memcpy_async(void* dst, const void* src,
                                                        std::size_t size) {
    if (size == 16) {
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
    } else if (size == 8) {
        *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(src);
    } else if (size == 4) {
        *reinterpret_cast<std::uint32_t*>(dst) = *reinterpret_cast<const std::uint32_t*>(src);
    } else {
        auto* d       = static_cast<std::uint8_t*>(dst);
        const auto* s = static_cast<const std::uint8_t*>(src);
        for (std::size_t i = 0; i < size; ++i) { d[i] = s[i]; }
    }
}

__device__ __forceinline__ void __pipeline_commit() {}

__device__ __forceinline__ void __pipeline_wait_prior(std::size_t /*groups*/) {}

#endif
