#pragma once

#include <hip/hip_fp16.h>

#include <cstdint>
#include <cstring>

// ROCm 7.x natively defines __hsub2_rn in <hip/amd_detail/amd_hip_fp16.h>.

// Host/device bit-cast helpers for __half
__host__ __device__ __forceinline__ __half ninfer_ushort_as_half(unsigned short x) {
    __half h;
#if defined(__HIP_DEVICE_COMPILE__)
    h = __ushort_as_half(x);
#else
    std::memcpy(&h, &x, sizeof(h));
#endif
    return h;
}
