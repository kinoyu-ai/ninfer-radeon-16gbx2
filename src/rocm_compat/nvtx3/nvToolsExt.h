#pragma once

// Zero-overhead NVTX3 stub for ROCm/HIP builds (avoids NVIDIA toolkit dependency).

#include <cstdint>

#define NVTX_VERSION                    3
#define NVTX_EVENT_ATTRIB_STRUCT_SIZE   sizeof(nvtxEventAttributes_t)
#define NVTX_COLOR_ARGB                 1
#define NVTX_PAYLOAD_TYPE_UNSIGNED_INT64 1
#define NVTX_MESSAGE_TYPE_REGISTERED    3

struct nvtxDomainRegistration_st {};
using nvtxDomainHandle_t = nvtxDomainRegistration_st*;
struct nvtxStringHandle_st {};
using nvtxStringHandle_t = nvtxStringHandle_st*;

struct nvtxEventAttributes_t {
    std::uint16_t version     = 0;
    std::uint16_t size        = 0;
    std::uint32_t category    = 0;
    std::int32_t colorType    = 0;
    std::uint32_t color       = 0;
    std::int32_t payloadType  = 0;
    std::int32_t reserved0    = 0;
    union {
        std::uint64_t ullValue;
        std::int64_t llValue;
        double dValue;
    } payload{};
    std::int32_t messageType = 0;
    union {
        const char* ascii;
        nvtxStringHandle_t registered;
    } message{};
};

inline nvtxDomainHandle_t nvtxDomainCreateA(const char*) noexcept { return nullptr; }
inline void nvtxDomainNameCategoryA(nvtxDomainHandle_t, std::uint32_t, const char*) noexcept {}
inline nvtxStringHandle_t nvtxDomainRegisterStringA(nvtxDomainHandle_t, const char*) noexcept {
    return nullptr;
}
inline void nvtxDomainRangePushEx(nvtxDomainHandle_t, const nvtxEventAttributes_t*) noexcept {}
inline void nvtxDomainRangePop(nvtxDomainHandle_t) noexcept {}
