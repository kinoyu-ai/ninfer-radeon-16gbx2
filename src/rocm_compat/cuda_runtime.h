#pragma once

// ROCm / HIP compatibility layer for NInfer (targeting RDNA4 gfx1200 Wave32 and ROCm 6.x/7.x).
// Activated only when compiling with -DNINFER_USE_ROCM=1 (src/rocm_compat is placed BEFORE
// standard include directories).

#include <hip/hip_runtime.h>
#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

#ifndef CUDART_VERSION
#define CUDART_VERSION 12080
#endif

// ---- Error types and values -------------------------------------------------
using cudaError_t = hipError_t;

#ifndef cudaSuccess
#define cudaSuccess                         hipSuccess
#endif
#ifndef cudaErrorInvalidValue
#define cudaErrorInvalidValue               hipErrorInvalidValue
#endif
#ifndef cudaErrorInvalidConfiguration
#define cudaErrorInvalidConfiguration       hipErrorInvalidConfiguration
#endif
#ifndef cudaErrorPeerAccessAlreadyEnabled
#define cudaErrorPeerAccessAlreadyEnabled   hipErrorPeerAccessAlreadyEnabled
#endif
#ifndef cudaErrorStreamCaptureUnsupported
#define cudaErrorStreamCaptureUnsupported   hipErrorStreamCaptureUnsupported
#endif
#ifndef cudaErrorStreamCaptureMerge
#define cudaErrorStreamCaptureMerge         hipErrorStreamCaptureMerge
#endif
#ifndef cudaErrorStreamCaptureUnjoined
#define cudaErrorStreamCaptureUnjoined      hipErrorStreamCaptureUnjoined
#endif

// ---- Core handles and structs -----------------------------------------------
using cudaStream_t          = hipStream_t;
using cudaEvent_t           = hipEvent_t;
using cudaDeviceProp        = hipDeviceProp_t;
using cudaUUID_t            = hipUUID;
using cudaGraph_t           = hipGraph_t;
using cudaGraphExec_t       = hipGraphExec_t;
using cudaPointerAttributes = hipPointerAttribute_t;
using cudaFuncAttribute     = hipFuncAttribute;
using cudaStreamCaptureStatus = hipStreamCaptureStatus;

// ---- Enum / flag constants --------------------------------------------------
#define cudaStreamNonBlocking                        hipStreamNonBlocking
#define cudaEventDisableTiming                       hipEventDisableTiming
#define cudaMemcpyHostToDevice                       hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost                       hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice                     hipMemcpyDeviceToDevice
#define cudaMemoryTypeDevice                         hipMemoryTypeDevice
#define cudaFuncAttributeMaxDynamicSharedMemorySize  hipFuncAttributeMaxDynamicSharedMemorySize
#define cudaStreamCaptureModeThreadLocal             hipStreamCaptureModeThreadLocal
#define cudaStreamCaptureStatusNone                  hipStreamCaptureStatusNone
#define cudaGraphInstantiateFlagDeviceLaunch         0u

// ---- Runtime API mappings ---------------------------------------------------
#define cudaGetErrorName            hipGetErrorName
#define cudaGetErrorString          hipGetErrorString
#define cudaGetLastError            hipGetLastError
#define cudaGetDeviceCount          hipGetDeviceCount
#define cudaGetDevice               hipGetDevice
#define cudaSetDevice               hipSetDevice
#define cudaGetDeviceProperties     hipGetDeviceProperties
#define cudaDeviceCanAccessPeer     hipDeviceCanAccessPeer
#define cudaDeviceEnablePeerAccess  hipDeviceEnablePeerAccess
#define cudaDriverGetVersion        hipDriverGetVersion
#define cudaRuntimeGetVersion       hipRuntimeGetVersion
#define cudaMemGetInfo              hipMemGetInfo

#define cudaMalloc                  hipMalloc
#define cudaFree                    hipFree
#define cudaMallocHost              hipHostMalloc
#define cudaFreeHost                hipHostFree
#define cudaMemcpy                  hipMemcpy
#define cudaMemcpyAsync             hipMemcpyAsync
#define cudaMemcpy2DAsync           hipMemcpy2DAsync
#define cudaMemcpyPeerAsync         hipMemcpyPeerAsync
#define cudaMemset                  hipMemset
#define cudaMemsetAsync             hipMemsetAsync
#define cudaMemset2DAsync           hipMemset2DAsync
#define cudaPointerGetAttributes    hipPointerGetAttributes

#define cudaStreamCreateWithFlags   hipStreamCreateWithFlags
#define cudaStreamDestroy           hipStreamDestroy
#define cudaStreamSynchronize       hipStreamSynchronize
#define cudaStreamWaitEvent         hipStreamWaitEvent
#define cudaStreamBeginCapture      hipStreamBeginCapture
#define cudaStreamEndCapture        hipStreamEndCapture
#define cudaStreamIsCapturing       hipStreamIsCapturing

#define cudaEventCreate             hipEventCreate
#define cudaEventCreateWithFlags    hipEventCreateWithFlags
#define cudaEventDestroy            hipEventDestroy
#define cudaEventRecord             hipEventRecord
#define cudaEventSynchronize        hipEventSynchronize
#define cudaEventElapsedTime        hipEventElapsedTime

#define cudaGraphDestroy            hipGraphDestroy
#define cudaGraphExecDestroy        hipGraphExecDestroy
#define cudaGraphGetNodes           hipGraphGetNodes
#define cudaGraphLaunch             hipGraphLaunch
#define cudaGraphUpload             hipGraphUpload

// ---- Signature-bridged HIP helpers ------------------------------------------

// CUDA 12+ cudaGraphInstantiate(exec, graph, flags) -> HIP hipGraphInstantiate
inline hipError_t ninfer_cuda_graph_instantiate(hipGraphExec_t* pGraphExec, hipGraph_t graph,
                                                unsigned long long flags = 0) {
#if defined(HIP_VERSION_MAJOR) && (HIP_VERSION_MAJOR >= 6)
    if (flags != 0) {
        return hipGraphInstantiateWithFlags(pGraphExec, graph, flags);
    }
#endif
    return hipGraphInstantiate(pGraphExec, graph, nullptr, nullptr, 0);
}
#define cudaGraphInstantiate ninfer_cuda_graph_instantiate

// CUDA 12+ 3-arg cudaGraphExecUpdate(exec, graph, &resultInfo) -> HIP 4-arg hipGraphExecUpdate
enum cudaGraphExecUpdateResult {
    cudaGraphExecUpdateSuccess = hipGraphExecUpdateSuccess,
};

struct cudaGraphExecUpdateResultInfo {
    hipGraphExecUpdateResult result = hipGraphExecUpdateSuccess;
    hipGraphNode_t errorNode        = nullptr;
    hipGraphNode_t errorFromNode    = nullptr;
};

inline hipError_t ninfer_cuda_graph_exec_update(hipGraphExec_t hGraphExec, hipGraph_t hGraph,
                                                cudaGraphExecUpdateResultInfo* resultInfo) {
    hipGraphNode_t error_node        = nullptr;
    hipGraphExecUpdateResult status  = hipGraphExecUpdateSuccess;
    hipError_t err                   = hipGraphExecUpdate(hGraphExec, hGraph, &error_node, &status);
    if (resultInfo != nullptr) {
        resultInfo->result    = status;
        resultInfo->errorNode = error_node;
    }
    return err;
}
#define cudaGraphExecUpdate ninfer_cuda_graph_exec_update

// RDNA4/HIP dynamic shared memory attribute helper: RDNA4 supports up to 64 KiB LDS natively.
template <class Func>
inline hipError_t ninfer_cuda_func_set_attribute(Func func, hipFuncAttribute attr, int value) {
    hipError_t err = hipFuncSetAttribute(reinterpret_cast<const void*>(func), attr, value);
    if (err == hipErrorNotSupported || err == hipErrorInvalidValue) {
        // Some ROCm versions return invalid/unsupported for MaxDynamicSharedMemorySize when
        // the requested size already fits within default LDS limits (64 KiB on gfx1200).
        if (attr == hipFuncAttributeMaxDynamicSharedMemorySize && value <= 65536) {
            (void)hipGetLastError();
            return hipSuccess;
        }
    }
    return err;
}
#define cudaFuncSetAttribute ninfer_cuda_func_set_attribute

// ---- Device-side CUDA intrinsics mapped to Wave32 HIP -----------------------
// Guard with __HIP__ (not __HIP_DEVICE_COMPILE__) so Clang's host pass also sees
// these __device__ overloads (e.g., 32-bit unsigned masks for __shfl*_sync).
#if defined(__HIP__) || defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__)

template <class T>
__device__ __forceinline__ T __ldg(const T* ptr) {
    return *ptr;
}

template <class T>
__device__ __forceinline__ T __shfl_sync(unsigned /*mask*/, T val, int src_lane, int width = 32) {
    return __shfl(val, src_lane, width);
}

template <class T>
__device__ __forceinline__ T __shfl_xor_sync(unsigned /*mask*/, T val, int lane_mask,
                                             int width = 32) {
    return __shfl_xor(val, lane_mask, width);
}

template <class T>
__device__ __forceinline__ T __shfl_down_sync(unsigned /*mask*/, T val, unsigned delta,
                                              int width = 32) {
    return __shfl_down(val, delta, width);
}

template <class T>
__device__ __forceinline__ T __shfl_up_sync(unsigned /*mask*/, T val, unsigned delta,
                                            int width = 32) {
    return __shfl_up(val, delta, width);
}

__device__ __forceinline__ unsigned __ballot_sync(unsigned mask, int predicate) {
    return static_cast<unsigned>(__ballot(predicate)) & mask;
}

__device__ __forceinline__ int __any_sync(unsigned /*mask*/, int predicate) {
    return __any(predicate);
}

__device__ __forceinline__ int __all_sync(unsigned /*mask*/, int predicate) {
    return __all(predicate);
}

// ROCm 7.x natively provides __activemask, __byte_perm, __fdiv_rn, __syncwarp.
__device__ __forceinline__ std::size_t __cvta_generic_to_shared(const void* ptr) {
    return reinterpret_cast<std::size_t>(ptr);
}

#endif // __HIP__
