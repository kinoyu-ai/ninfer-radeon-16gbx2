// Implements: include/ninfer/ops/allreduce.h
//
// Two backends:
//  - CUDA (default): UVA pull via cudaMemcpyAsync(D2D) + cross-device event choreography.
//  - ROCm/RDNA4 (NINFER_USE_ROCM): Coherent pinned host mailbox (hipHostMallocCoherent) with
//    system-scope release/acquire 2-flag ring synchronization and adaptive inline BF16 chunked
//    kernels (2 blocks <=32KB, 4 blocks <=128KB, 8 blocks >128KB). Eliminates ROCm's ~500us
//    cross-device hipStreamWaitEvent stall and allows independent per-device HIP Graph capture
//    without cross-device graph edges. Set NINFER_ROCM_AR_MODE=uva to fall back to event/UVA mode.
#include "ninfer/ops/allreduce.h"

#include "ops/common/math.cuh"
#include "ops/launcher/residual_add.h" // detail::residual_add_launch

#include <cuda_bf16.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace ninfer::ops {

#if defined(NINFER_USE_ROCM)

// ---- RDNA4 Coherent Host Mailbox State & Kernels ----------------------------

struct RocmMailboxState {
    static constexpr std::uint32_t kRingSlots     = 64;
    static constexpr std::uint32_t kMaxBlocks     = 16;
    static constexpr std::size_t kChunkMaxBytes   = 2ULL * 1024ULL * 1024ULL; // 2 MiB per chunk
    static constexpr std::uint32_t kFlagStrideU32 = 32; // 128 B cacheline separation per flag

    // Pinned coherent host memory mapped into both GPUs' address spaces.
    // Layout:
    //   payload_host[rank]: kRingSlots * kChunkMaxBytes (actually kRingSlots slots for small
    //     payloads <= 64 KiB, plus dedicated 2-slot large staging for prefill chunks > 64 KiB
    //     to keep total host memory compact ~16 MiB!).
    static constexpr std::size_t kSmallSlotBytes = 128ULL * 1024ULL; // covers T=1 BF16 & T=16 INT8-G64 (110 KB)!
    static constexpr std::uint32_t kLargeSlots   = 2;

    std::uint8_t* small_payload[2] = {nullptr, nullptr}; // each kRingSlots * kSmallSlotBytes (8 MiB)
    std::uint8_t* large_payload[2] = {nullptr, nullptr}; // each kLargeSlots * kChunkMaxBytes (4 MiB)
    std::uint32_t* small_ready     = nullptr; // [kRingSlots][2][kMaxBlocks][kFlagStrideU32]
    std::uint32_t* small_done      = nullptr;
    std::uint32_t* large_ready     = nullptr; // [kLargeSlots][2][kMaxBlocks][kFlagStrideU32]
    std::uint32_t* large_done      = nullptr;
    std::uint32_t* failed_flag     = nullptr; // single coherent u32 sticky error flag
    std::uint64_t* dev_seq_small[2] = {nullptr, nullptr};
    std::uint64_t* dev_seq_large[2] = {nullptr, nullptr};

    int fixed_blocks = 0; // 0 = adaptive (2/4/8), else clamped to [1..kMaxBlocks]
    bool use_uva     = false;
    bool use_int8_ar = true;

    RocmMailboxState(const ExecutionContext& ec) {
        if (const char* env = std::getenv("NINFER_ROCM_AR_MODE")) {
            if (std::strcmp(env, "uva") == 0) { use_uva = true; }
        }
        if (const char* env = std::getenv("NINFER_ROCM_AR_INT8")) {
            if (std::strcmp(env, "0") == 0) { use_int8_ar = false; }
        }
        if (const char* env = std::getenv("NINFER_ROCM_AR_BLOCKS")) {
            const int v = std::atoi(env);
            if (v > 0) { fixed_blocks = std::min<int>(v, static_cast<int>(kMaxBlocks)); }
        }

        const unsigned int coh_flags =
            hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent;
        const unsigned int wc_flags =
            hipHostMallocPortable | hipHostMallocMapped | hipHostMallocWriteCombined;

        auto alloc_host = [&](void** ptr, std::size_t bytes, unsigned int flags, const char* label) {
            hipError_t err = hipHostMalloc(ptr, bytes, flags);
            if (err != hipSuccess && (flags & hipHostMallocWriteCombined)) {
                // Fallback to coherent mapped host memory on ROCm/kernel stacks without WC support.
                err = hipHostMalloc(ptr, bytes, coh_flags);
            }
            if (err != hipSuccess) {
                throw std::runtime_error(std::string("RocmMailboxState: ") + label +
                                         " hipHostMalloc failed: " +
                                         hipGetErrorString(err));
            }
            std::memset(*ptr, 0, bytes);
        };

        for (int r = 0; r < 2; ++r) {
            // Write-Combined payload rings maximize PCIe 3.0 x4 64B write-combining bursts
            // while ready/done flags remain strictly coherent with system-scope atomics.
            alloc_host(reinterpret_cast<void**>(&small_payload[r]),
                       static_cast<std::size_t>(kRingSlots) * kSmallSlotBytes, wc_flags,
                       "small_payload");
            alloc_host(reinterpret_cast<void**>(&large_payload[r]),
                       static_cast<std::size_t>(kLargeSlots) * kChunkMaxBytes, wc_flags,
                       "large_payload");
        }
        const std::size_t small_flags_bytes =
            static_cast<std::size_t>(kRingSlots) * 2 * kMaxBlocks * kFlagStrideU32 *
            sizeof(std::uint32_t);
        const std::size_t large_flags_bytes =
            static_cast<std::size_t>(kLargeSlots) * 2 * kMaxBlocks * kFlagStrideU32 *
            sizeof(std::uint32_t);
        alloc_host(reinterpret_cast<void**>(&small_ready), small_flags_bytes, coh_flags,
                   "small_ready");
        alloc_host(reinterpret_cast<void**>(&small_done), small_flags_bytes, coh_flags,
                   "small_done");
        alloc_host(reinterpret_cast<void**>(&large_ready), large_flags_bytes, coh_flags,
                   "large_ready");
        alloc_host(reinterpret_cast<void**>(&large_done), large_flags_bytes, coh_flags,
                   "large_done");
        alloc_host(reinterpret_cast<void**>(&failed_flag), kFlagStrideU32 * sizeof(std::uint32_t),
                   coh_flags, "failed_flag");

        int prev = 0;
        CUDA_CHECK(hipGetDevice(&prev));
        for (int r = 0; r < 2; ++r) {
            CUDA_CHECK(hipSetDevice(ec.dev[r]->device));
            CUDA_CHECK(hipMalloc(reinterpret_cast<void**>(&dev_seq_small[r]), sizeof(std::uint64_t)));
            CUDA_CHECK(hipMemset(dev_seq_small[r], 0, sizeof(std::uint64_t)));
            CUDA_CHECK(hipMalloc(reinterpret_cast<void**>(&dev_seq_large[r]), sizeof(std::uint64_t)));
            CUDA_CHECK(hipMemset(dev_seq_large[r], 0, sizeof(std::uint64_t)));
        }
        CUDA_CHECK(hipSetDevice(prev));
    }

    ~RocmMailboxState() {
        for (int r = 0; r < 2; ++r) {
            if (small_payload[r] != nullptr) { (void)hipHostFree(small_payload[r]); }
            if (large_payload[r] != nullptr) { (void)hipHostFree(large_payload[r]); }
            if (dev_seq_small[r] != nullptr) { (void)hipFree(dev_seq_small[r]); }
            if (dev_seq_large[r] != nullptr) { (void)hipFree(dev_seq_large[r]); }
        }
        if (small_ready != nullptr) { (void)hipHostFree(small_ready); }
        if (small_done != nullptr) { (void)hipHostFree(small_done); }
        if (large_ready != nullptr) { (void)hipHostFree(large_ready); }
        if (large_done != nullptr) { (void)hipHostFree(large_done); }
        if (failed_flag != nullptr) { (void)hipHostFree(failed_flag); }
    }

    RocmMailboxState(const RocmMailboxState&)            = delete;
    RocmMailboxState& operator=(const RocmMailboxState&) = delete;
};

namespace {

__device__ __forceinline__ std::size_t rocm_flag_index(std::uint32_t slot, int rank, int blk) {
    return ((static_cast<std::size_t>(slot) * 2 + static_cast<std::size_t>(rank)) *
                RocmMailboxState::kMaxBlocks +
            static_cast<std::size_t>(blk)) *
           RocmMailboxState::kFlagStrideU32;
}

__device__ __forceinline__ bool rocm_wait_flag_ge(std::uint32_t* flag_ptr, std::uint32_t target,
                                                  std::uint32_t* failed_flag) {
    constexpr std::uint32_t kMaxPolls = 50000000u;
    for (std::uint32_t poll = 0; poll < kMaxPolls; ++poll) {
        const std::uint32_t seen =
            __hip_atomic_load(flag_ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        if (seen >= target) { return true; }
        if ((poll & 0x3ffu) == 0x3ffu) {
            if (__hip_atomic_load(failed_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0) {
                return false;
            }
        }
        __builtin_amdgcn_s_sleep(1);
    }
    __hip_atomic_store(failed_flag, target, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    return false;
}

// Inline BF16 chunked AllReduce kernel using coherent host mailbox (2-flag ring, graph-safe).
// Device-resident *seq_ptr increments once per call on block 0 thread 0 (broadcast via shared mem?
// No: every block computes seq = *seq_ptr + 1 BEFORE block 0 advances it at kernel exit? Even
// safer: host/separate tiny bump OR compute seq from *seq_ptr, and block 0 does NOT write *seq_ptr
// until all blocks finish? Across blocks in one launch we cannot sync without grid sync; instead
// pass `seq_offset` from a device counter incremented by a 1-thread bump or have each block read
// the same `*seq_ptr` and bump in a separate tiny? Even better: pass `uint32_t slot_count` and
// update `*seq_ptr` via atomicAdd? No, multi-block atomicAdd gives different values per block!
// Solution: each block reads the SAME `*seq_ptr` (which starts at 0, so epoch = *seq_ptr + 1),
// AND a dedicated 1-lane tail/head kernel bumps `*seq_ptr` by 1 — OR since `allreduce_sum` is
// single-block for decode? Wait: for decode (<=32KB) we use 2 blocks, so a 1-thread bump kernel
// costs <1us inside a HIP graph and guarantees every block sees the exact same `epoch`!)
__global__ void rocm_bump_seq_kernel(std::uint64_t* __restrict__ seq_ptr) {
    if (threadIdx.x == 0 && blockIdx.x == 0) { *seq_ptr += 1ULL; }
}

__global__ __launch_bounds__(256) void rocm_mailbox_allreduce_bf16_kernel(
    __nv_bfloat16* __restrict__ local_buf, std::uint8_t* __restrict__ send_ring,
    const std::uint8_t* __restrict__ recv_ring, std::uint32_t* __restrict__ ready_flags,
    std::uint32_t* __restrict__ done_flags, std::uint32_t* __restrict__ failed_flag,
    const std::uint64_t* __restrict__ seq_ptr, std::size_t n_elems, std::size_t slot_stride_bytes,
    std::uint32_t ring_slots, int rank, int nblocks) {
    __shared__ std::uint64_t s_epoch;
    __shared__ int s_abort;

    const int tid = static_cast<int>(threadIdx.x);
    const int bid = static_cast<int>(blockIdx.x);
    if (tid == 0) {
        s_epoch = *seq_ptr; // already bumped to 1, 2, 3, ... before launch
        s_abort =
            (__hip_atomic_load(failed_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0);
    }
    __syncthreads();
    if (s_abort) { return; }

    const std::uint32_t epoch      = static_cast<std::uint32_t>(s_epoch);
    const std::uint32_t slot       = static_cast<std::uint32_t>((s_epoch - 1ULL) % ring_slots);
    const std::uint32_t prev_epoch = (s_epoch > ring_slots) ? (epoch - ring_slots) : 0u;
    const int peer                 = 1 - rank;

    std::uint32_t* my_ready   = &ready_flags[rocm_flag_index(slot, rank, bid)];
    std::uint32_t* peer_ready = &ready_flags[rocm_flag_index(slot, peer, bid)];
    std::uint32_t* my_done    = &done_flags[rocm_flag_index(slot, rank, bid)];
    std::uint32_t* peer_done  = &done_flags[rocm_flag_index(slot, peer, bid)];

    // Step 1: Wait for peer to finish reading our previous occupant of this ring slot.
    if (prev_epoch > 0u) {
        if (tid == 0) {
            if (!rocm_wait_flag_ge(peer_done, prev_epoch, failed_flag)) { s_abort = 1; }
        }
        __syncthreads();
        if (s_abort) { return; }
    }

    auto* send_bf16       = reinterpret_cast<__nv_bfloat16*>(send_ring + slot * slot_stride_bytes);
    const auto* recv_bf16 = reinterpret_cast<const __nv_bfloat16*>(recv_ring + slot * slot_stride_bytes);

    // Partition elements across blocks in 8-element (16-byte) vectorized chunks.
    const std::size_t n_vec8      = n_elems / 8;
    const std::size_t vec8_per_b  = (n_vec8 + static_cast<std::size_t>(nblocks) - 1) / nblocks;
    const std::size_t vec8_begin  = static_cast<std::size_t>(bid) * vec8_per_b;
    const std::size_t vec8_end    = (vec8_begin + vec8_per_b < n_vec8) ? (vec8_begin + vec8_per_b) : n_vec8;
    const std::size_t tail_begin  = n_vec8 * 8;

    // Step 2: Publish our slice into coherent pinned send buffer.
    const auto* local_v4 = reinterpret_cast<const uint4*>(local_buf);
    auto* send_v4        = reinterpret_cast<uint4*>(send_bf16);
    for (std::size_t i = vec8_begin + static_cast<std::size_t>(tid); i < vec8_end; i += blockDim.x) {
        send_v4[i] = local_v4[i];
    }
    if (bid == nblocks - 1) {
        for (std::size_t i = tail_begin + static_cast<std::size_t>(tid); i < n_elems;
             i += blockDim.x) {
            send_bf16[i] = local_buf[i];
        }
    }

    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        __hip_atomic_store(my_ready, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        // Step 3: Wait for peer's slice to be published.
        if (!rocm_wait_flag_ge(peer_ready, epoch, failed_flag)) { s_abort = 1; }
    }
    __syncthreads();
    if (s_abort) { return; }

    // Step 4: Read peer's slice, FP32 accumulate + RNE BF16 store back into local_buf.
    auto* local_mut_v4  = reinterpret_cast<uint4*>(local_buf);
    const auto* recv_v4 = reinterpret_cast<const uint4*>(recv_bf16);
    for (std::size_t i = vec8_begin + static_cast<std::size_t>(tid); i < vec8_end; i += blockDim.x) {
        const uint4 a = local_mut_v4[i];
        const uint4 b = recv_v4[i];
        const float2 a0 = bf16x2_bits_to_float2(a.x);
        const float2 b0 = bf16x2_bits_to_float2(b.x);
        const float2 a1 = bf16x2_bits_to_float2(a.y);
        const float2 b1 = bf16x2_bits_to_float2(b.y);
        const float2 a2 = bf16x2_bits_to_float2(a.z);
        const float2 b2 = bf16x2_bits_to_float2(b.z);
        const float2 a3 = bf16x2_bits_to_float2(a.w);
        const float2 b3 = bf16x2_bits_to_float2(b.w);
        uint4 out;
        out.x = pack_bf16x2(a0.x + b0.x, a0.y + b0.y);
        out.y = pack_bf16x2(a1.x + b1.x, a1.y + b1.y);
        out.z = pack_bf16x2(a2.x + b2.x, a2.y + b2.y);
        out.w = pack_bf16x2(a3.x + b3.x, a3.y + b3.y);
        local_mut_v4[i] = out;
    }
    if (bid == nblocks - 1) {
        for (std::size_t i = tail_begin + static_cast<std::size_t>(tid); i < n_elems;
             i += blockDim.x) {
            const float sum = __bfloat162float(local_buf[i]) + __bfloat162float(recv_bf16[i]);
            local_buf[i]    = __float2bfloat16_rn(sum);
        }
    }

    // Step 5: Signal peer that we finished reading their slot so they may reuse it on wraparound.
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(my_done, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    } else if (bid == 0 && tid >= nblocks && tid < static_cast<int>(RocmMailboxState::kMaxBlocks)) {
        __hip_atomic_store(&done_flags[rocm_flag_index(slot, rank, tid)], epoch, __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

// INT8 Group-64 Quantized Write-Combined Host Mailbox AllReduce (1.94x less PCIe 3.0 x4 traffic!).
// Packs 8 groups (512B INT8 codes + 16B FP16 scales) into LDS so EVERY PCIe transfer is a
// 100% coalesced 16-byte uint4 TLP burst (zero 2-byte uncoalesced scale writes!).
__global__ __launch_bounds__(256) void rocm_mailbox_allreduce_int8_g64_kernel(
    __nv_bfloat16* __restrict__ local_buf, std::uint8_t* __restrict__ send_ring,
    const std::uint8_t* __restrict__ recv_ring, std::uint32_t* __restrict__ ready_flags,
    std::uint32_t* __restrict__ done_flags, std::uint32_t* __restrict__ failed_flag,
    const std::uint64_t* __restrict__ seq_ptr, std::size_t n_groups, std::size_t slot_stride_bytes,
    std::uint32_t ring_slots, int rank, int nblocks) {
    __shared__ std::uint64_t s_epoch;
    __shared__ int s_abort;
    __shared__ __align__(16) std::int8_t s_q[8][64];
    __shared__ __align__(16) std::uint16_t s_sc[8];

    const int tid  = static_cast<int>(threadIdx.x);
    const int bid  = static_cast<int>(blockIdx.x);
    const int warp = tid >> 5; // 0..7
    const int lane = tid & 31; // 0..31
    if (tid == 0) {
        s_epoch = *seq_ptr;
        s_abort =
            (__hip_atomic_load(failed_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0);
    }
    __syncthreads();
    if (s_abort) { return; }

    const std::uint32_t epoch      = static_cast<std::uint32_t>(s_epoch);
    const std::uint32_t slot       = static_cast<std::uint32_t>((s_epoch - 1ULL) % ring_slots);
    const std::uint32_t prev_epoch = (s_epoch > ring_slots) ? (epoch - ring_slots) : 0u;
    const int peer                 = 1 - rank;

    std::uint32_t* my_ready   = &ready_flags[rocm_flag_index(slot, rank, bid)];
    std::uint32_t* peer_ready = &ready_flags[rocm_flag_index(slot, peer, bid)];
    std::uint32_t* my_done    = &done_flags[rocm_flag_index(slot, rank, bid)];
    std::uint32_t* peer_done  = &done_flags[rocm_flag_index(slot, peer, bid)];

    if (prev_epoch > 0u) {
        if (tid == 0) {
            if (!rocm_wait_flag_ge(peer_done, prev_epoch, failed_flag)) { s_abort = 1; }
        }
        __syncthreads();
        if (s_abort) { return; }
    }

    // Slot layout: [n_groups * 64 bytes INT8 codes (64B aligned)] followed by [n_groups * 2 bytes FP16 scales]
    std::uint8_t* send_base       = send_ring + slot * slot_stride_bytes;
    const std::uint8_t* recv_base = recv_ring + slot * slot_stride_bytes;
    auto* send_q4                 = reinterpret_cast<uint4*>(send_base);
    auto* send_sc4                = reinterpret_cast<uint4*>(send_base + n_groups * 64);
    const auto* recv_q4           = reinterpret_cast<const uint4*>(recv_base);
    const auto* recv_sc4          = reinterpret_cast<const uint4*>(recv_base + n_groups * 64);

    // Process 8-group chunks (512B codes + 16B scales -> 100% uint4 coalesced PCIe TLPs!)
    const std::size_t n_chunks = n_groups / 8;
    const std::size_t c_per_b  = (n_chunks + static_cast<std::size_t>(nblocks) - 1) / nblocks;
    const std::size_t c_beg    = static_cast<std::size_t>(bid) * c_per_b;
    const std::size_t c_end    = (c_beg + c_per_b < n_chunks) ? (c_beg + c_per_b) : n_chunks;

    const auto* local_u32 = reinterpret_cast<const std::uint32_t*>(local_buf);
    for (std::size_t ch = c_beg; ch < c_end; ++ch) {
        const std::size_t g = ch * 8 + static_cast<std::size_t>(warp);
        const float2 v      = bf16x2_bits_to_float2(local_u32[g * 32 + static_cast<std::size_t>(lane)]);
        float amax          = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        }
        const __half sc_h = __float2half_rn(amax * (1.0f / 127.0f));
        const float sc    = __half2float(sc_h);
        const float inv   = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        int q0            = __float2int_rn(v.x * inv);
        int q1            = __float2int_rn(v.y * inv);
        q0                = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
        q1                = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
        s_q[warp][lane * 2]     = static_cast<std::int8_t>(q0);
        s_q[warp][lane * 2 + 1] = static_cast<std::int8_t>(q1);
        if (lane == 0) { s_sc[warp] = *reinterpret_cast<const std::uint16_t*>(&sc_h); }
        __syncthreads();
        if (tid < 32) {
            send_q4[ch * 32 + static_cast<std::size_t>(tid)] =
                reinterpret_cast<const uint4*>(s_q)[tid];
        } else if (tid == 32) {
            send_sc4[ch] = *reinterpret_cast<const uint4*>(s_sc);
        }
        __syncthreads();
    }

    // Handle any tail groups (n_groups % 8 != 0) on the last block
    if (bid == nblocks - 1 && (n_chunks * 8) < n_groups) {
        auto* send_sc_u16 = reinterpret_cast<std::uint16_t*>(send_base + n_groups * 64);
        const std::size_t g = n_chunks * 8 + static_cast<std::size_t>(warp);
        if (g < n_groups) {
            const float2 v = bf16x2_bits_to_float2(local_u32[g * 32 + static_cast<std::size_t>(lane)]);
            float amax     = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor(amax, off, 32));
            }
            const __half sc_h = __float2half_rn(amax * (1.0f / 127.0f));
            const float sc    = __half2float(sc_h);
            const float inv   = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            int q0            = __float2int_rn(v.x * inv);
            int q1            = __float2int_rn(v.y * inv);
            q0                = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
            q1                = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
            s_q[warp][lane * 2]     = static_cast<std::int8_t>(q0);
            s_q[warp][lane * 2 + 1] = static_cast<std::int8_t>(q1);
            __syncwarp();
            if (lane < 4) {
                send_q4[g * 4 + static_cast<std::size_t>(lane)] =
                    reinterpret_cast<const uint4*>(s_q[warp])[lane];
            }
            if (lane == 0) { send_sc_u16[g] = *reinterpret_cast<const std::uint16_t*>(&sc_h); }
        }
    }

    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(my_ready, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        if (!rocm_wait_flag_ge(peer_ready, epoch, failed_flag)) { s_abort = 1; }
    }
    __syncthreads();
    if (s_abort) { return; }

    auto* local_mut_u32 = reinterpret_cast<std::uint32_t*>(local_buf);
    for (std::size_t ch = c_beg; ch < c_end; ++ch) {
        if (tid < 32) {
            reinterpret_cast<uint4*>(s_q)[tid] =
                recv_q4[ch * 32 + static_cast<std::size_t>(tid)];
        } else if (tid == 32) {
            *reinterpret_cast<uint4*>(s_sc) = recv_sc4[ch];
        }
        __syncthreads();
        const std::size_t g   = ch * 8 + static_cast<std::size_t>(warp);
        const float rsc       = __half2float(__ushort_as_half(s_sc[warp]));
        const std::int8_t b0  = s_q[warp][lane * 2];
        const std::int8_t b1  = s_q[warp][lane * 2 + 1];
        const std::size_t idx = g * 32 + static_cast<std::size_t>(lane);
        const float2 a        = bf16x2_bits_to_float2(local_mut_u32[idx]);
        local_mut_u32[idx]    = pack_bf16x2(fmaf(static_cast<float>(b0), rsc, a.x),
                                            fmaf(static_cast<float>(b1), rsc, a.y));
        __syncthreads();
    }

    if (bid == nblocks - 1 && (n_chunks * 8) < n_groups) {
        const auto* recv_sc_u16 = reinterpret_cast<const std::uint16_t*>(recv_base + n_groups * 64);
        const std::size_t g     = n_chunks * 8 + static_cast<std::size_t>(warp);
        if (g < n_groups) {
            if (lane < 4) {
                reinterpret_cast<uint4*>(s_q[warp])[lane] =
                    recv_q4[g * 4 + static_cast<std::size_t>(lane)];
            }
            const float rsc = __half2float(__ushort_as_half(recv_sc_u16[g]));
            __syncwarp();
            const std::int8_t b0  = s_q[warp][lane * 2];
            const std::int8_t b1  = s_q[warp][lane * 2 + 1];
            const std::size_t idx = g * 32 + static_cast<std::size_t>(lane);
            const float2 a        = bf16x2_bits_to_float2(local_mut_u32[idx]);
            local_mut_u32[idx]    = pack_bf16x2(fmaf(static_cast<float>(b0), rsc, a.x),
                                                fmaf(static_cast<float>(b1), rsc, a.y));
        }
    }

    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(my_done, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    } else if (bid == 0 && tid >= nblocks && tid < static_cast<int>(RocmMailboxState::kMaxBlocks)) {
        __hip_atomic_store(&done_flags[rocm_flag_index(slot, rank, tid)], epoch, __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__global__ __launch_bounds__(256) void rocm_mailbox_allgather_bytes_kernel(
    std::uint8_t* __restrict__ dst_local, const std::uint8_t* __restrict__ src_local,
    std::uint8_t* __restrict__ dst_peer, std::uint8_t* __restrict__ send_ring,
    const std::uint8_t* __restrict__ recv_ring, std::uint32_t* __restrict__ ready_flags,
    std::uint32_t* __restrict__ done_flags, std::uint32_t* __restrict__ failed_flag,
    const std::uint64_t* __restrict__ seq_ptr, std::size_t send_bytes, std::size_t recv_bytes,
    std::size_t slot_stride_bytes, std::uint32_t ring_slots, int rank, int nblocks) {
    __shared__ std::uint64_t s_epoch;
    __shared__ int s_abort;

    const int tid = static_cast<int>(threadIdx.x);
    const int bid = static_cast<int>(blockIdx.x);
    if (tid == 0) {
        s_epoch = *seq_ptr;
        s_abort =
            (__hip_atomic_load(failed_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0);
    }
    __syncthreads();
    if (s_abort) { return; }

    const std::uint32_t epoch      = static_cast<std::uint32_t>(s_epoch);
    const std::uint32_t slot       = static_cast<std::uint32_t>((s_epoch - 1ULL) % ring_slots);
    const std::uint32_t prev_epoch = (s_epoch > ring_slots) ? (epoch - ring_slots) : 0u;
    const int peer                 = 1 - rank;

    std::uint32_t* my_ready   = &ready_flags[rocm_flag_index(slot, rank, bid)];
    std::uint32_t* peer_ready = &ready_flags[rocm_flag_index(slot, peer, bid)];
    std::uint32_t* my_done    = &done_flags[rocm_flag_index(slot, rank, bid)];
    std::uint32_t* peer_done  = &done_flags[rocm_flag_index(slot, peer, bid)];

    if (prev_epoch > 0u) {
        if (tid == 0) {
            if (!rocm_wait_flag_ge(peer_done, prev_epoch, failed_flag)) { s_abort = 1; }
        }
        __syncthreads();
        if (s_abort) { return; }
    }

    auto* send_slot       = send_ring + slot * slot_stride_bytes;
    const auto* recv_slot = recv_ring + slot * slot_stride_bytes;

    // Copy own slice both locally (src_local -> dst_local) and to send_slot.
    const std::size_t send_v16   = send_bytes / 16;
    const std::size_t per_b_send = (send_v16 + static_cast<std::size_t>(nblocks) - 1) / nblocks;
    const std::size_t s_beg      = static_cast<std::size_t>(bid) * per_b_send;
    const std::size_t s_end      = (s_beg + per_b_send < send_v16) ? (s_beg + per_b_send) : send_v16;
    for (std::size_t i = s_beg + static_cast<std::size_t>(tid); i < s_end; i += blockDim.x) {
        const uint4 v = reinterpret_cast<const uint4*>(src_local)[i];
        reinterpret_cast<uint4*>(dst_local)[i] = v;
        reinterpret_cast<uint4*>(send_slot)[i] = v;
    }
    if (bid == nblocks - 1) {
        for (std::size_t i = send_v16 * 16 + static_cast<std::size_t>(tid); i < send_bytes;
             i += blockDim.x) {
            const std::uint8_t b = src_local[i];
            dst_local[i]         = b;
            send_slot[i]         = b;
        }
    }

    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(my_ready, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        if (!rocm_wait_flag_ge(peer_ready, epoch, failed_flag)) { s_abort = 1; }
    }
    __syncthreads();
    if (s_abort) { return; }

    // Copy peer's slice from recv_slot -> dst_peer.
    const std::size_t recv_v16   = recv_bytes / 16;
    const std::size_t per_b_recv = (recv_v16 + static_cast<std::size_t>(nblocks) - 1) / nblocks;
    const std::size_t r_beg      = static_cast<std::size_t>(bid) * per_b_recv;
    const std::size_t r_end      = (r_beg + per_b_recv < recv_v16) ? (r_beg + per_b_recv) : recv_v16;
    for (std::size_t i = r_beg + static_cast<std::size_t>(tid); i < r_end; i += blockDim.x) {
        reinterpret_cast<uint4*>(dst_peer)[i] = reinterpret_cast<const uint4*>(recv_slot)[i];
    }
    if (bid == nblocks - 1) {
        for (std::size_t i = recv_v16 * 16 + static_cast<std::size_t>(tid); i < recv_bytes;
             i += blockDim.x) {
            dst_peer[i] = recv_slot[i];
        }
    }

    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(my_done, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    } else if (bid == 0 && tid >= nblocks && tid < static_cast<int>(RocmMailboxState::kMaxBlocks)) {
        __hip_atomic_store(&done_flags[rocm_flag_index(slot, rank, tid)], epoch, __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

int select_rocm_ar_blocks(const RocmMailboxState& mb, std::size_t chunk_bytes) {
    if (mb.fixed_blocks > 0) { return mb.fixed_blocks; }
    // Empirically tuned on 2x RX 9060 XT (RDNA4 gfx1200) with WC uint4 coalesced mailbox:
    //   <= 32 KiB (T=1..4 BF16): 2 blocks
    //   <= 64 KiB (T=5..9 INT8-G64): 8 blocks (5.85 ms x104 @ T=8)
    //   >  64 KiB (T=10..16 INT8-G64 & prefill): 16 blocks (9.48 ms x104 @ T=16, 8.26 ms @ T=12)
    if (chunk_bytes <= 32768) { return 2; }
    if (chunk_bytes <= 65536) { return 8; }
    return static_cast<int>(RocmMailboxState::kMaxBlocks);
}

} // namespace
#endif // NINFER_USE_ROCM

namespace {

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(message); }
}

void require_two_devices(const ExecutionContext& ec, const char* message) {
    require(ec.tp == 2 && ec.dev[0].has_value() && ec.dev[1].has_value(), message);
    require(ec.dev[0]->device != ec.dev[1]->device, message);
}

std::uint8_t* byte_offset(void* base, std::size_t offset) {
    return static_cast<std::uint8_t*>(base) + offset;
}

cudaError_t pull_peer(void* destination, const void* source, std::size_t bytes,
                      cudaStream_t stream) {
    return cudaMemcpyAsync(destination, source, bytes, cudaMemcpyDeviceToDevice, stream);
}

class CurrentDeviceGuard {
public:
    CurrentDeviceGuard() { CUDA_CHECK(cudaGetDevice(&previous_)); }

    ~CurrentDeviceGuard() {
        const cudaError_t status = cudaSetDevice(previous_);
        if (status != cudaSuccess) {
            std::fprintf(stderr, "GPU cleanup failed during cudaSetDevice: %s: %s\n",
                         cudaGetErrorName(status), cudaGetErrorString(status));
        }
    }

    CurrentDeviceGuard(const CurrentDeviceGuard&)            = delete;
    CurrentDeviceGuard& operator=(const CurrentDeviceGuard&) = delete;

    static void set(int device) { CUDA_CHECK(cudaSetDevice(device)); }

private:
    int previous_ = 0;
};

#ifndef NDEBUG
void require_resident_on(const void* pointer, int device, const char* message) {
    cudaPointerAttributes attributes{};
    CUDA_CHECK(cudaPointerGetAttributes(&attributes, pointer));
    require(attributes.type == cudaMemoryTypeDevice && attributes.device == device, message);
}

void require_disjoint(const void* first, std::size_t first_bytes, const void* second,
                      std::size_t second_bytes, const char* message) {
    const auto* a = static_cast<const std::uint8_t*>(first);
    const auto* b = static_cast<const std::uint8_t*>(second);
    require(a + first_bytes <= b || b + second_bytes <= a, message);
}
#endif

} // namespace

bool enable_peer_access(const ExecutionContext& ec) {
    if (ec.tp != 2 || !ec.dev[0].has_value() || !ec.dev[1].has_value()) { return false; }
    const int pair[2] = {ec.dev[0]->device, ec.dev[1]->device};
    if (pair[0] == pair[1]) { return false; }

    int forward = 0;
    int reverse = 0;
    CUDA_CHECK(cudaDeviceCanAccessPeer(&forward, pair[0], pair[1]));
    CUDA_CHECK(cudaDeviceCanAccessPeer(&reverse, pair[1], pair[0]));
    if (forward == 0 || reverse == 0) { return false; }

    const CurrentDeviceGuard guard;
    for (int rank = 0; rank < 2; ++rank) {
        CurrentDeviceGuard::set(pair[rank]);
        const cudaError_t status = cudaDeviceEnablePeerAccess(pair[1 - rank], 0);
        if (status == cudaErrorPeerAccessAlreadyEnabled) {
            cudaGetLastError();
            continue;
        }
        CUDA_CHECK(status);
    }
    return true;
}

PeerEvents::PeerEvents(const ExecutionContext& ec) {
    require_two_devices(ec, "PeerEvents: requires an ExecutionContext with two distinct devices");
    const CurrentDeviceGuard guard;
    cudaEvent_t created[4] = {nullptr, nullptr, nullptr, nullptr};
    for (int slot = 0; slot < 4; ++slot) {
        const int rank             = slot % 2;
        const cudaError_t creation = cudaSetDevice(ec.dev[rank]->device);
        cudaError_t status         = creation;
        if (status == cudaSuccess) {
            status = cudaEventCreateWithFlags(&created[slot], cudaEventDisableTiming);
        }
        if (status != cudaSuccess) {
            for (int done = 0; done < slot; ++done) { cudaEventDestroy(created[done]); }
            throw std::runtime_error(std::string("PeerEvents: event creation failed: ") +
                                     cudaGetErrorName(status) + ": " + cudaGetErrorString(status));
        }
    }
    inputs_ready_ = {created[0], created[1]};
    pull_done_    = {created[2], created[3]};
#if defined(NINFER_USE_ROCM)
    mailbox_ = std::make_unique<RocmMailboxState>(ec);
#endif
}

PeerEvents::~PeerEvents() {
    for (std::array<cudaEvent_t, 2>* group : {&inputs_ready_, &pull_done_}) {
        for (cudaEvent_t& event : *group) {
            if (event == nullptr) { continue; }
            const cudaError_t status = cudaEventDestroy(event);
            if (status != cudaSuccess) {
                std::fprintf(stderr, "GPU cleanup failed during cudaEventDestroy: %s: %s\n",
                             cudaGetErrorName(status), cudaGetErrorString(status));
            }
            event = nullptr;
        }
    }
}

PeerEvents::PeerEvents(PeerEvents&& other) noexcept
    : inputs_ready_(other.inputs_ready_), pull_done_(other.pull_done_)
#if defined(NINFER_USE_ROCM)
      ,
      mailbox_(std::move(other.mailbox_))
#endif
{
    other.inputs_ready_ = {nullptr, nullptr};
    other.pull_done_    = {nullptr, nullptr};
}

PeerEvents& PeerEvents::operator=(PeerEvents&& other) noexcept {
    inputs_ready_.swap(other.inputs_ready_);
    pull_done_.swap(other.pull_done_);
#if defined(NINFER_USE_ROCM)
    mailbox_.swap(other.mailbox_);
#endif
    return *this;
}

void allreduce_sum(const std::array<Tensor, 2>& buffer, const std::array<Tensor, 2>& staging,
                   const ExecutionContext& ec, const PeerEvents& events) {
    require_two_devices(ec,
                        "allreduce_sum: requires an ExecutionContext with two distinct devices");
    for (int rank = 0; rank < 2; ++rank) {
        require(buffer[rank].dtype == DType::BF16 && staging[rank].dtype == DType::BF16,
                "allreduce_sum: buffer/staging must be BF16");
        require(buffer[rank].data != nullptr && staging[rank].data != nullptr,
                "allreduce_sum: buffer/staging data must be non-null");
        require(buffer[rank].is_contiguous() && staging[rank].is_contiguous(),
                "allreduce_sum: buffer/staging must be contiguous");
        for (int d = 0; d < 4; ++d) {
            require(buffer[rank].ne[d] == buffer[0].ne[d] && staging[rank].ne[d] == buffer[0].ne[d],
                    "allreduce_sum: buffer/staging shapes must match on both devices");
        }
    }
    require(events.live(), "allreduce_sum: events must be live");

    const std::size_t bytes = buffer[0].bytes();
    if (bytes == 0) { return; }

#ifndef NDEBUG
    for (int rank = 0; rank < 2; ++rank) {
        require_resident_on(buffer[rank].data, ec.dev[rank]->device,
                            "allreduce_sum: buffer[r] must be resident on ec.dev[r]");
        require_resident_on(staging[rank].data, ec.dev[rank]->device,
                            "allreduce_sum: staging[r] must be resident on ec.dev[r]");
        require_disjoint(buffer[rank].data, bytes, staging[rank].data, bytes,
                         "allreduce_sum: staging[r] must not overlap buffer[r]");
    }
#endif

    const CurrentDeviceGuard guard;

#if defined(NINFER_USE_ROCM)
    if (RocmMailboxState* mb = events.rocm_mailbox(); mb != nullptr && !mb->use_uva) {
        const std::size_t total_elems = bytes / sizeof(__nv_bfloat16);
        const bool use_int8           = mb->use_int8_ar && total_elems >= 32768 && (total_elems % 64) == 0;
        if (use_int8) {
            const std::size_t total_groups    = total_elems / 64;
            const std::size_t wire_bytes      = total_groups * 66;
            const bool use_small              = (wire_bytes <= RocmMailboxState::kSmallSlotBytes);
            const std::size_t max_chunk_b     = use_small ? RocmMailboxState::kSmallSlotBytes
                                                          : RocmMailboxState::kChunkMaxBytes;
            const std::uint32_t ring_slots    = use_small ? RocmMailboxState::kRingSlots
                                                          : RocmMailboxState::kLargeSlots;
            const std::size_t max_chunk_grps  = max_chunk_b / 66;

            for (std::size_t g_off = 0; g_off < total_groups; g_off += max_chunk_grps) {
                const std::size_t chunk_grps  = std::min(max_chunk_grps, total_groups - g_off);
                const std::size_t chunk_wire  = chunk_grps * 66;
                const int nblocks             = select_rocm_ar_blocks(*mb, chunk_wire);

                for (int rank = 0; rank < 2; ++rank) {
                    const DeviceContext& local = *ec.dev[rank];
                    CurrentDeviceGuard::set(local.device);
                    std::uint64_t* seq_ptr =
                        use_small ? mb->dev_seq_small[rank] : mb->dev_seq_large[rank];
                    std::uint32_t* rdy = use_small ? mb->small_ready : mb->large_ready;
                    std::uint32_t* dn  = use_small ? mb->small_done : mb->large_done;
                    rocm_bump_seq_kernel<<<1, 1, 0, local.stream>>>(seq_ptr);
                    std::uint8_t* send_ring =
                        use_small ? mb->small_payload[rank] : mb->large_payload[rank];
                    const std::uint8_t* recv_ring =
                        use_small ? mb->small_payload[1 - rank] : mb->large_payload[1 - rank];
                    auto* local_ptr =
                        static_cast<__nv_bfloat16*>(buffer[rank].data) + g_off * 64;
                    rocm_mailbox_allreduce_int8_g64_kernel<<<dim3(nblocks), dim3(256), 0,
                                                             local.stream>>>(
                        local_ptr, send_ring, recv_ring, rdy, dn, mb->failed_flag, seq_ptr,
                        chunk_grps, max_chunk_b, ring_slots, rank, nblocks);
                    CUDA_CHECK(cudaGetLastError());
                }
            }
            return;
        }

        const bool use_small          = (bytes <= RocmMailboxState::kSmallSlotBytes);
        const std::size_t max_chunk_b =
            use_small ? RocmMailboxState::kSmallSlotBytes : RocmMailboxState::kChunkMaxBytes;
        const std::uint32_t ring_slots =
            use_small ? RocmMailboxState::kRingSlots : RocmMailboxState::kLargeSlots;
        const std::size_t max_chunk_elems = max_chunk_b / sizeof(__nv_bfloat16);

        for (std::size_t elem_off = 0; elem_off < total_elems; elem_off += max_chunk_elems) {
            const std::size_t chunk_elems = std::min(max_chunk_elems, total_elems - elem_off);
            const std::size_t chunk_bytes = chunk_elems * sizeof(__nv_bfloat16);
            const int nblocks             = select_rocm_ar_blocks(*mb, chunk_bytes);

            for (int rank = 0; rank < 2; ++rank) {
                const DeviceContext& local = *ec.dev[rank];
                CurrentDeviceGuard::set(local.device);
                std::uint64_t* seq_ptr =
                    use_small ? mb->dev_seq_small[rank] : mb->dev_seq_large[rank];
                std::uint32_t* rdy = use_small ? mb->small_ready : mb->large_ready;
                std::uint32_t* dn  = use_small ? mb->small_done : mb->large_done;
                rocm_bump_seq_kernel<<<1, 1, 0, local.stream>>>(seq_ptr);
                std::uint8_t* send_ring =
                    use_small ? mb->small_payload[rank] : mb->large_payload[rank];
                const std::uint8_t* recv_ring =
                    use_small ? mb->small_payload[1 - rank] : mb->large_payload[1 - rank];
                auto* local_ptr = static_cast<__nv_bfloat16*>(buffer[rank].data) + elem_off;
                rocm_mailbox_allreduce_bf16_kernel<<<dim3(nblocks), dim3(256), 0, local.stream>>>(
                    local_ptr, send_ring, recv_ring, rdy, dn, mb->failed_flag, seq_ptr, chunk_elems,
                    max_chunk_b, ring_slots, rank, nblocks);
                CUDA_CHECK(cudaGetLastError());
            }
        }
        return;
    }
#endif

    // CUDA / UVA fallback path
    for (int rank = 0; rank < 2; ++rank) {
        const DeviceContext& local = *ec.dev[rank];
        CurrentDeviceGuard::set(local.device);
        CUDA_CHECK(cudaEventRecord(events.inputs_ready(rank), local.stream));
    }

    for (int rank = 0; rank < 2; ++rank) {
        const DeviceContext& local = *ec.dev[rank];
        CurrentDeviceGuard::set(local.device);
        CUDA_CHECK(cudaStreamWaitEvent(local.stream, events.inputs_ready(1 - rank), 0));
        CUDA_CHECK(pull_peer(staging[rank].data, buffer[1 - rank].data, bytes, local.stream));
        CUDA_CHECK(cudaEventRecord(events.pull_done(rank), local.stream));
    }

    for (int rank = 0; rank < 2; ++rank) {
        const DeviceContext& local = *ec.dev[rank];
        CurrentDeviceGuard::set(local.device);
        CUDA_CHECK(cudaStreamWaitEvent(local.stream, events.pull_done(1 - rank), 0));
        Tensor accumulator = buffer[rank];
        detail::residual_add_launch(staging[rank], accumulator, local.stream);
    }
}

void allgather_rows(const std::array<Tensor, 2>& destination, const std::array<Tensor, 2>& part,
                    const ExecutionContext& ec, const PeerEvents& events) {
    require_two_devices(ec,
                        "allgather_rows: requires an ExecutionContext with two distinct devices");
    const DType dtype             = destination[0].dtype;
    const std::int32_t row_length = destination[0].ne[0];
    const std::int32_t total_rows = destination[0].ne[1];
    for (int rank = 0; rank < 2; ++rank) {
        require(destination[rank].dtype == dtype && part[rank].dtype == dtype,
                "allgather_rows: destination/part must share one dtype");
        require(destination[rank].data != nullptr && part[rank].data != nullptr,
                "allgather_rows: destination/part data must be non-null");
        require(destination[rank].is_contiguous() && part[rank].is_contiguous(),
                "allgather_rows: destination/part must be contiguous");
        require(destination[rank].ne[0] == row_length && part[rank].ne[0] == row_length,
                "allgather_rows: destination/part must agree on row length ne[0]");
        require(destination[rank].ne[1] == total_rows,
                "allgather_rows: both destinations must have the same row count");
        require(destination[rank].ne[2] == 1 && destination[rank].ne[3] == 1 &&
                    part[rank].ne[2] == 1 && part[rank].ne[3] == 1,
                "allgather_rows: destination/part must be two-dimensional [C, R]");
    }
    require(part[0].ne[1] + part[1].ne[1] == total_rows,
            "allgather_rows: owned row counts must sum to the destination row count");
    require(events.live(), "allgather_rows: events must be live");

    const std::size_t row_bytes = static_cast<std::size_t>(row_length) * dtype_size(dtype);
    const std::size_t block[2]  = {row_bytes * static_cast<std::size_t>(part[0].ne[1]),
                                   row_bytes * static_cast<std::size_t>(part[1].ne[1])};
    const std::size_t offset[2] = {0, block[0]};

#ifndef NDEBUG
    for (int rank = 0; rank < 2; ++rank) {
        require_resident_on(destination[rank].data, ec.dev[rank]->device,
                            "allgather_rows: destination[r] must be resident on ec.dev[r]");
        require_resident_on(part[rank].data, ec.dev[rank]->device,
                            "allgather_rows: part[r] must be resident on ec.dev[r]");
        require_disjoint(destination[rank].data, destination[rank].bytes(), part[rank].data,
                         block[rank], "allgather_rows: part[r] must not overlap destination[r]");
    }
#endif

    const CurrentDeviceGuard guard;

#if defined(NINFER_USE_ROCM)
    if (RocmMailboxState* mb = events.rocm_mailbox(); mb != nullptr && !mb->use_uva) {
        const std::size_t max_part_b = std::max(block[0], block[1]);
        const bool use_small         = (max_part_b <= RocmMailboxState::kSmallSlotBytes);
        const std::size_t max_chunk  =
            use_small ? RocmMailboxState::kSmallSlotBytes : RocmMailboxState::kChunkMaxBytes;
        const std::uint32_t ring_slots =
            use_small ? RocmMailboxState::kRingSlots : RocmMailboxState::kLargeSlots;

        for (std::size_t off = 0; off < max_part_b; off += max_chunk) {
            const std::size_t c0 = (off < block[0]) ? std::min(max_chunk, block[0] - off) : 0;
            const std::size_t c1 = (off < block[1]) ? std::min(max_chunk, block[1] - off) : 0;
            const int nblocks    = select_rocm_ar_blocks(*mb, std::max(c0, c1));

            for (int rank = 0; rank < 2; ++rank) {
                const DeviceContext& local = *ec.dev[rank];
                CurrentDeviceGuard::set(local.device);
                std::uint64_t* seq_ptr =
                    use_small ? mb->dev_seq_small[rank] : mb->dev_seq_large[rank];
                std::uint32_t* rdy = use_small ? mb->small_ready : mb->large_ready;
                std::uint32_t* dn  = use_small ? mb->small_done : mb->large_done;
                rocm_bump_seq_kernel<<<1, 1, 0, local.stream>>>(seq_ptr);
                std::uint8_t* send_ring =
                    use_small ? mb->small_payload[rank] : mb->large_payload[rank];
                const std::uint8_t* recv_ring =
                    use_small ? mb->small_payload[1 - rank] : mb->large_payload[1 - rank];
                const std::size_t s_bytes = (rank == 0) ? c0 : c1;
                const std::size_t r_bytes = (rank == 0) ? c1 : c0;
                auto* dst_local = byte_offset(destination[rank].data, offset[rank] + off);
                const auto* src_local =
                    static_cast<const std::uint8_t*>(part[rank].data) + off;
                auto* dst_peer = byte_offset(destination[rank].data, offset[1 - rank] + off);
                rocm_mailbox_allgather_bytes_kernel<<<dim3(nblocks), dim3(256), 0, local.stream>>>(
                    dst_local, src_local, dst_peer, send_ring, recv_ring, rdy, dn, mb->failed_flag,
                    seq_ptr, s_bytes, r_bytes, max_chunk, ring_slots, rank, nblocks);
                CUDA_CHECK(cudaGetLastError());
            }
        }
        return;
    }
#endif

    for (int rank = 0; rank < 2; ++rank) {
        const DeviceContext& local = *ec.dev[rank];
        CurrentDeviceGuard::set(local.device);
        CUDA_CHECK(cudaEventRecord(events.inputs_ready(rank), local.stream));
    }

    for (int rank = 0; rank < 2; ++rank) {
        const DeviceContext& local = *ec.dev[rank];
        CurrentDeviceGuard::set(local.device);
        CUDA_CHECK(cudaStreamWaitEvent(local.stream, events.inputs_ready(1 - rank), 0));
        CUDA_CHECK(cudaMemcpyAsync(byte_offset(destination[rank].data, offset[rank]),
                                   part[rank].data, block[rank], cudaMemcpyDeviceToDevice,
                                   local.stream));
        CUDA_CHECK(pull_peer(byte_offset(destination[rank].data, offset[1 - rank]),
                             part[1 - rank].data, block[1 - rank], local.stream));
        CUDA_CHECK(cudaEventRecord(events.pull_done(rank), local.stream));
    }

    for (int rank = 0; rank < 2; ++rank) {
        const DeviceContext& local = *ec.dev[rank];
        CurrentDeviceGuard::set(local.device);
        CUDA_CHECK(cudaStreamWaitEvent(local.stream, events.pull_done(1 - rank), 0));
    }
}

} // namespace ninfer::ops
