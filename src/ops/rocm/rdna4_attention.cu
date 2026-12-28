// Implements: src/ops/rocm/rdna4_attention.h
//
// RDNA4 (gfx1200) Wave32 Flash-Attention kernels:
//   - D=128 fits 4 elements/lane across a single 32-lane Wave32 (100% register resident!)
//   - Exploits Muse-Glimmer 1.5's 16:1 GQA ratio by sharing K/V loads across query-head warps.

#include "ops/rocm/rdna4_attention.h"

#include "core/device.h"
#include "ops/common/math.cuh"
#include "ops/common/math.h"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace ninfer::ops::rocm {
namespace {

constexpr int kHeadDim128 = 128;

// Runtime GPU architecture check so multi-arch fatbins (gfx1030/gfx110x/gfx120x) automatically
// use gfx12 WMMA FlashAttention-2 on RDNA4 and fast Shared-KV FlashAttention on RDNA2/RDNA3.
bool current_device_is_gfx12() {
#if defined(NINFER_USE_ROCM)
    static int cached[16] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
    int dev               = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) { return false; }
    if (cached[dev] < 0) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) == hipSuccess &&
            std::strncmp(prop.gcnArchName, "gfx12", 5) == 0) {
            cached[dev] = 1;
        } else {
            cached[dev] = 0;
        }
    }
    return cached[dev] == 1;
#else
    return false;
#endif
}

__device__ __forceinline__ int i_min(int a, int b) { return a < b ? a : b; }
__device__ __forceinline__ int i_max(int a, int b) { return a > b ? a : b; }

// ---- KV Cache Append (BF16 or INT8-G64) ------------------------------------

__global__ __launch_bounds__(128) void kv_append_bf16_d128_kernel(
    const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    const std::int32_t* __restrict__ positions, __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache, std::int32_t n_kv_heads, std::int32_t kv_cap,
    bool cyclic) {
    const int h   = static_cast<int>(blockIdx.x);
    const int tok = static_cast<int>(blockIdx.y);
    const int d   = static_cast<int>(threadIdx.x); // 0..127
    const int pos = positions[tok];
    if (pos < 0) { return; }
    const int slot = cyclic ? (pos % kv_cap) : pos;
    if (slot >= kv_cap) { return; }

    const std::int64_t src_i = (static_cast<std::int64_t>(tok) * n_kv_heads + h) * kHeadDim128 + d;
    const std::int64_t dst_i = (static_cast<std::int64_t>(slot) * n_kv_heads + h) * kHeadDim128 + d;
    k_cache[dst_i]           = k[src_i];
    v_cache[dst_i]           = v[src_i];
}

__global__ __launch_bounds__(128) void kv_append_int8_g64_d128_kernel(
    const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    const std::int32_t* __restrict__ positions, std::int8_t* __restrict__ k_cache,
    std::int8_t* __restrict__ v_cache, std::uint16_t* __restrict__ k_scales,
    std::uint16_t* __restrict__ v_scales, std::int32_t n_kv_heads, std::int32_t kv_cap,
    bool cyclic) {
    // 128 threads = 2 groups of 64 (each group = 2 Wave32s)
    const int h   = static_cast<int>(blockIdx.x);
    const int tok = static_cast<int>(blockIdx.y);
    const int d   = static_cast<int>(threadIdx.x); // 0..127
    const int pos = positions[tok];
    if (pos < 0) { return; }
    const int slot = cyclic ? (pos % kv_cap) : pos;
    if (slot >= kv_cap) { return; }

    const std::int64_t src_i = (static_cast<std::int64_t>(tok) * n_kv_heads + h) * kHeadDim128 + d;
    const std::int64_t dst_i = (static_cast<std::int64_t>(slot) * n_kv_heads + h) * kHeadDim128 + d;

    const float kf = __bfloat162float(k[src_i]);
    const float vf = __bfloat162float(v[src_i]);

    const int grp = d >> 6; // 0 or 1
    const int w   = (d >> 5) & 1;
    __shared__ float s_kmax[2][2];
    __shared__ float s_vmax[2][2];
    const float km = warp_max(fabsf(kf));
    const float vm = warp_max(fabsf(vf));
    if ((d & 31) == 0) {
        s_kmax[grp][w] = km;
        s_vmax[grp][w] = vm;
    }
    __syncthreads();

    const float k_amax = fmaxf(s_kmax[grp][0], s_kmax[grp][1]);
    const float v_amax = fmaxf(s_vmax[grp][0], s_vmax[grp][1]);
    const __half ks_h  = __float2half_rn(k_amax / 127.0f);
    const __half vs_h  = __float2half_rn(v_amax / 127.0f);
    const float ks     = __half2float(ks_h);
    const float vs     = __half2float(vs_h);
    const float k_inv  = (ks > 0.0f) ? (1.0f / ks) : 0.0f;
    const float v_inv  = (vs > 0.0f) ? (1.0f / vs) : 0.0f;

    const int kq = i_max(-127, i_min(127, __float2int_rn(kf * k_inv)));
    const int vq = i_max(-127, i_min(127, __float2int_rn(vf * v_inv)));
    k_cache[dst_i] = static_cast<std::int8_t>(kq);
    v_cache[dst_i] = static_cast<std::int8_t>(vq);

    if ((d & 63) == 0) {
        const std::int64_t sc_i = (static_cast<std::int64_t>(slot) * n_kv_heads + h) * 2 + grp;
        k_scales[sc_i]          = *reinterpret_cast<const std::uint16_t*>(&ks_h);
        v_scales[sc_i]          = *reinterpret_cast<const std::uint16_t*>(&vs_h);
    }
}

// ---- Causal GQA Flash-Attention (D=128, Wave32, Shared-KV 4 Q-heads/CTA) ---
// Each block processes 4 query heads sharing 1 KV head at 1 query token:
//   - 128 threads = 4 Wave32s, 1 Wave32 per query head.
//   - Each lane holds 4 elements of Q (and 4 elements of O accumulator) in registers!
//   - K and V tiles of 16 positions are loaded cooperatively into LDS ONCE and reused by all 4 Q warps
//     (4x fewer VRAM reads; full 16:1 GQA sharing across 4 CTAs hits L2 cache!).

template <bool Int8Kv>
__global__ __launch_bounds__(128, 4) void gqa_causal_d128_kernel(
    const __nv_bfloat16* __restrict__ q, const std::int32_t* __restrict__ positions,
    const void* __restrict__ k_cache_v, const void* __restrict__ v_cache_v,
    const std::uint16_t* __restrict__ k_scales, const std::uint16_t* __restrict__ v_scales,
    const __nv_bfloat16* __restrict__ gate, __nv_bfloat16* __restrict__ out, std::int32_t n_q_heads,
    std::int32_t n_kv_heads, std::int32_t kv_cap, std::int32_t window_size, float scale) {
    constexpr int kTileKV = 16;
    __shared__ float s_k[kTileKV][kHeadDim128]; // 8 KiB
    __shared__ float s_v[kTileKV][kHeadDim128]; // 8 KiB

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;   // 0..3
    const int lane     = tid & 31;   // 0..31 -> owns dims [4*lane .. 4*lane+3]
    const int q_group  = static_cast<int>(blockIdx.x);
    const int tok      = static_cast<int>(blockIdx.y);
    const int q_head   = q_group * 4 + warp;
    const int gqa_ratio = n_q_heads / n_kv_heads;
    const int kv_head  = (q_group * 4) / gqa_ratio;

    const int q_pos = positions[tok];
    if (q_pos < 0) { return; }

    const int start_pos =
        (window_size > 0 && q_pos >= window_size) ? (q_pos - window_size + 1) : 0;
    const int end_pos = q_pos + 1;

    const float scale_log2e = scale * 1.4426950408889634f;
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (q_head < n_q_heads) {
        const __nv_bfloat16* qp =
            q + (static_cast<std::int64_t>(tok) * n_q_heads + q_head) * kHeadDim128 + lane * 4;
        const float2 p0 = bf16x2_bits_to_float2(*reinterpret_cast<const std::uint32_t*>(qp));
        const float2 p1 = bf16x2_bits_to_float2(*reinterpret_cast<const std::uint32_t*>(qp + 2));
        q0              = p0.x * scale_log2e;
        q1              = p0.y * scale_log2e;
        q2              = p1.x * scale_log2e;
        q3              = p1.y * scale_log2e;
    }

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    const auto* kc_bf16 = static_cast<const __nv_bfloat16*>(k_cache_v);
    const auto* vc_bf16 = static_cast<const __nv_bfloat16*>(v_cache_v);
    const auto* kc_i8   = static_cast<const std::int8_t*>(k_cache_v);
    const auto* vc_i8   = static_cast<const std::int8_t*>(v_cache_v);

    for (int tile_pos = start_pos; tile_pos < end_pos; tile_pos += kTileKV) {
        const int tile_len = i_min(kTileKV, end_pos - tile_pos);

        // Cooperative load of tile_len x 128 K and V into LDS (128 threads -> 1 thread per dim)
        for (int t = 0; t < tile_len; ++t) {
            const int p    = tile_pos + t;
            const int slot = (window_size > 0) ? (p % kv_cap) : p;
            const std::int64_t base =
                (static_cast<std::int64_t>(slot) * n_kv_heads + kv_head) * kHeadDim128;
            if constexpr (Int8Kv) {
                const int grp           = tid >> 6;
                const std::int64_t sc_i = (static_cast<std::int64_t>(slot) * n_kv_heads + kv_head) * 2 + grp;
                const float ks          = __half2float(__ushort_as_half(k_scales[sc_i]));
                const float vs          = __half2float(__ushort_as_half(v_scales[sc_i]));
                s_k[t][tid]             = static_cast<float>(kc_i8[base + tid]) * ks;
                s_v[t][tid]             = static_cast<float>(vc_i8[base + tid]) * vs;
            } else {
                s_k[t][tid] = __bfloat162float(kc_bf16[base + tid]);
                s_v[t][tid] = __bfloat162float(vc_bf16[base + tid]);
            }
        }
        __syncthreads();

        if (q_head < n_q_heads) {
            const int d0 = lane * 4;
            for (int t = 0; t < tile_len; ++t) {
                float dot = q0 * s_k[t][d0] + q1 * s_k[t][d0 + 1] + q2 * s_k[t][d0 + 2] +
                            q3 * s_k[t][d0 + 3];
                dot = warp_sum(dot);

                const float m_new = fmaxf(m_max, dot);
                const float alpha = exp2f(m_max - m_new);
                const float p_val = exp2f(dot - m_new);
                l_sum             = l_sum * alpha + p_val;
                o0                = o0 * alpha + p_val * s_v[t][d0];
                o1                = o1 * alpha + p_val * s_v[t][d0 + 1];
                o2                = o2 * alpha + p_val * s_v[t][d0 + 2];
                o3                = o3 * alpha + p_val * s_v[t][d0 + 3];
                m_max             = m_new;
            }
        }
        __syncthreads();
    }

    if (q_head < n_q_heads) {
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        const std::int64_t off =
            (static_cast<std::int64_t>(tok) * n_q_heads + q_head) * kHeadDim128 + lane * 4;
        float r0 = o0 * inv_l, r1 = o1 * inv_l, r2 = o2 * inv_l, r3 = o3 * inv_l;
        if (gate != nullptr) {
            const __nv_bfloat16* gp = gate + off;
            const float2 g0 = bf16x2_bits_to_float2(*reinterpret_cast<const std::uint32_t*>(gp));
            const float2 g1 = bf16x2_bits_to_float2(*reinterpret_cast<const std::uint32_t*>(gp + 2));
            r0 *= sigmoid(g0.x);
            r1 *= sigmoid(g0.y);
            r2 *= sigmoid(g1.x);
            r3 *= sigmoid(g1.y);
        }
        __nv_bfloat16* op                     = out + off;
        *reinterpret_cast<std::uint32_t*>(op) = pack_bf16x2(r0, r1);
        *reinterpret_cast<std::uint32_t*>(op + 2) = pack_bf16x2(r2, r3);
    }
}

// ---- RDNA4 WMMA 16x16x16 FlashAttention-2 (T=5..16, D=128, 4-Warp Split-KV) ----
// Each CTA processes 1 Q-head x up to 16 query tokens (32 CTAs = 100% of RX 9060 XT CUs!).
// Inside each CTA, 4 warps partition KV positions in 16-pos tiles (64 KV pos/iter):
//   - S = K[16, 128] @ Q[16, 128]^T via 8 WMMAs (C-frag directly gives P in exact B-frag layout!)
//   - Softmax across 16 KV positions uses ONLY ONE __shfl_xor(..., 16) + exp2f!
//   - O[128, 16] += V^T[128, 16] @ P[16, 16] via 8 WMMAs with ZERO transpose on P!
//   - Final 4-warp online-softmax merge in LDS + optional fused Sigmoid(gate) epilogue!
using attn_bf16x8_t = short __attribute__((ext_vector_type(8)));
using attn_fp32x8_t = float __attribute__((ext_vector_type(8)));

template <bool Int8Kv>
__global__ __launch_bounds__(128, 2) void gqa_wmma_t16_d128_kernel(
    const __nv_bfloat16* __restrict__ q, const std::int32_t* __restrict__ positions,
    const void* __restrict__ k_cache_v, const void* __restrict__ v_cache_v,
    const std::uint16_t* __restrict__ k_scales, const std::uint16_t* __restrict__ v_scales,
    const __nv_bfloat16* __restrict__ gate, __nv_bfloat16* __restrict__ out, std::int32_t n_tok,
    std::int32_t n_q_heads, std::int32_t n_kv_heads, std::int32_t kv_cap, std::int32_t window_size,
    float scale) {
    __shared__ __align__(16) short s_q[16 * 136];
    __shared__ __align__(16) short s_kv[4][128 * 18];
    __shared__ std::int32_t s_pos[16];
    __shared__ float s_m[4][16];
    __shared__ float s_l[4][16];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qh   = static_cast<int>(blockIdx.x);
    if (qh >= n_q_heads) { return; }
    const int kvh   = qh / (n_q_heads / n_kv_heads);
    const int w_row = lane & 15;
    const int khalf = lane >> 4;

    if (tid < 16) { s_pos[tid] = (tid < n_tok) ? positions[tid] : -1; }

    for (int i = tid; i < 16 * 16; i += 128) {
        const int tok = i >> 4;
        const int d8  = (i & 15) * 8;
        uint4 v       = make_uint4(0u, 0u, 0u, 0u);
        if (tok < n_tok) {
            v = *reinterpret_cast<const uint4*>(
                q + (static_cast<std::int64_t>(tok) * n_q_heads + qh) * kHeadDim128 + d8);
        }
        *reinterpret_cast<uint4*>(&s_q[tok * 136 + d8]) = v;
    }
    __syncthreads();

    // Find CTA-wide [min_start, max_end) over all valid positions (skipping inert -1 slots!)
    int min_p = 1 << 30;
    int max_p = -1;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int pi = s_pos[i];
        if (pi >= 0) {
            min_p = i_min(min_p, pi);
            max_p = i_max(max_p, pi);
        }
    }
    if (max_p < 0) { return; }

    const int min_start =
        (window_size > 0 && min_p >= window_size) ? (min_p - window_size + 1) : 0;
    const int max_end       = max_p + 1;
    const float scale_log2e = scale * 1.4426950408889634f;
    const int my_qpos       = s_pos[w_row];

    attn_fp32x8_t o_acc[8];
#pragma unroll
    for (int dc = 0; dc < 8; ++dc) { o_acc[dc] = {0, 0, 0, 0, 0, 0, 0, 0}; }
    float m_max = -1e30f;
    float l_sum = 0.0f;

    const auto* kc_bf16 = static_cast<const __nv_bfloat16*>(k_cache_v);
    const auto* vc_bf16 = static_cast<const __nv_bfloat16*>(v_cache_v);
    const auto* kc_i8   = static_cast<const std::int8_t*>(k_cache_v);
    const auto* vc_i8   = static_cast<const std::int8_t*>(v_cache_v);

    short* my_kv  = s_kv[warp];
    const int grp = lane >> 4; // 0 (d=0..63) or 1 (d=64..127)

    for (int tile_pos = min_start + warp * 16; tile_pos < max_end; tile_pos += 64) {
        const int tile_len = i_min(16, max_end - tile_pos);

        for (int t = 0; t < tile_len; ++t) {
            const int p    = tile_pos + t;
            const int slot = (window_size > 0) ? (p % kv_cap) : p;
            const std::int64_t base =
                (static_cast<std::int64_t>(slot) * n_kv_heads + kvh) * kHeadDim128 + lane * 4;
            if constexpr (Int8Kv) {
                const std::int64_t sci =
                    (static_cast<std::int64_t>(slot) * n_kv_heads + kvh) * 2 + grp;
                const float ks       = __half2float(__ushort_as_half(k_scales[sci]));
                const std::uint32_t kw = *reinterpret_cast<const std::uint32_t*>(kc_i8 + base);
                const short b0 = static_cast<short>(
                    __float_as_uint(static_cast<float>(static_cast<std::int8_t>(kw & 0xffu)) * ks) >>
                    16);
                const short b1 = static_cast<short>(
                    __float_as_uint(
                        static_cast<float>(static_cast<std::int8_t>((kw >> 8) & 0xffu)) * ks) >>
                    16);
                const short b2 = static_cast<short>(
                    __float_as_uint(
                        static_cast<float>(static_cast<std::int8_t>((kw >> 16) & 0xffu)) * ks) >>
                    16);
                const short b3 = static_cast<short>(
                    __float_as_uint(static_cast<float>(static_cast<std::int8_t>(kw >> 24)) * ks) >>
                    16);
                const std::uint64_t packed =
                    static_cast<std::uint64_t>(static_cast<std::uint16_t>(b0)) |
                    (static_cast<std::uint64_t>(static_cast<std::uint16_t>(b1)) << 16) |
                    (static_cast<std::uint64_t>(static_cast<std::uint16_t>(b2)) << 32) |
                    (static_cast<std::uint64_t>(static_cast<std::uint16_t>(b3)) << 48);
                *reinterpret_cast<std::uint64_t*>(&my_kv[t * 136 + lane * 4]) = packed;
            } else {
                *reinterpret_cast<std::uint64_t*>(&my_kv[t * 136 + lane * 4]) =
                    *reinterpret_cast<const std::uint64_t*>(kc_bf16 + base);
            }
        }
        if (tile_len < 16) {
            for (int t = tile_len; t < 16; ++t) {
                *reinterpret_cast<std::uint64_t*>(&my_kv[t * 136 + lane * 4]) = 0ULL;
            }
        }
        __syncwarp();

        attn_fp32x8_t s_frag = {0, 0, 0, 0, 0, 0, 0, 0};
#if defined(__gfx1200__) || defined(__gfx1201__)
#pragma unroll
        for (int dc = 0; dc < 8; ++dc) {
            const int d_off       = dc * 16 + khalf * 8;
            const attn_bf16x8_t af = *reinterpret_cast<const attn_bf16x8_t*>(&my_kv[w_row * 136 + d_off]);
            const attn_bf16x8_t bf = *reinterpret_cast<const attn_bf16x8_t*>(&s_q[w_row * 136 + d_off]);
            s_frag = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af, bf, s_frag);
        }
#endif

        float local_max = -1e30f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int p      = tile_pos + khalf * 8 + i;
            const bool valid = (p < max_end) && (my_qpos >= 0) && (p <= my_qpos) &&
                               (window_size <= 0 || p > my_qpos - window_size);
            const float val = valid ? (s_frag[i] * scale_log2e) : -1e30f;
            s_frag[i]       = val;
            local_max       = fmaxf(local_max, val);
        }
        const float tile_max = fmaxf(local_max, __shfl_xor(local_max, 16, 32));
        const float m_new    = fmaxf(m_max, tile_max);
        const float alpha    = (m_max > -1e20f) ? exp2f(m_max - m_new) : 0.0f;

        attn_bf16x8_t p_bf16;
        float local_sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float p_val = (s_frag[i] > -1e20f) ? exp2f(s_frag[i] - m_new) : 0.0f;
            local_sum += p_val;
            p_bf16[i] = static_cast<short>(__float_as_uint(p_val) >> 16);
        }
        const float tile_sum = local_sum + __shfl_xor(local_sum, 16, 32);
        l_sum                = l_sum * alpha + tile_sum;
        m_max                = m_new;

#pragma unroll
        for (int dc = 0; dc < 8; ++dc) {
#pragma unroll
            for (int i = 0; i < 8; ++i) { o_acc[dc][i] *= alpha; }
        }

        __syncwarp();
        const int d0 = lane * 4;
        for (int t = 0; t < tile_len; ++t) {
            const int p    = tile_pos + t;
            const int slot = (window_size > 0) ? (p % kv_cap) : p;
            const std::int64_t base =
                (static_cast<std::int64_t>(slot) * n_kv_heads + kvh) * kHeadDim128 + d0;
            if constexpr (Int8Kv) {
                const std::int64_t sci =
                    (static_cast<std::int64_t>(slot) * n_kv_heads + kvh) * 2 + grp;
                const float vs       = __half2float(__ushort_as_half(v_scales[sci]));
                const std::uint32_t vw = *reinterpret_cast<const std::uint32_t*>(vc_i8 + base);
                my_kv[(d0 + 0) * 18 + t] = static_cast<short>(
                    __float_as_uint(static_cast<float>(static_cast<std::int8_t>(vw & 0xffu)) * vs) >>
                    16);
                my_kv[(d0 + 1) * 18 + t] = static_cast<short>(
                    __float_as_uint(
                        static_cast<float>(static_cast<std::int8_t>((vw >> 8) & 0xffu)) * vs) >>
                    16);
                my_kv[(d0 + 2) * 18 + t] = static_cast<short>(
                    __float_as_uint(
                        static_cast<float>(static_cast<std::int8_t>((vw >> 16) & 0xffu)) * vs) >>
                    16);
                my_kv[(d0 + 3) * 18 + t] = static_cast<short>(
                    __float_as_uint(static_cast<float>(static_cast<std::int8_t>(vw >> 24)) * vs) >>
                    16);
            } else {
                const std::uint64_t raw = *reinterpret_cast<const std::uint64_t*>(vc_bf16 + base);
                my_kv[(d0 + 0) * 18 + t] = static_cast<short>(raw & 0xffffu);
                my_kv[(d0 + 1) * 18 + t] = static_cast<short>((raw >> 16) & 0xffffu);
                my_kv[(d0 + 2) * 18 + t] = static_cast<short>((raw >> 32) & 0xffffu);
                my_kv[(d0 + 3) * 18 + t] = static_cast<short>((raw >> 48) & 0xffffu);
            }
        }
        if (tile_len < 16) {
            for (int t = tile_len; t < 16; ++t) {
                my_kv[(d0 + 0) * 18 + t] = 0;
                my_kv[(d0 + 1) * 18 + t] = 0;
                my_kv[(d0 + 2) * 18 + t] = 0;
                my_kv[(d0 + 3) * 18 + t] = 0;
            }
        }
        __syncwarp();

#if defined(__gfx1200__) || defined(__gfx1201__)
#pragma unroll
        for (int dc = 0; dc < 8; ++dc) {
            // The transposed tile has a 36-byte pitch, not vector alignment.
            attn_bf16x8_t vf;
            __builtin_memcpy(&vf, &my_kv[(dc * 16 + w_row) * 18 + khalf * 8], sizeof(vf));
            o_acc[dc] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(vf, p_bf16, o_acc[dc]);
        }
#endif
        __syncwarp();
    }

    if (khalf == 0) {
        s_m[warp][w_row] = m_max;
        s_l[warp][w_row] = l_sum;
    }
    __syncthreads();

    const float m_tot =
        fmaxf(fmaxf(s_m[0][w_row], s_m[1][w_row]), fmaxf(s_m[2][w_row], s_m[3][w_row]));
    const float w_scale = (m_max > -1e20f) ? exp2f(m_max - m_tot) : 0.0f;
    float l_tot         = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (s_m[w][w_row] > -1e20f) { l_tot += s_l[w][w_row] * exp2f(s_m[w][w_row] - m_tot); }
    }
    const float inv_l = (l_tot > 0.0f) ? (w_scale / l_tot) : 0.0f;

    float* s_of = reinterpret_cast<float*>(s_kv);
    for (int half_d = 0; half_d < 2; ++half_d) {
        __syncthreads();
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int dc = half_d * 4 + c;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d                         = c * 16 + khalf * 8 + i;
                s_of[(warp * 16 + w_row) * 64 + d] = o_acc[dc][i] * inv_l;
            }
        }
        __syncthreads();
        for (int idx = tid; idx < n_tok * 64; idx += 128) {
            const int tok = idx >> 6;
            if (s_pos[tok] < 0) { continue; }
            const int d64 = idx & 63;
            const int d   = half_d * 64 + d64;
            float val     = s_of[(0 * 16 + tok) * 64 + d64] + s_of[(1 * 16 + tok) * 64 + d64] +
                            s_of[(2 * 16 + tok) * 64 + d64] + s_of[(3 * 16 + tok) * 64 + d64];
            const std::int64_t off =
                (static_cast<std::int64_t>(tok) * n_q_heads + qh) * kHeadDim128 + d;
            if (gate != nullptr) { val *= sigmoid(__bfloat162float(gate[off])); }
            out[off] = __float2bfloat16_rn(val);
        }
    }
}

// DFlash2 Non-Causal SWA via RDNA4 WMMA 16x16x16 (q_len <= 16, 4-warp split-KV per Q-head!)
__global__ __launch_bounds__(128, 2) void dflash2_swa_wmma_t16_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ qk,
    const __nv_bfloat16* __restrict__ qv, const __nv_bfloat16* __restrict__ ctx_k,
    const __nv_bfloat16* __restrict__ ctx_v, __nv_bfloat16* __restrict__ out,
    std::int32_t ctx_len_arg, const std::int32_t* __restrict__ d_ctx_len, std::int32_t ctx_cap,
    std::int32_t q_len, std::int32_t n_q_heads, std::int32_t n_kv_heads, std::int32_t window_size,
    float scale) {
    __shared__ __align__(16) short s_q[16 * 136];
    __shared__ __align__(16) short s_kv[4][128 * 18];
    __shared__ float s_m[4][16];
    __shared__ float s_l[4][16];

    const std::int32_t ctx_len = (d_ctx_len != nullptr) ? *d_ctx_len : ctx_len_arg;
    const int tid              = static_cast<int>(threadIdx.x);
    const int warp             = tid >> 5;
    const int lane             = tid & 31;
    const int qh               = static_cast<int>(blockIdx.x);
    if (qh >= n_q_heads) { return; }
    const int kvh   = qh / (n_q_heads / n_kv_heads);
    const int w_row = lane & 15;
    const int khalf = lane >> 4;

    for (int i = tid; i < 16 * 16; i += 128) {
        const int tok = i >> 4;
        const int d8  = (i & 15) * 8;
        uint4 v       = make_uint4(0u, 0u, 0u, 0u);
        if (tok < q_len) {
            v = *reinterpret_cast<const uint4*>(
                q + (static_cast<std::int64_t>(tok) * n_q_heads + qh) * kHeadDim128 + d8);
        }
        *reinterpret_cast<uint4*>(&s_q[tok * 136 + d8]) = v;
    }
    __syncthreads();

    const int ctx_beg   = (ctx_len > window_size) ? (ctx_len - window_size) : 0;
    const int ctx_count = ctx_len - ctx_beg;
    const int total_kv  = ctx_count + q_len;
    const float scale_log2e = scale * 1.4426950408889634f;

    attn_fp32x8_t o_acc[8];
#pragma unroll
    for (int dc = 0; dc < 8; ++dc) { o_acc[dc] = {0, 0, 0, 0, 0, 0, 0, 0}; }
    float m_max  = -1e30f;
    float l_sum  = 0.0f;
    short* my_kv = s_kv[warp];

    for (int tile_k = warp * 16; tile_k < total_kv; tile_k += 64) {
        const int tile_len = i_min(16, total_kv - tile_k);

        for (int t = 0; t < tile_len; ++t) {
            const int ki = tile_k + t;
            const __nv_bfloat16* kp;
            if (ki < ctx_count) {
                const int slot = (ctx_beg + ki) % ctx_cap;
                kp = ctx_k + (static_cast<std::int64_t>(slot) * n_kv_heads + kvh) * kHeadDim128 +
                     lane * 4;
            } else {
                const int j = ki - ctx_count;
                kp = qk + (static_cast<std::int64_t>(j) * n_kv_heads + kvh) * kHeadDim128 + lane * 4;
            }
            *reinterpret_cast<std::uint64_t*>(&my_kv[t * 136 + lane * 4]) =
                *reinterpret_cast<const std::uint64_t*>(kp);
        }
        if (tile_len < 16) {
            for (int t = tile_len; t < 16; ++t) {
                *reinterpret_cast<std::uint64_t*>(&my_kv[t * 136 + lane * 4]) = 0ULL;
            }
        }
        __syncwarp();

        attn_fp32x8_t s_frag = {0, 0, 0, 0, 0, 0, 0, 0};
#if defined(__gfx1200__) || defined(__gfx1201__)
#pragma unroll
        for (int dc = 0; dc < 8; ++dc) {
            const int d_off        = dc * 16 + khalf * 8;
            const attn_bf16x8_t af = *reinterpret_cast<const attn_bf16x8_t*>(&my_kv[w_row * 136 + d_off]);
            const attn_bf16x8_t bf = *reinterpret_cast<const attn_bf16x8_t*>(&s_q[w_row * 136 + d_off]);
            s_frag = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af, bf, s_frag);
        }
#endif

        float local_max = -1e30f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int ki     = tile_k + khalf * 8 + i;
            const bool valid = (ki < total_kv) && (w_row < q_len);
            const float val  = valid ? (s_frag[i] * scale_log2e) : -1e30f;
            s_frag[i]        = val;
            local_max        = fmaxf(local_max, val);
        }
        const float tile_max = fmaxf(local_max, __shfl_xor(local_max, 16, 32));
        const float m_new    = fmaxf(m_max, tile_max);
        const float alpha    = (m_max > -1e20f) ? exp2f(m_max - m_new) : 0.0f;

        attn_bf16x8_t p_bf16;
        float local_sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float p_val = (s_frag[i] > -1e20f) ? exp2f(s_frag[i] - m_new) : 0.0f;
            local_sum += p_val;
            p_bf16[i] = static_cast<short>(__float_as_uint(p_val) >> 16);
        }
        const float tile_sum = local_sum + __shfl_xor(local_sum, 16, 32);
        l_sum                = l_sum * alpha + tile_sum;
        m_max                = m_new;

#pragma unroll
        for (int dc = 0; dc < 8; ++dc) {
#pragma unroll
            for (int i = 0; i < 8; ++i) { o_acc[dc][i] *= alpha; }
        }

        __syncwarp();
        const int d0 = lane * 4;
        for (int t = 0; t < tile_len; ++t) {
            const int ki = tile_k + t;
            const __nv_bfloat16* vp;
            if (ki < ctx_count) {
                const int slot = (ctx_beg + ki) % ctx_cap;
                vp = ctx_v + (static_cast<std::int64_t>(slot) * n_kv_heads + kvh) * kHeadDim128 + d0;
            } else {
                const int j = ki - ctx_count;
                vp = qv + (static_cast<std::int64_t>(j) * n_kv_heads + kvh) * kHeadDim128 + d0;
            }
            const std::uint64_t raw  = *reinterpret_cast<const std::uint64_t*>(vp);
            my_kv[(d0 + 0) * 18 + t] = static_cast<short>(raw & 0xffffu);
            my_kv[(d0 + 1) * 18 + t] = static_cast<short>((raw >> 16) & 0xffffu);
            my_kv[(d0 + 2) * 18 + t] = static_cast<short>((raw >> 32) & 0xffffu);
            my_kv[(d0 + 3) * 18 + t] = static_cast<short>((raw >> 48) & 0xffffu);
        }
        if (tile_len < 16) {
            for (int t = tile_len; t < 16; ++t) {
                my_kv[(d0 + 0) * 18 + t] = 0;
                my_kv[(d0 + 1) * 18 + t] = 0;
                my_kv[(d0 + 2) * 18 + t] = 0;
                my_kv[(d0 + 3) * 18 + t] = 0;
            }
        }
        __syncwarp();

#if defined(__gfx1200__) || defined(__gfx1201__)
#pragma unroll
        for (int dc = 0; dc < 8; ++dc) {
            // The transposed tile has a 36-byte pitch, not vector alignment.
            attn_bf16x8_t vf;
            __builtin_memcpy(&vf, &my_kv[(dc * 16 + w_row) * 18 + khalf * 8], sizeof(vf));
            o_acc[dc] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(vf, p_bf16, o_acc[dc]);
        }
#endif
        __syncwarp();
    }

    if (khalf == 0) {
        s_m[warp][w_row] = m_max;
        s_l[warp][w_row] = l_sum;
    }
    __syncthreads();

    const float m_tot =
        fmaxf(fmaxf(s_m[0][w_row], s_m[1][w_row]), fmaxf(s_m[2][w_row], s_m[3][w_row]));
    const float w_scale = (m_max > -1e20f) ? exp2f(m_max - m_tot) : 0.0f;
    float l_tot         = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (s_m[w][w_row] > -1e20f) { l_tot += s_l[w][w_row] * exp2f(s_m[w][w_row] - m_tot); }
    }
    const float inv_l = (l_tot > 0.0f) ? (w_scale / l_tot) : 0.0f;

    float* s_of = reinterpret_cast<float*>(s_kv);
    for (int half_d = 0; half_d < 2; ++half_d) {
        __syncthreads();
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int dc = half_d * 4 + c;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d                        = c * 16 + khalf * 8 + i;
                s_of[(warp * 16 + w_row) * 64 + d] = o_acc[dc][i] * inv_l;
            }
        }
        __syncthreads();
        for (int idx = tid; idx < q_len * 64; idx += 128) {
            const int tok = idx >> 6;
            const int d64 = idx & 63;
            const int d   = half_d * 64 + d64;
            const float val = s_of[(0 * 16 + tok) * 64 + d64] + s_of[(1 * 16 + tok) * 64 + d64] +
                              s_of[(2 * 16 + tok) * 64 + d64] + s_of[(3 * 16 + tok) * 64 + d64];
            out[(static_cast<std::int64_t>(tok) * n_q_heads + qh) * kHeadDim128 + d] =
                __float2bfloat16_rn(val);
        }
    }
}

// ---- DFlash2 Non-Causal SWA (D=128, Hq=32, Hkv=8) --------------------------

__global__ __launch_bounds__(128, 4) void dflash2_swa_d128_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ qk,
    const __nv_bfloat16* __restrict__ qv, const __nv_bfloat16* __restrict__ ctx_k,
    const __nv_bfloat16* __restrict__ ctx_v, __nv_bfloat16* __restrict__ out,
    std::int32_t ctx_len_arg, const std::int32_t* __restrict__ d_ctx_len, std::int32_t ctx_cap,
    std::int32_t q_len, std::int32_t n_q_heads, std::int32_t n_kv_heads, std::int32_t window_size,
    float scale) {
    const std::int32_t ctx_len = (d_ctx_len != nullptr) ? *d_ctx_len : ctx_len_arg;
    const int warp      = static_cast<int>(threadIdx.x) >> 5;
    const int lane      = static_cast<int>(threadIdx.x) & 31;
    const int q_head    = static_cast<int>(blockIdx.x) * 4 + warp;
    const int tok       = static_cast<int>(blockIdx.y);
    if (q_head >= n_q_heads || tok >= q_len) { return; }

    const int kv_head = q_head / (n_q_heads / n_kv_heads);
    const int d0      = lane * 4;

    const float scale_log2e = scale * 1.4426950408889634f;
    const __nv_bfloat16* qp =
        q + (static_cast<std::int64_t>(tok) * n_q_heads + q_head) * kHeadDim128 + d0;
    const float2 p0 = bf16x2_bits_to_float2(*reinterpret_cast<const std::uint32_t*>(qp));
    const float2 p1 = bf16x2_bits_to_float2(*reinterpret_cast<const std::uint32_t*>(qp + 2));
    const float q0 = p0.x * scale_log2e, q1 = p0.y * scale_log2e, q2 = p1.x * scale_log2e, q3 = p1.y * scale_log2e;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    auto attend_one = [&](const __nv_bfloat16* kp, const __nv_bfloat16* vp) {
        const float2 k0 = bf16x2_bits_to_float2(*reinterpret_cast<const std::uint32_t*>(kp));
        const float2 k1 = bf16x2_bits_to_float2(*reinterpret_cast<const std::uint32_t*>(kp + 2));
        const float2 v0 = bf16x2_bits_to_float2(*reinterpret_cast<const std::uint32_t*>(vp));
        const float2 v1 = bf16x2_bits_to_float2(*reinterpret_cast<const std::uint32_t*>(vp + 2));
        float dot       = q0 * k0.x + q1 * k0.y + q2 * k1.x + q3 * k1.y;
        dot             = warp_sum(dot);
        const float mn  = fmaxf(m_max, dot);
        const float a   = exp2f(m_max - mn);
        const float pv  = exp2f(dot - mn);
        l_sum           = l_sum * a + pv;
        o0              = o0 * a + pv * v0.x;
        o1              = o1 * a + pv * v0.y;
        o2              = o2 * a + pv * v1.x;
        o3              = o3 * a + pv * v1.y;
        m_max           = mn;
    };

    // Context ring [max(0, ctx_len - window_size), ctx_len)
    const int ctx_beg = (ctx_len > window_size) ? (ctx_len - window_size) : 0;
    for (int p = ctx_beg; p < ctx_len; ++p) {
        const int slot = p % ctx_cap;
        const std::int64_t off =
            (static_cast<std::int64_t>(slot) * n_kv_heads + kv_head) * kHeadDim128 + d0;
        attend_one(ctx_k + off, ctx_v + off);
    }
    // Non-causal attention across all query positions [0, q_len) in the draft block
    for (int j = 0; j < q_len; ++j) {
        const std::int64_t off =
            (static_cast<std::int64_t>(j) * n_kv_heads + kv_head) * kHeadDim128 + d0;
        attend_one(qk + off, qv + off);
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    __nv_bfloat16* op =
        out + (static_cast<std::int64_t>(tok) * n_q_heads + q_head) * kHeadDim128 + d0;
    *reinterpret_cast<std::uint32_t*>(op)     = pack_bf16x2(o0 * inv_l, o1 * inv_l);
    *reinterpret_cast<std::uint32_t*>(op + 2) = pack_bf16x2(o2 * inv_l, o3 * inv_l);
}

// ---- Vision ViT-G/14 Bidirectional Attention (D=96, H=16) ------------------

__global__ __launch_bounds__(128) void vision_attention_d96_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v, __nv_bfloat16* __restrict__ out, std::int32_t n_tok,
    std::int32_t n_heads, const std::int32_t* window_bounds, float scale) {
    // 1 Wave32 per query head; 32 lanes * 3 dims = 96 head_dim exact!
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int h    = static_cast<int>(blockIdx.x) * 4 + warp;
    const int tok  = static_cast<int>(blockIdx.y);
    if (h >= n_heads || tok >= n_tok) { return; }

    constexpr int D = 96;
    const int d0    = lane * 3;
    const __nv_bfloat16* qp = q + (static_cast<std::int64_t>(tok) * n_heads + h) * D + d0;
    const float q0          = __bfloat162float(qp[0]) * scale;
    const float q1          = __bfloat162float(qp[1]) * scale;
    const float q2          = __bfloat162float(qp[2]) * scale;

    const int k_beg = window_bounds ? window_bounds[2 * tok] : 0;
    const int k_end = window_bounds ? window_bounds[2 * tok + 1] : n_tok;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    for (int j = k_beg; j < k_end; ++j) {
        const std::int64_t off  = (static_cast<std::int64_t>(j) * n_heads + h) * D + d0;
        const float dot         = warp_sum(q0 * __bfloat162float(k[off]) +
                                           q1 * __bfloat162float(k[off + 1]) +
                                           q2 * __bfloat162float(k[off + 2]));
        const float mn          = fmaxf(m_max, dot);
        const float a           = expf(m_max - mn);
        const float pv          = expf(dot - mn);
        l_sum                   = l_sum * a + pv;
        o0                      = o0 * a + pv * __bfloat162float(v[off]);
        o1                      = o1 * a + pv * __bfloat162float(v[off + 1]);
        o2                      = o2 * a + pv * __bfloat162float(v[off + 2]);
        m_max                   = mn;
    }

    const float inv_l       = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    __nv_bfloat16* op       = out + (static_cast<std::int64_t>(tok) * n_heads + h) * D + d0;
    op[0]                   = __float2bfloat16_rn(o0 * inv_l);
    op[1]                   = __float2bfloat16_rn(o1 * inv_l);
    op[2]                   = __float2bfloat16_rn(o2 * inv_l);
}

// ---- Vision Patch Embed (Conv2d / Temporal Conv3d pt=2) + Bilinear PosEmb --

__global__ __launch_bounds__(256) void vision_patch_embed_posemb_kernel(
    const float* __restrict__ rgb, const __nv_bfloat16* __restrict__ w0,
    const __nv_bfloat16* __restrict__ w1, const __nv_bfloat16* __restrict__ pos_embd,
    __nv_bfloat16* __restrict__ out, std::int32_t patches_x, std::int32_t patches_y,
    std::int32_t n_frames, std::int32_t patch_size, std::int32_t hidden) {
    const int tok = static_cast<int>(blockIdx.x);
    const int py  = tok / patches_x;
    const int px  = tok - py * patches_x;
    const int W   = patches_x * patch_size;
    const int H   = patches_y * patch_size;
    const int patch_elems = 3 * patch_size * patch_size;

    // Bilinear coordinates into 32x32 learned pos_embd (use_ij_pos_encoding=true for 1.5)
    constexpr int kSide = 32;
    const float fy = (patches_y > 1)
                         ? (static_cast<float>(py) * static_cast<float>(kSide - 1) /
                            static_cast<float>(patches_y - 1))
                         : 0.0f;
    const float fx = (patches_x > 1)
                         ? (static_cast<float>(px) * static_cast<float>(kSide - 1) /
                            static_cast<float>(patches_x - 1))
                         : 0.0f;
    const int y0 = i_min(kSide - 1, static_cast<int>(floorf(fy)));
    const int x0 = i_min(kSide - 1, static_cast<int>(floorf(fx)));
    const int y1 = i_min(kSide - 1, y0 + 1);
    const int x1 = i_min(kSide - 1, x0 + 1);
    const float wy = fy - static_cast<float>(y0);
    const float wx = fx - static_cast<float>(x0);

    for (int oc = static_cast<int>(threadIdx.x); oc < hidden; oc += 256) {
        const __nv_bfloat16* k0 = w0 + static_cast<std::int64_t>(oc) * patch_elems;
        const __nv_bfloat16* k1 = w1 ? (w1 + static_cast<std::int64_t>(oc) * patch_elems) : nullptr;
        float acc = 0.0f;
        int ki    = 0;
        for (int c = 0; c < 3; ++c) {
            for (int dy = 0; dy < patch_size; ++dy) {
                const int iy = py * patch_size + dy;
                for (int dx = 0; dx < patch_size; ++dx) {
                    const int ix = px * patch_size + dx;
                    const float p0 =
                        rgb[(static_cast<std::int64_t>(c) * H + iy) * W + ix];
                    const float p1 =
                        (n_frames > 1)
                            ? rgb[((3 + static_cast<std::int64_t>(c)) * H + iy) * W + ix]
                            : p0;
                    if (k1 != nullptr) {
                        acc = fmaf(p0, __bfloat162float(k0[ki]),
                                   fmaf(p1, __bfloat162float(k1[ki]), acc));
                    } else {
                        acc = fmaf(0.5f * (p0 + p1), __bfloat162float(k0[ki]), acc);
                    }
                    ++ki;
                }
            }
        }
        // Add bilinear interpolated pos_embd[y, x, oc]
        const float pe00 = __bfloat162float(pos_embd[static_cast<std::int64_t>(y0 * kSide + x0) * hidden + oc]);
        const float pe01 = __bfloat162float(pos_embd[static_cast<std::int64_t>(y0 * kSide + x1) * hidden + oc]);
        const float pe10 = __bfloat162float(pos_embd[static_cast<std::int64_t>(y1 * kSide + x0) * hidden + oc]);
        const float pe11 = __bfloat162float(pos_embd[static_cast<std::int64_t>(y1 * kSide + x1) * hidden + oc]);
        const float pe   = (1.0f - wy) * ((1.0f - wx) * pe00 + wx * pe01) +
                           wy * ((1.0f - wx) * pe10 + wx * pe11);
        out[static_cast<std::int64_t>(tok) * hidden + oc] = __float2bfloat16_rn(acc + pe);
    }
}

} // namespace

void launch_kv_append_d128(const Tensor& k, const Tensor& v, const Tensor& positions,
                           Tensor& k_cache, Tensor& v_cache, Tensor* k_scales, Tensor* v_scales,
                           std::int32_t n_kv_heads, std::int32_t kv_cap, bool cyclic, bool int8_kv,
                           cudaStream_t stream) {
    const std::int32_t n_tok = positions.ne[0];
    const dim3 grid(static_cast<unsigned>(n_kv_heads), static_cast<unsigned>(n_tok), 1u);
    if (int8_kv) {
        kv_append_int8_g64_d128_kernel<<<grid, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(k.data), static_cast<const __nv_bfloat16*>(v.data),
            static_cast<const std::int32_t*>(positions.data),
            static_cast<std::int8_t*>(k_cache.data), static_cast<std::int8_t*>(v_cache.data),
            static_cast<std::uint16_t*>(k_scales->data),
            static_cast<std::uint16_t*>(v_scales->data), n_kv_heads, kv_cap, cyclic);
    } else {
        kv_append_bf16_d128_kernel<<<grid, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(k.data), static_cast<const __nv_bfloat16*>(v.data),
            static_cast<const std::int32_t*>(positions.data),
            static_cast<__nv_bfloat16*>(k_cache.data), static_cast<__nv_bfloat16*>(v_cache.data),
            n_kv_heads, kv_cap, cyclic);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_gqa_causal_d128(const Tensor& q, const Tensor& positions, const Tensor& k_cache,
                            const Tensor& v_cache, const Tensor* k_scales, const Tensor* v_scales,
                            std::int32_t n_q_heads, std::int32_t n_kv_heads, std::int32_t kv_cap,
                            std::int32_t window_size, float scale, bool int8_kv, Tensor& out,
                            cudaStream_t stream, const Tensor* gate) {
    const std::int32_t n_tok = positions.ne[0];
    const auto* gate_p =
        (gate != nullptr && gate->data != nullptr) ? static_cast<const __nv_bfloat16*>(gate->data)
                                                   : nullptr;
#if defined(NINFER_USE_ROCM)
    if (n_tok >= 5 && n_tok <= 16 && current_device_is_gfx12()) {
        const dim3 grid(static_cast<unsigned>(n_q_heads), 1u, 1u);
        if (int8_kv) {
            gqa_wmma_t16_d128_kernel<true><<<grid, 128, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(q.data),
                static_cast<const std::int32_t*>(positions.data), k_cache.data, v_cache.data,
                static_cast<const std::uint16_t*>(k_scales->data),
                static_cast<const std::uint16_t*>(v_scales->data), gate_p,
                static_cast<__nv_bfloat16*>(out.data), n_tok, n_q_heads, n_kv_heads, kv_cap,
                window_size, scale);
        } else {
            gqa_wmma_t16_d128_kernel<false><<<grid, 128, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(q.data),
                static_cast<const std::int32_t*>(positions.data), k_cache.data, v_cache.data,
                nullptr, nullptr, gate_p, static_cast<__nv_bfloat16*>(out.data), n_tok, n_q_heads,
                n_kv_heads, kv_cap, window_size, scale);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
#endif
    const dim3 grid(static_cast<unsigned>(div_up(n_q_heads, 4)), static_cast<unsigned>(n_tok), 1u);
    if (int8_kv) {
        gqa_causal_d128_kernel<true><<<grid, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(q.data),
            static_cast<const std::int32_t*>(positions.data), k_cache.data, v_cache.data,
            static_cast<const std::uint16_t*>(k_scales->data),
            static_cast<const std::uint16_t*>(v_scales->data), gate_p,
            static_cast<__nv_bfloat16*>(out.data), n_q_heads, n_kv_heads, kv_cap, window_size,
            scale);
    } else {
        gqa_causal_d128_kernel<false><<<grid, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(q.data),
            static_cast<const std::int32_t*>(positions.data), k_cache.data, v_cache.data, nullptr,
            nullptr, gate_p, static_cast<__nv_bfloat16*>(out.data), n_q_heads, n_kv_heads, kv_cap,
            window_size, scale);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_dflash2_swa_d128(const Tensor& q, const Tensor& qk, const Tensor& qv,
                             const Tensor& ctx_k, const Tensor& ctx_v, std::int32_t ctx_len,
                             std::int32_t ctx_cap, std::int32_t n_q_heads, std::int32_t n_kv_heads,
                             std::int32_t window_size, float scale, Tensor& out,
                             cudaStream_t stream, const std::int32_t* d_ctx_len) {
    const std::int32_t q_len = q.ne[2];
#if defined(NINFER_USE_ROCM)
    if (q_len >= 5 && q_len <= 16 && current_device_is_gfx12()) {
        const dim3 grid(static_cast<unsigned>(n_q_heads), 1u, 1u);
        dflash2_swa_wmma_t16_kernel<<<grid, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(q.data), static_cast<const __nv_bfloat16*>(qk.data),
            static_cast<const __nv_bfloat16*>(qv.data), static_cast<const __nv_bfloat16*>(ctx_k.data),
            static_cast<const __nv_bfloat16*>(ctx_v.data), static_cast<__nv_bfloat16*>(out.data),
            ctx_len, d_ctx_len, ctx_cap, q_len, n_q_heads, n_kv_heads, window_size, scale);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
#endif
    const dim3 grid(static_cast<unsigned>(div_up(n_q_heads, 4)), static_cast<unsigned>(q_len), 1u);
    dflash2_swa_d128_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q.data), static_cast<const __nv_bfloat16*>(qk.data),
        static_cast<const __nv_bfloat16*>(qv.data), static_cast<const __nv_bfloat16*>(ctx_k.data),
        static_cast<const __nv_bfloat16*>(ctx_v.data), static_cast<__nv_bfloat16*>(out.data),
        ctx_len, d_ctx_len, ctx_cap, q_len, n_q_heads, n_kv_heads, window_size, scale);
    CUDA_CHECK(cudaGetLastError());
}

void launch_vision_attention_d96(const Tensor& q, const Tensor& k, const Tensor& v,
                                 std::int32_t n_heads, const std::int32_t* window_bounds, float scale,
                                 Tensor& out, cudaStream_t stream) {
    const std::int32_t n_tok = q.ne[2];
    const dim3 grid(static_cast<unsigned>(div_up(n_heads, 4)), static_cast<unsigned>(n_tok), 1u);
    vision_attention_d96_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q.data), static_cast<const __nv_bfloat16*>(k.data),
        static_cast<const __nv_bfloat16*>(v.data), static_cast<__nv_bfloat16*>(out.data), n_tok,
        n_heads, window_bounds, scale);
    CUDA_CHECK(cudaGetLastError());
}

void launch_vision_patch_embed_posemb(const float* d_rgb_norm, const Tensor& patch_w0,
                                      const Tensor* patch_w1, const Tensor& pos_embd,
                                      std::int32_t patches_x, std::int32_t patches_y,
                                      std::int32_t n_frames, std::int32_t patch_size,
                                      std::int32_t hidden, Tensor& out, cudaStream_t stream) {
    const std::int32_t n_tok = patches_x * patches_y;
    const auto* w1p = (patch_w1 != nullptr && patch_w1->data != nullptr)
                          ? static_cast<const __nv_bfloat16*>(patch_w1->data)
                          : nullptr;
    vision_patch_embed_posemb_kernel<<<static_cast<unsigned>(n_tok), 256, 0, stream>>>(
        d_rgb_norm, static_cast<const __nv_bfloat16*>(patch_w0.data), w1p,
        static_cast<const __nv_bfloat16*>(pos_embd.data), static_cast<__nv_bfloat16*>(out.data),
        patches_x, patches_y, n_frames, patch_size, hidden);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::rocm
