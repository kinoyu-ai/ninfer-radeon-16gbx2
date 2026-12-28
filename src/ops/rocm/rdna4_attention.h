#pragma once

// RDNA4 (gfx1200) Wave32 Flash-Attention kernels tailored for Muse-Glimmer 1.5:
//   - Text GQA 16:1 (D=128, Hq=32/16, Hkv=2/1) with Cyclic SWA (W=2048) & Full Causal KV
//     supporting both BF16 and INT8-G64 KV cache storage.
//   - DFlash2 non-causal sliding-window attention (D=128, Hq=32, Hkv=8, W=2048).
//   - Vision ViT-G/14 block-diagonal window & global bidirectional attention (D=96, H=16).

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::rocm {

// Append K, V [D, Hkv, T] into flat ring/linear KV cache:
//   BF16 mode: k_cache/v_cache [D, Hkv, kv_cap] BF16
//   INT8 mode: k_cache/v_cache [D, Hkv, kv_cap] I8 + k_scales/v_scales [D/64, Hkv, kv_cap] F16
// Slot index for token i is (positions[i] % kv_cap) when cyclic==true, else positions[i].
void launch_kv_append_d128(const Tensor& k, const Tensor& v, const Tensor& positions,
                           Tensor& k_cache, Tensor& v_cache, Tensor* k_scales, Tensor* v_scales,
                           std::int32_t n_kv_heads, std::int32_t kv_cap, bool cyclic,
                           bool int8_kv, cudaStream_t stream);

// Causal GQA Flash-Attention (D=128, Hq/Hkv up to 16:1, shared-KV CTA across Q heads!):
//   q:         [128, Hq, T] BF16
//   positions: [T] I32 (device)
//   k_cache, v_cache: BF16 or I8 [128, Hkv, kv_cap]
//   window_size: >0 for SWA cyclic cache (2048), 0 for full causal attention
//   gate:      optional [128*Hq, T] BF16 -> fuses out *= sigmoid(gate) before store!
//   out:       [128, Hq, T] BF16
void launch_gqa_causal_d128(const Tensor& q, const Tensor& positions, const Tensor& k_cache,
                            const Tensor& v_cache, const Tensor* k_scales, const Tensor* v_scales,
                            std::int32_t n_q_heads, std::int32_t n_kv_heads, std::int32_t kv_cap,
                            std::int32_t window_size, float scale, bool int8_kv, Tensor& out,
                            cudaStream_t stream, const Tensor* gate = nullptr);

// DFlash2 non-causal SWA over cyclic context cache [max(0, L-W), L) + query K/V [L, L+T).
// When d_ctx_len != nullptr, reads ctx_len from device memory (100% HIP Graph capturable!).
void launch_dflash2_swa_d128(const Tensor& q, const Tensor& qk, const Tensor& qv,
                             const Tensor& ctx_k, const Tensor& ctx_v, std::int32_t ctx_len,
                             std::int32_t ctx_cap, std::int32_t n_q_heads, std::int32_t n_kv_heads,
                             std::int32_t window_size, float scale, Tensor& out,
                             cudaStream_t stream, const std::int32_t* d_ctx_len = nullptr);

// Vision ViT-G/14 bidirectional attention (D=96, H=16):
//   window_tokens == 0 -> full global attention across all n_tok
//   window_tokens > 0  -> block-diagonal window attention (each contiguous chunk of window_tokens)
void launch_vision_attention_d96(const Tensor& q, const Tensor& k, const Tensor& v,
                                 std::int32_t n_heads, std::int32_t window_tokens, float scale,
                                 Tensor& out, cudaStream_t stream);

// Patch Conv2d / Temporal Conv3d (pt=2) + Bilinear 32x32 Pos Emb for Vision ViT-G/14:
void launch_vision_patch_embed_posemb(const float* d_rgb_norm, const Tensor& patch_w0,
                                      const Tensor* patch_w1, const Tensor& pos_embd,
                                      std::int32_t patches_x, std::int32_t patches_y,
                                      std::int32_t n_frames, std::int32_t patch_size,
                                      std::int32_t hidden, Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops::rocm
