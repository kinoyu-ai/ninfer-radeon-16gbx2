#pragma once

// RDNA4 (gfx1200) native Wave32 + WMMA 16x16x16 high-throughput kernels for NInfer-ROCm
// and Muse-Glimmer 1.5 (Text 30B + DFlash2 + Vision ViT-G/14).

#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::rocm {

// ---- Q4 Group-64 RowSplit Linear / Fused Kernels (RDNA4 gfx1200 tuned) -----

// High-bandwidth Wave32 GEMV (T <= 4) and native gfx1200 WMMA 16x16x16 GEMM (T >= 5,
// with a dedicated N=16 tile path matching DFlash2's 16-token verification block!).
void launch_q4_linear(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);

// Fused SwiGLU FFN input projection: out = silu(W_gate @ x) * (W_up @ x)
// where w_gate_up is a row-concatenated Q4 weight [2*N_ff, K] (gate in [0..N_ff), up in [N_ff..2*N_ff)).
void launch_q4_linear_swiglu(const Tensor& x, const Weight& w_gate_up, Tensor& out,
                             cudaStream_t stream);

// Fused Linear + Residual Add: dst += W @ x (Q4 weight).
void launch_q4_linear_add(const Tensor& x, const Weight& w, Tensor& dst, cudaStream_t stream);

// Fused Muse-Glimmer 1.5 Attention input projections: Q, Gate, K, V from shared attn_inp.
void launch_q4_attn_qkvg(const Tensor& x, const Weight& w_q, const Weight& w_gate,
                         const Weight& w_k, const Weight& w_v, Tensor& out_q, Tensor& out_gate,
                         Tensor& out_k, Tensor& out_v, cudaStream_t stream);

// Fused DFlash2 Attention input projections: Q, K, V in 1 launch.
void launch_q4_attn_qkv(const Tensor& x, const Weight& w_q, const Weight& w_k, const Weight& w_v,
                        Tensor& out_q, Tensor& out_k, Tensor& out_v, cudaStream_t stream);

// Vectorized SwiGLU activation on split [2*ff, T] BF16 buffer -> [ff, T] BF16 output.
void launch_silu_mul_split(const Tensor& gate_up, Tensor& out, cudaStream_t stream);

// Fused Post-Norm + Residual Add + Next-Layer RMSNorm (saves 104 launches & 104 hidden round-trips!):
//   residual[c, t] += rmsnorm(x[:, t], post_eps)[c] * post_w[c]
//   next_norm_out[c, t] = rmsnorm(residual[:, t], next_eps)[c] * next_w[c]
void launch_post_rmsnorm_res_add_and_next_rmsnorm(const Tensor& x, const Tensor& post_w,
                                                  float post_eps, Tensor& residual,
                                                  const Tensor& next_w, float next_eps,
                                                  Tensor& next_norm_out, cudaStream_t stream);

// Graph-native DFlash2 target feature capture (replaces cudaMemcpy2DAsync):
//   dst_features[feat_idx * H .. +H, t] = hidden[:, t]
void launch_capture_dflash_feature(const Tensor& hidden, Tensor& dst_features,
                                   std::int32_t feat_idx, cudaStream_t stream);

// W8 (group-32 INT8) linear for Vision mmproj & DFlash2 high-precision layers.
void launch_w8_linear(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);

// BF16 linear (supports optional bias addition for Vision ViT layers).
void launch_bf16_linear(const Tensor& x, const Weight& w, const Tensor* bias, Tensor& out,
                        cudaStream_t stream);

// ---- Muse-Glimmer 1.5 Dedicated Fused Elementwise / Norm / RoPE Kernels ----

// Weightless RMSNorm (used immediately after token_embd in Muse-Glimmer 1.5):
//   out[c, t] = x[c, t] * rsqrt(mean(x[:, t]^2) + eps)
void launch_rmsnorm_noweight(const Tensor& x, float eps, Tensor& out, cudaStream_t stream);

// Fused Post-Norm + Residual Add (used 104x/token in Muse-Glimmer 1.5 with eps=1e-8):
//   residual[c, t] += rmsnorm(x[:, t], eps)[c] * weight[c]
void launch_post_rmsnorm_residual_add(const Tensor& x, const Tensor& weight, float eps,
                                      Tensor& residual, cudaStream_t stream);

// Fused QK per-head RMSNorm + optional RoPE (interleaved NORM for Muse-Glimmer Text,
// rotate_half NEOX when neox_rope == true for DFlash2).
// When apply_rope == false (Global NoPE layers), performs QK-norm only.
void launch_qk_rmsnorm_rope_interleaved(Tensor& q, Tensor& k, const Tensor& q_norm,
                                        const Tensor& k_norm, const Tensor& positions,
                                        std::int32_t head_dim, std::int32_t n_q_heads,
                                        std::int32_t n_kv_heads, float eps, float rope_theta,
                                        bool apply_rope, cudaStream_t stream,
                                        bool neox_rope = false);

// Fused Sigmoid Gate Multiply: out[i] = attn_out[i] * sigmoid(gate[i]) (in-place on attn_out).
void launch_sigmoid_gate_mul_inplace(Tensor& attn_out, const Tensor& gate, cudaStream_t stream);

// Fused Logit Scale + Tanh Softcap:
//   logits[i] = softcap > 0 ? softcap * tanh((logits[i] * scale) / softcap) : logits[i] * scale
void launch_logit_scale_softcap(Tensor& logits, float logit_scale, float softcap,
                                cudaStream_t stream);

// Q4 Token Embedding Gather (direct decode from Q4 group-64 embedding table + optional weightless RMSNorm).
void launch_q4_embed_gather_rmsnorm(const Tensor& token_ids, const Weight& embd_q4, float eps,
                                    Tensor& out, cudaStream_t stream, bool apply_rmsnorm = true);

// ---- DFlash2 Speculative Decoding Kernels ----------------------------------

// Dynamic grouped depthwise causal convolution across a block of draft tokens:
//   hidden  : [H, B*L] BF16 (B = block_size, L = n_blocks)
//   dynamic : [2 * kernel * (H / group), B*L] BF16
//   base    : [H, kernel, 2] F32 (or BF16)
//   side    : 0 or 1
//   out     : [H, B*L] BF16
void launch_dflash2_dynamic_conv(const Tensor& hidden, const Tensor& dynamic, const Tensor& base,
                                 std::int32_t block_size, std::int32_t kernel_size,
                                 std::int32_t group_size, std::int32_t side, Tensor& out,
                                 cudaStream_t stream);

// DFlash2 Top-K extraction per draft position with fused logit_scale + tanh softcap:
// Supports TP2 sharded vocabulary via `vocab_offset` (added to output token ids).
void launch_dflash2_topk_logits(const Tensor& logits, std::int32_t vocab_size,
                                std::int32_t vocab_offset, float logit_scale, float softcap,
                                std::int32_t top_k, Tensor& out_ids, Tensor& out_scores,
                                cudaStream_t stream);

// Fully GPU-resident DFlash2 Lattice Selector walk (ZERO host PCIe round-trips!):
//   top_ids    : [top_k, B] I32 (or [top_k, 2*B] when tp2_merge == true)
//   top_scores : [top_k, B] FP32 (or [top_k, 2*B] when tp2_merge == true)
//   gate       : [rank, B] BF16
//   sel_prev   : [rank, V] BF16
//   sel_next   : [rank, V] BF16
//   out_drafts : [B - 1] I32 (selected draft tokens for positions 1..B-1)
// If d_anchor_tok != nullptr, anchor token is read from device memory (100% HIP-Graph safe!).
void launch_dflash2_lattice_walk(const Tensor& top_ids, const Tensor& top_scores,
                                 const Tensor& gate, const Tensor& sel_prev, const Tensor& sel_next,
                                 std::int32_t anchor_tok, std::int32_t block_size,
                                 std::int32_t top_k, std::int32_t rank, float softcap,
                                 Tensor& out_drafts, cudaStream_t stream,
                                 const std::int32_t* d_anchor_tok = nullptr,
                                 bool tp2_merge = false);

// ---- Muse-Glimmer 1.5 Vision (ViT-G/14) Kernels ----------------------------

// Exact GELU(erf): y = 0.5 * x * (1 + erf(x * M_SQRT1_2))
void launch_gelu_erf_inplace(Tensor& x, cudaStream_t stream);

// 2D Interleaved RoPE for Vision Q/K [head_dim, n_heads, n_tok]:
// first half of head_dim uses pos_w, second half uses pos_h.
void launch_vision_rope2d_interleaved(Tensor& q, Tensor& k, const Tensor& pos_w,
                                      const Tensor& pos_h, std::int32_t head_dim,
                                      std::int32_t n_heads, float rope_theta, cudaStream_t stream);

// Gather rows by permutation index: out[:, i] = src[:, perm[i]]
void launch_gather_rows_bf16(const Tensor& src, const Tensor& perm, Tensor& out,
                             cudaStream_t stream);

// Video spatial avg pool (pf x pf) + 2x2 pixel-shuffle downsample:
//   src : [C, W * H] BF16 (raster order) -> out: [C * ds * ds, (W/(pf*ds)) * (H/(pf*ds))] BF16
void launch_vision_pool_pixel_shuffle(const Tensor& src, std::int32_t channels, std::int32_t w,
                                      std::int32_t h, std::int32_t pf, std::int32_t ds,
                                      Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops::rocm
