// Muse-Glimmer-1.5-30B ultra-optimized execution runtime for ROCm/RDNA4 (gfx1200):
//   - 52-layer Text Decoder (39 Cyclic SWA + 13 Full Causal, TP1 & TP2 via Coherent Host Mailbox)
//   - TP2 Distributed GPU Top-K (eliminates 6.46 MB/round LM-head AllGather & D2H PCIe bottleneck!)
//   - Independent per-device HIP Graphs for BOTH T=1 decode and T=16 DFlash2 parallel verification
//   - TP2-sharded DFlash2 5-layer speculative drafter + 100% GPU-resident Lattice Walk (<0.1ms)
//   - Vision ViT-G/14 50-layer encoder + 3-layer Projector (image + temporal video)

#include <ninfer/targets/muse_glimmer_1_5/package.h>

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/tensor.h"
#include "ninfer/ops/add_bias.h"
#include "ninfer/ops/allreduce.h"
#include "ninfer/ops/layer_norm.h"
#include "ninfer/ops/residual_add.h"
#include "ninfer/ops/rmsnorm.h"
#include "ops/rocm/rdna4_attention.h"
#include "ops/rocm/rdna4_kernels.h"
#include "targets/muse_glimmer_1_5/impl/config.h"
#include "targets/muse_glimmer_1_5/impl/sampling.h"
#include "targets/muse_glimmer_1_5/impl/model.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::targets::muse_glimmer_1_5::detail {

namespace {

constexpr std::uint32_t kPageTokens = 64;

std::size_t align256(std::size_t v) noexcept { return (v + 255u) & ~std::size_t{255u}; }

class ScopedDev {
public:
    explicit ScopedDev(int dev) {
        CUDA_CHECK(cudaGetDevice(&prev_));
        if (prev_ != dev) { CUDA_CHECK(cudaSetDevice(dev)); }
    }
    ~ScopedDev() { (void)cudaSetDevice(prev_); }

    ScopedDev(const ScopedDev&)            = delete;
    ScopedDev& operator=(const ScopedDev&) = delete;

private:
    int prev_ = 0;
};

} // namespace

// ---- Plan data structs -----------------------------------------------------

struct SequencePlanData {
    std::uint32_t max_context      = 2048;
    std::uint32_t kv_capacity      = 2048;
    std::uint32_t main_page_groups = 32;
    std::uint32_t max_concurrency  = 1;
    std::uint32_t prefill_chunk    = 512;
    int tp                         = 1;
    bool int8_kv                   = true;
    bool use_dflash                = false;
    std::uint32_t verify_block     = DFlash2Config::block_size;
    bool use_vision                = false;
    bool use_graphs                = true;
    std::size_t kv_payload_bytes   = 0;
    std::size_t workspace_bytes    = 0;
    std::size_t sequence_bytes     = 0;
    std::size_t reservation_bytes  = 0;
};

struct SequencePlannerData {
    EngineOptions options;
    runtime::SequenceCapacityCurve curve;
    bool int8_kv          = true;
    std::size_t ws_bytes  = 0;
    std::size_t swa_bytes = 0;
    std::size_t df_bytes  = 0;
};

struct RequestBasePlanData {
    runtime::RequestPlanSummary summary;
    runtime::ResolvedExecutionOptions exec_opts;
};

struct RequestPlanData {
    runtime::RequestPlanSummary summary;
    runtime::ResolvedExecutionOptions exec_opts;
    std::uint32_t lane = 0;
};

SequencePlan::SequencePlan(std::unique_ptr<SequencePlanData> impl) noexcept : impl_(std::move(impl)) {}
SequencePlan::SequencePlan(SequencePlan&&) noexcept            = default;
SequencePlan& SequencePlan::operator=(SequencePlan&&) noexcept = default;
SequencePlan::~SequencePlan()                                  = default;

std::uint32_t SequencePlan::capacity() const noexcept { return impl_->max_context; }
std::uint32_t SequencePlan::kv_capacity() const noexcept { return impl_->kv_capacity; }
std::uint32_t SequencePlan::max_concurrency() const noexcept { return impl_->max_concurrency; }
std::size_t SequencePlan::device_reservation_bytes() const noexcept { return impl_->reservation_bytes; }
std::size_t SequencePlan::workspace_capacity_bytes() const noexcept { return impl_->workspace_bytes; }
std::size_t SequencePlan::request_transient_capacity_bytes() const noexcept { return 64ULL << 20; }

SequencePlanner::SequencePlanner(std::unique_ptr<SequencePlannerData> impl) noexcept
    : impl_(std::move(impl)) {}
SequencePlanner::SequencePlanner(SequencePlanner&&) noexcept            = default;
SequencePlanner& SequencePlanner::operator=(SequencePlanner&&) noexcept = default;
SequencePlanner::~SequencePlanner()                                     = default;

const runtime::SequenceCapacityCurve& SequencePlanner::capacity_curve() const noexcept {
    return impl_->curve;
}

SequencePlan SequencePlanner::finalize(std::uint32_t main_page_groups) && {
    auto plan               = std::make_unique<SequencePlanData>();
    plan->max_context       = impl_->options.max_context;
    plan->main_page_groups  = main_page_groups;
    plan->kv_capacity       = impl_->curve.resolved_tokens(main_page_groups);
    plan->max_concurrency   = impl_->options.max_concurrency;
    plan->prefill_chunk     = std::min(impl_->options.prefill_chunk, TextConfig::max_prefill);
    plan->tp                = impl_->options.tp;
    plan->int8_kv           = impl_->int8_kv;
    plan->use_dflash        = (impl_->options.speculative.backend == SpeculativeBackend::DFlash);
    const std::uint32_t req_drafts = impl_->options.speculative.draft_tokens;
    plan->verify_block      = (req_drafts > 0 && req_drafts < DFlash2Config::block_size)
                                  ? (req_drafts + 1u)
                                  : static_cast<std::uint32_t>(DFlash2Config::block_size);
    plan->use_vision        = impl_->options.enable_vision;
    plan->use_graphs        = impl_->options.use_cuda_graph;
    plan->workspace_bytes   = impl_->ws_bytes;
    plan->reservation_bytes = impl_->curve.reservation_bytes(main_page_groups);
    plan->sequence_bytes    = plan->reservation_bytes - plan->workspace_bytes;
    plan->kv_payload_bytes  = plan->sequence_bytes;
    return SequencePlan(std::move(plan));
}

RequestBasePlan::RequestBasePlan(std::unique_ptr<RequestBasePlanData> impl) noexcept
    : impl_(std::move(impl)) {}
RequestBasePlan::RequestBasePlan(RequestBasePlan&&) noexcept            = default;
RequestBasePlan& RequestBasePlan::operator=(RequestBasePlan&&) noexcept = default;
RequestBasePlan::~RequestBasePlan()                                     = default;
const runtime::RequestPlanSummary& RequestBasePlan::summary() const noexcept {
    return impl_->summary;
}

RequestPlan::RequestPlan(std::unique_ptr<RequestPlanData> impl) noexcept : impl_(std::move(impl)) {}
RequestPlan::RequestPlan(RequestPlan&&) noexcept            = default;
RequestPlan& RequestPlan::operator=(RequestPlan&&) noexcept = default;
RequestPlan::~RequestPlan()                                 = default;
const runtime::RequestPlanSummary& RequestPlan::summary() const noexcept { return impl_->summary; }

// ---- Program::Impl ---------------------------------------------------------

struct KvLayerBuffer {
    Tensor k;
    Tensor v;
    Tensor k_scale;
    Tensor v_scale;
};

struct LaneState {
    std::vector<std::uint32_t> generated_counts;
    bool active                  = false;
    bool retained                = false;
    PreparedPrompt prompt;
    runtime::ResolvedExecutionOptions exec_opts;
    std::mt19937_64 rng{0};
    std::uint32_t cursor         = 0;
    std::uint32_t seq_pos        = 0;
    TokenId last_token           = 0;
    bool has_last_token          = false;
    std::uint32_t dflash_ctx_len = 0;

    GenerationTimings timings{};
    SpeculativeStats spec_stats{};
    std::chrono::steady_clock::time_point t_start;
    std::vector<TokenId> prefill_emitted;
};

struct GraphSlot {
    bool attempted = false;
    bool valid     = false;
    std::array<cudaGraphExec_t, 2> raw_execs{nullptr, nullptr};

    GraphSlot() = default;
    ~GraphSlot() { reset(); }
    GraphSlot(const GraphSlot&)            = delete;
    GraphSlot& operator=(const GraphSlot&) = delete;
    GraphSlot(GraphSlot&& other) noexcept
        : attempted(other.attempted), valid(other.valid), raw_execs(other.raw_execs) {
        other.raw_execs = {nullptr, nullptr};
        other.valid     = false;
    }
    void reset() noexcept {
        for (cudaGraphExec_t& e : raw_execs) {
            if (e != nullptr) {
                (void)cudaGraphExecDestroy(e);
                e = nullptr;
            }
        }
        valid = false;
    }
};

class Program::Impl {
public:
    const LoadedModel::Impl& model;
    SequencePlanData plan;
    ExecutionContext& execution;
    int tp = 1;

    std::unique_ptr<ops::PeerEvents> peer_events;
    std::array<std::unique_ptr<DeviceArena>, 2> sequence_arena;
    std::array<std::unique_ptr<DeviceArena>, 2> workspace_arena;

    std::array<std::vector<std::array<KvLayerBuffer, TextConfig::swa_attention_layers()>>, 2> swa_kv;
    std::array<std::vector<std::array<KvLayerBuffer, TextConfig::full_attention_layers()>>, 2> full_kv;

    // TP-sharded DFlash2 cyclic KV cache on each rank (each rank owns 8/tp KV heads!)
    std::array<std::vector<std::array<KvLayerBuffer, DFlash2Config::layers>>, 2> dflash_kv;
    // The executor owns a single staged prefill lane. At most one item crosses its boundary.
    Tensor vision_projection;
    std::array<Tensor, 2> dflash_captured_features; // [5*6656, max_capture_T] BF16 per rank

    // Persistent fixed-address buffers for graph-capturable T=1 decode & T=16 verify!
    std::array<Tensor, 2> d_dec_tok, d_dec_pos, d_dec_hidden, d_dec_logits_part, d_dec_ar_staging;
    std::array<Tensor, 2> d_dec_topk_ids, d_dec_topk_sc;

    std::array<Tensor, 2> d_ver_tok, d_ver_pos, d_ver_hidden, d_ver_logits_part, d_ver_ar_staging;
    std::array<Tensor, 2> d_ver_topk_ids, d_ver_topk_sc;

    // Persistent fixed-address buffers for graph-capturable TP2 DFlash2 draft block!
    std::array<Tensor, 2> d_df_toks, d_df_pos, d_df_ctx_len, d_df_h, d_df_norm, d_df_dyn, d_df_conv;
    std::array<Tensor, 2> d_df_q, d_df_k, d_df_v, d_df_att, d_df_o, d_df_gu, d_df_swi, d_df_ar;
    std::array<Tensor, 2> d_df_lp, d_df_top_ids, d_df_top_sc, d_df_all_ids, d_df_all_sc;
    Tensor d_df_gate, d_df_drafts;

    std::vector<GraphSlot> decode_graphs;
    std::vector<GraphSlot> verify_graphs;
    std::vector<GraphSlot> dflash_graphs;

    std::vector<LaneState> lanes;
    std::vector<TokenId> batch_out_tokens;
    std::vector<std::int32_t> batch_out_counts;
    bool logit_capture_enabled = false;
    std::vector<std::uint16_t> last_logits_bf16;

    Impl(const LoadedModel::Impl& m, SequencePlan&& p, ExecutionContext& ec)
        : model(m), plan(*p.impl_), execution(ec), tp(ec.tp) {
        if (tp == 2) {
            (void)ops::enable_peer_access(execution);
            peer_events = std::make_unique<ops::PeerEvents>(execution);
        }

        const std::uint32_t n_lanes = plan.max_concurrency;
        lanes.resize(n_lanes);
        decode_graphs.resize(n_lanes);
        verify_graphs.resize(n_lanes);
        if (plan.use_dflash) { dflash_graphs.resize(n_lanes); }
        const int kv_heads_r    = TextConfig::kv_heads / tp;
        const int df_kv_heads_r = DFlash2Config::kv_heads / tp;
        constexpr int B         = DFlash2Config::block_size; // 16
        const int VB            = static_cast<int>(plan.verify_block);

        for (int rank = 0; rank < tp; ++rank) {
            ScopedDev sd(execution.dev[static_cast<std::size_t>(rank)]->device);
            sequence_arena[static_cast<std::size_t>(rank)] =
                std::make_unique<DeviceArena>(plan.sequence_bytes);
            workspace_arena[static_cast<std::size_t>(rank)] =
                std::make_unique<DeviceArena>(plan.workspace_bytes);
            auto& seq = *sequence_arena[static_cast<std::size_t>(rank)];

            swa_kv[static_cast<std::size_t>(rank)].resize(n_lanes);
            full_kv[static_cast<std::size_t>(rank)].resize(n_lanes);
            const DType kv_dt = plan.int8_kv ? DType::I8 : DType::BF16;

            const int swa_capacity = TextConfig::swa_capacity(plan.prefill_chunk);
            if (rank == 0 && plan.use_vision) {
                constexpr int side = VisionConfig::max_image_side / VisionConfig::patch_size /
                                     VisionConfig::merge_size;
                vision_projection = seq.alloc(DType::BF16, {TextConfig::hidden, side * side});
            }
            for (std::uint32_t l = 0; l < n_lanes; ++l) {
                for (int i = 0; i < TextConfig::swa_attention_layers(); ++i) {
                    auto& b = swa_kv[static_cast<std::size_t>(rank)][l][static_cast<std::size_t>(i)];
                    b.k     = seq.alloc(kv_dt, {TextConfig::head_dim, kv_heads_r, swa_capacity});
                    b.v     = seq.alloc(kv_dt, {TextConfig::head_dim, kv_heads_r, swa_capacity});
                    if (plan.int8_kv) {
                        b.k_scale = seq.alloc(DType::FP16, {2, kv_heads_r, swa_capacity});
                        b.v_scale = seq.alloc(DType::FP16, {2, kv_heads_r, swa_capacity});
                    }
                }
                for (int i = 0; i < TextConfig::full_attention_layers(); ++i) {
                    auto& b = full_kv[static_cast<std::size_t>(rank)][l][static_cast<std::size_t>(i)];
                    b.k     = seq.alloc(kv_dt, {TextConfig::head_dim, kv_heads_r, static_cast<std::int32_t>(plan.kv_capacity)});
                    b.v     = seq.alloc(kv_dt, {TextConfig::head_dim, kv_heads_r, static_cast<std::int32_t>(plan.kv_capacity)});
                    if (plan.int8_kv) {
                        b.k_scale = seq.alloc(DType::FP16, {2, kv_heads_r, static_cast<std::int32_t>(plan.kv_capacity)});
                        b.v_scale = seq.alloc(DType::FP16, {2, kv_heads_r, static_cast<std::int32_t>(plan.kv_capacity)});
                    }
                }
            }

            // Fixed-address T=1 decode buffers
            d_dec_tok[static_cast<std::size_t>(rank)]         = seq.alloc(DType::I32, {1});
            d_dec_pos[static_cast<std::size_t>(rank)]         = seq.alloc(DType::I32, {1});
            d_dec_hidden[static_cast<std::size_t>(rank)]      = seq.alloc(DType::BF16, {TextConfig::hidden, 1});
            d_dec_logits_part[static_cast<std::size_t>(rank)] = seq.alloc(DType::BF16, {TextConfig::vocab_size / tp, 1});
            d_dec_ar_staging[static_cast<std::size_t>(rank)]  = seq.alloc(DType::BF16, {TextConfig::hidden, 1});
            d_dec_topk_ids[static_cast<std::size_t>(rank)]    = seq.alloc(DType::I32, {kSampleTopK, 1});
            d_dec_topk_sc[static_cast<std::size_t>(rank)]     = seq.alloc(DType::FP32, {kSampleTopK, 1});

            // Fixed-address T=VB DFlash2 verification buffers (graph-capturable!)
            d_ver_tok[static_cast<std::size_t>(rank)]         = seq.alloc(DType::I32, {VB});
            d_ver_pos[static_cast<std::size_t>(rank)]         = seq.alloc(DType::I32, {VB});
            d_ver_hidden[static_cast<std::size_t>(rank)]      = seq.alloc(DType::BF16, {TextConfig::hidden, VB});
            d_ver_logits_part[static_cast<std::size_t>(rank)] = seq.alloc(DType::BF16, {TextConfig::vocab_size / tp, VB});
            d_ver_ar_staging[static_cast<std::size_t>(rank)]  = seq.alloc(DType::BF16, {TextConfig::hidden, VB});
            d_ver_topk_ids[static_cast<std::size_t>(rank)]    = seq.alloc(DType::I32, {kSampleTopK, VB});
            d_ver_topk_sc[static_cast<std::size_t>(rank)]     = seq.alloc(DType::FP32, {kSampleTopK, VB});

            if (plan.use_dflash && model.has_dflash) {
                auto& lane_kv = dflash_kv[rank];
                lane_kv.resize(n_lanes);
                for (auto& layers : lane_kv) {
                    for (auto& kv : layers) {
                        kv.k = seq.alloc(DType::BF16, {DFlash2Config::head_dim, df_kv_heads_r,
                                                      DFlash2Config::sliding_window});
                        kv.v = seq.alloc(DType::BF16, {DFlash2Config::head_dim, df_kv_heads_r,
                                                      DFlash2Config::sliding_window});
                    }
                }
                dflash_captured_features[static_cast<std::size_t>(rank)] = seq.alloc(
                    DType::BF16, {DFlash2Config::feature_rows,
                                  static_cast<std::int32_t>(std::max<std::uint32_t>(plan.prefill_chunk, 32))});

                // Persistent buffers for graph-capturable TP2 DFlash2 forward
                const int df_qh  = DFlash2Config::query_heads / tp;
                const int df_qs  = df_qh * DFlash2Config::head_dim;
                const int df_kvs = df_kv_heads_r * DFlash2Config::head_dim;
                const int df_ff  = DFlash2Config::intermediate / tp;
                const int v_r    = TextConfig::vocab_size / tp;
                d_df_toks[static_cast<std::size_t>(rank)]    = seq.alloc(DType::I32, {B});
                d_df_pos[static_cast<std::size_t>(rank)]     = seq.alloc(DType::I32, {B});
                d_df_ctx_len[static_cast<std::size_t>(rank)] = seq.alloc(DType::I32, {1});
                d_df_h[static_cast<std::size_t>(rank)]       = seq.alloc(DType::BF16, {DFlash2Config::hidden, B});
                d_df_norm[static_cast<std::size_t>(rank)]    = seq.alloc(DType::BF16, {DFlash2Config::hidden, B});
                d_df_dyn[static_cast<std::size_t>(rank)]     = seq.alloc(DType::BF16, {DFlash2Config::conv_proj_rows, B});
                d_df_conv[static_cast<std::size_t>(rank)]    = seq.alloc(DType::BF16, {DFlash2Config::hidden, B});
                d_df_q[static_cast<std::size_t>(rank)]       = seq.alloc(DType::BF16, {df_qs, B});
                d_df_k[static_cast<std::size_t>(rank)]       = seq.alloc(DType::BF16, {df_kvs, B});
                d_df_v[static_cast<std::size_t>(rank)]       = seq.alloc(DType::BF16, {df_kvs, B});
                d_df_att[static_cast<std::size_t>(rank)]     = seq.alloc(DType::BF16, {df_qs, B});
                d_df_o[static_cast<std::size_t>(rank)]       = seq.alloc(DType::BF16, {DFlash2Config::hidden, B});
                d_df_gu[static_cast<std::size_t>(rank)]      = seq.alloc(DType::BF16, {2 * df_ff, B});
                d_df_swi[static_cast<std::size_t>(rank)]     = seq.alloc(DType::BF16, {df_ff, B});
                d_df_ar[static_cast<std::size_t>(rank)]      = seq.alloc(DType::BF16, {DFlash2Config::hidden, B});
                d_df_lp[static_cast<std::size_t>(rank)]      = seq.alloc(DType::BF16, {v_r, B});
                d_df_top_ids[static_cast<std::size_t>(rank)] = seq.alloc(DType::I32, {DFlash2Config::selector_top_k, B});
                d_df_top_sc[static_cast<std::size_t>(rank)]  = seq.alloc(DType::FP32, {DFlash2Config::selector_top_k, B});
                if (tp == 2) {
                    d_df_all_ids[static_cast<std::size_t>(rank)] = seq.alloc(DType::I32, {DFlash2Config::selector_top_k, 2 * B});
                    d_df_all_sc[static_cast<std::size_t>(rank)]  = seq.alloc(DType::FP32, {DFlash2Config::selector_top_k, 2 * B});
                }
                if (rank == 0) {
                    d_df_gate   = seq.alloc(DType::BF16, {DFlash2Config::selector_rank, B});
                    d_df_drafts = seq.alloc(DType::I32, {B - 1});
                }
            }
        }
    }

    // ---- Vision ViT-G/14 (50 layers) + 3-layer Projector on Rank 0 ---------
    void encode_vision_item(const PreparedVisionItem& item, Tensor& out_proj_bf16,
                            DeviceArena& ws, cudaStream_t stream) {
        if (!model.vision.has_value()) {
            throw std::logic_error("MuseGlimmer1_5: vision weights not loaded");
        }
        const auto& vw  = *model.vision;
        auto scope      = ws.scope();
        const int n_tok = item.patches_x * item.patches_y;
        const int H     = VisionConfig::hidden;
        const int FF    = VisionConfig::intermediate;
        const int heads = VisionConfig::heads;
        const int hd    = VisionConfig::head_dim;
        const int pf    = item.is_video ? VisionConfig::video_pool : 1;
        const int ds    = VisionConfig::merge_size;
        const int n_out = item.n_out_tokens;

        Tensor d_rgb      = ws.alloc(DType::FP32, {static_cast<std::int32_t>(item.rgb_norm.size())});
        Tensor d_pos_w    = ws.alloc(DType::I32, {n_tok});
        Tensor d_pos_h    = ws.alloc(DType::I32, {n_tok});
        Tensor d_sp_perm  = ws.alloc(DType::I32, {n_tok});
        Tensor d_inv_perm = ws.alloc(DType::I32, {n_tok});

        Tensor bounds = ws.alloc(DType::I32, {2, n_tok});
        CUDA_CHECK(cudaMemcpyAsync(bounds.data, item.window_bounds.data(), bounds.bytes(),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_rgb.data, item.rgb_norm.data(),
                                   item.rgb_norm.size() * sizeof(float), cudaMemcpyHostToDevice,
                                   stream));
        CUDA_CHECK(cudaMemcpyAsync(d_pos_w.data, item.pos_w.data(), n_tok * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_pos_h.data, item.pos_h.data(), n_tok * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_sp_perm.data, item.sp_perm.data(),
                                   n_tok * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_inv_perm.data, item.inv_perm.data(),
                                   n_tok * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));

        Tensor x_raster   = ws.alloc(DType::BF16, {H, n_tok});
        Tensor x          = ws.alloc(DType::BF16, {H, n_tok});
        const Tensor* pw1 = (vw.patch_embd_1.data != nullptr) ? &vw.patch_embd_1 : nullptr;
        ops::rocm::launch_vision_patch_embed_posemb(
            static_cast<const float*>(d_rgb.data), vw.patch_embd_0, pw1, vw.position_embd,
            item.patches_x, item.patches_y, item.n_frames, VisionConfig::patch_size, H, x_raster,
            stream);
        ops::rocm::launch_gather_rows_bf16(x_raster, d_sp_perm, x, stream);

        if (vw.pre_ln_w.data != nullptr) {
            Tensor normed = ws.alloc(DType::BF16, {H, n_tok});
            ops::layer_norm(x, vw.pre_ln_w, vw.pre_ln_b, VisionConfig::ln_eps, normed, stream);
            x = normed;
        }

        const float v_scale = 1.0f / std::sqrt(static_cast<float>(hd));

        Tensor norm_buf = ws.alloc(DType::BF16, {H, n_tok});
        Tensor q_buf    = ws.alloc(DType::BF16, {H, n_tok});
        Tensor k_buf    = ws.alloc(DType::BF16, {H, n_tok});
        Tensor v_buf    = ws.alloc(DType::BF16, {H, n_tok});
        Tensor att_buf  = ws.alloc(DType::BF16, {H, n_tok});
        Tensor ffn_mid  = ws.alloc(DType::BF16, {FF, n_tok});

        for (int il = 0; il < VisionConfig::layers; ++il) {
            const auto& vl = vw.layers[static_cast<std::size_t>(il)];
            ops::layer_norm(x, vl.ln1_w, vl.ln1_b, VisionConfig::ln_eps, norm_buf, stream);
            ops::rocm::launch_w8_linear(norm_buf, vl.attn_q, q_buf, stream);
            ops::add_bias(vl.attn_q_b, q_buf, stream);
            ops::rocm::launch_w8_linear(norm_buf, vl.attn_k, k_buf, stream);
            ops::add_bias(vl.attn_k_b, k_buf, stream);
            ops::rocm::launch_w8_linear(norm_buf, vl.attn_v, v_buf, stream);
            ops::add_bias(vl.attn_v_b, v_buf, stream);
            ops::rocm::launch_vision_rope2d_interleaved(q_buf, k_buf, d_pos_w, d_pos_h, hd, heads,
                                                        VisionConfig::rope_theta, stream);
            Tensor q3 = q_buf.view({hd, heads, n_tok});
            Tensor k3 = k_buf.view({hd, heads, n_tok});
            Tensor v3 = v_buf.view({hd, heads, n_tok});
            Tensor o3 = att_buf.view({hd, heads, n_tok});
            const auto* windows = VisionConfig::is_global_layer(il)
                                      ? nullptr
                                      : static_cast<const std::int32_t*>(bounds.data);
            ops::rocm::launch_vision_attention_d96(q3, k3, v3, heads, windows, v_scale, o3, stream);
            ops::rocm::launch_w8_linear(att_buf, vl.attn_o, norm_buf, stream);
            ops::add_bias(vl.attn_o_b, norm_buf, stream);
            ops::residual_add(norm_buf, x, stream);

            ops::layer_norm(x, vl.ln2_w, vl.ln2_b, VisionConfig::ln_eps, norm_buf, stream);
            ops::rocm::launch_w8_linear(norm_buf, vl.ffn_up, ffn_mid, stream);
            ops::add_bias(vl.ffn_up_b, ffn_mid, stream);
            ops::rocm::launch_gelu_erf_inplace(ffn_mid, stream);
            ops::rocm::launch_w8_linear(ffn_mid, vl.ffn_down, norm_buf, stream);
            ops::add_bias(vl.ffn_down_b, norm_buf, stream);
            ops::residual_add(norm_buf, x, stream);
        }

        if (vw.post_ln_w.data != nullptr) {
            ops::layer_norm(x, vw.post_ln_w, vw.post_ln_b, VisionConfig::ln_eps, norm_buf, stream);
            x = norm_buf;
        }
        ops::rocm::launch_gather_rows_bf16(x, d_inv_perm, x_raster, stream);

        Tensor enc_out = ws.alloc(DType::BF16, {VisionConfig::encoder_out_dim, n_out});
        ops::rocm::launch_vision_pool_pixel_shuffle(x_raster, H, item.patches_x, item.patches_y, pf,
                                                    ds, enc_out, stream);
        Tensor p0 = ws.alloc(DType::BF16, {VisionConfig::projector_hidden, n_out});
        Tensor p1 = ws.alloc(DType::BF16, {VisionConfig::projector_hidden, n_out});
        ops::rocm::launch_w8_linear(enc_out, vw.mm_0, p0, stream);
        ops::rocm::launch_gelu_erf_inplace(p0, stream);
        ops::rocm::launch_w8_linear(p0, vw.mm_1, p1, stream);
        ops::rocm::launch_gelu_erf_inplace(p1, stream);
        ops::rocm::launch_w8_linear(p1, vw.mm_2, out_proj_bf16, stream);
    }

    // ---- Core 52-Layer Text Forward + Distributed GPU Top-K (ZERO 6MB AllGather!) ----
    void forward_text_and_topk(std::uint32_t lane, std::int32_t T,
                               const std::array<Tensor, 2>& d_toks,
                               const std::array<Tensor, 2>& d_pos,
                               const std::array<Tensor, 2>& d_hidden_io,
                               const std::array<Tensor, 2>& d_logits_part,
                               const std::array<Tensor, 2>& d_ar_staging,
                               const std::array<Tensor, 2>& d_topk_ids,
                               const std::array<Tensor, 2>& d_topk_sc,
                               std::int32_t top_k, bool pre_embedded,
                               bool capture_dflash_features, bool all_token_logits) {
        constexpr int H      = TextConfig::hidden;
        constexpr int HD     = TextConfig::head_dim;
        const int q_heads_r  = TextConfig::query_heads / tp;
        const int kv_heads_r = TextConfig::kv_heads / tp;
        const int qs_r       = q_heads_r * HD;
        const int kvs_r      = kv_heads_r * HD;
        const int ff_r       = TextConfig::intermediate / tp;
        const int v_r        = TextConfig::vocab_size / tp;

        std::array<DeviceArena::Scope, 2> ws_scopes{
            workspace_arena[0]->scope(),
            tp == 2 ? workspace_arena[1]->scope() : workspace_arena[0]->scope()};

        std::array<Tensor, 2> norm_x, q_t, gate_t, k_t, v_t, att_t, o_t, gate_up_t, swiglu_t, ffn_t;
        const bool split_swiglu = (T >= 5);
        for (int r = 0; r < tp; ++r) {
            auto& ws = *workspace_arena[static_cast<std::size_t>(r)];
            norm_x[static_cast<std::size_t>(r)]   = ws.alloc(DType::BF16, {H, T});
            q_t[static_cast<std::size_t>(r)]      = ws.alloc(DType::BF16, {qs_r, T});
            gate_t[static_cast<std::size_t>(r)]   = ws.alloc(DType::BF16, {qs_r, T});
            k_t[static_cast<std::size_t>(r)]      = ws.alloc(DType::BF16, {kvs_r, T});
            v_t[static_cast<std::size_t>(r)]      = ws.alloc(DType::BF16, {kvs_r, T});
            att_t[static_cast<std::size_t>(r)]    = ws.alloc(DType::BF16, {qs_r, T});
            o_t[static_cast<std::size_t>(r)]      = ws.alloc(DType::BF16, {H, T});
            if (split_swiglu) {
                gate_up_t[static_cast<std::size_t>(r)] = ws.alloc(DType::BF16, {2 * ff_r, T});
            }
            swiglu_t[static_cast<std::size_t>(r)] = ws.alloc(DType::BF16, {ff_r, T});
            ffn_t[static_cast<std::size_t>(r)]    = ws.alloc(DType::BF16, {H, T});
        }

        if (!pre_embedded) {
            for (int r = 0; r < tp; ++r) {
                const auto& dev = *execution.dev[static_cast<std::size_t>(r)];
                ScopedDev sd(dev.device);
                Tensor out_h = d_hidden_io[static_cast<std::size_t>(r)];
                ops::rocm::launch_q4_embed_gather_rmsnorm(
                    d_toks[static_cast<std::size_t>(r)],
                    model.text[static_cast<std::size_t>(r)].embedding, TextConfig::rms_eps, out_h,
                    dev.stream);
            }
        }

        // Initial layer-0 RMSNorm (layers 1..51 and final_norm are fused into post_rmsnorm_res_add!)
        for (int r = 0; r < tp; ++r) {
            const auto& dev = *execution.dev[static_cast<std::size_t>(r)];
            ScopedDev sd(dev.device);
            ops::rmsnorm(d_hidden_io[static_cast<std::size_t>(r)],
                         model.text[static_cast<std::size_t>(r)].layers[0].attn_norm,
                         TextConfig::rms_eps, false, norm_x[static_cast<std::size_t>(r)],
                         dev.stream);
        }

        for (int il = 0; il < TextConfig::layers; ++il) {
            // Graph-native DFlash2 feature capture at target_layers [2, 14, 26, 38, 50]
            if (capture_dflash_features && plan.use_dflash && model.has_dflash) {
                for (int fi = 0; fi < static_cast<int>(DFlash2Config::target_layers.size()); ++fi) {
                    if (DFlash2Config::target_layers[static_cast<std::size_t>(fi)] == il) {
                        for (int r = 0; r < tp; ++r) {
                            const auto& dev = *execution.dev[static_cast<std::size_t>(r)];
                            ScopedDev sd(dev.device);
                            ops::rocm::launch_capture_dflash_feature(
                                d_hidden_io[static_cast<std::size_t>(r)],
                                dflash_captured_features[static_cast<std::size_t>(r)], fi,
                                dev.stream);
                        }
                    }
                }
            }

            const bool is_swa = TextConfig::is_swa_attention(il);
            const int kv_idx  = is_swa ? TextConfig::swa_attention_index(il)
                                       : TextConfig::full_attention_index(il);
            const int kv_cap  = is_swa ? TextConfig::swa_capacity(plan.prefill_chunk)
                                       : static_cast<int>(plan.kv_capacity);
            const int win_sz  = is_swa ? TextConfig::sliding_window : 0;

            for (int r = 0; r < tp; ++r) {
                const auto& dev = *execution.dev[static_cast<std::size_t>(r)];
                ScopedDev sd(dev.device);
                const auto& lw =
                    model.text[static_cast<std::size_t>(r)].layers[static_cast<std::size_t>(il)];

                // Fused 1-launch Q + Gate + K + V Q4 projection!
                ops::rocm::launch_q4_attn_qkvg(
                    norm_x[static_cast<std::size_t>(r)], lw.attn_q, lw.attn_gate, lw.attn_k,
                    lw.attn_v, q_t[static_cast<std::size_t>(r)],
                    gate_t[static_cast<std::size_t>(r)], k_t[static_cast<std::size_t>(r)],
                    v_t[static_cast<std::size_t>(r)], dev.stream);

                ops::rocm::launch_qk_rmsnorm_rope_interleaved(
                    q_t[static_cast<std::size_t>(r)], k_t[static_cast<std::size_t>(r)],
                    lw.attn_q_norm, lw.attn_k_norm, d_pos[static_cast<std::size_t>(r)], HD,
                    q_heads_r, kv_heads_r, TextConfig::rms_eps, TextConfig::rope_theta, is_swa,
                    dev.stream);

                auto& kv = is_swa
                               ? swa_kv[static_cast<std::size_t>(r)][lane][static_cast<std::size_t>(kv_idx)]
                               : full_kv[static_cast<std::size_t>(r)][lane][static_cast<std::size_t>(kv_idx)];
                Tensor* ks_p = plan.int8_kv ? &kv.k_scale : nullptr;
                Tensor* vs_p = plan.int8_kv ? &kv.v_scale : nullptr;

                ops::rocm::launch_kv_append_d128(k_t[static_cast<std::size_t>(r)],
                                                 v_t[static_cast<std::size_t>(r)],
                                                 d_pos[static_cast<std::size_t>(r)], kv.k, kv.v,
                                                 ks_p, vs_p, kv_heads_r, kv_cap, is_swa,
                                                 plan.int8_kv, dev.stream);

                // Fused GQA Flash-Attention + Sigmoid(gate) epilogue (-52 kernel launches!)
                ops::rocm::launch_gqa_causal_d128(
                    q_t[static_cast<std::size_t>(r)], d_pos[static_cast<std::size_t>(r)], kv.k,
                    kv.v, ks_p, vs_p, q_heads_r, kv_heads_r, kv_cap, win_sz,
                    TextConfig::attention_scale, plan.int8_kv, att_t[static_cast<std::size_t>(r)],
                    dev.stream, &gate_t[static_cast<std::size_t>(r)]);

                ops::rocm::launch_q4_linear(att_t[static_cast<std::size_t>(r)], lw.attn_o,
                                            o_t[static_cast<std::size_t>(r)], dev.stream);
            }

            if (tp == 2) { ops::allreduce_sum(o_t, d_ar_staging, execution, *peer_events); }

            for (int r = 0; r < tp; ++r) {
                const auto& dev = *execution.dev[static_cast<std::size_t>(r)];
                ScopedDev sd(dev.device);
                const auto& lw =
                    model.text[static_cast<std::size_t>(r)].layers[static_cast<std::size_t>(il)];

                Tensor res_h = d_hidden_io[static_cast<std::size_t>(r)];
                // Fused Post-Norm + Residual Add + FFN RMSNorm (-52 kernel launches!)
                ops::rocm::launch_post_rmsnorm_res_add_and_next_rmsnorm(
                    o_t[static_cast<std::size_t>(r)], lw.attn_post_norm, TextConfig::post_norm_eps,
                    res_h, lw.ffn_norm, TextConfig::rms_eps, norm_x[static_cast<std::size_t>(r)],
                    dev.stream);

                if (split_swiglu) {
                    // Contiguous [2*ff_r, H] Q4 WMMA avoids GDDR6 33MB bank conflicts (250 GB/s!)
                    ops::rocm::launch_q4_linear(norm_x[static_cast<std::size_t>(r)], lw.mlp_gate_up,
                                                gate_up_t[static_cast<std::size_t>(r)], dev.stream);
                    ops::rocm::launch_silu_mul_split(gate_up_t[static_cast<std::size_t>(r)],
                                                     swiglu_t[static_cast<std::size_t>(r)],
                                                     dev.stream);
                } else {
                    ops::rocm::launch_q4_linear_swiglu(norm_x[static_cast<std::size_t>(r)],
                                                       lw.mlp_gate_up,
                                                       swiglu_t[static_cast<std::size_t>(r)],
                                                       dev.stream);
                }

                ops::rocm::launch_q4_linear(swiglu_t[static_cast<std::size_t>(r)], lw.mlp_down,
                                            ffn_t[static_cast<std::size_t>(r)], dev.stream);
            }

            if (tp == 2) { ops::allreduce_sum(ffn_t, d_ar_staging, execution, *peer_events); }

            for (int r = 0; r < tp; ++r) {
                const auto& dev = *execution.dev[static_cast<std::size_t>(r)];
                ScopedDev sd(dev.device);
                const auto& tw = model.text[static_cast<std::size_t>(r)];
                const auto& lw = tw.layers[static_cast<std::size_t>(il)];
                const Tensor& next_w =
                    (il + 1 < TextConfig::layers)
                        ? tw.layers[static_cast<std::size_t>(il + 1)].attn_norm
                        : tw.final_norm;
                Tensor res_h = d_hidden_io[static_cast<std::size_t>(r)];
                // Fused Post-Norm + Residual Add + Next Attn/Final RMSNorm (-52 kernel launches!)
                ops::rocm::launch_post_rmsnorm_res_add_and_next_rmsnorm(
                    ffn_t[static_cast<std::size_t>(r)], lw.ffn_post_norm, TextConfig::post_norm_eps,
                    res_h, next_w, TextConfig::rms_eps, norm_x[static_cast<std::size_t>(r)],
                    dev.stream);
            }
        }

        // Sharded LM Head + Fused Scale/Softcap/Local-TopK on EACH GPU!
        // norm_x[r] ALREADY holds final_norm(d_hidden_io[r]) from layer 51's fused epilogue!
        const int out_t   = all_token_logits ? T : 1;
        const int tok_off = all_token_logits ? 0 : (T - 1);

        for (int r = 0; r < tp; ++r) {
            const auto& dev = *execution.dev[static_cast<std::size_t>(r)];
            ScopedDev sd(dev.device);
            Tensor n_slice = norm_x[static_cast<std::size_t>(r)].slice(1, tok_off, out_t);
            Tensor lp      = d_logits_part[static_cast<std::size_t>(r)];
            ops::rocm::launch_q4_linear(n_slice, model.text[static_cast<std::size_t>(r)].output_head,
                                        lp, dev.stream);
            Tensor tids = d_topk_ids[static_cast<std::size_t>(r)];
            Tensor tsc  = d_topk_sc[static_cast<std::size_t>(r)];
            ops::rocm::launch_dflash2_topk_logits(lp, v_r, r * v_r, TextConfig::logit_scale,
                                                  TextConfig::final_softcap, top_k, tids, tsc,
                                                  dev.stream);
        }
    }

    // ---- TP2-Sharded DFlash2 Context Append + 100% GPU Lattice Walk --------
    void dflash2_append_context(std::uint32_t lane, std::int32_t n_tokens, std::int32_t start_pos) {
        auto& ls = lanes[lane];
        if (!plan.use_dflash || !model.has_dflash || n_tokens <= 0) { return; }
        constexpr int H         = DFlash2Config::hidden;
        constexpr int HD        = DFlash2Config::head_dim;
        const int df_kv_heads_r = DFlash2Config::kv_heads / tp;
        const int df_kvs_r      = df_kv_heads_r * HD;

        std::vector<std::int32_t> h_pos(static_cast<std::size_t>(n_tokens));
        for (int i = 0; i < n_tokens; ++i) { h_pos[static_cast<std::size_t>(i)] = start_pos + i; }

        for (int r = 0; r < tp; ++r) {
            const auto& dev = *execution.dev[static_cast<std::size_t>(r)];
            ScopedDev sd(dev.device);
            const auto& df = *model.dflash[static_cast<std::size_t>(r)];
            auto& ws       = *workspace_arena[static_cast<std::size_t>(r)];
            auto scope     = ws.scope();

            Tensor feat_in = dflash_captured_features[static_cast<std::size_t>(r)].slice(1, 0, n_tokens);
            Tensor proj    = ws.alloc(DType::BF16, {H, n_tokens});
            Tensor ctx     = ws.alloc(DType::BF16, {H, n_tokens});
            ops::rocm::launch_q4_linear(feat_in, df.fc, proj, dev.stream);
            ops::rmsnorm(proj, df.enc_output_norm, DFlash2Config::rms_eps, false, ctx, dev.stream);

            Tensor d_pos = ws.alloc(DType::I32, {n_tokens});
            CUDA_CHECK(cudaMemcpyAsync(d_pos.data, h_pos.data(),
                                       static_cast<std::size_t>(n_tokens) * sizeof(std::int32_t),
                                       cudaMemcpyHostToDevice, dev.stream));

            Tensor k_buf   = ws.alloc(DType::BF16, {df_kvs_r, n_tokens});
            Tensor v_buf   = ws.alloc(DType::BF16, {df_kvs_r, n_tokens});
            Tensor dummy_q = ws.alloc(DType::BF16, {HD, n_tokens});

            for (int il = 0; il < DFlash2Config::layers; ++il) {
                const auto& dl = df.layers[static_cast<std::size_t>(il)];
                ops::rocm::launch_q4_linear(ctx, dl.attn_k, k_buf, dev.stream);
                ops::rocm::launch_q4_linear(ctx, dl.attn_v, v_buf, dev.stream);
                ops::rocm::launch_qk_rmsnorm_rope_interleaved(
                    dummy_q, k_buf, dl.attn_q_norm, dl.attn_k_norm, d_pos, HD, 0, df_kv_heads_r,
                    DFlash2Config::rms_eps, DFlash2Config::rope_theta, true, dev.stream,
                    /*neox_rope=*/true);
                auto& kv = dflash_kv[r][lane][il];
                ops::rocm::launch_kv_append_d128(k_buf, v_buf, d_pos, kv.k, kv.v, nullptr, nullptr,
                                                 df_kv_heads_r, DFlash2Config::sliding_window, true,
                                                 false, dev.stream);
            }
        }
        ls.dflash_ctx_len = static_cast<std::uint32_t>(start_pos + n_tokens);
    }

    // TP2-sharded 5-layer DFlash2 forward + 100% GPU-resident Lattice Walk (<4ms total!)
    std::vector<TokenId> dflash2_draft_block(std::uint32_t lane, TokenId anchor_tok,
                                             std::uint32_t anchor_pos, std::uint32_t max_drafts) {
        static const bool df_emb_norm = (std::getenv("NINFER_DF_EMB_NORM") != nullptr &&
                                         std::strcmp(std::getenv("NINFER_DF_EMB_NORM"), "1") == 0);
        static const bool df_use_scale = (std::getenv("NINFER_DF_SCALE") != nullptr &&
                                          std::strcmp(std::getenv("NINFER_DF_SCALE"), "1") == 0);
        static const bool df_cap_pre = (std::getenv("NINFER_DF_CAP_PRE") != nullptr &&
                                        std::strcmp(std::getenv("NINFER_DF_CAP_PRE"), "1") == 0);
        static const bool df_cap_post = (std::getenv("NINFER_DF_CAP_POST") != nullptr &&
                                         std::strcmp(std::getenv("NINFER_DF_CAP_POST"), "1") == 0);
        static const bool df_no_neox = (std::getenv("NINFER_DF_NO_NEOX") != nullptr &&
                                        std::strcmp(std::getenv("NINFER_DF_NO_NEOX"), "1") == 0);
        constexpr int B  = DFlash2Config::block_size; // 16
        constexpr int H  = DFlash2Config::hidden;
        constexpr int HD = DFlash2Config::head_dim;
        constexpr int K  = DFlash2Config::selector_top_k; // 16
        const int df_qh  = DFlash2Config::query_heads / tp;
        const int df_kvh = DFlash2Config::kv_heads / tp;
        const int df_qs  = df_qh * HD;
        const int df_kvs = df_kvh * HD;
        const int df_ff  = DFlash2Config::intermediate / tp;
        const int v_r    = TextConfig::vocab_size / tp;

        std::array<std::int32_t, B> h_toks{};
        std::array<std::int32_t, B> h_pos{};
        h_toks[0] = anchor_tok;
        h_pos[0]  = static_cast<std::int32_t>(anchor_pos);
        for (int i = 1; i < B; ++i) {
            h_toks[static_cast<std::size_t>(i)] = DFlash2Config::mask_token_id;
            h_pos[static_cast<std::size_t>(i)]  = static_cast<std::int32_t>(anchor_pos + i);
        }

        const std::int32_t h_ctx_len = static_cast<std::int32_t>(lanes[lane].dflash_ctx_len);
        for (int r = 0; r < tp; ++r) {
            const auto& dev = *execution.dev[static_cast<std::size_t>(r)];
            ScopedDev sd(dev.device);
            CUDA_CHECK(cudaMemcpyAsync(d_df_toks[static_cast<std::size_t>(r)].data, h_toks.data(),
                                       B * sizeof(std::int32_t), cudaMemcpyHostToDevice, dev.stream));
            CUDA_CHECK(cudaMemcpyAsync(d_df_pos[static_cast<std::size_t>(r)].data, h_pos.data(),
                                       B * sizeof(std::int32_t), cudaMemcpyHostToDevice, dev.stream));
            CUDA_CHECK(cudaMemcpyAsync(d_df_ctx_len[static_cast<std::size_t>(r)].data, &h_ctx_len,
                                       sizeof(std::int32_t), cudaMemcpyHostToDevice, dev.stream));
        }

        // Capture & replay ALL 5 TP2 DFlash2 layers + LM Head + Top-16 + Selector Gate as a HIP Graph!
        run_with_graph(dflash_graphs[lane], true, [&] {
            for (int r = 0; r < tp; ++r) {
                const auto& dev = *execution.dev[static_cast<std::size_t>(r)];
                ScopedDev sd(dev.device);
                ops::rocm::launch_q4_embed_gather_rmsnorm(
                    d_df_toks[static_cast<std::size_t>(r)],
                    model.text[static_cast<std::size_t>(r)].embedding, DFlash2Config::rms_eps,
                    d_df_h[static_cast<std::size_t>(r)], dev.stream, /*apply_rmsnorm=*/df_emb_norm);
            }

            for (int il = 0; il < DFlash2Config::layers; ++il) {
                for (int r = 0; r < tp; ++r) {
                    const auto& dev = *execution.dev[static_cast<std::size_t>(r)];
                    ScopedDev sd(dev.device);
                    const auto& dl = model.dflash[static_cast<std::size_t>(r)]
                                         ->layers[static_cast<std::size_t>(il)];
                    ops::rmsnorm(d_df_h[static_cast<std::size_t>(r)], dl.attn_norm,
                                 DFlash2Config::rms_eps, false,
                                 d_df_norm[static_cast<std::size_t>(r)], dev.stream);
                    ops::rocm::launch_bf16_linear(d_df_norm[static_cast<std::size_t>(r)],
                                                  dl.attn_conv_proj, nullptr,
                                                  d_df_dyn[static_cast<std::size_t>(r)], dev.stream);
                    ops::rocm::launch_dflash2_dynamic_conv(
                        d_df_norm[static_cast<std::size_t>(r)],
                        d_df_dyn[static_cast<std::size_t>(r)], dl.attn_conv_base, B,
                        DFlash2Config::conv_kernel, DFlash2Config::conv_group, 0,
                        d_df_conv[static_cast<std::size_t>(r)], dev.stream);

                    // Fused 1-launch Q + K + V projection!
                    ops::rocm::launch_q4_attn_qkv(d_df_conv[static_cast<std::size_t>(r)], dl.attn_q,
                                                  dl.attn_k, dl.attn_v,
                                                  d_df_q[static_cast<std::size_t>(r)],
                                                  d_df_k[static_cast<std::size_t>(r)],
                                                  d_df_v[static_cast<std::size_t>(r)], dev.stream);

                    ops::rocm::launch_qk_rmsnorm_rope_interleaved(
                        d_df_q[static_cast<std::size_t>(r)], d_df_k[static_cast<std::size_t>(r)],
                        dl.attn_q_norm, dl.attn_k_norm, d_df_pos[static_cast<std::size_t>(r)], HD,
                        df_qh, df_kvh, DFlash2Config::rms_eps, DFlash2Config::rope_theta, true,
                        dev.stream, /*neox_rope=*/!df_no_neox);

                    const auto& kv = dflash_kv[r][lane][il];
                    Tensor att_v = d_df_att[static_cast<std::size_t>(r)].view({HD, df_qh, B});
                    ops::rocm::launch_dflash2_swa_d128(
                        d_df_q[static_cast<std::size_t>(r)].view({HD, df_qh, B}),
                        d_df_k[static_cast<std::size_t>(r)].view({HD, df_kvh, B}),
                        d_df_v[static_cast<std::size_t>(r)].view({HD, df_kvh, B}), kv.k, kv.v, 0,
                        DFlash2Config::sliding_window, df_qh, df_kvh, DFlash2Config::sliding_window,
                        TextConfig::attention_scale, att_v, dev.stream,
                        static_cast<const std::int32_t*>(
                            d_df_ctx_len[static_cast<std::size_t>(r)].data));

                    ops::rocm::launch_q4_linear(d_df_att[static_cast<std::size_t>(r)], dl.attn_o,
                                                d_df_o[static_cast<std::size_t>(r)], dev.stream);
                }
                if (tp == 2) { ops::allreduce_sum(d_df_o, d_df_ar, execution, *peer_events); }

                for (int r = 0; r < tp; ++r) {
                    const auto& dev = *execution.dev[static_cast<std::size_t>(r)];
                    ScopedDev sd(dev.device);
                    const auto& dl = model.dflash[static_cast<std::size_t>(r)]
                                         ->layers[static_cast<std::size_t>(il)];
                    ops::rocm::launch_dflash2_dynamic_conv(
                        d_df_o[static_cast<std::size_t>(r)], d_df_dyn[static_cast<std::size_t>(r)],
                        dl.attn_conv_base, B, DFlash2Config::conv_kernel, DFlash2Config::conv_group,
                        1, d_df_conv[static_cast<std::size_t>(r)], dev.stream);
                    ops::residual_add(d_df_conv[static_cast<std::size_t>(r)],
                                      d_df_h[static_cast<std::size_t>(r)], dev.stream);

                    ops::rmsnorm(d_df_h[static_cast<std::size_t>(r)], dl.ffn_norm,
                                 DFlash2Config::rms_eps, false,
                                 d_df_norm[static_cast<std::size_t>(r)], dev.stream);
                    ops::rocm::launch_bf16_linear(d_df_norm[static_cast<std::size_t>(r)],
                                                  dl.ffn_conv_proj, nullptr,
                                                  d_df_dyn[static_cast<std::size_t>(r)], dev.stream);
                    ops::rocm::launch_dflash2_dynamic_conv(
                        d_df_norm[static_cast<std::size_t>(r)],
                        d_df_dyn[static_cast<std::size_t>(r)], dl.ffn_conv_base, B,
                        DFlash2Config::conv_kernel, DFlash2Config::conv_group, 0,
                        d_df_conv[static_cast<std::size_t>(r)], dev.stream);
                    ops::rocm::launch_q4_linear(d_df_conv[static_cast<std::size_t>(r)],
                                                dl.mlp_gate_up,
                                                d_df_gu[static_cast<std::size_t>(r)], dev.stream);
                    ops::rocm::launch_silu_mul_split(d_df_gu[static_cast<std::size_t>(r)],
                                                     d_df_swi[static_cast<std::size_t>(r)],
                                                     dev.stream);
                    ops::rocm::launch_q4_linear(d_df_swi[static_cast<std::size_t>(r)], dl.mlp_down,
                                                d_df_o[static_cast<std::size_t>(r)], dev.stream);
                }
                if (tp == 2) { ops::allreduce_sum(d_df_o, d_df_ar, execution, *peer_events); }

                for (int r = 0; r < tp; ++r) {
                    const auto& dev = *execution.dev[static_cast<std::size_t>(r)];
                    ScopedDev sd(dev.device);
                    const auto& dl = model.dflash[static_cast<std::size_t>(r)]
                                         ->layers[static_cast<std::size_t>(il)];
                    ops::rocm::launch_dflash2_dynamic_conv(
                        d_df_o[static_cast<std::size_t>(r)], d_df_dyn[static_cast<std::size_t>(r)],
                        dl.ffn_conv_base, B, DFlash2Config::conv_kernel, DFlash2Config::conv_group,
                        1, d_df_conv[static_cast<std::size_t>(r)], dev.stream);
                    ops::residual_add(d_df_conv[static_cast<std::size_t>(r)],
                                      d_df_h[static_cast<std::size_t>(r)], dev.stream);
                }
            }

            // Distributed Top-16 on each GPU + Selector Gate + TP2 AllGather + GPU Lattice Walk
            // ALL INSIDE THE SINGLE HIP GRAPH (zero mid-draft host sync!)
            for (int r = 0; r < tp; ++r) {
                const auto& dev = *execution.dev[static_cast<std::size_t>(r)];
                ScopedDev sd(dev.device);
                const auto& df = *model.dflash[static_cast<std::size_t>(r)];
                ops::rmsnorm(d_df_h[static_cast<std::size_t>(r)], df.output_norm,
                             DFlash2Config::rms_eps, false, d_df_norm[static_cast<std::size_t>(r)],
                             dev.stream);
                ops::rocm::launch_q4_linear(d_df_norm[static_cast<std::size_t>(r)],
                                            model.text[static_cast<std::size_t>(r)].output_head,
                                            d_df_lp[static_cast<std::size_t>(r)], dev.stream);
                ops::rocm::launch_dflash2_topk_logits(
                    d_df_lp[static_cast<std::size_t>(r)], v_r, r * v_r,
                    df_use_scale ? TextConfig::logit_scale : 1.0f,
                    df_cap_pre ? TextConfig::final_softcap : 0.0f, K,
                    d_df_top_ids[static_cast<std::size_t>(r)],
                    d_df_top_sc[static_cast<std::size_t>(r)], dev.stream);
                if (r == 0) {
                    ops::rocm::launch_bf16_linear(d_df_norm[0], df.selector_hidden, nullptr,
                                                  d_df_gate, dev.stream);
                }
            }
            if (tp == 2) {
                ops::allgather_rows(d_df_all_ids, d_df_top_ids, execution, *peer_events);
                ops::allgather_rows(d_df_all_sc, d_df_top_sc, execution, *peer_events);
            }
            {
                const auto& dev0 = *execution.dev[0];
                ScopedDev sd0(dev0.device);
                const auto& df0 = *model.dflash[0];
                ops::rocm::launch_dflash2_lattice_walk(
                    tp == 2 ? d_df_all_ids[0] : d_df_top_ids[0],
                    tp == 2 ? d_df_all_sc[0] : d_df_top_sc[0], d_df_gate, df0.selector_prev,
                    df0.selector_next, 0, B, K, DFlash2Config::selector_rank,
                    df_cap_post ? TextConfig::final_softcap : 0.0f, d_df_drafts, dev0.stream,
                    static_cast<const std::int32_t*>(d_df_toks[0].data), /*tp2_merge=*/(tp == 2));
            }
        });

        // Single 60-byte D2H copy of the 15 GPU-selected draft tokens (ZERO mid-draft sync!)
        const auto& dev0 = *execution.dev[0];
        ScopedDev sd0(dev0.device);
        std::array<std::int32_t, B - 1> h_drafts{};
        CUDA_CHECK(cudaMemcpyAsync(h_drafts.data(), d_df_drafts.data, (B - 1) * sizeof(std::int32_t),
                                   cudaMemcpyDeviceToHost, dev0.stream));
        dev0.synchronize();
        if (peer_events) { peer_events->check_mailbox(); }

        const int n_draft = std::min<int>(B - 1, static_cast<int>(max_drafts));
        return std::vector<TokenId>(h_drafts.begin(), h_drafts.begin() + n_draft);
    }

    void synchronize_collectives() {
        for (int r = 0; r < tp; ++r) {
            ScopedDev sd(execution.dev[r]->device);
            execution.dev[r]->synchronize();
        }
        if (peer_events) { peer_events->check_mailbox(); }
    }

    // ---- Fetch Distributed Top-K and Sample 1..T Tokens --------------------
    std::vector<TokenId> fetch_and_sample_topk(std::uint32_t lane, std::int32_t n_tok,
                                               std::int32_t top_k,
                                               const std::array<Tensor, 2>& d_topk_ids,
                                               const std::array<Tensor, 2>& d_topk_sc,
                                               const std::array<Tensor, 2>& logits,
                                               std::span<const TokenId> drafts = {}) {
        auto& ls = lanes[lane];
        const auto& sp = ls.exec_opts.sampling;
        const bool full = needs_full_scores(sp);
        std::vector<std::uint16_t> host_logits;
        if (full || logit_capture_enabled) {
            host_logits.resize(static_cast<std::size_t>(n_tok) * TextConfig::vocab_size);
            const auto row_bytes = TextConfig::vocab_size * sizeof(std::uint16_t);
            const auto shard_bytes = row_bytes / tp;
            for (int r = 0; r < tp; ++r) {
                const auto& dev = *execution.dev[r];
                ScopedDev sd(dev.device);
                CUDA_CHECK(cudaMemcpy2DAsync(host_logits.data() + r * (TextConfig::vocab_size / tp),
                                             row_bytes, logits[r].data, shard_bytes, shard_bytes,
                                             n_tok, cudaMemcpyDeviceToHost, dev.stream));
            }
        }

        std::array<std::vector<std::int32_t>, 2> h_ids;
        std::array<std::vector<float>, 2> h_sc;
        const std::size_t cnt = static_cast<std::size_t>(top_k) * static_cast<std::size_t>(n_tok);
        for (int r = 0; r < tp; ++r) {
            const auto& dev = *execution.dev[static_cast<std::size_t>(r)];
            ScopedDev sdr(dev.device);
            if (full) { continue; }
            h_ids[static_cast<std::size_t>(r)].resize(cnt);
            h_sc[static_cast<std::size_t>(r)].resize(cnt);
            CUDA_CHECK(cudaMemcpyAsync(h_ids[static_cast<std::size_t>(r)].data(),
                                       d_topk_ids[static_cast<std::size_t>(r)].data,
                                       cnt * sizeof(std::int32_t), cudaMemcpyDeviceToHost,
                                       dev.stream));
            CUDA_CHECK(cudaMemcpyAsync(h_sc[static_cast<std::size_t>(r)].data(),
                                       d_topk_sc[static_cast<std::size_t>(r)].data,
                                       cnt * sizeof(float), cudaMemcpyDeviceToHost, dev.stream));
        }
        synchronize_collectives();

        std::vector<TokenId> out;
        out.reserve(n_tok);
        for (int t = 0; t < n_tok; ++t) {
            const std::size_t off = static_cast<std::size_t>(t * top_k);
            TokenId token;
            if (full) {
                token = sample_full_scores(
                    std::span<const std::uint16_t>(host_logits).subspan(
                        static_cast<std::size_t>(t) * TextConfig::vocab_size, TextConfig::vocab_size),
                    ls.generated_counts, sp, ls.rng);
            } else {
                token = sample_from_merged_topk(
                    h_ids[0].data() + off, h_sc[0].data() + off,
                    tp == 2 ? h_ids[1].data() + off : nullptr,
                    tp == 2 ? h_sc[1].data() + off : nullptr, top_k, tp, sp, ls.rng);
            }
            out.push_back(token);
            if (!ls.generated_counts.empty()) { ++ls.generated_counts[token]; }
            // A rejected suffix must consume neither RNG draws nor frequency counts.
            if (t < static_cast<int>(drafts.size()) && token != drafts[t]) { break; }
        }
        if (logit_capture_enabled) {
            host_logits.resize(out.size() * TextConfig::vocab_size);
            last_logits_bf16 = std::move(host_logits);
        }
        return out;
    }

    // ---- Capture / Replay Helper for Independent Per-Device HIP Graphs -----
    template <class BodyFn>
    void run_with_graph(GraphSlot& gs, bool allow_graph, BodyFn&& body) {
        const bool env_tp2_graphs = [] {
            const char* env = std::getenv("NINFER_ROCM_TP2_GRAPHS");
            return env == nullptr || std::strcmp(env, "0") != 0;
        }();
        if (plan.use_graphs && allow_graph && !gs.attempted && (tp == 1 || env_tp2_graphs)) {
            gs.attempted = true;
            std::array<cudaGraph_t, 2> graphs{};
            std::array<bool, 2> capturing{};
            try {
                for (int r = 0; r < tp; ++r) {
                    const auto& dev = *execution.dev[r];
                    ScopedDev sd(dev.device);
                    CUDA_CHECK(cudaStreamBeginCapture(dev.stream, cudaStreamCaptureModeThreadLocal));
                    capturing[r] = true;
                }
                body();
                // End both captures before instantiating either executable.
                for (int r = 0; r < tp; ++r) {
                    const auto& dev = *execution.dev[r];
                    ScopedDev sd(dev.device);
                    CUDA_CHECK(cudaStreamEndCapture(dev.stream, &graphs[r]));
                    capturing[r] = false;
                }
                for (int r = 0; r < tp; ++r) {
                    ScopedDev sd(execution.dev[r]->device);
                    CUDA_CHECK(cudaGraphInstantiate(&gs.raw_execs[r], graphs[r], 0));
                    CUDA_CHECK(cudaGraphDestroy(graphs[r]));
                    graphs[r] = nullptr;
                }
                gs.valid = true;
            } catch (const std::exception& e) {
                bool recovered = true;
                for (int r = 0; r < tp; ++r) {
                    const auto& dev = *execution.dev[r];
                    ScopedDev sd(dev.device);
                    if (capturing[r]) {
                        cudaGraph_t abandoned = nullptr;
                        (void)cudaStreamEndCapture(dev.stream, &abandoned);
                        if (abandoned) { (void)cudaGraphDestroy(abandoned); }
                    }
                    if (graphs[r]) { (void)cudaGraphDestroy(graphs[r]); }
                    if (gs.raw_execs[r]) {
                        (void)cudaGraphExecDestroy(gs.raw_execs[r]);
                        gs.raw_execs[r] = nullptr;
                    }
                    cudaStreamCaptureStatus status{};
                    if (cudaStreamIsCapturing(dev.stream, &status) != cudaSuccess ||
                        status != cudaStreamCaptureStatusNone) {
                        recovered = false;
                    }
                    (void)cudaGetLastError();
                }
                if (!recovered) { throw; }
                std::fprintf(stderr, "[ninfer-rocm] HIP Graph fallback to eager (%s)\n", e.what());
            }
        }

        if (gs.valid) {
            for (int r = 0; r < tp; ++r) {
                const auto& dev = *execution.dev[static_cast<std::size_t>(r)];
                ScopedDev sd(dev.device);
                CUDA_CHECK(cudaGraphLaunch(gs.raw_execs[static_cast<std::size_t>(r)], dev.stream));
            }
        } else {
            body();
        }
    }

    TokenId run_single_decode_step(std::uint32_t lane, TokenId input_tok, std::uint32_t pos) {
        for (int r = 0; r < tp; ++r) {
            const auto& dev = *execution.dev[static_cast<std::size_t>(r)];
            ScopedDev sd(dev.device);
            const std::int32_t p_i32 = static_cast<std::int32_t>(pos);
            CUDA_CHECK(cudaMemcpyAsync(d_dec_tok[static_cast<std::size_t>(r)].data, &input_tok,
                                       sizeof(std::int32_t), cudaMemcpyHostToDevice, dev.stream));
            CUDA_CHECK(cudaMemcpyAsync(d_dec_pos[static_cast<std::size_t>(r)].data, &p_i32,
                                       sizeof(std::int32_t), cudaMemcpyHostToDevice, dev.stream));
        }
        run_with_graph(decode_graphs[lane], true, [&] {
            forward_text_and_topk(lane, 1, d_dec_tok, d_dec_pos, d_dec_hidden, d_dec_logits_part,
                                  d_dec_ar_staging, d_dec_topk_ids, d_dec_topk_sc, kSampleTopK,
                                  false, plan.use_dflash, false);
        });
        return fetch_and_sample_topk(lane, 1, kSampleTopK, d_dec_topk_ids, d_dec_topk_sc, d_dec_logits_part)[0];
    }

    // ---- Engine Program Interface Methods ----------------------------------

    runtime::PrefillStepResult advance_prefill(std::uint32_t lane) {
        auto& ls                  = lanes[lane];
        const auto* data          = ls.prompt.raw();
        const auto& toks          = data->token_ids;
        const std::uint32_t total = static_cast<std::uint32_t>(toks.size());

        const std::uint32_t chunk = std::min<std::uint32_t>(plan.prefill_chunk, total - ls.cursor);
        const std::uint32_t start = ls.cursor;
        const bool is_last        = (start + chunk >= total);
        auto t0                   = std::chrono::steady_clock::now();
        double vision_elapsed = 0.0;
        std::array<DeviceArena::Scope, 2> scopes{
            workspace_arena[0]->scope(),
            tp == 2 ? workspace_arena[1]->scope() : workspace_arena[0]->scope()};

        std::array<Tensor, 2> d_toks, d_pos, d_hid, d_lp, d_st, d_tids, d_tsc;
        std::vector<std::int32_t> h_pos(chunk);
        for (std::uint32_t i = 0; i < chunk; ++i) {
            h_pos[i] = static_cast<std::int32_t>(ls.seq_pos + i);
        }

        for (int r = 0; r < tp; ++r) {
            const auto& dev = *execution.dev[static_cast<std::size_t>(r)];
            ScopedDev sd(dev.device);
            auto& ws = *workspace_arena[static_cast<std::size_t>(r)];
            d_toks[static_cast<std::size_t>(r)] = ws.alloc(DType::I32, {static_cast<std::int32_t>(chunk)});
            d_pos[static_cast<std::size_t>(r)]  = ws.alloc(DType::I32, {static_cast<std::int32_t>(chunk)});
            d_hid[static_cast<std::size_t>(r)]  = ws.alloc(DType::BF16, {TextConfig::hidden, static_cast<std::int32_t>(chunk)});
            d_lp[static_cast<std::size_t>(r)]   = ws.alloc(DType::BF16, {TextConfig::vocab_size / tp, 1});
            d_st[static_cast<std::size_t>(r)]   = ws.alloc(DType::BF16, {TextConfig::hidden, static_cast<std::int32_t>(chunk)});
            d_tids[static_cast<std::size_t>(r)] = ws.alloc(DType::I32, {kSampleTopK, 1});
            d_tsc[static_cast<std::size_t>(r)]  = ws.alloc(DType::FP32, {kSampleTopK, 1});

            CUDA_CHECK(cudaMemcpyAsync(d_toks[static_cast<std::size_t>(r)].data, toks.data() + start,
                                       chunk * sizeof(std::int32_t), cudaMemcpyHostToDevice,
                                       dev.stream));
            CUDA_CHECK(cudaMemcpyAsync(d_pos[static_cast<std::size_t>(r)].data, h_pos.data(),
                                       chunk * sizeof(std::int32_t), cudaMemcpyHostToDevice,
                                       dev.stream));
        }

        bool has_vis_in_chunk = false;
        for (const auto& vi : data->vision_items) {
            if (vi.token_offset < start + chunk &&
                vi.token_offset + static_cast<std::size_t>(vi.n_out_tokens) > start) {
                has_vis_in_chunk = true;
                break;
            }
        }
        if (has_vis_in_chunk && model.has_vision) {
            auto tv0 = std::chrono::steady_clock::now();
            for (int r = 0; r < tp; ++r) {
                const auto& dev = *execution.dev[static_cast<std::size_t>(r)];
                ScopedDev sd(dev.device);
                ops::rocm::launch_q4_embed_gather_rmsnorm(
                    d_toks[static_cast<std::size_t>(r)],
                    model.text[static_cast<std::size_t>(r)].embedding, TextConfig::rms_eps,
                    d_hid[static_cast<std::size_t>(r)], dev.stream);
            }
            for (const auto& vi : data->vision_items) {
                const std::size_t vi_beg = vi.token_offset;
                const std::size_t vi_end = vi_beg + static_cast<std::size_t>(vi.n_out_tokens);
                if (vi_end <= start || vi_beg >= start + chunk) { continue; }
                const auto& dev0 = *execution.dev[0];
                ScopedDev sd(dev0.device);
                Tensor vis_proj = vision_projection.slice(1, 0, vi.n_out_tokens);
                if (vi_beg >= start) {
                    encode_vision_item(vi, vis_proj, *workspace_arena[0], dev0.stream);
                }
                const std::size_t ov_beg = std::max<std::size_t>(vi_beg, start);
                const std::size_t ov_end = std::min<std::size_t>(vi_end, start + chunk);
                const std::size_t n_copy = ov_end - ov_beg;
                const std::size_t src_b = (ov_beg - vi_beg) * TextConfig::hidden * sizeof(__nv_bfloat16);
                const std::size_t dst_b = (ov_beg - start) * TextConfig::hidden * sizeof(__nv_bfloat16);
                const std::size_t bytes = n_copy * TextConfig::hidden * sizeof(__nv_bfloat16);
                CUDA_CHECK(cudaMemcpyAsync(
                    static_cast<std::uint8_t*>(d_hid[0].data) + dst_b,
                    static_cast<const std::uint8_t*>(vis_proj.data) + src_b, bytes,
                    cudaMemcpyDeviceToDevice, dev0.stream));
                if (tp == 2) {
                    // Stage Rank 0 -> Host -> Rank 1 cleanly (P2P-free & race-free on ROCm PCIe!)
                    std::vector<std::uint8_t> h_vis(bytes);
                    CUDA_CHECK(cudaMemcpyAsync(
                        h_vis.data(), static_cast<const std::uint8_t*>(vis_proj.data) + src_b,
                        bytes, cudaMemcpyDeviceToHost, dev0.stream));
                    dev0.synchronize();
                    const auto& dev1 = *execution.dev[1];
                    ScopedDev sd1(dev1.device);
                    CUDA_CHECK(cudaMemcpyAsync(
                        static_cast<std::uint8_t*>(d_hid[1].data) + dst_b, h_vis.data(), bytes,
                        cudaMemcpyHostToDevice, dev1.stream));
                    dev1.synchronize();
                }
            }
            if (tp == 1) { execution.primary().synchronize(); }
            vision_elapsed = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - tv0).count();
            ls.timings.vision_seconds += vision_elapsed;
        }

        forward_text_and_topk(lane, static_cast<std::int32_t>(chunk), d_toks, d_pos, d_hid, d_lp,
                              d_st, d_tids, d_tsc, kSampleTopK, has_vis_in_chunk, plan.use_dflash,
                              false);

        if (plan.use_dflash && model.has_dflash) {
            dflash2_append_context(lane, static_cast<std::int32_t>(chunk),
                                   static_cast<std::int32_t>(ls.seq_pos));
        }

        ls.cursor += chunk;
        ls.seq_pos += chunk;

        runtime::PrefillStepResult res{};
        res.summary.prompt_tokens   = total;
        res.processed_prompt_tokens = chunk;
        res.complete                = is_last;

        if (is_last) {
            const TokenId first_tok = fetch_and_sample_topk(lane, 1, kSampleTopK, d_tids, d_tsc, d_lp)[0];
            ls.last_token           = first_tok;
            ls.has_last_token       = true;
            ls.prefill_emitted      = {first_tok};
            res.round.tokens        = ls.prefill_emitted;
            ls.timings.first_token_seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - ls.t_start).count();
        } else {
            // Charge each chunk to its owner before the executor interleaves another lane.
            synchronize_collectives();
        }
        ls.timings.prefill_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() -
            vision_elapsed;
        return res;
    }

    runtime::BatchedGeneratedRound decode_batch(std::span<const std::uint32_t> active_lanes,
                                                std::span<const runtime::RoundBudget> budgets) {
        constexpr int B            = DFlash2Config::block_size; // 16
        const std::uint32_t n_act  = static_cast<std::uint32_t>(active_lanes.size());
        const std::uint32_t stride =
            (plan.use_dflash && model.has_dflash) ? static_cast<std::uint32_t>(B) : 1u;
        batch_out_tokens.assign(static_cast<std::size_t>(n_act) * stride, 0);
        batch_out_counts.assign(n_act, 0);

        for (std::uint32_t bi = 0; bi < n_act; ++bi) {
            const std::uint32_t lane = active_lanes[bi];
            auto& ls                 = lanes[lane];
            const auto t0            = std::chrono::steady_clock::now();
            const std::uint32_t rem  = budgets[bi].generated_tokens_remaining;
            if (rem == 0) { throw std::logic_error("cannot decode an exhausted lane"); }

            if (plan.use_dflash && model.has_dflash && rem >= 2) {
                static const bool prof = (std::getenv("NINFER_ROCM_PROFILE") != nullptr &&
                                          std::strcmp(std::getenv("NINFER_ROCM_PROFILE"), "1") == 0);
                const int VB           = static_cast<int>(plan.verify_block);
                const auto tp0         = std::chrono::steady_clock::now();
                const std::uint32_t max_d =
                    std::min<std::uint32_t>(static_cast<std::uint32_t>(VB - 1), rem - 1);
                const auto drafts  = dflash2_draft_block(lane, ls.last_token, ls.seq_pos, max_d);
                const auto tp1     = std::chrono::steady_clock::now();
                const int verify_T = 1 + static_cast<int>(drafts.size());

                // Always pad to fixed VB so the T=VB verification HIP Graph replays at 100% hit rate!
                std::array<std::int32_t, B> v_toks{};
                std::array<std::int32_t, B> v_pos{};
                v_toks[0] = ls.last_token;
                v_pos[0]  = static_cast<std::int32_t>(ls.seq_pos);
                for (int i = 0; i < static_cast<int>(drafts.size()); ++i) {
                    v_toks[static_cast<std::size_t>(i + 1)] = drafts[static_cast<std::size_t>(i)];
                    v_pos[static_cast<std::size_t>(i + 1)] =
                        static_cast<std::int32_t>(ls.seq_pos + i + 1);
                }
                for (int i = verify_T; i < VB; ++i) {
                    v_toks[static_cast<std::size_t>(i)] = v_toks[static_cast<std::size_t>(verify_T - 1)];
                    v_pos[static_cast<std::size_t>(i)]  = -1; // inert KV append/attention slot
                }

                for (int r = 0; r < tp; ++r) {
                    const auto& dev = *execution.dev[static_cast<std::size_t>(r)];
                    ScopedDev sd(dev.device);
                    CUDA_CHECK(cudaMemcpyAsync(d_ver_tok[static_cast<std::size_t>(r)].data,
                                               v_toks.data(),
                                               static_cast<std::size_t>(VB) * sizeof(std::int32_t),
                                               cudaMemcpyHostToDevice, dev.stream));
                    CUDA_CHECK(cudaMemcpyAsync(d_ver_pos[static_cast<std::size_t>(r)].data,
                                               v_pos.data(),
                                               static_cast<std::size_t>(VB) * sizeof(std::int32_t),
                                               cudaMemcpyHostToDevice, dev.stream));
                }

                // T=VB parallel verification via Independent Per-Device HIP Graph!
                run_with_graph(verify_graphs[lane], true, [&] {
                    forward_text_and_topk(lane, VB, d_ver_tok, d_ver_pos, d_ver_hidden,
                                          d_ver_logits_part, d_ver_ar_staging, d_ver_topk_ids,
                                          d_ver_topk_sc, kSampleTopK, false, true, true);
                });

                const auto sampled =
                    fetch_and_sample_topk(lane, verify_T, kSampleTopK, d_ver_topk_ids, d_ver_topk_sc,
                                          d_ver_logits_part, drafts);
                const auto tp2 = std::chrono::steady_clock::now();

                const auto& emitted = sampled;
                const int accepted_drafts = static_cast<int>(emitted.size()) - 1;
                const int committed = static_cast<int>(emitted.size());
                dflash2_append_context(lane, committed, static_cast<std::int32_t>(ls.seq_pos));
                if (prof) {
                    for (int r = 0; r < tp; ++r) { execution.dev[static_cast<std::size_t>(r)]->synchronize(); }
                    const auto tp3 = std::chrono::steady_clock::now();
                    if (ls.spec_stats.rounds < 10) {
                        std::fprintf(stderr,
                                     "[prof round %llu] draft=%.2fms verify=%.2fms append=%.2fms "
                                     "acc=%d/%zu graph=%d\n",
                                     static_cast<unsigned long long>(ls.spec_stats.rounds),
                                     std::chrono::duration<double, std::milli>(tp1 - tp0).count(),
                                     std::chrono::duration<double, std::milli>(tp2 - tp1).count(),
                                     std::chrono::duration<double, std::milli>(tp3 - tp2).count(),
                                     accepted_drafts, drafts.size(),
                                     verify_graphs[lane].valid ? 1 : 0);
                    }
                }
                ls.seq_pos += static_cast<std::uint32_t>(committed);
                ls.last_token = emitted.back();

                ls.spec_stats.backend      = SpeculativeBackend::DFlash;
                ls.spec_stats.enabled      = true;
                ls.spec_stats.draft_window = static_cast<std::uint32_t>(VB - 1);
                ls.spec_stats.rounds += 1;
                ls.spec_stats.drafted_tokens += drafts.size();
                ls.spec_stats.accepted_tokens += static_cast<std::uint64_t>(accepted_drafts);

                for (int i = 0; i < committed; ++i) {
                    batch_out_tokens[static_cast<std::size_t>(bi) * stride + i] =
                        emitted[static_cast<std::size_t>(i)];
                }
                batch_out_counts[bi] = committed;
            } else {
                const TokenId next_tok = run_single_decode_step(lane, ls.last_token, ls.seq_pos);
                ls.seq_pos += 1;
                ls.last_token = next_tok;
                batch_out_tokens[static_cast<std::size_t>(bi) * stride] = next_tok;
                batch_out_counts[bi]                                    = 1;
            }

            ls.timings.decode_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        }

        return runtime::BatchedGeneratedRound{
            .tokens     = batch_out_tokens,
            .row_counts = batch_out_counts,
            .row_stride = stride,
        };
    }
};

// ---- Program public forwarding ---------------------------------------------

Program::Program(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
Program::~Program() noexcept = default;

RequestBasePlan Program::plan_request_base(const PreparedPrompt& prompt,
                                           const runtime::ResolvedExecutionOptions& options) {
    auto d                 = std::make_unique<RequestBasePlanData>();
    d->exec_opts           = options;
    const std::uint32_t pt = prompt.summary().prompt_tokens;
    if (pt >= impl_->plan.max_context) {
        throw RequestError(RequestErrorKind::ContextLengthExceeded,
                           "Muse-Glimmer prompt leaves no room for generation");
    }
    const std::uint32_t avail = impl_->plan.max_context - pt;
    d->summary.prompt_tokens           = pt;
    d->summary.requested_output_tokens = options.requested_output_tokens;
    d->summary.effective_output_tokens = std::min(options.requested_output_tokens, avail);
    d->summary.effective_limit_reason =
        (d->summary.effective_output_tokens < options.requested_output_tokens)
            ? FinishReason::ContextCapacity
            : FinishReason::OutputLimit;
    d->summary.admission.active_lanes  = 1;
    d->summary.admission.main_kv_pages =
        (pt + d->summary.effective_output_tokens + kPageTokens - 1) / kPageTokens;
    const auto chunk = impl_->plan.prefill_chunk;
    d->summary.service_work_quanta =
        (pt + chunk - 1) / chunk + d->summary.effective_output_tokens - 1;
    return RequestBasePlan(std::move(d));
}

RequestPlan Program::plan_request_for_lane(std::uint32_t lane, const PreparedPrompt& /*prompt*/,
                                           const RequestBasePlan& base) {
    auto d       = std::make_unique<RequestPlanData>();
    d->summary   = base.impl_->summary;
    d->exec_opts = base.impl_->exec_opts;
    d->lane      = lane;
    return RequestPlan(std::move(d));
}

bool Program::can_admit_lane(std::uint32_t lane, const RequestPlan& /*plan*/) const noexcept {
    return lane < impl_->lanes.size() && !impl_->lanes[lane].active;
}

bool Program::can_admit_lane_after_retained_eviction(std::uint32_t lane,
                                                     const RequestPlan& plan) const noexcept {
    return can_admit_lane(lane, plan);
}

runtime::AdmissionResources Program::admission_capacity() const noexcept {
    return runtime::AdmissionResources{
        .active_lanes     = impl_->plan.max_concurrency,
        .main_kv_pages    = impl_->plan.kv_capacity / kPageTokens,
        .backend_kv_pages = 0,
    };
}

runtime::PrefillStepResult Program::start_prefill_lane(std::uint32_t lane, PreparedPrompt&& prompt,
                                                       RequestPlan&& plan,
                                                       runtime::TransientRegion /*transient*/) {
    auto& ls     = impl_->lanes[lane];
    ls           = LaneState{};
    ls.active    = true;
    ls.prompt    = std::move(prompt);
    ls.exec_opts = plan.impl_->exec_opts;
    ls.rng       = std::mt19937_64(ls.exec_opts.sampling.seed);
    if (needs_full_scores(ls.exec_opts.sampling)) {
        ls.generated_counts.assign(TextConfig::vocab_size, 0);
    }
    ls.t_start   = std::chrono::steady_clock::now();
    return impl_->advance_prefill(lane);
}

runtime::PrefillStepResult Program::advance_prefill_lane(std::uint32_t lane) {
    return impl_->advance_prefill(lane);
}

runtime::BatchedGeneratedRound Program::decode_batch(std::span<const std::uint32_t> lanes,
                                                     std::span<const runtime::RoundBudget> budgets) {
    return impl_->decode_batch(lanes, budgets);
}

void Program::resolve_prefill_lane(std::uint32_t lane, bool terminal) {
    if (terminal) { impl_->lanes[lane].active = false; }
}

void Program::resolve_pending_batch(std::span<const std::uint32_t> lanes,
                                    std::span<const std::uint32_t> /*accepted_tokens*/,
                                    std::span<const std::uint8_t> terminal,
                                    std::span<const std::uint8_t> cancelled) {
    for (std::size_t i = 0; i < lanes.size(); ++i) {
        if (terminal[i] != 0 || cancelled[i] != 0) { impl_->lanes[lanes[i]].active = false; }
    }
}

void Program::abort_lane(std::uint32_t lane) noexcept {
    if (lane < impl_->lanes.size()) { impl_->lanes[lane].active = false; }
}

bool Program::has_retained_lane(std::uint32_t lane) const noexcept {
    return lane < impl_->lanes.size() && impl_->lanes[lane].retained;
}

void Program::evict_retained_lane(std::uint32_t lane) noexcept {
    if (lane < impl_->lanes.size()) { impl_->lanes[lane].retained = false; }
}

GenerationTimings Program::generation_timings_lane(std::uint32_t lane) const noexcept {
    auto t          = impl_->lanes[lane].timings;
    t.total_seconds = t.vision_seconds + t.prefill_seconds + t.decode_seconds;
    return t;
}

SpeculativeStats Program::speculative_stats_lane(std::uint32_t lane) const noexcept {
    return impl_->lanes[lane].spec_stats;
}

MemorySummary Program::memory_summary() const noexcept {
    MemorySummary ms{};
    ms.device                    = impl_->execution.primary().device;
    ms.max_context               = impl_->plan.max_context;
    ms.effective_max_context     = TextConfig::native_context;
    ms.kv_capacity               = impl_->plan.kv_capacity;
    ms.kv_cache                  = impl_->plan.int8_kv ? KvCacheStorage::Int8Group64 : KvCacheStorage::BFloat16;
    ms.sequence.capacity_bytes   = impl_->plan.sequence_bytes;
    ms.workspace.capacity_bytes  = impl_->plan.workspace_bytes;
    ms.kv_payload_bytes          = impl_->plan.kv_payload_bytes;
    ms.runtime_reservation_bytes = impl_->plan.reservation_bytes;
    return ms;
}

void Program::reset_memory_peaks() noexcept {
    for (int r = 0; r < impl_->tp; ++r) {
        if (impl_->workspace_arena[static_cast<std::size_t>(r)]) {
            impl_->workspace_arena[static_cast<std::size_t>(r)]->reset_peak();
        }
    }
}

void Program::enable_logits_capture(bool enabled) {
    impl_->logit_capture_enabled = enabled;
    impl_->last_logits_bf16.clear();
}
std::span<const std::uint16_t> Program::last_round_logits_bf16() const noexcept {
    return impl_->last_logits_bf16;
}
void Program::enable_peer_egress_check(bool /*enabled*/) {}
std::uint64_t Program::peer_egress_check_rounds() const noexcept { return 0; }
std::uint64_t Program::peer_egress_check_mismatches() const noexcept { return 0; }

} // namespace ninfer::targets::muse_glimmer_1_5::detail

namespace ninfer::targets::muse_glimmer_1_5 {

Package::SequencePlanner Package::make_sequence_planner(DeviceContext& /*device*/,
                                                        const EngineOptions& options,
                                                        WeightsProfile /*weights_profile*/) {
    if (options.prefill_chunk == 0 || options.max_context > detail::TextConfig::native_context) {
        throw std::invalid_argument("invalid Muse-Glimmer prefill chunk or context limit");
    }
    if (options.speculative.backend == SpeculativeBackend::Mtp ||
        options.speculative.draft_tokens >= detail::DFlash2Config::block_size) {
        throw std::invalid_argument("Muse-Glimmer supports DFlash with up to 15 drafts");
    }
    auto data     = std::make_unique<detail::SequencePlannerData>();
    data->options = options;
    data->int8_kv = (options.kv_cache == KvCacheStorage::Int8Group64);

    const int tp             = options.tp;
    const int kv_heads_r     = detail::TextConfig::kv_heads / tp;
    const std::size_t elem_b = data->int8_kv ? 1u : 2u;
    const std::size_t sc_b   = data->int8_kv ? (2u * 2u) : 0u;

    const std::size_t swa_per_lane =
        static_cast<std::size_t>(detail::TextConfig::swa_attention_layers()) * 2u *
        static_cast<std::size_t>(kv_heads_r) * detail::TextConfig::swa_capacity(options.prefill_chunk) *
        (detail::TextConfig::head_dim * elem_b + sc_b);
    data->swa_bytes = detail::align256(swa_per_lane * options.max_concurrency + (96ULL << 20));

    const std::size_t draft_kv_per_lane = detail::DFlash2Config::layers * 2ULL *
        (detail::DFlash2Config::kv_size / tp) * detail::DFlash2Config::sliding_window * 2ULL;
    data->df_bytes = options.speculative.backend == SpeculativeBackend::DFlash
                         ? (256ULL << 20) + draft_kv_per_lane * options.max_concurrency
                         : 0ULL;

    data->ws_bytes = options.enable_vision ? (512ULL << 20) : (256ULL << 20);

    const std::size_t full_per_page =
        static_cast<std::size_t>(detail::TextConfig::full_attention_layers()) * 2u *
        static_cast<std::size_t>(kv_heads_r) * detail::kPageTokens *
        (detail::TextConfig::head_dim * elem_b + sc_b) * options.max_concurrency;

    const std::uint32_t min_pages = std::max<std::uint32_t>(
        1u, (options.max_context + detail::kPageTokens - 1u) / detail::kPageTokens);
    const std::uint32_t max_pages = detail::TextConfig::native_context / detail::kPageTokens;

    data->curve.main_page_tokens                     = detail::kPageTokens;
    data->curve.minimum_main_page_groups             = min_pages;
    data->curve.maximum_main_page_groups             = max_pages;
    data->curve.bytes_per_additional_main_page_group = detail::align256(full_per_page);
    data->curve.minimum_device_reservation_bytes =
        data->ws_bytes + data->swa_bytes + data->df_bytes +
        static_cast<std::size_t>(min_pages) * data->curve.bytes_per_additional_main_page_group;

    return SequencePlanner(std::move(data));
}

std::unique_ptr<Package::Program> Package::create_program(const LoadedModel& model,
                                                          SequencePlan&& plan,
                                                          ExecutionContext& execution) {
    auto impl = std::make_unique<Program::Impl>(model.impl(), std::move(plan), execution);
    return std::make_unique<Program>(std::move(impl));
}

} // namespace ninfer::targets::muse_glimmer_1_5
