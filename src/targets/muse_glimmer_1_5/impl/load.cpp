// Muse-Glimmer-1.5-30B artifact loader and TP1/TP2 shard planner.

#include <ninfer/targets/muse_glimmer_1_5/package.h>

#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "artifact/typed_binding.h"
#include "targets/muse_glimmer_1_5/impl/config.h"
#include "targets/muse_glimmer_1_5/impl/model.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::targets::muse_glimmer_1_5 {
namespace detail {

struct TextLayerHandles {
    artifact::ObjectHandle attn_norm;
    artifact::ObjectHandle attn_post_norm;
    artifact::ObjectHandle attn_q;
    artifact::ObjectHandle attn_gate;
    artifact::ObjectHandle attn_k;
    artifact::ObjectHandle attn_v;
    artifact::ObjectHandle attn_q_norm;
    artifact::ObjectHandle attn_k_norm;
    artifact::ObjectHandle attn_o;
    artifact::ObjectHandle ffn_norm;
    artifact::ObjectHandle ffn_post_norm;
    artifact::ObjectHandle mlp_gate_up;
    artifact::ObjectHandle mlp_down;
};

struct DFlash2LayerHandles {
    artifact::ObjectHandle attn_norm;
    artifact::ObjectHandle ffn_norm;
    artifact::ObjectHandle attn_q_norm;
    artifact::ObjectHandle attn_k_norm;
    artifact::ObjectHandle attn_q;
    artifact::ObjectHandle attn_k;
    artifact::ObjectHandle attn_v;
    artifact::ObjectHandle attn_o;
    artifact::ObjectHandle mlp_gate_up;
    artifact::ObjectHandle mlp_down;
    artifact::ObjectHandle attn_conv_base;
    artifact::ObjectHandle attn_conv_proj;
    artifact::ObjectHandle ffn_conv_base;
    artifact::ObjectHandle ffn_conv_proj;
};

struct VisionLayerHandles {
    artifact::ObjectHandle ln1_w, ln1_b, ln2_w, ln2_b;
    artifact::ObjectHandle attn_q, attn_q_b;
    artifact::ObjectHandle attn_k, attn_k_b;
    artifact::ObjectHandle attn_v, attn_v_b;
    artifact::ObjectHandle attn_o, attn_o_b;
    artifact::ObjectHandle ffn_up, ffn_up_b;
    artifact::ObjectHandle ffn_down, ffn_down_b;
};

class LoadPlan::Impl {
public:
    artifact::MaterializationPlan plan;
    int tp          = 1;
    bool has_dflash = false;
    bool has_vision = false;
    bool has_patch1 = false;
    bool has_pre_ln = false;
    bool has_post_ln = false;

    artifact::ObjectHandle cfg_res;
    artifact::ObjectHandle vocab_res;
    artifact::ObjectHandle merges_res;
    artifact::ObjectHandle template_res;

    artifact::ObjectHandle embedding;
    artifact::ObjectHandle final_norm;
    artifact::ObjectHandle output_head;
    std::array<TextLayerHandles, TextConfig::layers> text_layers{};

    // DFlash2 handles
    artifact::ObjectHandle df_fc;
    artifact::ObjectHandle df_enc_norm;
    artifact::ObjectHandle df_out_norm;
    artifact::ObjectHandle df_sel_hidden;
    artifact::ObjectHandle df_sel_prev;
    artifact::ObjectHandle df_sel_next;
    std::array<DFlash2LayerHandles, DFlash2Config::layers> df_layers{};

    // Vision handles
    artifact::ObjectHandle vis_patch0;
    artifact::ObjectHandle vis_patch1;
    artifact::ObjectHandle vis_pos;
    artifact::ObjectHandle vis_pre_ln_w, vis_pre_ln_b;
    artifact::ObjectHandle vis_post_ln_w, vis_post_ln_b;
    std::array<VisionLayerHandles, VisionConfig::layers> vis_layers{};
    artifact::ObjectHandle vis_mm0, vis_mm1, vis_mm2;
};

LoadPlan::LoadPlan(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
LoadPlan::LoadPlan(LoadPlan&&) noexcept            = default;
LoadPlan& LoadPlan::operator=(LoadPlan&&) noexcept = default;
LoadPlan::~LoadPlan()                              = default;

const artifact::MaterializationPlan& LoadPlan::materialization() const {
    return impl_->plan;
}

LoadedModel::LoadedModel(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
LoadedModel::~LoadedModel() = default;

namespace {

std::string bytes_to_string(std::span<const std::byte> data) {
    return std::string(reinterpret_cast<const char*>(data.data()), data.size());
}

artifact::ShardPlacement muse_tp2_shard_resolver(std::string_view name) {
    using artifact::ShardAxis;
    using artifact::ShardPlacement;
    using artifact::SliceRange;

    auto split_rows_half = [](std::uint64_t total) {
        ShardPlacement sp;
        sp.axis             = ShardAxis::Rows;
        const std::uint64_t h = total / 2;
        sp.device_ranges[0] = {SliceRange{0, h}};
        sp.device_ranges[1] = {SliceRange{h, total - h}};
        return sp;
    };
    auto split_cols_half = [](std::uint64_t total) {
        ShardPlacement sp;
        sp.axis             = ShardAxis::Columns;
        const std::uint64_t h = total / 2;
        sp.device_ranges[0] = {SliceRange{0, h}};
        sp.device_ranges[1] = {SliceRange{h, total - h}};
        return sp;
    };

    // Column-parallel text projections (split output rows across rank 0 / rank 1)
    if (name == "text.output_head") { return split_rows_half(TextConfig::vocab_size); }
    if (name.ends_with(".attn.q") && name.starts_with("text.")) {
        return split_rows_half(TextConfig::query_size);
    }
    if (name.ends_with(".attn.gate") && name.starts_with("text.")) {
        return split_rows_half(TextConfig::query_size);
    }
    if (name.ends_with(".attn.k") && name.starts_with("text.")) {
        return split_rows_half(TextConfig::kv_size);
    }
    if (name.ends_with(".attn.v") && name.starts_with("text.")) {
        return split_rows_half(TextConfig::kv_size);
    }
    if (name.ends_with(".mlp.gate_up") && name.starts_with("text.")) {
        // Concatenated [gate(19968), up(19968)] -> each rank gets [gate_half(9984), up_half(9984)]
        ShardPlacement sp;
        sp.axis               = ShardAxis::Rows;
        constexpr std::uint64_t ff   = TextConfig::intermediate;
        constexpr std::uint64_t half = ff / 2;
        sp.device_ranges[0]          = {SliceRange{0, half}, SliceRange{ff, half}};
        sp.device_ranges[1]          = {SliceRange{half, half}, SliceRange{ff + half, half}};
        return sp;
    }

    // Row-parallel text projections (split input K columns; outputs summed by AllReduce)
    if (name.ends_with(".attn.o") && name.starts_with("text.")) {
        return split_cols_half(TextConfig::query_size);
    }
    if (name.ends_with(".mlp.down") && name.starts_with("text.")) {
        return split_cols_half(TextConfig::intermediate);
    }

    // TP2 sharding for DFlash2 5-layer drafter (halves draft VRAM bandwidth: 1.48GB -> 0.74GB/GPU!)
    if (name.starts_with("dflash.layers.")) {
        if (name.ends_with(".attn.q")) { return split_rows_half(DFlash2Config::query_size); }
        if (name.ends_with(".attn.k")) { return split_rows_half(DFlash2Config::kv_size); }
        if (name.ends_with(".attn.v")) { return split_rows_half(DFlash2Config::kv_size); }
        if (name.ends_with(".mlp.gate_up")) {
            ShardPlacement sp;
            sp.axis                      = ShardAxis::Rows;
            constexpr std::uint64_t ff   = DFlash2Config::intermediate;
            constexpr std::uint64_t half = ff / 2;
            sp.device_ranges[0]          = {SliceRange{0, half}, SliceRange{ff, half}};
            sp.device_ranges[1]          = {SliceRange{half, half}, SliceRange{ff + half, half}};
            return sp;
        }
        if (name.ends_with(".attn.o")) { return split_cols_half(DFlash2Config::query_size); }
        if (name.ends_with(".mlp.down")) { return split_cols_half(DFlash2Config::intermediate); }
    }

    // Only the projected embeddings are broadcast to the other rank.
    if (name.starts_with("vision.")) {
        return ShardPlacement{.axis = ShardAxis::PrimaryOnly, .device_ranges = {}};
    }
    ShardPlacement rep;
    rep.axis = ShardAxis::Replicated;
    return rep;
}

} // namespace
} // namespace detail

ModelSamplingDefaults Package::sampling_defaults(std::string_view /*model*/) {
    ModelSamplingDefaults d;
    d.thinking = SamplingPreset{
        .temperature       = 1.0F,
        .top_k             = 64,
        .top_p             = 0.95F,
        .min_p             = 0.0F,
        .presence_penalty  = 0.0F,
        .frequency_penalty = 0.0F,
    };
    d.non_thinking = d.thinking;
    return d;
}

Package::WeightsProfile Package::resolve_weights(const artifact::ArtifactIdentity& identity) {
    if (identity.model_id != model_id) {
        throw std::invalid_argument("MuseGlimmer1_5: unexpected model_id '" + identity.model_id +
                                    "'");
    }
    if (identity.weights_id != "groupwise-q4-rocm") {
        throw std::invalid_argument("MuseGlimmer1_5: unsupported weights_id '" +
                                    identity.weights_id + "'");
    }
    return WeightsProfile::GroupwiseQ4Rocm;
}

Package::LoadPlan Package::plan_load(artifact::Binder& binder, const EngineOptions& options,
                                     WeightsProfile /*weights_profile*/) {
    using artifact::NumericFormat;
    using artifact::TensorPlacement;

    auto impl = std::make_unique<LoadPlan::Impl>();
    impl->tp  = options.tp;
    if (binder.device_count() != options.tp) {
        throw std::logic_error("MuseGlimmer1_5: binder device_count != options.tp");
    }
    if (options.tp == 2) { binder.set_shard_resolver(detail::muse_tp2_shard_resolver); }

    impl->cfg_res      = artifact::bind_raw_resource(binder, "muse_glimmer.config.json");
    impl->vocab_res    = artifact::bind_raw_resource(binder, "tokenizer.vocab.json");
    impl->merges_res   = artifact::bind_raw_resource(binder, "tokenizer.merges.txt");
    impl->template_res = artifact::bind_raw_resource(binder, "tokenizer.chat_template.jinja");

    const bool want_dflash = options.speculative.backend == SpeculativeBackend::DFlash;
    const bool want_vision = options.enable_vision;

    // Bind Text 52 layers
    constexpr std::uint64_t H   = detail::TextConfig::hidden;
    constexpr std::uint64_t FF  = detail::TextConfig::intermediate;
    constexpr std::uint64_t V   = detail::TextConfig::vocab_size;
    constexpr std::uint64_t QS  = detail::TextConfig::query_size;
    constexpr std::uint64_t KVS = detail::TextConfig::kv_size;
    constexpr std::uint64_t HD  = detail::TextConfig::head_dim;

    impl->embedding   = artifact::bind_device_tensor(binder, "text.embedding", NumericFormat::Q4G64_F16S, {V, H});
    impl->final_norm  = artifact::bind_device_tensor(binder, "text.final_norm", NumericFormat::BF16, {H});
    impl->output_head = artifact::bind_device_tensor(binder, "text.output_head", NumericFormat::Q4G64_F16S, {V, H});

    for (int i = 0; i < detail::TextConfig::layers; ++i) {
        const std::string p = "text.layers." + std::to_string(i);
        auto& lh            = impl->text_layers[static_cast<std::size_t>(i)];
        lh.attn_norm      = artifact::bind_device_tensor(binder, p + ".attn_norm", NumericFormat::BF16, {H});
        lh.attn_post_norm = artifact::bind_device_tensor(binder, p + ".attn_post_norm", NumericFormat::BF16, {H});
        lh.attn_q         = artifact::bind_device_tensor(binder, p + ".attn.q", NumericFormat::Q4G64_F16S, {QS, H});
        lh.attn_gate      = artifact::bind_device_tensor(binder, p + ".attn.gate", NumericFormat::Q4G64_F16S, {QS, H});
        lh.attn_k         = artifact::bind_device_tensor(binder, p + ".attn.k", NumericFormat::Q4G64_F16S, {KVS, H});
        lh.attn_v         = artifact::bind_device_tensor(binder, p + ".attn.v", NumericFormat::Q4G64_F16S, {KVS, H});
        lh.attn_q_norm    = artifact::bind_device_tensor(binder, p + ".attn.q_norm", NumericFormat::BF16, {HD});
        lh.attn_k_norm    = artifact::bind_device_tensor(binder, p + ".attn.k_norm", NumericFormat::BF16, {HD});
        lh.attn_o         = artifact::bind_device_tensor(binder, p + ".attn.o", NumericFormat::Q4G64_F16S, {H, QS});
        lh.ffn_norm       = artifact::bind_device_tensor(binder, p + ".ffn_norm", NumericFormat::BF16, {H});
        lh.ffn_post_norm  = artifact::bind_device_tensor(binder, p + ".ffn_post_norm", NumericFormat::BF16, {H});
        lh.mlp_gate_up    = artifact::bind_device_tensor(binder, p + ".mlp.gate_up", NumericFormat::Q4G64_F16S, {2 * FF, H});
        lh.mlp_down       = artifact::bind_device_tensor(binder, p + ".mlp.down", NumericFormat::Q4G64_F16S, {H, FF});
    }

    // Bind DFlash2 if requested
    if (want_dflash) {
        impl->has_dflash       = true;
        constexpr std::uint64_t DF_F   = detail::DFlash2Config::feature_rows;
        constexpr std::uint64_t DF_KVS = detail::DFlash2Config::kv_size;
        constexpr std::uint64_t DF_CP  = detail::DFlash2Config::conv_proj_rows;
        constexpr std::uint64_t DF_RK  = detail::DFlash2Config::selector_rank;

        impl->df_fc         = artifact::bind_device_tensor(binder, "dflash.fc", NumericFormat::Q4G64_F16S, {H, DF_F});
        impl->df_enc_norm   = artifact::bind_device_tensor(binder, "dflash.enc_output_norm", NumericFormat::BF16, {H});
        impl->df_out_norm   = artifact::bind_device_tensor(binder, "dflash.output_norm", NumericFormat::BF16, {H});
        impl->df_sel_hidden = artifact::bind_device_tensor(binder, "dflash.selector_hidden", NumericFormat::BF16, {DF_RK, H});
        impl->df_sel_prev   = artifact::bind_device_tensor(binder, "dflash.selector_prev", NumericFormat::BF16, {V, DF_RK});
        impl->df_sel_next   = artifact::bind_device_tensor(binder, "dflash.selector_next", NumericFormat::BF16, {V, DF_RK});

        for (int i = 0; i < detail::DFlash2Config::layers; ++i) {
            const std::string p = "dflash.layers." + std::to_string(i);
            auto& dh            = impl->df_layers[static_cast<std::size_t>(i)];
            dh.attn_norm      = artifact::bind_device_tensor(binder, p + ".attn_norm", NumericFormat::BF16, {H});
            dh.ffn_norm       = artifact::bind_device_tensor(binder, p + ".ffn_norm", NumericFormat::BF16, {H});
            dh.attn_q_norm    = artifact::bind_device_tensor(binder, p + ".attn.q_norm", NumericFormat::BF16, {HD});
            dh.attn_k_norm    = artifact::bind_device_tensor(binder, p + ".attn.k_norm", NumericFormat::BF16, {HD});
            dh.attn_q         = artifact::bind_device_tensor(binder, p + ".attn.q", NumericFormat::Q4G64_F16S, {QS, H});
            dh.attn_k         = artifact::bind_device_tensor(binder, p + ".attn.k", NumericFormat::Q4G64_F16S, {DF_KVS, H});
            dh.attn_v         = artifact::bind_device_tensor(binder, p + ".attn.v", NumericFormat::Q4G64_F16S, {DF_KVS, H});
            dh.attn_o         = artifact::bind_device_tensor(binder, p + ".attn.o", NumericFormat::Q4G64_F16S, {H, QS});
            dh.mlp_gate_up    = artifact::bind_device_tensor(binder, p + ".mlp.gate_up", NumericFormat::Q4G64_F16S, {2 * FF, H});
            dh.mlp_down       = artifact::bind_device_tensor(binder, p + ".mlp.down", NumericFormat::Q4G64_F16S, {H, FF});
            dh.attn_conv_base = artifact::bind_device_tensor(binder, p + ".attn_conv_base", NumericFormat::FP32, {2, 2, H});
            dh.attn_conv_proj = artifact::bind_device_tensor(binder, p + ".attn_conv_proj", NumericFormat::BF16, {DF_CP, H});
            dh.ffn_conv_base  = artifact::bind_device_tensor(binder, p + ".ffn_conv_base", NumericFormat::FP32, {2, 2, H});
            dh.ffn_conv_proj  = artifact::bind_device_tensor(binder, p + ".ffn_conv_proj", NumericFormat::BF16, {DF_CP, H});
        }
    } else {
        binder.validate_unconsumed_matching("dflash.");
    }

    // Bind Vision ViT-G/14 if requested
    if (want_vision) {
        impl->has_vision = true;
        constexpr std::uint64_t VH  = detail::VisionConfig::hidden;
        constexpr std::uint64_t VFF = detail::VisionConfig::intermediate;
        constexpr std::uint64_t VP  = detail::VisionConfig::patch_size;
        constexpr std::uint64_t VEO = detail::VisionConfig::encoder_out_dim;
        constexpr std::uint64_t VPH = detail::VisionConfig::projector_hidden;

        impl->vis_patch0 = artifact::bind_device_tensor(binder, "vision.patch_embd_0", NumericFormat::BF16, {VH, 3, VP, VP});
        try {
            impl->vis_patch1 = artifact::bind_device_tensor(binder, "vision.patch_embd_1", NumericFormat::BF16, {VH, 3, VP, VP});
            impl->has_patch1 = true;
        } catch (...) { impl->has_patch1 = false; }
        impl->vis_pos = artifact::bind_device_tensor(binder, "vision.position_embd", NumericFormat::BF16,
                                                     {detail::VisionConfig::pos_emb_tokens, VH});
        try {
            impl->vis_pre_ln_w = artifact::bind_device_tensor(binder, "vision.pre_ln.weight", NumericFormat::BF16, {VH});
            impl->vis_pre_ln_b = artifact::bind_device_tensor(binder, "vision.pre_ln.bias", NumericFormat::BF16, {VH});
            impl->has_pre_ln   = true;
        } catch (...) { impl->has_pre_ln = false; }
        try {
            impl->vis_post_ln_w = artifact::bind_device_tensor(binder, "vision.post_ln.weight", NumericFormat::BF16, {VH});
            impl->vis_post_ln_b = artifact::bind_device_tensor(binder, "vision.post_ln.bias", NumericFormat::BF16, {VH});
            impl->has_post_ln   = true;
        } catch (...) { impl->has_post_ln = false; }

        for (int i = 0; i < detail::VisionConfig::layers; ++i) {
            const std::string p = "vision.layers." + std::to_string(i);
            auto& vh            = impl->vis_layers[static_cast<std::size_t>(i)];
            vh.ln1_w    = artifact::bind_device_tensor(binder, p + ".ln1.weight", NumericFormat::BF16, {VH});
            vh.ln1_b    = artifact::bind_device_tensor(binder, p + ".ln1.bias", NumericFormat::BF16, {VH});
            vh.ln2_w    = artifact::bind_device_tensor(binder, p + ".ln2.weight", NumericFormat::BF16, {VH});
            vh.ln2_b    = artifact::bind_device_tensor(binder, p + ".ln2.bias", NumericFormat::BF16, {VH});
            vh.attn_q   = artifact::bind_device_tensor(binder, p + ".attn.q", NumericFormat::W8G32_F16S, {VH, VH});
            vh.attn_q_b = artifact::bind_device_tensor(binder, p + ".attn.q.bias", NumericFormat::BF16, {VH});
            vh.attn_k   = artifact::bind_device_tensor(binder, p + ".attn.k", NumericFormat::W8G32_F16S, {VH, VH});
            vh.attn_k_b = artifact::bind_device_tensor(binder, p + ".attn.k.bias", NumericFormat::BF16, {VH});
            vh.attn_v   = artifact::bind_device_tensor(binder, p + ".attn.v", NumericFormat::W8G32_F16S, {VH, VH});
            vh.attn_v_b = artifact::bind_device_tensor(binder, p + ".attn.v.bias", NumericFormat::BF16, {VH});
            vh.attn_o   = artifact::bind_device_tensor(binder, p + ".attn.o", NumericFormat::W8G32_F16S, {VH, VH});
            vh.attn_o_b = artifact::bind_device_tensor(binder, p + ".attn.o.bias", NumericFormat::BF16, {VH});
            vh.ffn_up   = artifact::bind_device_tensor(binder, p + ".ffn.up", NumericFormat::W8G32_F16S, {VFF, VH});
            vh.ffn_up_b = artifact::bind_device_tensor(binder, p + ".ffn.up.bias", NumericFormat::BF16, {VFF});
            vh.ffn_down   = artifact::bind_device_tensor(binder, p + ".ffn.down", NumericFormat::W8G32_F16S, {VH, VFF});
            vh.ffn_down_b = artifact::bind_device_tensor(binder, p + ".ffn.down.bias", NumericFormat::BF16, {VH});
        }
        impl->vis_mm0 = artifact::bind_device_tensor(binder, "vision.mm.0", NumericFormat::W8G32_F16S, {VPH, VEO});
        impl->vis_mm1 = artifact::bind_device_tensor(binder, "vision.mm.1", NumericFormat::W8G32_F16S, {VPH, VPH});
        impl->vis_mm2 = artifact::bind_device_tensor(binder, "vision.mm.2", NumericFormat::W8G32_F16S, {H, VPH});
    } else {
        binder.validate_unconsumed_matching("vision.");
    }

    impl->plan = binder.finish();
    return LoadPlan(std::move(impl));
}

std::unique_ptr<Package::LoadedModel>
Package::construct_loaded_model(LoadPlan&& plan, artifact::MaterializedArtifact&& materialized) {
    using artifact::NumericFormat;

    auto m        = std::make_unique<LoadedModel::Impl>();
    m->tp         = plan.impl_->tp;
    m->has_dflash = plan.impl_->has_dflash;
    m->has_vision = plan.impl_->has_vision;

    m->resources.config_json   = detail::bytes_to_string(materialized.resource_bytes(plan.impl_->cfg_res));
    m->resources.vocab_json    = detail::bytes_to_string(materialized.resource_bytes(plan.impl_->vocab_res));
    m->resources.merges_txt    = detail::bytes_to_string(materialized.resource_bytes(plan.impl_->merges_res));
    m->resources.chat_template = detail::bytes_to_string(materialized.resource_bytes(plan.impl_->template_res));
    m->resources.has_dflash    = m->has_dflash;
    m->resources.has_vision    = m->has_vision;

    const int tp = m->tp;
    constexpr std::int32_t H   = detail::TextConfig::hidden;
    constexpr std::int32_t FF  = detail::TextConfig::intermediate;
    constexpr std::int32_t V   = detail::TextConfig::vocab_size;
    constexpr std::int32_t QS  = detail::TextConfig::query_size;
    constexpr std::int32_t KVS = detail::TextConfig::kv_size;
    constexpr std::int32_t HD  = detail::TextConfig::head_dim;

    const std::int32_t qs_r  = QS / tp;
    const std::int32_t kvs_r = KVS / tp;
    const std::int32_t ff_r  = FF / tp;
    const std::int32_t v_r   = V / tp;

    for (int rank = 0; rank < tp; ++rank) {
        auto& tr       = m->text[static_cast<std::size_t>(rank)];
        tr.embedding   = artifact::materialized_weight(materialized, plan.impl_->embedding, NumericFormat::Q4G64_F16S, V, H, rank);
        tr.final_norm  = artifact::materialized_tensor(materialized, plan.impl_->final_norm, NumericFormat::BF16, {H}, rank);
        tr.output_head = artifact::materialized_weight(materialized, plan.impl_->output_head, NumericFormat::Q4G64_F16S, v_r, H, rank);

        for (int i = 0; i < detail::TextConfig::layers; ++i) {
            const auto& lh = plan.impl_->text_layers[static_cast<std::size_t>(i)];
            auto& lw       = tr.layers[static_cast<std::size_t>(i)];
            lw.attn_norm      = artifact::materialized_tensor(materialized, lh.attn_norm, NumericFormat::BF16, {H}, rank);
            lw.attn_post_norm = artifact::materialized_tensor(materialized, lh.attn_post_norm, NumericFormat::BF16, {H}, rank);
            lw.attn_q         = artifact::materialized_weight(materialized, lh.attn_q, NumericFormat::Q4G64_F16S, qs_r, H, rank);
            lw.attn_gate      = artifact::materialized_weight(materialized, lh.attn_gate, NumericFormat::Q4G64_F16S, qs_r, H, rank);
            lw.attn_k         = artifact::materialized_weight(materialized, lh.attn_k, NumericFormat::Q4G64_F16S, kvs_r, H, rank);
            lw.attn_v         = artifact::materialized_weight(materialized, lh.attn_v, NumericFormat::Q4G64_F16S, kvs_r, H, rank);
            lw.attn_q_norm    = artifact::materialized_tensor(materialized, lh.attn_q_norm, NumericFormat::BF16, {HD}, rank);
            lw.attn_k_norm    = artifact::materialized_tensor(materialized, lh.attn_k_norm, NumericFormat::BF16, {HD}, rank);
            lw.attn_o         = artifact::materialized_weight(materialized, lh.attn_o, NumericFormat::Q4G64_F16S, H, qs_r, rank);
            lw.ffn_norm       = artifact::materialized_tensor(materialized, lh.ffn_norm, NumericFormat::BF16, {H}, rank);
            lw.ffn_post_norm  = artifact::materialized_tensor(materialized, lh.ffn_post_norm, NumericFormat::BF16, {H}, rank);
            lw.mlp_gate_up    = artifact::materialized_weight(materialized, lh.mlp_gate_up, NumericFormat::Q4G64_F16S, 2 * ff_r, H, rank);
            lw.mlp_down       = artifact::materialized_weight(materialized, lh.mlp_down, NumericFormat::Q4G64_F16S, H, ff_r, rank);
        }
    }

    if (m->has_dflash) {
        constexpr std::int32_t DF_F   = detail::DFlash2Config::feature_rows;
        constexpr std::int32_t DF_KVS = detail::DFlash2Config::kv_size;
        constexpr std::int32_t DF_CP  = detail::DFlash2Config::conv_proj_rows;
        constexpr std::int32_t DF_RK  = detail::DFlash2Config::selector_rank;
        const std::int32_t df_qs_r    = QS / tp;
        const std::int32_t df_kvs_r   = DF_KVS / tp;
        const std::int32_t df_ff_r    = FF / tp;

        for (int rank = 0; rank < tp; ++rank) {
            detail::DFlash2Weights df{};
            df.fc              = artifact::materialized_weight(materialized, plan.impl_->df_fc, NumericFormat::Q4G64_F16S, H, DF_F, rank);
            df.enc_output_norm = artifact::materialized_tensor(materialized, plan.impl_->df_enc_norm, NumericFormat::BF16, {H}, rank);
            df.output_norm     = artifact::materialized_tensor(materialized, plan.impl_->df_out_norm, NumericFormat::BF16, {H}, rank);
            df.selector_hidden = artifact::materialized_weight(materialized, plan.impl_->df_sel_hidden, NumericFormat::BF16, DF_RK, H, rank);
            df.selector_prev   = artifact::materialized_tensor(materialized, plan.impl_->df_sel_prev, NumericFormat::BF16, {DF_RK, V}, rank);
            df.selector_next   = artifact::materialized_tensor(materialized, plan.impl_->df_sel_next, NumericFormat::BF16, {DF_RK, V}, rank);

            for (int i = 0; i < detail::DFlash2Config::layers; ++i) {
                const auto& dh = plan.impl_->df_layers[static_cast<std::size_t>(i)];
                auto& dw       = df.layers[static_cast<std::size_t>(i)];
                dw.attn_norm      = artifact::materialized_tensor(materialized, dh.attn_norm, NumericFormat::BF16, {H}, rank);
                dw.ffn_norm       = artifact::materialized_tensor(materialized, dh.ffn_norm, NumericFormat::BF16, {H}, rank);
                dw.attn_q_norm    = artifact::materialized_tensor(materialized, dh.attn_q_norm, NumericFormat::BF16, {HD}, rank);
                dw.attn_k_norm    = artifact::materialized_tensor(materialized, dh.attn_k_norm, NumericFormat::BF16, {HD}, rank);
                dw.attn_q         = artifact::materialized_weight(materialized, dh.attn_q, NumericFormat::Q4G64_F16S, df_qs_r, H, rank);
                dw.attn_k         = artifact::materialized_weight(materialized, dh.attn_k, NumericFormat::Q4G64_F16S, df_kvs_r, H, rank);
                dw.attn_v         = artifact::materialized_weight(materialized, dh.attn_v, NumericFormat::Q4G64_F16S, df_kvs_r, H, rank);
                dw.attn_o         = artifact::materialized_weight(materialized, dh.attn_o, NumericFormat::Q4G64_F16S, H, df_qs_r, rank);
                dw.mlp_gate_up    = artifact::materialized_weight(materialized, dh.mlp_gate_up, NumericFormat::Q4G64_F16S, 2 * df_ff_r, H, rank);
                dw.mlp_down       = artifact::materialized_weight(materialized, dh.mlp_down, NumericFormat::Q4G64_F16S, H, df_ff_r, rank);
                dw.attn_conv_base = artifact::materialized_tensor(materialized, dh.attn_conv_base, NumericFormat::FP32, {H, 2, 2}, rank);
                dw.attn_conv_proj = artifact::materialized_weight(materialized, dh.attn_conv_proj, NumericFormat::BF16, DF_CP, H, rank);
                dw.ffn_conv_base  = artifact::materialized_tensor(materialized, dh.ffn_conv_base, NumericFormat::FP32, {H, 2, 2}, rank);
                dw.ffn_conv_proj  = artifact::materialized_weight(materialized, dh.ffn_conv_proj, NumericFormat::BF16, DF_CP, H, rank);
            }
            m->dflash[static_cast<std::size_t>(rank)] = std::move(df);
        }
    }

    if (m->has_vision) {
        detail::VisionWeights vw{};
        constexpr std::int32_t VH  = detail::VisionConfig::hidden;
        constexpr std::int32_t VFF = detail::VisionConfig::intermediate;
        constexpr std::int32_t VP  = detail::VisionConfig::patch_size;
        constexpr std::int32_t VEO = detail::VisionConfig::encoder_out_dim;
        constexpr std::int32_t VPH = detail::VisionConfig::projector_hidden;

        vw.patch_embd_0  = artifact::materialized_tensor(materialized, plan.impl_->vis_patch0, NumericFormat::BF16, {VP * VP * 3, VH}, 0);
        if (plan.impl_->has_patch1) {
            vw.patch_embd_1 = artifact::materialized_tensor(materialized, plan.impl_->vis_patch1, NumericFormat::BF16, {VP * VP * 3, VH}, 0);
        }
        vw.position_embd = artifact::materialized_tensor(materialized, plan.impl_->vis_pos, NumericFormat::BF16, {VH, detail::VisionConfig::pos_emb_tokens}, 0);
        if (plan.impl_->has_pre_ln) {
            vw.pre_ln_w = artifact::materialized_tensor(materialized, plan.impl_->vis_pre_ln_w, NumericFormat::BF16, {VH}, 0);
            vw.pre_ln_b = artifact::materialized_tensor(materialized, plan.impl_->vis_pre_ln_b, NumericFormat::BF16, {VH}, 0);
        }
        if (plan.impl_->has_post_ln) {
            vw.post_ln_w = artifact::materialized_tensor(materialized, plan.impl_->vis_post_ln_w, NumericFormat::BF16, {VH}, 0);
            vw.post_ln_b = artifact::materialized_tensor(materialized, plan.impl_->vis_post_ln_b, NumericFormat::BF16, {VH}, 0);
        }
        for (int i = 0; i < detail::VisionConfig::layers; ++i) {
            const auto& vh = plan.impl_->vis_layers[static_cast<std::size_t>(i)];
            auto& vl       = vw.layers[static_cast<std::size_t>(i)];
            vl.ln1_w      = artifact::materialized_tensor(materialized, vh.ln1_w, NumericFormat::BF16, {VH}, 0);
            vl.ln1_b      = artifact::materialized_tensor(materialized, vh.ln1_b, NumericFormat::BF16, {VH}, 0);
            vl.ln2_w      = artifact::materialized_tensor(materialized, vh.ln2_w, NumericFormat::BF16, {VH}, 0);
            vl.ln2_b      = artifact::materialized_tensor(materialized, vh.ln2_b, NumericFormat::BF16, {VH}, 0);
            vl.attn_q     = artifact::materialized_weight(materialized, vh.attn_q, NumericFormat::W8G32_F16S, VH, VH, 0);
            vl.attn_q_b   = artifact::materialized_tensor(materialized, vh.attn_q_b, NumericFormat::BF16, {VH}, 0);
            vl.attn_k     = artifact::materialized_weight(materialized, vh.attn_k, NumericFormat::W8G32_F16S, VH, VH, 0);
            vl.attn_k_b   = artifact::materialized_tensor(materialized, vh.attn_k_b, NumericFormat::BF16, {VH}, 0);
            vl.attn_v     = artifact::materialized_weight(materialized, vh.attn_v, NumericFormat::W8G32_F16S, VH, VH, 0);
            vl.attn_v_b   = artifact::materialized_tensor(materialized, vh.attn_v_b, NumericFormat::BF16, {VH}, 0);
            vl.attn_o     = artifact::materialized_weight(materialized, vh.attn_o, NumericFormat::W8G32_F16S, VH, VH, 0);
            vl.attn_o_b   = artifact::materialized_tensor(materialized, vh.attn_o_b, NumericFormat::BF16, {VH}, 0);
            vl.ffn_up     = artifact::materialized_weight(materialized, vh.ffn_up, NumericFormat::W8G32_F16S, VFF, VH, 0);
            vl.ffn_up_b   = artifact::materialized_tensor(materialized, vh.ffn_up_b, NumericFormat::BF16, {VFF}, 0);
            vl.ffn_down   = artifact::materialized_weight(materialized, vh.ffn_down, NumericFormat::W8G32_F16S, VH, VFF, 0);
            vl.ffn_down_b = artifact::materialized_tensor(materialized, vh.ffn_down_b, NumericFormat::BF16, {VH}, 0);
        }
        vw.mm_0 = artifact::materialized_weight(materialized, plan.impl_->vis_mm0, NumericFormat::W8G32_F16S, VPH, VEO, 0);
        vw.mm_1 = artifact::materialized_weight(materialized, plan.impl_->vis_mm1, NumericFormat::W8G32_F16S, VPH, VPH, 0);
        vw.mm_2 = artifact::materialized_weight(materialized, plan.impl_->vis_mm2, NumericFormat::W8G32_F16S, H, VPH, 0);
        m->vision = std::move(vw);
    }

    m->materialized = std::move(materialized);
    return std::unique_ptr<LoadedModel>(new LoadedModel(std::move(m)));
}

Package::Frontend Package::make_frontend(const LoadedModel& model, const EngineOptions& options) {
    return Frontend(model.impl().resources, options);
}

} // namespace ninfer::targets::muse_glimmer_1_5
