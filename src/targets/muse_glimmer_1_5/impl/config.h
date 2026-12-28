#pragma once

// Muse-Glimmer-1.5-30B exact architectural constants (verified from Meta config.json,
// llama.cpp src/models/muse-glimmer.cpp, tools/mtmd/models/muse-glimmer.cpp, and
// Unsloth GGUF headers: UD-Q4_K_XL, dflash-Q4_K_M, mmproj-Q8_0).

#include <array>
#include <cstdint>

namespace ninfer::targets::muse_glimmer_1_5::detail {

struct TextConfig {
    static constexpr int layers       = 52;
    static constexpr int hidden       = 6656;
    static constexpr int intermediate = 19968;
    static constexpr int vocab_size   = 202048;

    static constexpr int query_heads  = 32;
    static constexpr int kv_heads     = 2;
    static constexpr int head_dim     = 128;
    static constexpr int query_size   = query_heads * head_dim; // 4096
    static constexpr int kv_size      = kv_heads * head_dim;    // 256
    static constexpr int gate_up_rows = 2 * intermediate;       // 39936

    static constexpr int sliding_window       = 2048;
    // A forward call appends every row before its first query reads the ring.
    // Retain the old window across the largest prefill or speculative block.
    static constexpr std::uint32_t max_prefill = 1024;
    static constexpr int swa_capacity(std::uint32_t chunk) noexcept {
        const auto extent = chunk < 16 ? 16u : (chunk > max_prefill ? max_prefill : chunk);
        return sliding_window + static_cast<int>((extent + 62u) & ~63u);
    }
    static constexpr int swa_pattern_period   = 4; // [Local, Local, Local, Global]
    static constexpr float rms_eps            = 1.0e-5F;
    static constexpr float post_norm_eps      = 1.0e-8F;
    static constexpr float rope_theta         = 500000.0F;
    static constexpr float attention_scale    = 0.08838834764831845F; // 1 / sqrt(128)
    static constexpr float logit_scale        = 0.19611613513818404F; // 1 / sqrt(26)
    static constexpr float final_softcap      = 20.0F;

    static constexpr std::int32_t bos_token_id   = 200000;
    static constexpr std::int32_t eos_token_id   = 200001;
    static constexpr std::int32_t eot_token_id   = 200008;
    static constexpr std::int32_t pad_token_id   = 200018;
    static constexpr std::int32_t video_token_id = 200091;
    static constexpr std::int32_t image_token_id = 200092;

    static constexpr std::uint32_t native_context = 1048576;

    [[nodiscard]] static constexpr bool is_full_attention(int layer) noexcept {
        return (layer % swa_pattern_period) == (swa_pattern_period - 1);
    }

    [[nodiscard]] static constexpr bool is_swa_attention(int layer) noexcept {
        return !is_full_attention(layer);
    }

    [[nodiscard]] static constexpr int full_attention_layers() noexcept {
        return layers / swa_pattern_period; // 13
    }

    [[nodiscard]] static constexpr int swa_attention_layers() noexcept {
        return layers - full_attention_layers(); // 39
    }

    [[nodiscard]] static constexpr int full_attention_index(int layer) noexcept {
        return layer / swa_pattern_period;
    }

    [[nodiscard]] static constexpr int swa_attention_index(int layer) noexcept {
        return layer - (layer / swa_pattern_period);
    }
};

static_assert(TextConfig::full_attention_layers() == 13);
static_assert(TextConfig::swa_attention_layers() == 39);
static_assert((TextConfig::hidden % 128) == 0);
static_assert((TextConfig::intermediate % 128) == 0);
static_assert((TextConfig::vocab_size % 64) == 0);

struct DFlash2Config {
    static constexpr int layers          = 5;
    static constexpr int hidden          = 6656;
    static constexpr int intermediate    = 19968;
    static constexpr int query_heads     = 32;
    static constexpr int kv_heads        = 8;
    static constexpr int head_dim        = 128;
    static constexpr int query_size      = query_heads * head_dim; // 4096
    static constexpr int kv_size         = kv_heads * head_dim;    // 1024
    static constexpr int block_size      = 16;
    static constexpr int conv_kernel     = 2;
    static constexpr int conv_group      = 16;
    static constexpr int conv_groups     = hidden / conv_group; // 416
    static constexpr int conv_proj_rows  = 2 * conv_kernel * conv_groups; // 1664
    static constexpr int selector_rank   = 256;
    static constexpr int selector_top_k  = 16;
    static constexpr int sliding_window  = 2048;
    static constexpr float rope_theta    = 500000.0F;
    static constexpr float rms_eps       = 1.0e-5F;
    static constexpr std::int32_t mask_token_id = 201818;

    static constexpr std::array<int, 5> target_layers{2, 14, 26, 38, 50};
    static constexpr int feature_rows = static_cast<int>(target_layers.size()) * hidden; // 33280
};

struct VisionConfig {
    static constexpr int layers           = 50;
    static constexpr int hidden           = 1536;
    static constexpr int intermediate     = 8960;
    static constexpr int heads            = 16;
    static constexpr int head_dim         = hidden / heads; // 96
    static constexpr int max_image_side   = 896;
    static constexpr int patch_size       = 14;
    static constexpr int patch_temporal   = 2;
    static constexpr int pos_emb_side     = 32;
    static constexpr int pos_emb_tokens   = pos_emb_side * pos_emb_side; // 1024
    static constexpr int sparse_factor    = 4;
    static constexpr int merge_size       = 2;
    static constexpr int video_pool       = 2;
    static constexpr int encoder_out_dim  = hidden * merge_size * merge_size; // 6144
    static constexpr int projector_hidden = 4096;
    static constexpr int text_hidden      = TextConfig::hidden; // 6656
    static constexpr float ln_eps         = 1.0e-5F;
    static constexpr float rope_theta     = 10000.0F;

    [[nodiscard]] static constexpr bool is_global_layer(int layer) noexcept {
        return (layer == layers - 1) || (((layer + 1) % sparse_factor) == 0);
    }
};

} // namespace ninfer::targets::muse_glimmer_1_5::detail
