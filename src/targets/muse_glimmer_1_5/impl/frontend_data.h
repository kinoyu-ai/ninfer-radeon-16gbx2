#pragma once

#include "ninfer/types.h"

namespace ninfer::targets::muse_glimmer_1_5::detail {

struct FrontendResources {
    std::string config_json;
    std::string vocab_json;
    std::string merges_txt;
    std::string chat_template;
    bool has_vision = false;
    bool has_dflash = false;
};

// Prepared vision media item ready for ViT-G/14 encoding.
struct PreparedVisionItem {
    bool is_video = false;
    std::int32_t width_px  = 0;
    std::int32_t height_px = 0;
    std::int32_t patches_x = 0;
    std::int32_t patches_y = 0;
    std::int32_t n_frames  = 1; // 1 for image, 2 for temporal pair
    std::int32_t n_out_tokens = 0;
    std::size_t token_offset  = 0; // start offset of placeholder tokens in prompt
    std::vector<float> rgb_norm;   // [n_frames, 3, height_px, width_px] normalized (x/255-0.5)/0.5
    std::vector<std::int32_t> pos_w;
    std::vector<std::int32_t> pos_h;
    std::vector<std::int32_t> window_bounds; // [begin, end) per permuted patch
    std::vector<std::int32_t> sp_perm;
    std::vector<std::int32_t> inv_perm;
};

struct PreparedPromptData {
    std::vector<TokenId> token_ids;
    std::vector<PreparedVisionItem> vision_items;
    PromptSummary summary;
    PromptPreparationStats stats;
    bool allow_prefix_identity = true;
    bool enable_thinking       = true;
};

} // namespace ninfer::targets::muse_glimmer_1_5::detail
