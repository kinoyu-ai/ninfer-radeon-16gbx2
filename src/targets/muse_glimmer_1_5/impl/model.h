#pragma once

#include "artifact/materializer.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "targets/muse_glimmer_1_5/impl/frontend_data.h"
#include "targets/muse_glimmer_1_5/impl/config.h"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ninfer::targets::muse_glimmer_1_5::detail {

struct TextLayerWeights {
    Tensor attn_norm;
    Tensor attn_post_norm;
    Weight attn_q;
    Weight attn_gate;
    Weight attn_k;
    Weight attn_v;
    Tensor attn_q_norm;
    Tensor attn_k_norm;
    Weight attn_o;
    Tensor ffn_norm;
    Tensor ffn_post_norm;
    Weight mlp_gate_up;
    Weight mlp_down;
};

struct TextRankWeights {
    Weight embedding;
    Tensor final_norm;
    Weight output_head; // [vocab/tp, hidden]
    std::array<TextLayerWeights, TextConfig::layers> layers;
};

struct DFlash2LayerWeights {
    Tensor attn_norm;
    Tensor ffn_norm;
    Tensor attn_q_norm;
    Tensor attn_k_norm;
    Weight attn_q;
    Weight attn_k;
    Weight attn_v;
    Weight attn_o;
    Weight mlp_gate_up;
    Weight mlp_down;
    Tensor attn_conv_base; // [hidden, kernel, 2] F32
    Weight attn_conv_proj; // [conv_proj_rows, hidden] BF16
    Tensor ffn_conv_base;  // [hidden, kernel, 2] F32
    Weight ffn_conv_proj;  // [conv_proj_rows, hidden] BF16
};

struct DFlash2Weights {
    Weight fc;              // [hidden, 5*hidden] Q4
    Tensor enc_output_norm; // [hidden] BF16
    Tensor output_norm;     // [hidden] BF16
    Weight selector_hidden; // [rank, hidden] BF16
    Tensor selector_prev;   // [rank, vocab] BF16
    Tensor selector_next;   // [rank, vocab] BF16
    std::array<DFlash2LayerWeights, DFlash2Config::layers> layers;
};

struct VisionLayerWeights {
    Tensor ln1_w;
    Tensor ln1_b;
    Tensor ln2_w;
    Tensor ln2_b;
    Weight attn_q;
    Tensor attn_q_b;
    Weight attn_k;
    Tensor attn_k_b;
    Weight attn_v;
    Tensor attn_v_b;
    Weight attn_o;
    Tensor attn_o_b;
    Weight ffn_up;
    Tensor ffn_up_b;
    Weight ffn_down;
    Tensor ffn_down_b;
};

struct VisionWeights {
    Tensor patch_embd_0; // [hidden, 3, 14, 14] BF16
    Tensor patch_embd_1; // optional second temporal slab
    Tensor position_embd; // [hidden, 1024] BF16
    Tensor pre_ln_w;
    Tensor pre_ln_b;
    Tensor post_ln_w;
    Tensor post_ln_b;
    std::array<VisionLayerWeights, VisionConfig::layers> layers;
    Weight mm_0; // [4096, 6144] W8
    Weight mm_1; // [4096, 4096] W8
    Weight mm_2; // [6656, 4096] W8
};

class LoadedModel::Impl {
public:
    artifact::MaterializedArtifact materialized;
    int tp          = 1;
    bool has_dflash = false;
    bool has_vision = false;
    std::array<TextRankWeights, 2> text{};
    std::array<std::optional<DFlash2Weights>, 2> dflash;
    std::optional<VisionWeights> vision;
    FrontendResources resources;
};

} // namespace ninfer::targets::muse_glimmer_1_5::detail
