#pragma once

#include "ninfer/types.h"
#include "targets/muse_glimmer_1_5/impl/config.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <random>
#include <span>
#include <vector>

namespace ninfer::targets::muse_glimmer_1_5::detail {

inline constexpr int kSampleTopK = 64;

struct Cand {
    float score;
    TokenId id;
};

inline bool needs_full_scores(const ResolvedSamplingParameters& sp) {
    return sp.presence_penalty != 0 || sp.frequency_penalty != 0 || sp.top_k > kSampleTopK;
}

inline TokenId sample_candidates(std::span<Cand> cands, const ResolvedSamplingParameters& sp,
                                 std::mt19937_64& rng) {
    const auto better = [](const Cand& a, const Cand& b) {
        return a.score > b.score || (a.score == b.score && a.id < b.id);
    };
    if (sp.temperature <= 0.0F) {
        return std::min_element(cands.begin(), cands.end(), better)->id;
    }
    const auto k = std::min<std::size_t>(cands.size(), sp.top_k > 0 ? sp.top_k : kSampleTopK);
    std::partial_sort(cands.begin(), cands.begin() + k, cands.end(), better);
    const float best = cands[0].score;
    float sum = 0;
    for (auto& c : cands.first(k)) {
        c.score = std::exp((c.score - best) / sp.temperature);
        sum += c.score;
    }
    std::size_t keep = 1;
    float cum = cands[0].score;
    while (keep < k && cands[keep].score >= sp.min_p &&
           (sp.top_p >= 1.0F || cum < sp.top_p * sum)) {
        cum += cands[keep++].score;
    }
    const float r = std::uniform_real_distribution<float>(0, cum)(rng);
    float acc = 0;
    for (const auto& c : cands.first(keep)) {
        acc += c.score;
        if (r < acc) { return c.id; }
    }
    return cands[keep - 1].id;
}

inline TokenId sample_from_merged_topk(const std::int32_t* ids_r0, const float* sc_r0,
                                       const std::int32_t* ids_r1, const float* sc_r1,
                                       int k_per_rank, int tp, const ResolvedSamplingParameters& sp,
                                       std::mt19937_64& rng) {
    Cand cands[2 * kSampleTopK];
    int n = 0;
    for (int i = 0; i < k_per_rank; ++i) { cands[n++] = {sc_r0[i], ids_r0[i]}; }
    if (tp == 2) {
        for (int i = 0; i < k_per_rank; ++i) { cands[n++] = {sc_r1[i], ids_r1[i]}; }
    }
    return sample_candidates({cands, static_cast<std::size_t>(n)}, sp, rng);
}

// Penalties can promote a token outside both ranks' original top-64.
inline TokenId sample_full_scores(std::span<const std::uint16_t> logits,
                                  std::span<const std::uint32_t> counts,
                                  const ResolvedSamplingParameters& sp, std::mt19937_64& rng) {
    std::vector<Cand> candidates(logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i) {
        const auto raw = std::bit_cast<float>(static_cast<std::uint32_t>(logits[i]) << 16);
        const float cap = TextConfig::final_softcap;
        const float score = cap * std::tanh(raw * TextConfig::logit_scale / cap);
        candidates[i] = {score - sp.presence_penalty * (counts[i] > 0) -
                             sp.frequency_penalty * static_cast<float>(counts[i]),
                         static_cast<TokenId>(i)};
    }
    return sample_candidates(candidates, sp, rng);
}

} // namespace ninfer::targets::muse_glimmer_1_5::detail
