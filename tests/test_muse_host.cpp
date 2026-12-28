// CPU regression checks for Muse's output, sampling, vision and KV rules.
#include <ninfer/targets/muse_glimmer_1_5/package.h>
#include "media/decode/decode.h"
#include "targets/muse_glimmer_1_5/impl/frontend_data.h"
#include "targets/muse_glimmer_1_5/impl/sampling.h"
#include <nlohmann/json.hpp>
#include <iostream>
#include <stdexcept>

namespace ninfer::media::decode {
// A known partial patch grid, with no dependency on a media codec.
Image decode_image(std::span<const std::uint8_t>, const Policy&) {
    return Image{420, 420, std::vector<std::uint8_t>(420 * 420 * 3)};
}
Video decode_video(std::span<const std::uint8_t>, const Policy&, double, int, int) {
    throw std::logic_error("unexpected video");
}
} // namespace ninfer::media::decode

namespace {
using namespace ninfer;
using namespace ninfer::targets::muse_glimmer_1_5::detail;

void check(bool ok, const char* message) {
    if (!ok) { throw std::runtime_error(message); }
}

template <class Fn> void rejects(Fn fn) {
    try { fn(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid input accepted");
}

runtime::OutputDecision step(OutputSession& s, std::initializer_list<TokenId> ids,
                             std::uint32_t remaining = 42) {
    return s.preview({ids.begin(), ids.size()}, remaining, FinishReason::OutputLimit);
}

void test_frontend() {
    FrontendResources resources;
    resources.vocab_json = R"({"tokens":["a","<|eot|>","<|message|>","<|start|>","b","\u00e3","\u0123","\u0124","#","##","<|eom|>","<think>","</think>"]})";
    resources.merges_txt = "# #\n";
    resources.has_vision = true;
    EngineOptions options;
    options.enable_vision = true;
    Frontend fe(resources, options);
    rejects([&]{ (void)fe.prepare_tokens({}); });
    rejects([&]{ (void)fe.prepare_tokens({-1}); });
    rejects([&]{ (void)fe.prepare_tokens({TextConfig::vocab_size}); });
    const auto prompt = fe.prepare_tokens({0});
    for (TokenId id : {2, 3, 10, 11, 12}) {
        auto s = fe.make_output_session(prompt, {});
        const auto d = step(s, {id}, 1);
        check(d.accepted_tokens == 1 && d.finish_reason == FinishReason::OutputLimit, "control at cap");
    }
    auto eos = fe.make_output_session(prompt, {});
    const auto d = step(eos, {1, 0});
    check(d.accepted_tokens == 1 && d.finish_reason == FinishReason::StopToken &&
          eos.commit_preview().empty(), "EOT must be consumed and withheld");

    StopPolicy stops;
    stops.strings = {StopString{"ab"}};
    auto s = fe.make_output_session(prompt, stops, OutputOptions{.raw = true});
    (void)step(s, {0});
    check(s.commit_preview().empty(), "premature stop prefix");
    const auto stop = step(s, {4, 0});
    check(stop.finish_reason == FinishReason::StopString && stop.accepted_tokens == 1 &&
          s.commit_preview().empty(), "split stop");
    stops.strings[0].include_in_output = true;
    s = fe.make_output_session(prompt, stops, OutputOptions{.raw = true});
    check(step(s, {0, 4, 0}).accepted_tokens == 2 &&
          s.commit_preview().at(0).text == "ab", "include stop");
    s = fe.make_output_session(prompt, stops, OutputOptions{.raw = true});
    check(step(s, {0}, 1).finished() && s.commit_preview().at(0).text == "a", "flush prefix");
    s = fe.make_output_session(prompt, {});
    (void)step(s, {2, 5});
    check(s.commit_preview().empty(), "split UTF-8 lead");
    (void)step(s, {6});
    check(s.commit_preview().empty(), "split UTF-8 continuation");
    (void)step(s, {7});
    const auto utf = s.commit_preview();
    check(utf.at(0).text == "\xe3\x81\x82", "split UTF-8 value");
    (void)nlohmann::json(utf.at(0).text).dump();
    (void)step(s, {0, 11, 4, 12, 0});
    const auto deltas = s.commit_preview();
    check(deltas.size() == 3 && deltas[1].channel == OutputChannel::Reasoning &&
          deltas[1].text == "b" && deltas[2].text == "a", "ordered channel deltas");
    (void)step(s, {5}, 1);
    check(s.commit_preview().at(0).text == "\xef\xbf\xbd", "truncated code point");

    PromptInput input;
    input.options.tool_jsons.push_back("{}");
    rejects([&]{ (void)fe.prepare(input); });
    input.options.tool_jsons.clear();
    input.messages.emplace_back().tool_call_id = "tool";
    rejects([&]{ (void)fe.prepare(input); });
    input.messages[0].tool_call_id.clear();
    input.messages[0].parts.push_back(MessagePart{.text = "##"});
    input.messages[0].parts.push_back(MessagePart{.kind = MessagePartKind::Media});
    const auto prepared = fe.prepare(input);
    const auto& ids = prepared.token_ids();
    check(std::find(ids.begin(), ids.end(), 9) != ids.end(), "hash merge was lost");
    const auto& vi = prepared.raw()->vision_items.at(0);
    for (int i = 0; i < 900; ++i) {
        const int first = vi.window_bounds[2*i], end = vi.window_bounds[2*i+1];
        check(first <= i && i < end && end <= 900, "invalid local window");
        for (int j = first; j < end; ++j) {
            const int a = vi.sp_perm[i], b = vi.sp_perm[j];
            check(a % 30 / 7 == b % 30 / 7 && a / 30 / 7 == b / 30 / 7, "cross-window pair");
        }
    }
}

void test_cache() {
    for (int n : {1, 2, 16, 128, 512, 1024}) {
        const int cap = TextConfig::swa_capacity(n);
        std::vector<int> kv(cap);
        const int cursor = 2 * cap;
        for (int i = 0; i < cursor + n; ++i) { kv[i % cap] = i; }
        for (int p = cursor - TextConfig::sliding_window + 1; p <= cursor; ++p) {
            check(kv[p % cap] == p, "future KV read");
        }
    }
}

void test_sampling() {
    std::mt19937_64 rng(0);
    ResolvedSamplingParameters sp{};
    std::vector<std::uint16_t> logits(65, 0x4000); // 2.0
    logits.back() = 0x3f80; // 1.0
    std::vector<std::uint32_t> counts(65, 1);
    counts.back() = 0;
    sp.presence_penalty = 1;
    check(sample_full_scores(logits, counts, sp, rng) == 64, "penalty before top-k");
    sp.presence_penalty = 0;
    sp.frequency_penalty = -1;
    counts[7] = 2;
    check(sample_full_scores(logits, counts, sp, rng) == 7, "frequency counts");
    sp.frequency_penalty = 0;
    sp.top_k = 65;
    check(needs_full_scores(sp), "large top-k");
    check(sample_full_scores(logits, counts, sp, rng) == 0, "greedy tie");
}
} // namespace

int main() {
    test_frontend();
    test_cache();
    test_sampling();
    std::cout << "Muse host checks passed\n";
}
