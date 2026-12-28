// Muse-Glimmer-1.5-30B Frontend: GPT-2 byte-level BPE (inkling2), chat template,
// reasoning/content output session, and ViT-G/14 image/video preprocessing.

#include <ninfer/targets/muse_glimmer_1_5/package.h>

#include "media/decode/decode.h"
#include "targets/muse_glimmer_1_5/impl/config.h"
#include "targets/muse_glimmer_1_5/impl/frontend_data.h"
#include "text/stream_utf8.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninfer::targets::muse_glimmer_1_5::detail {

namespace {

// Standard GPT-2 byte-to-unicode mapping used by GGUF gpt2/inkling2 BPE tokenizers.
struct ByteEncoder {
    std::array<std::string, 256> b2u;
    std::unordered_map<std::string, std::uint8_t> u2b;

    ByteEncoder() {
        auto append_utf8 = [](std::uint32_t cp) -> std::string {
            std::string s;
            if (cp < 0x80) {
                s.push_back(static_cast<char>(cp));
            } else if (cp < 0x800) {
                s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            } else {
                s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            }
            return s;
        };
        std::array<bool, 256> direct{};
        for (int b = '!'; b <= '~'; ++b) { direct[static_cast<std::size_t>(b)] = true; }
        for (int b = 0xA1; b <= 0xAC; ++b) { direct[static_cast<std::size_t>(b)] = true; }
        for (int b = 0xAE; b <= 0xFF; ++b) { direct[static_cast<std::size_t>(b)] = true; }
        std::uint32_t extra = 256;
        for (int b = 0; b < 256; ++b) {
            const std::uint32_t cp =
                direct[static_cast<std::size_t>(b)] ? static_cast<std::uint32_t>(b) : extra++;
            const std::string sym               = append_utf8(cp);
            b2u[static_cast<std::size_t>(b)]    = sym;
            u2b[sym]                            = static_cast<std::uint8_t>(b);
        }
    }
};

const ByteEncoder& byte_encoder() {
    static const ByteEncoder enc;
    return enc;
}

std::string utf8_to_gpt2_bytes(std::string_view text) {
    const auto& enc = byte_encoder();
    std::string out;
    out.reserve(text.size() * 2);
    for (unsigned char c : text) { out += enc.b2u[c]; }
    return out;
}

std::string gpt2_bytes_to_utf8(std::string_view token) {
    const auto& enc = byte_encoder();
    std::string out;
    out.reserve(token.size());
    std::size_t i = 0;
    while (i < token.size()) {
        std::size_t len = 1;
        const unsigned char b = static_cast<unsigned char>(token[i]);
        if ((b & 0xE0) == 0xC0 && i + 1 < token.size()) {
            len = 2;
        } else if ((b & 0xF0) == 0xE0 && i + 2 < token.size()) {
            len = 3;
        } else if ((b & 0xF8) == 0xF0 && i + 3 < token.size()) {
            len = 4;
        }
        const std::string sym(token.substr(i, len));
        auto it = enc.u2b.find(sym);
        if (it != enc.u2b.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            out += sym;
        }
        i += len;
    }
    return out;
}

// Compute Muse-Glimmer-1.5 sparse window grouping permutation & 1-indexed 2D RoPE coords
// (exact match to llama.cpp mtmd-subcontext.cpp PROJECTOR_TYPE_MUSE_GLIMMER_1_5).
void fill_vision_permutations(PreparedVisionItem& item) {
    const int px = item.patches_x;
    const int py = item.patches_y;
    const int n  = px * py;
    const int sf = VisionConfig::sparse_factor; // 4
    const int wx = std::max(1, px / sf);
    const int wy = std::max(1, py / sf);

    item.window_bounds.resize(static_cast<std::size_t>(n) * 2);
    item.sp_perm.resize(static_cast<std::size_t>(n));
    item.inv_perm.resize(static_cast<std::size_t>(n));
    item.pos_w.resize(static_cast<std::size_t>(n));
    item.pos_h.resize(static_cast<std::size_t>(n));

    int out_idx = 0;
    for (int gy = 0; gy < py; gy += wy) {
        const int y_end = std::min(py, gy + wy);
        for (int gx = 0; gx < px; gx += wx) {
            const int x_end = std::min(px, gx + wx);
            const int begin = out_idx;
            const int end = begin + (x_end - gx) * (y_end - gy);
            for (int y = gy; y < y_end; ++y) {
                for (int x = gx; x < x_end; ++x) {
                    const int raster = y * px + x;
                    item.sp_perm[static_cast<std::size_t>(out_idx)]  = raster;
                    item.window_bounds[2 * out_idx] = begin;
                    item.window_bounds[2 * out_idx + 1] = end;
                    item.inv_perm[static_cast<std::size_t>(raster)]  = out_idx;
                    item.pos_w[static_cast<std::size_t>(out_idx)]    = x + 1;
                    item.pos_h[static_cast<std::size_t>(out_idx)]    = y + 1;
                    ++out_idx;
                }
            }
        }
    }
}

PreparedVisionItem preprocess_media(const OwnedMedia& media) {
    PreparedVisionItem item;
    item.is_video = (media.kind == MediaKind::Video);
    const int ds  = VisionConfig::merge_size;
    const int pf  = item.is_video ? VisionConfig::video_pool : 1;
    const int ps  = VisionConfig::patch_size;
    const int align_px = ps * ds * pf;

    std::vector<media::decode::Image> frames;
    media::decode::Policy policy{};
    if (item.is_video) {
        auto vid = media::decode::decode_video(media.bytes, policy, 1.0, 2, 2);
        if (vid.frames.empty()) { throw std::runtime_error("MuseGlimmer vision: empty video"); }
        frames.push_back(std::move(vid.frames.front()));
        if (vid.frames.size() > 1) {
            frames.push_back(std::move(vid.frames[vid.frames.size() / 2]));
        } else {
            frames.push_back(frames.front());
        }
    } else {
        frames.push_back(media::decode::decode_image(media.bytes, policy));
    }

    const int src_w = std::max(1, frames[0].width);
    const int src_h = std::max(1, frames[0].height);
    // Target nominal max 896px side aligned to ps * ds * pf (matches clip.vision.image_size=896).
    const double scale = std::min(1.0, static_cast<double>(VisionConfig::max_image_side) / static_cast<double>(std::max(src_w, src_h)));
    int dst_w = std::max(align_px, static_cast<int>(std::round(src_w * scale / align_px)) * align_px);
    int dst_h = std::max(align_px, static_cast<int>(std::round(src_h * scale / align_px)) * align_px);
    dst_w = std::min(dst_w, VisionConfig::max_image_side);
    dst_h = std::min(dst_h, VisionConfig::max_image_side);

    item.width_px     = dst_w;
    item.height_px    = dst_h;
    item.patches_x    = dst_w / ps;
    item.patches_y    = dst_h / ps;
    item.n_frames     = static_cast<std::int32_t>(frames.size());
    item.n_out_tokens = (item.patches_x / (ds * pf)) * (item.patches_y / (ds * pf));
    item.rgb_norm.resize(static_cast<std::size_t>(item.n_frames) * 3 * dst_h * dst_w);

    for (int f = 0; f < item.n_frames; ++f) {
        const auto& img = frames[static_cast<std::size_t>(f)];
        for (int y = 0; y < dst_h; ++y) {
            const float fy = (static_cast<float>(y) + 0.5f) * static_cast<float>(img.height) /
                                 static_cast<float>(dst_h) -
                             0.5f;
            const int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, img.height - 1);
            for (int x = 0; x < dst_w; ++x) {
                const float fx = (static_cast<float>(x) + 0.5f) * static_cast<float>(img.width) /
                                     static_cast<float>(dst_w) -
                                 0.5f;
                const int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, img.width - 1);
                const std::size_t s_off =
                    (static_cast<std::size_t>(y0) * img.width + x0) * 3;
                for (int c = 0; c < 3; ++c) {
                    const float px = static_cast<float>(img.rgb[s_off + c]) / 255.0f;
                    const float n  = (px - 0.5f) / 0.5f;
                    const std::size_t d_off =
                        ((static_cast<std::size_t>(f) * 3 + c) * dst_h + y) * dst_w + x;
                    item.rgb_norm[d_off] = n;
                }
            }
        }
    }
    fill_vision_permutations(item);
    return item;
}

} // namespace

// ---- PreparedPrompt --------------------------------------------------------

PreparedPrompt::PreparedPrompt() noexcept                            = default;
PreparedPrompt::~PreparedPrompt()                                    = default;
PreparedPrompt::PreparedPrompt(PreparedPrompt&&) noexcept            = default;
PreparedPrompt& PreparedPrompt::operator=(PreparedPrompt&&) noexcept = default;
PreparedPrompt::PreparedPrompt(std::unique_ptr<PreparedPromptData> data) noexcept
    : data_(std::move(data)) {}

PromptSummary PreparedPrompt::summary() const {
    return data_ ? data_->summary : PromptSummary{};
}

PromptPreparationStats PreparedPrompt::preparation_stats() const noexcept {
    return data_ ? data_->stats : PromptPreparationStats{};
}

PreparedPrompt::operator bool() const noexcept { return data_ != nullptr; }

const std::vector<TokenId>& PreparedPrompt::token_ids() const {
    static const std::vector<TokenId> empty;
    return data_ ? data_->token_ids : empty;
}

// ---- Frontend::Impl (BPE Tokenizer + Chat Template) ------------------------

class Frontend::Impl {
public:
    bool vision_enabled = false;
    std::uint32_t max_context = TextConfig::native_context;

    std::vector<std::string> id_to_token;
    std::unordered_map<std::string, TokenId> token_to_id;
    std::unordered_map<std::string, std::uint32_t> bpe_ranks;
    std::unordered_map<std::string, TokenId> special_tokens;

    TokenId bos_id           = TextConfig::bos_token_id;
    TokenId eos_id           = TextConfig::eos_token_id;
    TokenId eot_id           = TextConfig::eot_token_id;
    TokenId eom_id           = -1;
    TokenId start_id         = -1;
    TokenId message_id       = -1;
    TokenId pad_id           = TextConfig::pad_token_id;
    TokenId image_id         = TextConfig::image_token_id;
    TokenId video_id         = TextConfig::video_token_id;
    TokenId thought_start_id = -1;
    TokenId thought_end_id   = -1;

    StopPolicy default_stop;

    Impl(const FrontendResources& res, const EngineOptions& options)
        : vision_enabled(options.enable_vision && res.has_vision),
          max_context(options.max_context) {
        const auto jv = nlohmann::json::parse(res.vocab_json);
        bos_id        = jv.value("bos_token_id", TextConfig::bos_token_id);
        eos_id        = jv.value("eos_token_id", TextConfig::eos_token_id);
        eot_id        = jv.value("eot_token_id", TextConfig::eot_token_id);
        pad_id        = jv.value("pad_token_id", TextConfig::pad_token_id);

        const auto& toks = jv.at("tokens");
        id_to_token.reserve(toks.size());
        token_to_id.reserve(toks.size() * 2);
        const auto& ttypes = jv.contains("token_types") ? jv.at("token_types") : nlohmann::json::array();
        for (std::size_t i = 0; i < toks.size(); ++i) {
            std::string s = toks[i].get<std::string>();
            const auto id = static_cast<TokenId>(i);
            id_to_token.push_back(s);
            token_to_id[s] = id;
            const int tt   = (i < ttypes.size()) ? ttypes[i].get<int>() : 1;
            if (tt == 3 || tt == 4 || (s.size() >= 4 && s.starts_with("<|") && s.ends_with("|>"))) {
                special_tokens[s] = id;
            }
            if (s == "<|thought|>" || s == "<think>") { thought_start_id = id; }
            if (s == "<|/thought|>" || s == "</think>") { thought_end_id = id; }
            if (s == "<|start|>") { start_id = id; }
            if (s == "<|message|>") { message_id = id; }
            if (s == "<|eom|>") { eom_id = id; }
            if (s == "<|eot|>") { eot_id = id; }
            if (s == "<|patch|>") { image_id = id; }
            if (s == "<|video|>") { video_id = id; }
        }

        // Parse BPE merges
        std::istringstream ms(res.merges_txt);
        std::string line;
        std::uint32_t rank = 0;
        while (std::getline(ms, line)) {
            if (line.empty()) { continue; }
            bpe_ranks.emplace(std::move(line), rank++);
        }

        default_stop.token_ids = {eos_id, eot_id};
    }

    void bpe_encode_chunk(std::string_view piece, std::vector<TokenId>& out) const {
        if (piece.empty()) { return; }
        const std::string encoded = utf8_to_gpt2_bytes(piece);
        // Split into UTF-8 codepoints (each is 1 gpt2 byte symbol)
        std::vector<std::string> word;
        for (std::size_t i = 0; i < encoded.size();) {
            std::size_t len       = 1;
            const unsigned char b = static_cast<unsigned char>(encoded[i]);
            if ((b & 0xE0) == 0xC0) { len = 2; }
            else if ((b & 0xF0) == 0xE0) { len = 3; }
            else if ((b & 0xF8) == 0xF0) { len = 4; }
            word.emplace_back(encoded.substr(i, len));
            i += len;
        }
        while (word.size() > 1) {
            std::uint32_t best_rank = std::numeric_limits<std::uint32_t>::max();
            std::size_t best_pos    = word.size();
            for (std::size_t i = 0; i + 1 < word.size(); ++i) {
                const std::string pair = word[i] + " " + word[i + 1];
                auto it                = bpe_ranks.find(pair);
                if (it != bpe_ranks.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_pos  = i;
                }
            }
            if (best_pos == word.size()) { break; }
            word[best_pos] += word[best_pos + 1];
            word.erase(word.begin() + static_cast<std::ptrdiff_t>(best_pos + 1));
        }
        for (const auto& sym : word) {
            auto it = token_to_id.find(sym);
            if (it != token_to_id.end()) { out.push_back(it->second); }
        }
    }

    void encode_text(std::string_view text, std::vector<TokenId>& out) const {
        // Simple greedy split on special tokens + whitespace-aware word chunks.
        std::size_t pos = 0;
        while (pos < text.size()) {
            if (text[pos] == '<' && pos + 1 < text.size() && text[pos + 1] == '|') {
                const std::size_t end = text.find("|>", pos + 2);
                if (end != std::string_view::npos && end - pos < 48) {
                    const std::string cand(text.substr(pos, end + 2 - pos));
                    auto it = special_tokens.find(cand);
                    if (it != special_tokens.end()) {
                        out.push_back(it->second);
                        pos = end + 2;
                        continue;
                    }
                }
            }
            // Collect next word/punctuation piece up to next space/newline or special token
            std::size_t next = pos + 1;
            while (next < text.size()) {
                if (text[next] == '<' && next + 1 < text.size() && text[next + 1] == '|') { break; }
                if (text[next] == '\n') { break; }
                if (text[next] == ' ' && text[next - 1] != ' ') { break; }
                if (next - pos >= 64) { break; }
                ++next;
            }
            bpe_encode_chunk(text.substr(pos, next - pos), out);
            pos = next;
        }
    }

    std::string decode_token(TokenId id, bool preserve_special) const {
        if (id < 0 || static_cast<std::size_t>(id) >= id_to_token.size()) { return {}; }
        const std::string& raw = id_to_token[static_cast<std::size_t>(id)];
        if (special_tokens.contains(raw)) { return preserve_special ? raw : std::string{}; }
        return gpt2_bytes_to_utf8(raw);
    }
};

// ---- OutputSession::Impl ---------------------------------------------------

class OutputSession::Impl {
public:
    enum class ParseState : std::uint8_t {
        InHeader,
        InReasoning,
        InContent,
    };

    std::shared_ptr<const Frontend::Impl> fe;
    StopPolicy stop;
    OutputOptions opts;
    ParseState state;
    std::string header_buf;
    std::string utf8_tail;
    std::string stop_tail;
    std::uint32_t reasoning_toks = 0;
    PublishedOutput pending_pub;

    Impl(std::shared_ptr<const Frontend::Impl> frontend, StopPolicy caller_stop,
         OutputOptions output_opts, bool start_in_header)
        : fe(std::move(frontend)), stop(std::move(caller_stop)), opts(output_opts),
          state(start_in_header && !opts.raw ? ParseState::InHeader : ParseState::InContent) {
        if (stop.include_model_defaults) {
            stop.token_ids.push_back(fe->eos_id);
            stop.token_ids.push_back(fe->eot_id);
        }
        for (const auto& marker : stop.strings) {
            std::string decoded;
            if (marker.text.empty() ||
                text::decode_utf8_prefix(marker.text, decoded) != marker.text.size() ||
                decoded != marker.text) {
                throw std::invalid_argument("stop strings must be non-empty UTF-8");
            }
        }
    }

    OutputChannel channel() const noexcept {
        return state == ParseState::InReasoning ? OutputChannel::Reasoning : OutputChannel::Content;
    }

    void publish(std::string_view bytes) {
        if (bytes.empty()) { return; }
        if (pending_pub.empty() || pending_pub.back().channel != channel()) {
            pending_pub.push_back(OutputDelta{channel(), {}});
        }
        pending_pub.back().text.append(bytes);
    }

    // Keep only a possible marker prefix and an incomplete code point between rounds.
    bool feed(std::string_view bytes, bool close = false) {
        utf8_tail.append(bytes);
        const auto consumed = text::decode_utf8_prefix(utf8_tail, stop_tail);
        utf8_tail.erase(0, consumed);
        if (close && !utf8_tail.empty()) {
            stop_tail.append(text::kReplacementCharacter);
            utf8_tail.clear();
        }
        std::size_t hold = 0;
        std::size_t first = std::string::npos;
        const StopString* match = nullptr;
        for (const auto& marker : stop.strings) {
            if (marker.channel != channel()) { continue; }
            const auto pos = stop_tail.find(marker.text);
            if (pos < first) {
                first = pos;
                match = &marker;
            }
            if (!close) {
                hold = std::max(hold, text::longest_suffix_prefix(stop_tail, marker.text));
            }
        }
        if (match != nullptr) {
            publish(std::string_view(stop_tail).substr(0, first));
            if (match->include_in_output) { publish(match->text); }
            stop_tail.clear();
            utf8_tail.clear();
            return true;
        }
        const auto ready = stop_tail.size() - hold;
        publish(std::string_view(stop_tail).substr(0, ready));
        stop_tail.erase(0, ready);
        return false;
    }

    bool consume(TokenId tok) {
        if (opts.raw) { return feed(fe->decode_token(tok, opts.preserve_special_tokens)); }
        if (tok == fe->eom_id || tok == fe->start_id || tok == fe->message_id ||
            tok == fe->thought_start_id || tok == fe->thought_end_id) {
            if (feed({}, true)) { return true; }
            if (tok == fe->eom_id || tok == fe->start_id) {
                state = ParseState::InHeader;
            } else if (tok == fe->thought_start_id ||
                       (tok == fe->message_id && header_buf.find("to=self") != std::string::npos)) {
                state = ParseState::InReasoning;
            } else {
                state = ParseState::InContent;
            }
            header_buf.clear();
            return false;
        }
        auto bytes = fe->decode_token(tok, opts.preserve_special_tokens);
        if (state == ParseState::InHeader) {
            header_buf += bytes;
            if (header_buf.size() <= 64) { return false; }
            bytes = std::exchange(header_buf, {});
            state = ParseState::InContent;
        }
        if (state == ParseState::InReasoning) { ++reasoning_toks; }
        return feed(bytes);
    }

    runtime::OutputDecision preview(std::span<const TokenId> tokens,
                                    std::uint32_t budget_remaining, FinishReason limit_reason) {
        pending_pub.clear();
        runtime::OutputDecision dec{};
        for (TokenId tok : tokens) {
            if (dec.accepted_tokens == budget_remaining) { break; }
            // The executor commits token IDs even when their text is withheld.
            ++dec.accepted_tokens;
            if (std::find(stop.token_ids.begin(), stop.token_ids.end(), tok) != stop.token_ids.end()) {
                const bool matched = stop.publish_stop_token && feed(fe->decode_token(tok, true));
                dec.finish_reason = matched ? FinishReason::StopString : FinishReason::StopToken;
                break;
            }
            if (consume(tok)) {
                dec.finish_reason = FinishReason::StopString;
                break;
            }
        }
        if (!dec.finished() && dec.accepted_tokens == budget_remaining) {
            dec.finish_reason = limit_reason;
        }
        if (dec.finished() && feed({}, true)) { dec.finish_reason = FinishReason::StopString; }
        return dec;
    }
};

OutputSession::OutputSession() noexcept                            = default;
OutputSession::~OutputSession()                                    = default;
OutputSession::OutputSession(OutputSession&&) noexcept             = default;
OutputSession& OutputSession::operator=(OutputSession&&) noexcept  = default;
OutputSession::OutputSession(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

runtime::OutputDecision OutputSession::preview(std::span<const TokenId> tokens,
                                               std::uint32_t budget_remaining,
                                               FinishReason limit_reason) {
    return impl_->preview(tokens, budget_remaining, limit_reason);
}

runtime::OutputDecision OutputSession::preview_terminal(FinishReason reason) {
    impl_->pending_pub.clear();
    return runtime::OutputDecision{.accepted_tokens = 0, .finish_reason = reason};
}

PublishedOutput OutputSession::commit_preview() noexcept {
    PublishedOutput out = std::move(impl_->pending_pub);
    impl_->pending_pub.clear();
    return out;
}

std::uint32_t OutputSession::reasoning_tokens() const noexcept { return impl_->reasoning_toks; }

// ---- Frontend public methods -----------------------------------------------

Frontend::Frontend(const Frontend&)                = default;
Frontend& Frontend::operator=(const Frontend&)     = default;
Frontend::Frontend(Frontend&&) noexcept            = default;
Frontend& Frontend::operator=(Frontend&&) noexcept = default;
Frontend::~Frontend()                              = default;
Frontend::Frontend(const FrontendResources& resources, const EngineOptions& options)
    : impl_(std::make_shared<Impl>(resources, options)) {}

PreparedPrompt Frontend::prepare(PromptInput input, const PreparationControl& /*control*/) const {
    if (!input.options.tool_jsons.empty() ||
        std::any_of(input.messages.begin(), input.messages.end(), [](const ChatMessage& msg) {
            return !msg.tool_calls.empty() || !msg.tool_call_id.empty() || msg.role == ChatRole::Tool;
        })) {
        throw std::invalid_argument("Muse-Glimmer does not support tool definitions or tool history");
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto data     = std::make_unique<PreparedPromptData>();
    data->enable_thinking = input.options.enable_thinking;

    std::vector<TokenId>& ids = data->token_ids;
    ids.push_back(impl_->bos_id);

    auto role_name = [](ChatRole r) -> std::string_view {
        switch (r) {
        case ChatRole::System: return "system";
        case ChatRole::Developer: return "developer";
        case ChatRole::User: return "user";
        case ChatRole::Assistant: return "assistant";
        case ChatRole::Tool: return "tool";
        }
        return "user";
    };

    auto effort_strength = [](std::optional<ReasoningEffort> e) -> std::string_view {
        if (!e.has_value()) { return "8"; } // low default (matches production --reasoning-effort low)
        switch (*e) {
        case ReasoningEffort::Low: return "8";
        case ReasoningEffort::Medium: return "32";
        case ReasoningEffort::XHigh: return "512";
        }
        return "8";
    };

    // Exact Muse-Glimmer-1.5 chat template (<|start|>role<|message|>...<|eot|>)
    std::string sys_instructions;
    std::size_t msg_start = 0;
    if (!input.messages.empty() &&
        (input.messages[0].role == ChatRole::System || input.messages[0].role == ChatRole::Developer)) {
        for (const MessagePart& part : input.messages[0].parts) {
            if (part.kind == MessagePartKind::Text) { sys_instructions += part.text; }
        }
        msg_start = 1;
    }
    std::string sys_body =
        "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
        "Knowledge cutoff: 2026-02-28.";
    if (!sys_instructions.empty()) { sys_body += "\n\n" + sys_instructions; }
    sys_body += "\n\nReasoning strength: " +
                std::string(effort_strength(input.options.reasoning_effort)) + ".";
    sys_body +=
        "\n\nUse the appropriate recipient for each message:\n\n"
        "- \"self\": private reasoning and tool planning.\n"
        "- \"commentary\": user-visible intermediate updates while the assistant will continue "
        "working, including messages sent to the user before or between tool calls.\n"
        "- \"user\": messages that end the assistant turn, such as a completed response or "
        "clarification question that waits for the user's reply; do not use for pre-tool updates "
        "or partial responses.\n\n"
        "# Valid recipients: \"self\", \"commentary\", \"user\".";
    impl_->encode_text("<|start|>system<|message|>" + sys_body + "<|eot|>", ids);

    for (std::size_t mi = msg_start; mi < input.messages.size(); ++mi) {
        const ChatMessage& msg = input.messages[mi];
        if (msg.role == ChatRole::Assistant) {
            if (!msg.reasoning_content.empty()) {
                impl_->encode_text("<|start|>assistant to=self<|message|>" + msg.reasoning_content +
                                       "<|eom|>",
                                   ids);
            }
            impl_->encode_text("<|start|>assistant to=user<|message|>", ids);
        } else {
            impl_->encode_text(
                "<|start|>" + std::string(role_name(msg.role)) + "<|message|>", ids);
        }
        for (const MessagePart& part : msg.parts) {
            if (part.kind == MessagePartKind::Text) {
                impl_->encode_text(part.text, ids);
            } else if (part.kind == MessagePartKind::Media) {
                if (!impl_->vision_enabled) {
                    throw RequestError(RequestErrorKind::MediaBudgetExceeded,
                                       "MuseGlimmer1_5: Vision media requires --vision");
                }
                PreparedVisionItem item = preprocess_media(part.media);
                item.token_offset       = ids.size();
                const TokenId ph        = item.is_video ? impl_->video_id : impl_->image_id;
                for (int k = 0; k < item.n_out_tokens; ++k) { ids.push_back(ph); }
                data->vision_items.push_back(std::move(item));
            }
        }
        impl_->encode_text("<|eot|>", ids);
    }
    if (input.options.add_generation_prompt) {
        if (input.options.enable_thinking) {
            impl_->encode_text("<|start|>assistant", ids);
        } else {
            impl_->encode_text("<|start|>assistant to=user<|message|>", ids);
        }
    }

    data->summary.prompt_tokens = static_cast<std::uint32_t>(ids.size());
    data->summary.has_media     = !data->vision_items.empty();
    data->stats.media_items     = data->vision_items.size();
    for (const auto& vi : data->vision_items) {
        data->stats.vision_tokens += static_cast<std::uint64_t>(vi.n_out_tokens);
        data->stats.raw_patches += static_cast<std::uint64_t>(vi.patches_x) * vi.patches_y;
    }
    data->stats.seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return PreparedPrompt(std::move(data));
}

std::uint32_t Frontend::count_tokens(PromptInput input, const PreparationControl& control) const {
    return prepare(std::move(input), control).summary().prompt_tokens;
}

PreparedPrompt Frontend::prepare_tokens(std::vector<TokenId> token_ids,
                                        bool allow_prefix_identity) const {
    if (token_ids.empty() ||
        std::any_of(token_ids.begin(), token_ids.end(), [](TokenId id) {
            return id < 0 || id >= TextConfig::vocab_size;
        })) {
        throw std::invalid_argument("Muse-Glimmer requires non-empty in-vocabulary token IDs");
    }
    auto data                   = std::make_unique<PreparedPromptData>();
    data->token_ids             = std::move(token_ids);
    data->allow_prefix_identity = allow_prefix_identity;
    data->summary.prompt_tokens = static_cast<std::uint32_t>(data->token_ids.size());
    return PreparedPrompt(std::move(data));
}

PromptCapabilities Frontend::prompt_capabilities() const noexcept {
    PromptCapabilities caps{};
    caps.enable_thinking                 = true;
    caps.reasoning_effort.low            = true;
    caps.reasoning_effort.medium         = true;
    caps.reasoning_effort.xhigh          = true;
    caps.reasoning_effort.default_effort = ReasoningEffort::XHigh;
    return caps;
}

MediaCacheSummary Frontend::media_cache_summary() const { return MediaCacheSummary{}; }

OutputSession Frontend::make_output_session(const PreparedPrompt& prompt,
                                            const StopPolicy& caller_stop,
                                            const OutputOptions& output) const {
    const bool start_in_header =
        prompt.raw() != nullptr && prompt.raw()->enable_thinking && impl_->message_id >= 0;
    return OutputSession(
        std::make_unique<OutputSession::Impl>(impl_, caller_stop, output, start_in_header));
}

const StopPolicy& Frontend::default_stop_policy() const noexcept { return impl_->default_stop; }

} // namespace ninfer::targets::muse_glimmer_1_5::detail
