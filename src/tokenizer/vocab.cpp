// Change notice: ported from the pinned reference implementation (4f96610e),
// vocabulary core (SPM + BPE sessions). Identifiers renamed to the quant
// namespace. Deviations, all deliberate and documented at the site:
// byte_to_token returns kNoToken instead of throwing on a missing byte
// token; detokenize keeps the upstream leading-space strip rule but does
// not implement the lstrip/rstrip per-token piece variants.

#include "quant/vocab.h"
#include "quant/text_unicode.h"
#include "quant/text_utf8.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <map>
#include <queue>
#include <stdexcept>
#include <utility>

namespace quant {
namespace {

const std::string kEscapedSpace = "\xE2\x96\x81"; // U+2581

void replace_all(std::string & s, const std::string & from, const std::string & to) {
    if (from.empty()) return;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
}

TokenAttr attr_from_token_type(int32_t t) {
    switch (t) {
        case 1: return TokenAttr::Unknown;
        case 2: return TokenAttr::Unused;
        case 3: return TokenAttr::Normal;
        case 4: return TokenAttr::Control;
        case 5: return TokenAttr::UserDefined;
        case 6: return TokenAttr::Byte;
        case 0: return TokenAttr::Undefined;
        default: return TokenAttr::Undefined;
    }
}

// One merge symbol chain entry used by both sessions. text points into
// the session-local copy of the input word, which outlives the session.
struct Symbol {
    int prev = -1;
    int next = -1;
    const char * text = nullptr;
    size_t n = 0;
};

struct SpmBigram {
    int left = -1;
    int right = -1;
    float score = 0.0f;
    size_t size = 0;
    struct Comparator {
        bool operator()(const SpmBigram & l, const SpmBigram & r) const {
            return (l.score < r.score) || (l.score == r.score && l.left > r.left);
        }
    };
};

struct BpeBigram {
    int left = -1;
    int right = -1;
    int rank = 0;
    size_t size = 0;
    struct Comparator {
        bool operator()(const BpeBigram & l, const BpeBigram & r) const {
            return l.rank > r.rank || (l.rank == r.rank && l.left > r.left);
        }
    };
};

PreType pre_type_from_string(const std::string & pre, bool & ignore_merges) {
    ignore_merges = false;
    if (pre.empty()) return PreType::Default;
    if (pre == "llama3" || pre == "llama-v3" || pre == "llama-bpe" || pre == "falcon3" ||
        pre == "falcon-h1" || pre == "midm-2.0" || pre == "jina-v5-nano" || pre == "lfm2") {
        return PreType::Llama3;
    }
    if (pre == "gpt-2" || pre == "phi-2" || pre == "jina-es" || pre == "jina-de" ||
        pre == "gigachat" || pre == "jina-v2-es" || pre == "jina-v2-de" || pre == "a.x-4.0" ||
        pre == "mellum" || pre == "modern-bert" || pre == "exaone4" ||
        pre == "jina-v1-en" || pre == "jina-v2-code" || pre == "roberta-bpe") {
        return PreType::Gpt2;
    }
    if (pre == "qwen2" || pre == "deepseek-r1-qwen" || pre == "kormo" || pre == "f2llmv2" || pre == "domyn-edge" || pre == "megrez") {
        return PreType::Qwen2;
    }
    if (pre == "qwen35") return PreType::Qwen35;
    if (pre == "qwen4") { ignore_merges = true; return PreType::Qwen35; }
    if (pre == "whitespace") return PreType::Whitespace;
    if (pre == "deepseek-llm") return PreType::DeepSeekLlm;
    if (pre == "deepseek-coder") return PreType::DeepSeekCoder;
    if (pre == "deepseek-v3") return PreType::DeepSeek3Llm;
    if (pre == "falcon") return PreType::Falcon;
    if (pre == "flint") return PreType::Flint;
    throw std::runtime_error("Vocab: unsupported pre-tokenizer type '" + pre + "'");
}

} // namespace

Vocab::Vocab(VocabConfig cfg) : cfg_(std::move(cfg)) {
    init_indexes();
}

void Vocab::init_indexes() {
    token_to_id_.reserve(cfg_.tokens.size());
    max_token_len_ = 0;
    for (size_t i = 0; i < cfg_.tokens.size(); ++i) {
        token_to_id_[cfg_.tokens[i].text] = static_cast<TokenId>(i);
        max_token_len_ = std::max(max_token_len_, static_cast<int>(cfg_.tokens[i].text.size()));
    }
    // BPE ranks. Key views point into bpe_rank_strs_, whose deque nodes
    // keep the strings address-stable.
    bpe_ranks_.reserve(cfg_.merges.size());
    for (size_t i = 0; i < cfg_.merges.size(); ++i) {
        const std::string & word = cfg_.merges[i];
        const char * sep = (!word.empty() && word.size() > 1) ? std::strchr(word.c_str() + 1, ' ') : nullptr;
        const std::string left_s = sep ? word.substr(0, size_t(sep - word.c_str())) : word;
        const std::string right_s = sep ? sep + 1 : "";
        auto & left = bpe_rank_strs_.emplace_back(left_s);
        auto & right = bpe_rank_strs_.emplace_back(right_s);
        bpe_ranks_.emplace(BpeRankKey(left, right), static_cast<int>(i));
    }
    piece_cache_.assign(cfg_.tokens.size(), {});
    for (size_t i = 0; i < cfg_.tokens.size(); ++i) {
        piece_cache_[i] = piece_for_token(static_cast<TokenId>(i));
    }
    // OPT-1/OPT-2 (L2): precompute parse-special token texts once,
    // longest first, bucketed by first byte.
    std::vector<std::pair<std::string, TokenId>> specials;
    for (size_t i = 0; i < cfg_.tokens.size(); ++i) {
        const TokenData & td = cfg_.tokens[i];
        if (td.text.empty()) continue;
        if (has_attr(td.attr, TokenAttr::Control) ||
            has_attr(td.attr, TokenAttr::UserDefined)) {
            specials.emplace_back(td.text, static_cast<TokenId>(i));
        }
    }
    std::sort(specials.begin(), specials.end(),
              [](const auto & a, const auto & b) { return a.first.size() > b.first.size(); });
    for (auto & sp : specials) {
        specials_by_first_byte_[static_cast<unsigned char>(sp.first[0])].push_back(std::move(sp));
    }
}

Vocab Vocab::from_metadata(const MetadataCapture & md) {
    VocabConfig cfg;
    cfg.tokenizer_model = md.get_string(gguf_keys::kTokenizerModel);
    cfg.tokenizer_pre = md.get_string(gguf_keys::kTokenizerPre);

    const std::string & model = cfg.tokenizer_model;
    if (model == "no_vocab" || model == "none" || model.empty()) {
        cfg.type = VocabType::None;
        const uint32_t n = md.get_u32(gguf_keys::kVocabSize, 0);
        cfg.tokens.assign(n, TokenData{});
        cfg.token_type_count = static_cast<int>(md.get_u32(gguf_keys::kTokenizerTokenTypeCount, 0));
        return Vocab(std::move(cfg));
    }

    if (model == "llama") {
        cfg.type = VocabType::Spm;
        cfg.bos_id = 1;
        cfg.eos_id = 2;
        cfg.unk_id = 0;
        cfg.add_space_prefix = true;
        cfg.add_bos = true;
        cfg.add_eos = false;
    } else if (model == "gpt2") {
        cfg.type = VocabType::Bpe;
        cfg.bos_id = 11;
        cfg.eos_id = 11;
    } else {
        throw std::runtime_error("Vocab: unsupported tokenizer model '" + model +
                                 "' (only the SPM and BPE session families are implemented)");
    }

    // Pre-tokenizer family (BPE only; SPM stays Default).
    if (cfg.type == VocabType::Bpe) {
        bool ignore_merges = false;
        cfg.pre_type = pre_type_from_string(cfg.tokenizer_pre, ignore_merges);
        cfg.ignore_merges = ignore_merges;
        switch (cfg.pre_type) {
            case PreType::DeepSeekLlm:
            case PreType::DeepSeekCoder:
            case PreType::Falcon:
            case PreType::DeepSeek3Llm:
            case PreType::Flint:
                throw std::runtime_error("Vocab: unsupported pre-tokenizer family for pre '" +
                                         cfg.tokenizer_pre + "' (session not implemented)");
            default:
                break;
        }
        cfg.merges = md.get_string_array(gguf_keys::kTokenizerMerges);
        if (cfg.merges.empty() && cfg.tokenizer_pre != "kimi-k2") {
            throw std::runtime_error("Vocab: BPE metadata has no merges array");
        }
    }

    cfg.token_type_count = static_cast<int>(md.get_u32(gguf_keys::kTokenizerTokenTypeCount, 0));

    // Shared scalar metadata (bool / signed ids), all optional in the file.
    const auto opt_id = [&](const char * key, TokenId def) -> TokenId {
        return md.has(key) ? static_cast<TokenId>(md.get_i64(key, def)) : def;
    };
    cfg.bos_id = opt_id(gguf_keys::kTokenizerBosId, cfg.bos_id);
    cfg.eos_id = opt_id(gguf_keys::kTokenizerEosId, cfg.eos_id);
    cfg.eot_id = opt_id(gguf_keys::kTokenizerEotId, kNoToken);
    cfg.eom_id = opt_id(gguf_keys::kTokenizerEomId, kNoToken);
    cfg.unk_id = opt_id(gguf_keys::kTokenizerUnkId, cfg.unk_id);
    cfg.sep_id = opt_id(gguf_keys::kTokenizerSepId, kNoToken);
    cfg.pad_id = opt_id(gguf_keys::kTokenizerPadId, kNoToken);
    cfg.cls_id = opt_id(gguf_keys::kTokenizerClsId, kNoToken);
    cfg.mask_id = opt_id(gguf_keys::kTokenizerMaskId, kNoToken);
    cfg.prefix_id = opt_id(gguf_keys::kTokenizerPrefixId, kNoToken);
    cfg.suffix_id = opt_id(gguf_keys::kTokenizerSuffixId, kNoToken);
    cfg.middle_id = opt_id(gguf_keys::kTokenizerMiddleId, kNoToken);
    cfg.fim_pre_id = opt_id(gguf_keys::kTokenizerFimPreId, kNoToken);
    cfg.fim_suf_id = opt_id(gguf_keys::kTokenizerFimSufId, kNoToken);
    cfg.fim_mid_id = opt_id(gguf_keys::kTokenizerFimMidId, kNoToken);
    cfg.fim_pad_id = opt_id(gguf_keys::kTokenizerFimPadId, kNoToken);
    cfg.fim_rep_id = opt_id(gguf_keys::kTokenizerFimRepId, kNoToken);
    cfg.fim_sep_id = opt_id(gguf_keys::kTokenizerFimSepId, kNoToken);

    cfg.add_bos = md.get_bool(gguf_keys::kTokenizerAddBos, cfg.add_bos);
    cfg.add_eos = md.get_bool(gguf_keys::kTokenizerAddEos, cfg.add_eos);
    cfg.add_sep = md.get_bool(gguf_keys::kTokenizerAddSep, false);
    cfg.dna_auto_tags = md.get_bool(gguf_keys::kTokenizerDnaAutoTags, false);
    cfg.add_space_prefix = md.get_bool(gguf_keys::kTokenizerAddSpacePrefix, cfg.add_space_prefix);
    cfg.remove_extra_whitespaces = md.get_bool(gguf_keys::kTokenizerRemoveExtraWhitespaces, false);
    cfg.clean_spaces = md.get_bool(gguf_keys::kTokenizerCleanSpaces, false);

    cfg.normalizer.nfc = md.get_bool(gguf_keys::kTokenizerNormalizerNfc, false);
    cfg.normalizer.lowercase = md.get_bool(gguf_keys::kTokenizerNormalizerLowercase, true);
    cfg.normalizer.strip_accents = md.get_bool(gguf_keys::kTokenizerNormalizerStripAccents, true);

    cfg.metaspace_prepend_scheme = static_cast<MetaspacePrependScheme>(
        md.get_i64(gguf_keys::kTokenizerMetaspacePrependScheme, 0));

    // Suppress tokens (signed i32 array).
    for (int32_t v : md.get_i32_array(gguf_keys::kTokenizerSuppressTokens)) {
        cfg.suppress_tokens.push_back(v);
    }

    // Precompiled charmap bytes are captured verbatim (i8 or u8 arrays).
    {
        std::vector<uint8_t> bytes = md.get_u8_array(gguf_keys::kTokenizerPrecompiledCharsmap);
        cfg.precompiled_charsmap.assign(bytes.begin(), bytes.end());
    }

    // Token list (required), scores (f32 or i32), token types (i32).
    const std::vector<std::string> words = md.get_string_array(gguf_keys::kTokenizerTokens);
    if (words.empty()) {
        throw std::runtime_error("Vocab: metadata has no token list");
    }
    const uint32_t n_tokens = static_cast<uint32_t>(words.size());

    std::vector<float> scores;
    if (md.has(gguf_keys::kTokenizerScores)) {
        scores = md.get_f32_array(gguf_keys::kTokenizerScores);
        if (scores.size() < n_tokens) {
            throw std::runtime_error("Vocab: scores array shorter than token list");
        }
    }
    std::vector<int32_t> toktypes;
    if (md.has(gguf_keys::kTokenizerTokenType)) {
        toktypes = md.get_i32_array(gguf_keys::kTokenizerTokenType);
        if (toktypes.size() < n_tokens) {
            throw std::runtime_error("Vocab: token_type array shorter than token list");
        }
    }

    cfg.tokens.resize(n_tokens);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        TokenData & td = cfg.tokens[i];
        td.text = words[i].empty() ? ("[EMPTY_" + std::to_string(i) + "]") : words[i];
        td.score = scores.empty() ? 0.0f : scores[i];
        td.attr = toktypes.empty() ? TokenAttr::Normal : attr_from_token_type(toktypes[i]);
    }

    return Vocab(std::move(cfg));
}

const TokenData & Vocab::token_data(TokenId id) const {
    if (id < 0 || static_cast<uint32_t>(id) >= cfg_.tokens.size()) {
        throw std::out_of_range("Vocab: token id out of range");
    }
    return cfg_.tokens[static_cast<size_t>(id)];
}

const std::string & Vocab::token_text(TokenId id) const { return token_data(id).text; }
float Vocab::token_score(TokenId id) const { return token_data(id).score; }
TokenAttr Vocab::token_attr(TokenId id) const { return token_data(id).attr; }

bool Vocab::is_normal(TokenId id) const { return has_attr(token_attr(id), TokenAttr::Normal); }
bool Vocab::is_unknown(TokenId id) const { return has_attr(token_attr(id), TokenAttr::Unknown); }
bool Vocab::is_control(TokenId id) const { return has_attr(token_attr(id), TokenAttr::Control); }
bool Vocab::is_byte(TokenId id) const { return has_attr(token_attr(id), TokenAttr::Byte); }
bool Vocab::is_user_defined(TokenId id) const { return has_attr(token_attr(id), TokenAttr::UserDefined); }
bool Vocab::is_unused(TokenId id) const { return has_attr(token_attr(id), TokenAttr::Unused); }
bool Vocab::is_eog(TokenId id) const {
    return id == cfg_.eos_id || id == cfg_.eot_id || id == cfg_.eom_id;
}

uint8_t Vocab::token_to_byte(TokenId id) const {
    const std::string & t = token_text(id);
    if (t.size() == 6 && t[0] == '<' && t[1] == '0' && t[2] == 'x' && t[5] == '>' &&
        std::isxdigit(static_cast<unsigned char>(t[3])) && std::isxdigit(static_cast<unsigned char>(t[4]))) {
        char buf[3] = { t[3], t[4], '\0' };
        return static_cast<uint8_t>(std::strtol(buf, nullptr, 16));
    }
    return 0;
}

TokenId Vocab::byte_to_token(uint8_t ch) const {
    if (cfg_.type == VocabType::Bpe) {
        return text_to_token(text::byte_to_utf8(ch));
    }
    static const char * hex = "0123456789ABCDEF";
    const char buf[7] = { '<', '0', 'x', hex[ch >> 4], hex[ch & 15], '>', '\0' };
    TokenId id = text_to_token(buf);
    if (id != kNoToken) return id;
    return text_to_token(std::string(1, static_cast<char>(ch)));
}

TokenId Vocab::text_to_token(const std::string & text) const {
    auto it = token_to_id_.find(text);
    return it == token_to_id_.end() ? kNoToken : it->second;
}

std::string Vocab::piece_for_token(TokenId id) const {
    const TokenData & td = token_data(id);
    if (has_attr(td.attr, TokenAttr::Byte)) {
        return std::string(1, static_cast<char>(token_to_byte(id)));
    }
    if (cfg_.type == VocabType::Bpe && has_attr(td.attr, TokenAttr::Normal)) {
        // Byte-decode: each code point of the stored token maps back to
        // one original byte through the byte-encoding map.
        std::string decoded;
        decoded.reserve(td.text.size());
        for (uint32_t cpt : text::codepoints_from_utf8(td.text)) {
            try {
                decoded += static_cast<char>(text::codepoint_to_byte(cpt));
            } catch (const std::out_of_range &) {
                decoded += text::codepoint_to_utf8(cpt);
            }
        }
        return decoded;
    }
    if (cfg_.type == VocabType::Spm) {
        std::string result = td.text;
        replace_all(result, kEscapedSpace, " ");
        return result;
    }
    return td.text;
}

const std::string & Vocab::token_to_piece(TokenId token) const {
    if (token < 0 || static_cast<uint32_t>(token) >= piece_cache_.size()) {
        throw std::out_of_range("Vocab: token id out of range");
    }
    return piece_cache_[static_cast<size_t>(token)];
}

int Vocab::find_bpe_rank(std::string_view left, std::string_view right) const {
    auto it = bpe_ranks_.find(BpeRankKey(left, right));
    return it == bpe_ranks_.end() ? -1 : it->second;
}

std::vector<std::string> Vocab::get_bpe_merges() const { return cfg_.merges; }

// ---------------------------------------------------------------------------
// SPM session: score-priority bigram merging over UTF-8 symbols, then
// re-segmentation of merged pieces that never became vocabulary tokens
// into byte tokens.
// ---------------------------------------------------------------------------
void Vocab::tokenize_spm(const std::string & text, std::vector<TokenId> & output) const {
    std::vector<Symbol> symbols;
    std::map<std::string, std::pair<int, int>> rev_merge;
    using Queue = std::priority_queue<SpmBigram, std::vector<SpmBigram>, SpmBigram::Comparator>;
    Queue work_queue;

    const auto try_add_bigram = [&](int left, int right) {
        if (left < 0 || right < 0) return;
        const std::string joined(symbols[static_cast<size_t>(left)].text,
                                 symbols[static_cast<size_t>(left)].n + symbols[static_cast<size_t>(right)].n);
        const TokenId token = text_to_token(joined);
        if (token == kNoToken) return;
        SpmBigram bigram;
        bigram.left = left;
        bigram.right = right;
        bigram.score = token_data(token).score;
        bigram.size = joined.size();
        work_queue.push(bigram);
        rev_merge[joined] = { left, right };
    };

    // OPT-3 (L2): symbol count is bounded by byte length; reserve once.
    symbols.reserve(text.size());
    int index = 0;
    size_t offs = 0;
    while (offs < text.size()) {
        Symbol sym;
        const size_t len = text::len_utf8(text[offs]);
        sym.text = text.c_str() + offs;
        sym.n = std::min(len, text.size() - offs);
        offs += sym.n;
        sym.prev = index - 1;
        sym.next = (offs == text.size()) ? -1 : index + 1;
        ++index;
        symbols.push_back(sym);
    }
    for (int i = 1; i < static_cast<int>(symbols.size()); ++i) {
        try_add_bigram(i - 1, i);
    }
    while (!work_queue.empty()) {
        const SpmBigram bigram = work_queue.top();
        work_queue.pop();
        Symbol & left_sym = symbols[static_cast<size_t>(bigram.left)];
        Symbol & right_sym = symbols[static_cast<size_t>(bigram.right)];
        if (left_sym.n == 0 || right_sym.n == 0 || left_sym.n + right_sym.n != bigram.size) {
            continue;
        }
        left_sym.n += right_sym.n;
        right_sym.n = 0;
        left_sym.next = right_sym.next;
        if (right_sym.next >= 0) {
            symbols[static_cast<size_t>(right_sym.next)].prev = bigram.left;
        }
        try_add_bigram(left_sym.prev, bigram.left);
        try_add_bigram(bigram.left, left_sym.next);
    }

    // Re-segment (iterative; merges of a long token can be deep).
    for (int i = 0; i != -1; i = symbols[static_cast<size_t>(i)].next) {
        std::vector<const Symbol *> todo = { &symbols[static_cast<size_t>(i)] };
        while (!todo.empty()) {
            const Symbol * cur = todo.back();
            todo.pop_back();
            const std::string piece(cur->text, cur->n);
            const TokenId token = text_to_token(piece);
            if (token != kNoToken) {
                output.push_back(token);
                continue;
            }
            auto it = rev_merge.find(piece);
            if (it == rev_merge.end()) {
                for (size_t j = 0; j < cur->n; ++j) {
                    const TokenId byte_id = byte_to_token(static_cast<uint8_t>(cur->text[j]));
                    if (byte_id != kNoToken) output.push_back(byte_id);
                }
                continue;
            }
            todo.push_back(&symbols[static_cast<size_t>(it->second.second)]);
            todo.push_back(&symbols[static_cast<size_t>(it->second.first)]);
        }
    }
}

// ---------------------------------------------------------------------------
// BPE session: regex pre-split, then rank-priority bigram merging per word.
// ---------------------------------------------------------------------------
std::vector<std::string> Vocab::bpe_regex_exprs() const {
    switch (cfg_.pre_type) {
        case PreType::Gpt2:
            return { "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)" };
        case PreType::Llama3:
            return { "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+" };
        case PreType::Qwen2:
            return { "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+" };
        case PreType::Qwen35:
            return { "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+" };
        case PreType::Whitespace:
            return { "\\S+" };
        case PreType::Default:
        default:
            return {
                "[\\p{P}\\$\\+<=>\\^~\\|]+",
                "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)",
                "\\p{N}+",
                "[0-9][0-9][0-9]",
            };
    }
}

void Vocab::tokenize_bpe(const std::string & text, std::vector<TokenId> & output) const {
    const std::vector<std::string> regex_exprs = bpe_regex_exprs();
    const std::vector<std::string> word_collection = text::regex_split(text, regex_exprs, cfg_.byte_encode);

    std::vector<Symbol> symbols_final;
    std::vector<Symbol> symbols;
    int final_prev_index = -1;

    using Queue = std::priority_queue<BpeBigram, std::vector<BpeBigram>, BpeBigram::Comparator>;

    const auto add_new_bigram = [&](Queue & q, int left, int right) {
        if (left < 0 || right < 0) return;
        const int rank = find_bpe_rank(
            std::string_view(symbols[static_cast<size_t>(left)].text, symbols[static_cast<size_t>(left)].n),
            std::string_view(symbols[static_cast<size_t>(right)].text, symbols[static_cast<size_t>(right)].n));
        if (rank < 0) return;
        BpeBigram b;
        b.left = left;
        b.right = right;
        b.size = symbols[static_cast<size_t>(left)].n + symbols[static_cast<size_t>(right)].n;
        b.rank = rank;
        q.push(b);
    };

    for (const std::string & word : word_collection) {
        Queue work_queue;
        symbols.clear();
        // OPT-3 (L2): symbol count is bounded by byte length; reserve once.
        if (symbols.capacity() < word.size()) symbols.reserve(word.size());
        size_t offset = 0;

        if (cfg_.ignore_merges && text_to_token(word) != kNoToken) {
            symbols.push_back(Symbol{ -1, -1, word.c_str(), word.size() });
            offset = word.size();
        }

        int index = 0;
        while (offset < word.size()) {
            Symbol sym;
            sym.text = word.c_str() + offset;
            sym.n = std::min(word.size() - offset, text::len_utf8(word[offset]));
            offset += sym.n;
            sym.prev = index - 1;
            sym.next = (offset == word.size()) ? -1 : index + 1;
            ++index;
            symbols.push_back(sym);
        }
        for (int i = 1; i < static_cast<int>(symbols.size()); ++i) {
            add_new_bigram(work_queue, i - 1, i);
        }
        while (!work_queue.empty()) {
            const BpeBigram bigram = work_queue.top();
            work_queue.pop();
            Symbol & left_sym = symbols[static_cast<size_t>(bigram.left)];
            Symbol & right_sym = symbols[static_cast<size_t>(bigram.right)];
            if (left_sym.n == 0 || right_sym.n == 0 ||
                left_sym.n + right_sym.n != bigram.size) {
                continue;
            }
            left_sym.n += right_sym.n;
            right_sym.n = 0;
            left_sym.next = right_sym.next;
            if (right_sym.next >= 0) {
                symbols[static_cast<size_t>(right_sym.next)].prev = bigram.left;
            }
            add_new_bigram(work_queue, left_sym.prev, bigram.left);
            add_new_bigram(work_queue, bigram.left, left_sym.next);
        }
        for (const Symbol & sym : symbols) {
            if (sym.n == 0) continue;
            Symbol copy = sym;
            copy.prev = final_prev_index;
            copy.next = -1;
            if (final_prev_index != -1) {
                symbols_final[static_cast<size_t>(final_prev_index)].next =
                    static_cast<int>(symbols_final.size());
            }
            symbols_final.push_back(copy);
            final_prev_index = static_cast<int>(symbols_final.size()) - 1;
        }
        // Symbol text pointers reference strings inside word_collection,
        // which is fully built before this loop and outlives the call, so
        // the final resolution pass after the loop is safe.
    }

    for (const Symbol & sym : symbols_final) {
        if (sym.n == 0) continue;
        const std::string piece(sym.text, sym.n);
        const TokenId token = text_to_token(piece);
        if (token == kNoToken) {
            for (char c : piece) {
                TokenId byte_token = kNoToken;
                if (cfg_.byte_encode) {
                    byte_token = text_to_token(std::string(1, c));
                } else {
                    static const char * hexd = "0123456789ABCDEF";
                    const uint8_t ch = static_cast<uint8_t>(c);
                    const char buf[7] = { '<', '0', 'x', hexd[ch >> 4], hexd[ch & 15], '>', '\0' };
                    byte_token = text_to_token(buf);
                }
                if (byte_token != kNoToken) output.push_back(byte_token);
            }
        } else {
            output.push_back(token);
        }
    }
}

std::vector<TokenId> Vocab::tokenize(const std::string & text, bool add_special, bool parse_special) const {
    std::vector<TokenId> output;
    if (cfg_.type == VocabType::None) {
        return output;
    }

    // Partition into raw-text and special-token fragments.
    struct Fragment {
        bool is_token = false;
        std::string raw;
        TokenId token = kNoToken;
    };
    std::vector<Fragment> fragments;
    if (!text.empty()) {
        if (!parse_special) {
            fragments.push_back(Fragment{ false, text, kNoToken });
        } else {
            // OPT-2 (L2): only specials starting with the current byte can
            // match here (precomputed buckets; see init_indexes).
            size_t pos = 0;
            while (pos < text.size()) {
                bool matched = false;
                const auto & bucket = specials_by_first_byte_[static_cast<unsigned char>(text[pos])];
                for (const auto & [sp_text, sp_id] : bucket) {
                    if (text.compare(pos, sp_text.size(), sp_text) == 0) {
                        fragments.push_back(Fragment{ true, {}, sp_id });
                        pos += sp_text.size();
                        matched = true;
                        break;
                    }
                }
                if (!matched) {
                    // Accumulate one raw byte position; merge with the
                    // previous raw fragment when contiguous.
                    if (!fragments.empty() && !fragments.back().is_token) {
                        fragments.back().raw += text[pos];
                    } else {
                        fragments.push_back(Fragment{ false, std::string(1, text[pos]), kNoToken });
                    }
                    ++pos;
                }
            }
        }
    }

    if (cfg_.type == VocabType::Spm) {
        const bool prepend_first = cfg_.metaspace_prepend_scheme == MetaspacePrependScheme::First;
        bool prepend_space = cfg_.add_space_prefix;
        if (add_special && cfg_.add_bos && cfg_.bos_id != kNoToken) {
            output.push_back(cfg_.bos_id);
        }
        bool first_fragment = true;
        for (const Fragment & frag : fragments) {
            if (!frag.is_token) {
                std::string t = frag.raw;
                replace_all(t, " ", kEscapedSpace);
                if (prepend_space && (!prepend_first || first_fragment) &&
                    t.rfind(kEscapedSpace, 0) != 0) {
                    t.insert(0, kEscapedSpace);
                }
                tokenize_spm(t, output);
                prepend_space = false;
            } else {
                output.push_back(frag.token);
                prepend_space = cfg_.add_space_prefix && !prepend_first;
            }
            first_fragment = false;
        }
        if (add_special && cfg_.add_eos && cfg_.eos_id != kNoToken) {
            output.push_back(cfg_.eos_id);
        }
        return output;
    }

    // BPE
    if (add_special && cfg_.add_bos && cfg_.bos_id != kNoToken) {
        output.push_back(cfg_.bos_id);
    }
    for (const Fragment & frag : fragments) {
        if (!frag.is_token) {
            tokenize_bpe(frag.raw, output);
        } else {
            output.push_back(frag.token);
        }
    }
    if (add_special && cfg_.add_eos && cfg_.eos_id != kNoToken) {
        output.push_back(cfg_.eos_id);
    }
    return output;
}

int32_t Vocab::tokenize(const char * text, int32_t text_len, TokenId * tokens, int32_t n_tokens_max,
                        bool add_special, bool parse_special) const {
    if (!tokens || n_tokens_max <= 0) return 0;
    const std::string s(text ? text : "", text_len > 0 ? static_cast<size_t>(text_len) : 0);
    const std::vector<TokenId> ids = tokenize(s, add_special, parse_special);
    const int32_t n = std::min<int32_t>(static_cast<int32_t>(ids.size()), n_tokens_max);
    for (int32_t i = 0; i < n; ++i) tokens[i] = ids[static_cast<size_t>(i)];
    return n;
}

std::string Vocab::detokenize(const std::vector<TokenId> & tokens, bool special) const {
    std::string result;
    bool remove_space = cfg_.add_space_prefix;
    if (!special && cfg_.add_bos && !tokens.empty() && tokens[0] == cfg_.bos_id) {
        remove_space = false;
    }
    bool first = true;
    for (TokenId id : tokens) {
        if (id < 0 || static_cast<uint32_t>(id) >= cfg_.tokens.size()) continue;
        const TokenData & td = cfg_.tokens[static_cast<size_t>(id)];
        if (!special && has_attr(td.attr, TokenAttr::Control)) {
            continue;
        }
        bool is_special_piece = has_attr(td.attr, TokenAttr::Control) && special;
        std::string piece = is_special_piece ? td.text : token_to_piece(id);
        if (first && remove_space && !piece.empty() && piece[0] == ' ') {
            piece.erase(piece.begin());
        }
        result += piece;
        first = false;
        remove_space = false;
    }
    return result;
}

} // namespace quant
