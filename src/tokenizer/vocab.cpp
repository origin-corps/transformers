// Change notice: ported from the pinned reference implementation (4f96610e),
// vocabulary core (SPM + BPE + WPM + UGM + RWKV + PLaMo2/3 sessions, plus
// the BPE-family HybridDNA and Whitespace sessions). Identifiers renamed
// to the quant namespace. Deviations, all deliberate and documented at
// the site: byte_to_token returns kNoToken instead of throwing on a
// missing byte token; detokenize keeps the upstream leading-space strip
// rule but does not implement the lstrip/rstrip per-token piece variants
// or the clean_spaces post-pass punctuation fixes; a missing configured
// unk id drops the would-be unknown token instead of emitting kNoToken;
// upstream's RWKV no-progress hang (prefix path with no terminal token)
// emits unk and advances one byte; UGM metaspace_prepend_scheme is
// ignored exactly as upstream (honoring it is tracked in
// docs/engine-todo-census.md, ledger L8-0564);
// the HybridDNA reserved-marker suffix is stripped from detokenized
// pieces only, not from stored token text (see vocab.h).

#include "quant/vocab.h"
#include "quant/text_unicode.h"
#include "quant/text_utf8.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cfloat>
#include <limits>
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

// --- compact byte trie (left-child/right-sibling, root at index 0) ---
// Mirrors upstream naive_trie insert/traverse semantics (last insert wins
// at a terminal) on one flat node vector instead of a std::map per node.
using ByteTrie = std::vector<ByteTrieNode>;

void trie_init(ByteTrie & trie) {
    trie.clear();
    trie.push_back(ByteTrieNode{});
}

int32_t trie_child(const ByteTrie & trie, int32_t node, uint8_t byte) {
    if (node < 0 || static_cast<size_t>(node) >= trie.size()) return -1;
    for (int32_t cur = trie[static_cast<size_t>(node)].first_child; cur >= 0;
         cur = trie[static_cast<size_t>(cur)].next_sibling) {
        if (trie[static_cast<size_t>(cur)].byte == byte) return cur;
    }
    return -1;
}

void trie_insert(ByteTrie & trie, std::string_view key, TokenId value) {
    if (trie.empty()) trie_init(trie);
    int32_t node = 0;
    for (char ch : key) {
        const uint8_t byte = static_cast<uint8_t>(ch);
        int32_t child = trie_child(trie, node, byte);
        if (child < 0) {
            child = static_cast<int32_t>(trie.size());
            ByteTrieNode fresh;
            fresh.byte = byte;
            fresh.next_sibling = trie[static_cast<size_t>(node)].first_child;
            trie.push_back(fresh);
            trie[static_cast<size_t>(node)].first_child = child;
        }
        node = child;
    }
    trie[static_cast<size_t>(node)].value = value;
}

// Longest *path* length (not longest terminal), mirroring upstream
// naive_trie::get_longest_prefix, which the UGM normalizer uses. The
// distinction only affects chunking ahead of the precompiled-charmap
// check; output bytes are identical for terminal tokens.
size_t trie_longest_prefix_len(const ByteTrie & trie, std::string_view key) {
    size_t len = 0;
    int32_t node = 0;
    while (len < key.size()) {
        const int32_t child = trie_child(trie, node, static_cast<uint8_t>(key[len]));
        if (child < 0) break;
        node = child;
        ++len;
    }
    return len;
}

bool is_chinese_cpt(uint32_t cpt) {
    return (cpt >= 0x04E00 && cpt <= 0x09FFF) || (cpt >= 0x03400 && cpt <= 0x04DBF) ||
           (cpt >= 0x20000 && cpt <= 0x2A6DF) || (cpt >= 0x2B700 && cpt <= 0x2B73F) ||
           (cpt >= 0x2B740 && cpt <= 0x2B81F) || (cpt >= 0x2B920 && cpt <= 0x2CEAF) ||
           (cpt >= 0x0F900 && cpt <= 0x0FAFF) || (cpt >= 0x2F800 && cpt <= 0x2FA1F);
}

// RWKV token unescape: \t \n \r, \xHH, and \c -> c for any other c.
// Hex digits accept both cases (upstream arithmetic only handles
// lowercase correctly); valid lowercase escapes decode identically.
std::string unescape_rwkv_token(std::string_view escaped) {
    std::string output;
    output.reserve(escaped.size());
    bool escaping = false;
    int hex_remaining = 0;
    uint8_t hex_acc = 0;
    const auto hex_val = [](char c) -> uint8_t {
        if (c >= '0' && c <= '9') return static_cast<uint8_t>(c - '0');
        if (c >= 'a' && c <= 'f') return static_cast<uint8_t>(c - 'a' + 10);
        if (c >= 'A' && c <= 'F') return static_cast<uint8_t>(c - 'A' + 10);
        return static_cast<uint8_t>(c);
    };
    for (char c : escaped) {
        if (hex_remaining != 0) {
            hex_acc = static_cast<uint8_t>((hex_acc << 4) + hex_val(c));
            if (--hex_remaining == 0) {
                output.push_back(static_cast<char>(hex_acc));
                hex_acc = 0;
            }
            continue;
        }
        if (escaping) {
            if (c == 't') output.push_back('\t');
            else if (c == 'n') output.push_back('\n');
            else if (c == 'r') output.push_back('\r');
            else if (c == 'x') hex_remaining = 2;
            else output.push_back(c);
            escaping = false;
            continue;
        }
        if (c == '\\') {
            escaping = true;
            continue;
        }
        output.push_back(c);
    }
    return output;
}

const std::string kDnaKmerMarker = "\xEE\x80\x80"; // U+E000 reserved suffix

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
    // Session-specific indexes, built once here (upstream builds the
    // equivalent tokenizer objects in init_tokenizer after token load).
    if (cfg_.type == VocabType::Ugm) {
        float min_score = FLT_MAX;
        trie_init(ugm_trie_);
        trie_init(ugm_user_trie_);
        for (size_t i = 0; i < cfg_.tokens.size(); ++i) {
            const TokenData & td = cfg_.tokens[i];
            const TokenId id = static_cast<TokenId>(i);
            if (has_attr(td.attr, TokenAttr::Normal)) {
                min_score = std::min(min_score, td.score);
            }
            if (has_attr(td.attr, TokenAttr::Normal) || has_attr(td.attr, TokenAttr::UserDefined) ||
                has_attr(td.attr, TokenAttr::Unused)) {
                trie_insert(ugm_trie_, td.text, id);
            }
            if (has_attr(td.attr, TokenAttr::UserDefined)) {
                trie_insert(ugm_user_trie_, td.text, id);
            }
        }
        ugm_unknown_score_ = min_score - 10.0f;
        // Decode the precompiled charmap once. Entries are little-endian
        // u32s (upstream reinterpret_casts the host bytes and byte-swaps
        // on big-endian hosts); manual LE decode is endian-safe and
        // avoids aliasing UB.
        ugm_xcda_.clear();
        ugm_replacements_.clear();
        if (!cfg_.precompiled_charsmap.empty()) {
            const std::vector<char> & cm = cfg_.precompiled_charsmap;
            if (cm.size() < sizeof(uint32_t)) {
                throw std::runtime_error("precompiled_charsmap too small for xcda_blob_size header!");
            }
            const auto le32 = [&](size_t off) -> uint32_t {
                return static_cast<uint32_t>(static_cast<unsigned char>(cm[off])) |
                       (static_cast<uint32_t>(static_cast<unsigned char>(cm[off + 1])) << 8) |
                       (static_cast<uint32_t>(static_cast<unsigned char>(cm[off + 2])) << 16) |
                       (static_cast<uint32_t>(static_cast<unsigned char>(cm[off + 3])) << 24);
            };
            const uint32_t blob_size = le32(0);
            if (static_cast<size_t>(blob_size) + sizeof(uint32_t) >= cm.size()) {
                throw std::runtime_error("Index out of array bounds in precompiled charsmap!");
            }
            const size_t n_entries = blob_size / sizeof(uint32_t);
            ugm_xcda_.reserve(n_entries);
            for (size_t i = 0; i < n_entries; ++i) {
                ugm_xcda_.push_back(le32(sizeof(uint32_t) + i * sizeof(uint32_t)));
            }
            const size_t repl_off = sizeof(uint32_t) + blob_size;
            ugm_replacements_.assign(cm.begin() + static_cast<ptrdiff_t>(repl_off), cm.end());
        }
    } else if (cfg_.type == VocabType::Rwkv) {
        trie_init(rwkv_trie_);
        for (size_t i = 0; i < cfg_.tokens.size(); ++i) {
            trie_insert(rwkv_trie_, unescape_rwkv_token(cfg_.tokens[i].text),
                        static_cast<TokenId>(i));
        }
    } else if (cfg_.type == VocabType::Plamo2 || cfg_.type == VocabType::Plamo3) {
        plamo_bytes_.fill(kNoToken);
        plamo_max_cpt_len_ = 0;
        for (size_t i = 0; i < cfg_.tokens.size(); ++i) {
            const TokenData & td = cfg_.tokens[i];
            const TokenId id = static_cast<TokenId>(i);
            if (has_attr(td.attr, TokenAttr::Byte)) {
                if (td.text.size() == 6 && td.text.compare(0, 3, "<0x") == 0 && td.text.back() == '>' &&
                    std::isxdigit(static_cast<unsigned char>(td.text[3])) &&
                    std::isxdigit(static_cast<unsigned char>(td.text[4]))) {
                    const int byte_val = static_cast<int>(std::strtol(td.text.substr(3, 2).c_str(), nullptr, 16));
                    if (byte_val >= 0 && byte_val < 256) plamo_bytes_[static_cast<size_t>(byte_val)] = id;
                }
                continue;
            }
            const int n_cpts = static_cast<int>(text::codepoints_from_utf8(td.text).size());
            plamo_max_cpt_len_ = std::max(plamo_max_cpt_len_, n_cpts);
        }
        for (int b = 0; b < 256; ++b) {
            if (plamo_bytes_[static_cast<size_t>(b)] == kNoToken) {
                throw std::runtime_error("Vocab: PLaMo byte token for byte " + std::to_string(b) +
                                         " is not set");
            }
        }
    }
    if (cfg_.type == VocabType::Bpe && cfg_.tokenizer_model == "hybriddna") {
        dna_oov_id_ = text_to_token("<oov>");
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

    // Model defaults below mirror the pinned reference load() defaults;
    // shared metadata keys read afterwards override them when present.
    if (model == "llama") {
        cfg.type = VocabType::Spm;
        cfg.bos_id = 1;
        cfg.eos_id = 2;
        cfg.unk_id = 0;
        cfg.add_space_prefix = true;
        cfg.add_bos = true;
        cfg.add_eos = false;
    } else if (model == "bert") {
        cfg.type = VocabType::Wpm;
        cfg.bos_id = 101;
        cfg.eos_id = kNoToken;
        cfg.unk_id = 100;
        cfg.sep_id = 102;
        cfg.pad_id = 0;
        cfg.mask_id = 103;
        cfg.add_space_prefix = false;
        cfg.clean_spaces = true;
        cfg.add_bos = true;
        cfg.add_eos = false;
        cfg.add_sep = true;
    } else if (model == "gpt2" || model == "hybriddna" || model == "whitespace") {
        // HybridDNA / Whitespace are BPE-family sessions selected by
        // tokenizer_model at tokenize time (upstream dispatch).
        cfg.type = VocabType::Bpe;
        cfg.bos_id = 11;
        cfg.eos_id = 11;
        cfg.escape_whitespaces = false;
    } else if (model == "t5") {
        cfg.type = VocabType::Ugm;
        cfg.bos_id = kNoToken;
        cfg.eos_id = 1;
        cfg.unk_id = 2;
        cfg.pad_id = 0;
        cfg.add_bos = false;
        cfg.add_eos = true;
    } else if (model == "rwkv") {
        cfg.type = VocabType::Rwkv;
        cfg.bos_id = kNoToken;
        cfg.eos_id = kNoToken;
        cfg.unk_id = kNoToken;
        cfg.sep_id = kNoToken;
        cfg.pad_id = kNoToken;
        cfg.add_space_prefix = false;
        cfg.clean_spaces = false;
        cfg.add_bos = false;
        cfg.add_eos = false;
    } else if (model == "plamo2" || model == "plamo3") {
        cfg.type = (model == "plamo2") ? VocabType::Plamo2 : VocabType::Plamo3;
        cfg.bos_id = 1;
        cfg.eos_id = 2;
        cfg.unk_id = 0;
        cfg.pad_id = 3;
        // add_bos/add_eos stay false unless the file says otherwise
        // (upstream load defaults for this family).
    } else {
        throw std::runtime_error("Vocab: unsupported tokenizer model '" + model +
                                 "' (implemented: llama, bert, gpt2, hybriddna, whitespace, t5, rwkv, plamo2, plamo3)");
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
        // Upstream BPE tokenizer construction disables byte encoding for
        // the whitespace pre-tokenizer (raw UTF-8 tokens, <0xXX> fallback).
        if (cfg.pre_type == PreType::Whitespace) {
            cfg.byte_encode = false;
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
    // Family defaults above (bert sep/pad/mask, t5/plamo pad) survive
    // when the file carries no explicit id for them.
    cfg.sep_id = opt_id(gguf_keys::kTokenizerSepId, cfg.sep_id);
    cfg.pad_id = opt_id(gguf_keys::kTokenizerPadId, cfg.pad_id);
    cfg.cls_id = opt_id(gguf_keys::kTokenizerClsId, kNoToken);
    cfg.mask_id = opt_id(gguf_keys::kTokenizerMaskId, cfg.mask_id);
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
    cfg.add_sep = md.get_bool(gguf_keys::kTokenizerAddSep, cfg.add_sep);
    cfg.dna_auto_tags = md.get_bool(gguf_keys::kTokenizerDnaAutoTags, false);
    cfg.add_space_prefix = md.get_bool(gguf_keys::kTokenizerAddSpacePrefix, cfg.add_space_prefix);
    cfg.remove_extra_whitespaces = md.get_bool(gguf_keys::kTokenizerRemoveExtraWhitespaces, false);
    cfg.clean_spaces = md.get_bool(gguf_keys::kTokenizerCleanSpaces, cfg.clean_spaces);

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
    // Upstream: WPM and BPE use the byte-level UTF-8 map; SPM/UGM/PLaMo
    // use <0xXX> tokens. RWKV aborts upstream; the <0xXX>/char fallback
    // below is the Fusion no-throw deviation (see file header).
    if (cfg_.type == VocabType::Bpe || cfg_.type == VocabType::Wpm) {
        return text_to_token(text::byte_to_utf8(ch));
    }
    static const char * hex = "0123456789ABCDEF";
    const char buf[7] = { '<', '0', 'x', hex[ch >> 4], hex[ch & 15], '>', '\0' };
    TokenId id = text_to_token(buf);
    if (id != kNoToken) return id;
    return text_to_token(std::string(1, static_cast<char>(ch)));
}

TokenId Vocab::text_to_token(const std::string & text) const {
    return text_to_token_view(text);
}

TokenId Vocab::text_to_token_view(std::string_view text) const {
    // Heterogeneous lookup via StrViewHash: substring searches in
    // WPM/PLaMo need no temporary std::string.
    auto it = token_to_id_.find(text);
    return it == token_to_id_.end() ? kNoToken : it->second;
}

std::string Vocab::piece_for_token(TokenId id) const {
    const TokenData & td = token_data(id);
    // RWKV pieces are the escape-decoded token bytes for every attribute
    // (upstream token_to_piece RWKV case ignores attrs entirely).
    if (cfg_.type == VocabType::Rwkv) {
        return unescape_rwkv_token(td.text);
    }
    if (has_attr(td.attr, TokenAttr::Byte)) {
        // <0xXX> byte tokens (SPM/UGM/PLaMo) parse directly; a byte-mapped
        // BPE byte token decodes through the byte-encoding map instead of
        // token_to_byte's <0x..>-only parse (which would yield NUL).
        if (td.text.size() == 6 && td.text[1] == '0') {
            return std::string(1, static_cast<char>(token_to_byte(id)));
        }
        if (cfg_.type == VocabType::Bpe) {
            try {
                const auto cpts = text::codepoints_from_utf8(td.text);
                if (cpts.size() == 1) {
                    return std::string(1, static_cast<char>(text::codepoint_to_byte(cpts[0])));
                }
            } catch (const std::exception &) {
                // fall through to the <0x..> parse result below
            }
        }
        return std::string(1, static_cast<char>(token_to_byte(id)));
    }
    // HybridDNA k-mer tokens: stored text carries the reserved marker
    // suffix (kept in token_to_id_ so k-mers stay distinct from identical
    // base tokens); the detokenized piece strips the marker and, for
    // N-padded tail tokens, the trailing N pad (upstream load-time erase).
    std::string_view effective_text = td.text;
    std::string stripped_text;
    if (cfg_.type == VocabType::Bpe && cfg_.tokenizer_model == "hybriddna" &&
        dna_oov_id_ != kNoToken && id > dna_oov_id_ &&
        td.text.size() > kDnaKmerMarker.size() &&
        td.text.compare(td.text.size() - kDnaKmerMarker.size(), kDnaKmerMarker.size(),
                        kDnaKmerMarker) == 0) {
        stripped_text = td.text.substr(0, td.text.size() - kDnaKmerMarker.size());
        const size_t last_base = stripped_text.find_last_not_of('N');
        if (last_base != std::string::npos) {
            stripped_text.erase(last_base + 1);
        }
        effective_text = stripped_text;
    }
    if (cfg_.type == VocabType::Bpe && has_attr(td.attr, TokenAttr::Normal)) {
        if (cfg_.escape_whitespaces &&
            effective_text.find(kEscapedSpace) != std::string_view::npos) {
            std::string result(effective_text);
            replace_all(result, kEscapedSpace, " ");
            return result;
        }
        // Byte-decode: each code point of the stored token maps back to
        // one original byte through the byte-encoding map.
        std::string decoded;
        decoded.reserve(effective_text.size());
        const std::string effective_owned =
            (effective_text.data() == td.text.data()) ? std::string() : std::string(effective_text);
        const std::string & decode_input =
            (effective_text.data() == td.text.data()) ? td.text : effective_owned;
        for (uint32_t cpt : text::codepoints_from_utf8(decode_input)) {
            try {
                decoded += static_cast<char>(text::codepoint_to_byte(cpt));
            } catch (const std::out_of_range &) {
                decoded += text::codepoint_to_utf8(cpt);
            }
        }
        return decoded;
    }
    if (cfg_.type == VocabType::Spm || cfg_.type == VocabType::Wpm || cfg_.type == VocabType::Ugm) {
        // Upstream SPM/WPM/UGM piece rule: special/user-defined tokens
        // keep their stored text; normal tokens unescape the metaspace
        // marker. (Byte tokens were handled above.)
        if (has_attr(td.attr, TokenAttr::Unknown) || has_attr(td.attr, TokenAttr::Control) ||
            has_attr(td.attr, TokenAttr::UserDefined)) {
            return td.text;
        }
        std::string result = td.text;
        replace_all(result, kEscapedSpace, " ");
        return result;
    }
    // PLaMo normal/control tokens and any remaining attrs: stored text.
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

// ---------------------------------------------------------------------------
// WPM session ("bert"): normalize (NFD/accent strip/lowercase), split on
// whitespace and around punctuation/symbols/CJK characters, then greedy
// longest match per word against a phantom-prepended word, discarding the
// whole word to a single unk when any position fails to match.
// ---------------------------------------------------------------------------
void Vocab::tokenize_wpm(const std::string & text, std::vector<TokenId> & output) const {
    std::vector<uint32_t> cpts = text::codepoints_from_utf8(text);
    if (cfg_.normalizer.strip_accents) {
        cpts = text::normalize_nfd(cpts);
    }
    // Preprocess into words; mirrors upstream preprocess(), except that
    // separator code points (upstream asserts none occur) act as word
    // boundaries here instead of aborting.
    std::vector<std::string> words(1, "");
    for (uint32_t cpt : cpts) {
        const text::CodepointFlags flags = text::flags_from_codepoint(cpt);
        if (flags.is_whitespace() || flags.is_separator()) {
            if (words.back().size()) {
                words.emplace_back();
            }
            continue;
        }
        if (cpt == 0 || cpt == 0xFFFD || flags.is_control()) {
            continue;
        }
        if (cfg_.normalizer.strip_accents && flags.is_accent_mark()) {
            continue;
        }
        const std::string s = text::codepoint_to_utf8(
            cfg_.normalizer.lowercase ? text::to_lower_codepoint(cpt) : cpt);
        if (flags.is_punctuation() || (cpt < 0x7F && flags.is_symbol()) || is_chinese_cpt(cpt)) {
            if (words.back().size()) {
                words.emplace_back();
            }
            words.back() = s;
            words.emplace_back();
        } else {
            words.back() += s;
        }
    }
    if (!words.back().size()) {
        words.pop_back();
    }

    for (const std::string & word : words) {
        if (word.empty()) {
            continue;
        }
        const std::string word1 = kEscapedSpace + word;
        const size_t current_tokens = output.size();
        size_t i = 0;
        while (i < word1.size()) {
            bool match = false;
            const size_t max_len = std::min(word1.size() - i, static_cast<size_t>(max_token_len_));
            for (size_t len = max_len; len > 0; --len) {
                const TokenId id = text_to_token_view(std::string_view(word1).substr(i, len));
                if (id != kNoToken) {
                    output.push_back(id);
                    match = true;
                    i += len;
                    break;
                }
            }
            if (!match) {
                output.resize(current_tokens);
                break;
            }
        }
        if (output.size() == current_tokens && cfg_.unk_id != kNoToken) {
            output.push_back(cfg_.unk_id);
        }
    }
}

// ---------------------------------------------------------------------------
// UGM session ("t5"): SentencePiece normalization (optional NFC, then
// precompiled-charmap prefix replacement with escaped-space handling),
// then Viterbi over token scores with a penalized unknown fallback.
// metaspace_prepend_scheme is ignored, exactly as upstream.
// ---------------------------------------------------------------------------
Vocab::UgMNormChunk Vocab::ugm_normalize_prefix(const std::string & input, size_t offset) const {
    if (offset >= input.size()) {
        return { input.c_str() + input.size(), 0, 0 };
    }
    const size_t user_len =
        trie_longest_prefix_len(ugm_user_trie_, std::string_view(input).substr(offset));
    if (user_len > 0) {
        return { input.c_str() + offset, user_len, user_len };
    }
    if (!ugm_xcda_.empty()) {
        const auto packed_at = [&](size_t idx) -> uint32_t {
            if (idx >= ugm_xcda_.size()) {
                throw std::runtime_error("Index out of array bounds in XCDA array!");
            }
            return ugm_xcda_[idx];
        };
        const auto get_base = [&](size_t idx) -> uint32_t {
            const uint32_t packed = packed_at(idx);
            return (packed >> 10) << ((packed & (1U << 9)) >> 6);
        };
        const auto get_lcheck = [&](size_t idx) -> uint32_t {
            return packed_at(idx) & ((1U << 31) | 0xffU);
        };
        const auto get_leaf = [&](size_t idx) -> bool {
            return ((packed_at(idx) >> 8) & 1U) != 0;
        };
        const auto get_value = [&](size_t idx) -> uint32_t {
            return packed_at(idx) & ((1U << 31) - 1);
        };
        size_t longest_len = 0;
        size_t longest_off = 0;
        uint32_t node_index = get_base(0);
        for (size_t prefix = offset; prefix < input.size(); ++prefix) {
            const unsigned char c = static_cast<unsigned char>(input[prefix]);
            if (c == 0) {
                break;
            }
            node_index ^= c;
            if (get_lcheck(node_index) != c) {
                break;
            }
            const bool is_leaf = get_leaf(node_index);
            node_index ^= get_base(node_index);
            if (is_leaf) {
                longest_len = prefix - offset + 1;
                longest_off = get_value(node_index);
            }
        }
        if (longest_len > 0) {
            if (longest_off >= ugm_replacements_.size()) {
                throw std::runtime_error("Index out of array bounds in precompiled charsmap!");
            }
            const size_t nul = ugm_replacements_.find('\0', longest_off);
            if (nul == std::string::npos) {
                throw std::runtime_error("Unterminated string in precompiled charsmap!");
            }
            return { ugm_replacements_.c_str() + longest_off, nul - longest_off, longest_len };
        }
    }
    const text::Utf8ParseResult parse = text::parse_utf8_codepoint(input, offset);
    if (parse.status == text::Utf8ParseResult::Success && parse.bytes_consumed > 0) {
        return { input.c_str() + offset, parse.bytes_consumed, parse.bytes_consumed };
    }
    static const char kReplacementChar[] = "\xEF\xBF\xBD";
    return { kReplacementChar, 3, 1 };
}

void Vocab::ugm_normalize(const std::string & input, std::string * normalized) const {
    normalized->clear();
    normalized->reserve(input.size() * 3);
    const std::string space = cfg_.escape_whitespaces ? kEscapedSpace : " ";
    const bool shall_prepend_space = !cfg_.treat_whitespace_as_suffix && cfg_.add_space_prefix;
    const bool shall_append_space = cfg_.treat_whitespace_as_suffix && cfg_.add_space_prefix;
    const bool shall_merge_spaces = cfg_.remove_extra_whitespaces;
    bool is_space_prepended = false;
    bool processing_non_ws = false;
    size_t offset = 0;
    while (offset < input.size()) {
        const UgMNormChunk chunk = ugm_normalize_prefix(input, offset);
        for (size_t i = 0; i < chunk.len; ++i) {
            const char c = chunk.ptr[i];
            if (c != ' ') {
                if (!processing_non_ws) {
                    processing_non_ws = true;
                    if ((shall_prepend_space && !is_space_prepended) || shall_merge_spaces) {
                        normalized->append(space);
                        is_space_prepended = true;
                    }
                }
                normalized->push_back(c);
            } else {
                if (processing_non_ws) {
                    processing_non_ws = false;
                }
                if (!shall_merge_spaces) {
                    normalized->append(space);
                }
            }
        }
        if (chunk.consumed == 0) {
            break;
        }
        offset += chunk.consumed;
    }
    if (shall_append_space) {
        normalized->append(space);
    }
}

void Vocab::tokenize_ugm(const std::string & text, std::vector<TokenId> & output) const {
    std::string normalized;
    if (cfg_.normalizer.nfc) {
        try {
            std::string canonical;
            for (uint32_t cpt : text::normalize_nfc(text::codepoints_from_utf8(text))) {
                canonical += text::codepoint_to_utf8(cpt);
            }
            ugm_normalize(canonical, &normalized);
        } catch (const std::invalid_argument &) {
            ugm_normalize(text, &normalized);
        }
    } else {
        ugm_normalize(text, &normalized);
    }
    const size_t input_len = normalized.size();
    if (input_len == 0) {
        return;
    }
    const size_t output_size = output.size();
    struct Best {
        TokenId token = kNoToken;
        size_t offset = 0;
        double score = -DBL_MAX;
    };
    std::vector<Best> results(input_len + 1, Best{ cfg_.unk_id, 0, -DBL_MAX });
    results[0] = Best{ cfg_.unk_id, 0, 0.0 };
    for (size_t offset = 0; offset < input_len;) {
        const size_t n_units =
            std::min(text::len_utf8(normalized[offset]), input_len - offset);
        const Best current = results[offset];
        bool single_cpt_token = false;
        int32_t node = trie_child(ugm_trie_, 0, static_cast<uint8_t>(normalized[offset]));
        size_t prefix = offset + 1;
        while (node >= 0) {
            const TokenId token_id = ugm_trie_[static_cast<size_t>(node)].value;
            if (token_id != kNoToken) {
                if (prefix - offset == n_units) {
                    single_cpt_token = true;
                }
                const double score_value =
                    is_user_defined(token_id) ? 0.0 : static_cast<double>(token_score(token_id));
                const double challenger = current.score + score_value;
                Best & champ = results[prefix];
                if (challenger > champ.score) {
                    champ = Best{ token_id, offset, challenger };
                }
            }
            if (prefix >= input_len) {
                break;
            }
            node = trie_child(ugm_trie_, node, static_cast<uint8_t>(normalized[prefix++]));
        }
        if (!single_cpt_token) {
            const double challenger = current.score + static_cast<double>(ugm_unknown_score_);
            Best & champ = results[offset + n_units];
            if (challenger > champ.score) {
                champ = Best{ cfg_.unk_id, offset, challenger };
            }
        }
        offset += n_units;
    }
    bool prev_unknown = false;
    for (Best cur = results[input_len];; cur = results[cur.offset]) {
        const bool unknown_tok = cur.token == cfg_.unk_id && cfg_.unk_id != kNoToken;
        if (!(prev_unknown && unknown_tok) && cur.token != kNoToken) {
            output.push_back(cur.token);
        }
        if (cur.offset == 0) {
            break;
        }
        prev_unknown = unknown_tok;
    }
    std::reverse(output.begin() + static_cast<ptrdiff_t>(output_size), output.end());
}

// ---------------------------------------------------------------------------
// RWKV session: longest match over the escape-decoded token byte trie.
// ---------------------------------------------------------------------------
void Vocab::tokenize_rwkv(const std::string & text, std::vector<TokenId> & output) const {
    size_t pos = 0;
    while (pos < text.size()) {
        int32_t node = trie_child(rwkv_trie_, 0, static_cast<uint8_t>(text[pos]));
        if (node < 0) {
            if (cfg_.unk_id != kNoToken) {
                output.push_back(cfg_.unk_id);
            }
            ++pos;
            continue;
        }
        TokenId best_id = kNoToken;
        size_t best_len = 0;
        size_t p = pos;
        while (node >= 0) {
            const TokenId value = rwkv_trie_[static_cast<size_t>(node)].value;
            if (value != kNoToken) {
                best_id = value;
                best_len = p - pos + 1;
            }
            ++p;
            if (p >= text.size()) {
                break;
            }
            node = trie_child(rwkv_trie_, node, static_cast<uint8_t>(text[p]));
        }
        if (best_len == 0) {
            // Prefix path with no terminal token: upstream pushes token 0
            // and resets position to 0 (no progress). Emit unk instead.
            if (cfg_.unk_id != kNoToken) {
                output.push_back(cfg_.unk_id);
            }
            ++pos;
            continue;
        }
        output.push_back(best_id);
        pos += best_len;
    }
}

// ---------------------------------------------------------------------------
// PLaMo2/3 sessions. Simplification (documented equivalence): upstream
// flattens all token suffixes into a scored table and runs a right-to-left
// DP over it. Finite-score rows are exactly the real (non-byte) tokens, so
// the same DP is evaluated here by direct longest-first candidate lookup
// per code point, with upstream's sentinel unknown row (score -10^7 in
// round(score*10^4) units) evaluated last and strict-improvement updates
// (longest piece wins ties). PLaMo3 additionally pre-segments on
// <|plamo:...|> spans, repeated-character/space runs, and U+EE00 markers.
// ---------------------------------------------------------------------------
void Vocab::plamo_encode_cpts(const std::vector<uint32_t> & cpts,
                              std::vector<TokenId> & output) const {
    const size_t n = cpts.size();
    if (n == 0) {
        return;
    }
    const std::string utf8 = text::codepoints_to_utf8(cpts);
    std::vector<size_t> offsets(n + 1, 0);
    for (size_t i = 0; i < n; ++i) {
        offsets[i + 1] = offsets[i] + text::codepoint_to_utf8(cpts[i]).size();
    }
    struct Path {
        int len = 0;
        TokenId token = -1;
    };
    constexpr int64_t kInf = int64_t(1) << 60;
    std::vector<int64_t> dp(n + 1, kInf);
    std::vector<Path> path(n + 1);
    dp[n] = 0;
    for (int i = static_cast<int>(n) - 1; i >= 0; --i) {
        int64_t best = kInf;
        Path best_path{ 1, -1 };
        const int max_len = std::min(plamo_max_cpt_len_, static_cast<int>(n) - i);
        const size_t byte_start = offsets[static_cast<size_t>(i)];
        for (int len = max_len; len >= 1; --len) {
            const size_t end = i + static_cast<size_t>(len);
            const size_t byte_len = offsets[end] - byte_start;
            const TokenId id =
                text_to_token_view(std::string_view(utf8).substr(byte_start, byte_len));
            if (id == kNoToken) {
                continue;
            }
            if (has_attr(token_attr(id), TokenAttr::Byte)) {
                continue;
            }
            const float score = token_score(id);
            if (!std::isfinite(score)) {
                continue; // upstream maps non-finite scores to INVALID_SCORE rows
            }
            const int64_t table_score =
                static_cast<int64_t>(std::round(static_cast<double>(score) * 1e4));
            const int64_t cand = dp[end] - table_score;
            if (cand < best) {
                best = cand;
                best_path = Path{ len, id };
            }
        }
        const int64_t unknown_cand = dp[static_cast<size_t>(i) + 1] + 10000000;
        if (unknown_cand < best) {
            best = unknown_cand;
            best_path = Path{ 1, -1 };
        }
        dp[static_cast<size_t>(i)] = best;
        path[static_cast<size_t>(i)] = best_path;
    }
    size_t pos = 0;
    while (pos < n) {
        const Path step = path[pos];
        if (step.token >= 0) {
            output.push_back(step.token);
        } else {
            for (size_t b = offsets[pos]; b < offsets[pos + 1]; ++b) {
                output.push_back(plamo_bytes_[static_cast<unsigned char>(utf8[b])]);
            }
        }
        pos += step.len > 0 ? static_cast<size_t>(step.len) : 1;
    }
}

void Vocab::tokenize_plamo(const std::string & text, std::vector<TokenId> & output) const {
    std::vector<uint32_t> cpts = text::codepoints_from_utf8(text);
    if (cfg_.type == VocabType::Plamo2) {
        if (!cpts.empty() && cpts[0] == 0xFEFF) {
            cpts.erase(cpts.begin());
        }
        plamo_encode_cpts(cpts, output);
        return;
    }
    const size_t n = cpts.size();
    std::vector<bool> cut(n + 1, false);
    // Pass 1: <|plamo:...|> spans (body < 64 code points, no whitespace;
    // U+001C..U+001F count as whitespace here, as upstream).
    {
        static constexpr uint32_t prefix[] = { '<', '|', 'p', 'l', 'a', 'm', 'o', ':' };
        const size_t prefix_len = std::size(prefix);
        size_t i = 0;
        while (i + prefix_len <= n) {
            if (!std::equal(prefix, prefix + prefix_len, cpts.begin() + static_cast<ptrdiff_t>(i))) {
                ++i;
                continue;
            }
            size_t j = i + prefix_len;
            while (j < n && j - (i + prefix_len) < 64 && cpts[j] != '|' &&
                   (cpts[j] < 0x1C || cpts[j] > 0x1F) &&
                   !text::flags_from_codepoint(cpts[j]).is_whitespace()) {
                ++j;
            }
            if (j + 1 < n && cpts[j] == '|' && cpts[j + 1] == '>') {
                cut[i] = true;
                cut[j + 2] = true;
                i = j + 2;
            } else {
                ++i;
            }
        }
    }
    // Pass 2: runs of a repeated character (>= 4, except newline) or of
    // spaces (>= 2) become their own segment; runs never cross a pass-1 cut.
    {
        size_t i = 0;
        while (i < n) {
            const uint32_t c = cpts[i];
            size_t run = 1;
            while (i + run < n && cpts[i + run] == c && !cut[i + run]) {
                ++run;
            }
            if ((c != '\n' && run >= 4) || (c == ' ' && run >= 2)) {
                cut[i] = true;
                cut[i + run] = true;
            }
            i += run;
        }
    }
    size_t seg_start = 0;
    for (size_t seg_end = 0; seg_end <= n; ++seg_end) {
        const bool is_boundary = seg_end < n && cpts[seg_end] == 0xEE00;
        if (seg_end == n || cut[seg_end] || is_boundary) {
            if (seg_start < seg_end) {
                const std::vector<uint32_t> segment(
                    cpts.begin() + static_cast<ptrdiff_t>(seg_start),
                    cpts.begin() + static_cast<ptrdiff_t>(seg_end));
                plamo_encode_cpts(segment, output);
            }
            seg_start = seg_end + (is_boundary ? 1 : 0);
        }
    }
}

// ---------------------------------------------------------------------------
// HybridDNA session (BPE family): <dna>...</dna> content is cut into
// fixed 6-mers (right-padded with 'A', or 'N' for pad_n vocabs); other
// text goes through the base BPE session. With dna_auto_tags, untagged
// IUPAC runs in outside text are tagged as DNA first.
// ---------------------------------------------------------------------------
void Vocab::tokenize_hybriddna(const std::string & text, std::vector<TokenId> & output) const {
    static const std::string open_tag = "<dna>";
    static const std::string close_tag = "</dna>";
    constexpr size_t kKmer = 6;
    const TokenId dna_begin_id = text_to_token(open_tag);
    const TokenId dna_end_id = text_to_token(close_tag);
    const TokenId dna_oov_id = text_to_token("<oov>");
    if (dna_begin_id == kNoToken || dna_end_id == kNoToken || dna_oov_id == kNoToken) {
        tokenize_bpe(text, output);
        return;
    }
    const char pad_char =
        text_to_token(std::string("A") + std::string(kKmer - 1, 'N') + kDnaKmerMarker) != kNoToken
            ? 'N'
            : 'A';

    const auto is_letter = [](char c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
    };
    const auto is_acgt = [](char c) { return c == 'A' || c == 'C' || c == 'G' || c == 'T'; };
    const auto to_upper = [](char c) { return c >= 'a' && c <= 'z' ? char(c - 32) : c; };
    const auto is_iupac = [&](char c) {
        return std::string_view("ACGTRYSWKMBDHVN").find(to_upper(c)) != std::string_view::npos;
    };
    const auto normalize_spaced_dna = [&](const std::string & in) {
        const auto is_blank = [](char c) { return c == ' ' || c == '\t'; };
        std::string out;
        size_t p = 0;
        while (p < in.size()) {
            if (is_acgt(in[p]) && (p == 0 || !is_letter(in[p - 1]))) {
                size_t match_end = std::string::npos;
                size_t chunk = p;
                for (int n_chunks = 1;; ++n_chunks) {
                    size_t chunk_end = chunk;
                    while (chunk_end < in.size() && chunk_end - chunk < 5 && is_acgt(in[chunk_end])) {
                        ++chunk_end;
                    }
                    if (chunk_end == chunk) {
                        break;
                    }
                    if (n_chunks >= 6 && (chunk_end == in.size() || !is_letter(in[chunk_end]))) {
                        match_end = chunk_end;
                    }
                    size_t next = chunk_end;
                    while (next < in.size() && is_blank(in[next])) {
                        ++next;
                    }
                    if (next == chunk_end) {
                        break;
                    }
                    chunk = next;
                }
                if (match_end != std::string::npos) {
                    std::string seq;
                    for (size_t i = p; i < match_end; ++i) {
                        if (!is_blank(in[i])) {
                            seq += in[i];
                        }
                    }
                    out += seq.size() >= 12 ? seq : in.substr(p, match_end - p);
                    p = match_end;
                    continue;
                }
            }
            out += in[p++];
        }
        return out;
    };

    const auto tokenize_dna = [&](const std::string & content, bool has_start, bool has_end) {
        if (has_start) {
            output.push_back(dna_begin_id);
        }
        const auto cpts = text::codepoints_from_utf8(content);
        size_t first = 0;
        size_t last = cpts.size();
        while (first < last && text::flags_from_codepoint(cpts[first]).is_whitespace()) {
            ++first;
        }
        while (last > first && text::flags_from_codepoint(cpts[last - 1]).is_whitespace()) {
            --last;
        }
        const auto kmer_token = [&](size_t from, size_t to) -> TokenId {
            std::string kmer;
            for (size_t i = from; i < to; ++i) {
                const uint32_t c = cpts[i] < 128 ? static_cast<uint32_t>(to_upper(static_cast<char>(cpts[i])))
                                                 : cpts[i];
                if (c > 127 || !is_acgt(static_cast<char>(c))) {
                    return dna_oov_id;
                }
                kmer += static_cast<char>(c);
            }
            kmer.append(kKmer - kmer.size(), pad_char);
            const TokenId tok = text_to_token(kmer + kDnaKmerMarker);
            return tok != kNoToken ? tok : dna_oov_id;
        };
        size_t i = first;
        for (; i + kKmer <= last; i += kKmer) {
            output.push_back(kmer_token(i, i + kKmer));
        }
        if (i < last) {
            output.push_back(kmer_token(i, last));
        }
        if (has_end) {
            output.push_back(dna_end_id);
        }
    };

    const auto tokenize_text = [&](const std::string & raw) {
        const auto bpe = [&](const std::string & piece) {
            if (!piece.empty()) {
                tokenize_bpe(piece, output);
            }
        };
        if (!cfg_.dna_auto_tags) {
            bpe(raw);
            return;
        }
        const std::string normalized = normalize_spaced_dna(raw);
        size_t prev = 0;
        size_t i = 0;
        while (i < normalized.size()) {
            if (!is_iupac(normalized[i])) {
                ++i;
                continue;
            }
            size_t j = i;
            size_t n_ambiguous = 0;
            for (; j < normalized.size() && is_iupac(normalized[j]); ++j) {
                n_ambiguous += !is_acgt(to_upper(normalized[j]));
            }
            const size_t len = j - i;
            if ((n_ambiguous == 0 && len >= 6) ||
                (n_ambiguous > 0 && len >= 12 && 5 * n_ambiguous <= len)) {
                bpe(normalized.substr(prev, i - prev));
                tokenize_dna(normalized.substr(i, len), true, true);
                prev = j;
            }
            i = j;
        }
        bpe(normalized.substr(prev));
    };

    size_t pos = 0;
    while (pos < text.size()) {
        const size_t start = text.find(open_tag, pos);
        const size_t end = text.find(close_tag, pos);
        if (start == std::string::npos && end == std::string::npos) {
            tokenize_text(text.substr(pos));
            break;
        }
        if (start == std::string::npos || end < start) {
            tokenize_dna(text.substr(pos, end - pos), false, true);
            pos = end + close_tag.size();
            continue;
        }
        tokenize_text(text.substr(pos, start - pos));
        const size_t content_start = start + open_tag.size();
        if (end == std::string::npos) {
            tokenize_dna(text.substr(content_start), true, false);
            break;
        }
        tokenize_dna(text.substr(content_start, end - content_start), true, true);
        pos = end + close_tag.size();
    }
}

// ---------------------------------------------------------------------------
// Whitespace session (BPE family): drop whitespace, optionally lowercase,
// and BPE each remaining segment (mirrors the upstream session override;
// the \\S+ pre-tokenizer regex then re-splits each segment identically).
// ---------------------------------------------------------------------------
void Vocab::tokenize_whitespace(const std::string & text, std::vector<TokenId> & output) const {
    std::string segment;
    const auto flush = [&]() {
        if (!segment.empty()) {
            tokenize_bpe(segment, output);
            segment.clear();
        }
    };
    for (uint32_t cpt : text::codepoints_from_utf8(text)) {
        if (text::flags_from_codepoint(cpt).is_whitespace()) {
            flush();
        } else {
            segment += text::codepoint_to_utf8(
                cfg_.normalizer.lowercase ? text::to_lower_codepoint(cpt) : cpt);
        }
    }
    flush();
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

    // BPE family and the WPM/UGM/RWKV/PLaMo sessions. BOS/EOS handling is
    // cfg-gated (add_special && cfg flag && id set), consistent with the
    // SPM/BPE branches above; upstream-family defaults in from_metadata
    // set these flags so real files match upstream tokenize() behavior
    // (WPM appends sep, RWKV appends neither, UGM/PLaMo append eos).
    if (add_special && cfg_.add_bos && cfg_.bos_id != kNoToken) {
        output.push_back(cfg_.bos_id);
    }
    for (const Fragment & frag : fragments) {
        if (!frag.is_token) {
            switch (cfg_.type) {
                case VocabType::Wpm:
                    tokenize_wpm(frag.raw, output);
                    break;
                case VocabType::Ugm:
                    tokenize_ugm(frag.raw, output);
                    break;
                case VocabType::Rwkv:
                    tokenize_rwkv(frag.raw, output);
                    break;
                case VocabType::Plamo2:
                case VocabType::Plamo3:
                    tokenize_plamo(frag.raw, output);
                    break;
                case VocabType::Bpe:
                default:
                    if (cfg_.tokenizer_model == "hybriddna") {
                        tokenize_hybriddna(frag.raw, output);
                    } else if (cfg_.tokenizer_model == "whitespace") {
                        tokenize_whitespace(frag.raw, output);
                    } else {
                        tokenize_bpe(frag.raw, output);
                    }
                    break;
            }
        } else {
            output.push_back(frag.token);
        }
    }
    if (cfg_.type == VocabType::Wpm && add_special && cfg_.add_sep && cfg_.sep_id != kNoToken) {
        output.push_back(cfg_.sep_id);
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
    // Metaspace prepend_scheme "first": still remove the leading space of
    // the first rendered piece when a skipped BOS consumed remove_space
    // (upstream restricts this to BPE/SPM; honored for all vocab types).
    const bool remove_first_space = cfg_.metaspace_prepend_scheme == MetaspacePrependScheme::First;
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
        if (first && (remove_space || remove_first_space) && !piece.empty() && piece[0] == ' ') {
            piece.erase(piece.begin());
        }
        result += piece;
        first = false;
        remove_space = false;
    }
    return result;
}

} // namespace quant
