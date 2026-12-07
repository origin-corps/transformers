#pragma once

// Change notice: ported from the pinned reference implementation (4f96610e),
// vocabulary core. Identifiers renamed to the quant namespace. Implemented
// session families: SPM, BPE, WPM ("bert"), UGM ("t5"), RWKV, PLaMo2/3,
// and the BPE-family HybridDNA / Whitespace sessions (selected by
// tokenizer_model, as upstream). Unsupported model families fail loudly in
// from_metadata instead of silently mis-tokenizing.

#include "quant/gguf_min.h"

#include <array>
#include <cstdint>
#include <deque>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace quant {

using TokenId = int32_t;
inline constexpr TokenId kNoToken = -1;

// Per-token attributes. Bit values match the on-disk token_type integers
// used by metadata writers (unknown=1, unused=2, normal=3, control=4,
// user-defined=5, byte=6, undefined=0 map onto these bits).
enum class TokenAttr : uint16_t {
    Undefined = 0,
    Unknown = 1u << 0,
    Unused = 1u << 1,
    Normal = 1u << 2,
    Control = 1u << 3,
    UserDefined = 1u << 4,
    Byte = 1u << 5,
    Normalized = 1u << 6,
    Lstrip = 1u << 7,
    Rstrip = 1u << 8,
    SingleWord = 1u << 9,
};

constexpr TokenAttr operator|(TokenAttr a, TokenAttr b) {
    return static_cast<TokenAttr>(static_cast<uint16_t>(a) | static_cast<uint16_t>(b));
}
constexpr TokenAttr operator&(TokenAttr a, TokenAttr b) {
    return static_cast<TokenAttr>(static_cast<uint16_t>(a) & static_cast<uint16_t>(b));
}
constexpr bool has_attr(TokenAttr attrs, TokenAttr flag) {
    return static_cast<uint16_t>(attrs & flag) != 0;
}

// HybridDNA and Whitespace are BPE-family sessions (type Bpe, selected by
// tokenizer_model), matching upstream dispatch; they have no distinct type.
enum class VocabType : uint8_t {
    None = 0,
    Spm = 1,
    Bpe = 2,
    Wpm = 3,    // "bert"
    Ugm = 4,    // "t5": unigram Viterbi over SentencePiece scores
    Rwkv = 5,   // "rwkv": longest match over escape-decoded token bytes
    Plamo2 = 6, // "plamo2": DP over token scores + byte fallback, no pre-segmentation
    Plamo3 = 7, // "plamo3": same DP plus tag/run pre-segmentation
};

// Pre-tokenizer families with an implemented regex set. Numeric values
// follow the reference numbering for the implemented subset.
enum class PreType : uint8_t {
    Default = 0,
    Llama3 = 1,
    DeepSeekLlm = 2,
    DeepSeekCoder = 3,
    Falcon = 4,
    Gpt2 = 7,
    Qwen2 = 11,
    DeepSeek3Llm = 28,
    Qwen35 = 46,
    Whitespace = 53,
    Flint = 62,
};

enum class MetaspacePrependScheme : uint8_t { Never = 0, First = 1, Always = 2 };

struct TokenData {
    std::string text;
    float score = 0.0f;
    TokenAttr attr = TokenAttr::Normal;
};

struct NormalizerOptions {
    bool nfc = false;
    bool lowercase = true;
    bool strip_accents = true;
};

// Plain-data description of a vocabulary. Used both by from_metadata and
// by synthetic tests/tools that build a vocabulary in memory.
struct VocabConfig {
    VocabType type = VocabType::Bpe;
    PreType pre_type = PreType::Default;
    std::string tokenizer_model;
    std::string tokenizer_pre;

    std::vector<TokenData> tokens;
    std::vector<std::string> merges; // each "left right"

    TokenId bos_id = kNoToken;
    TokenId eos_id = kNoToken;
    TokenId eot_id = kNoToken;
    TokenId eom_id = kNoToken;
    TokenId unk_id = kNoToken;
    TokenId sep_id = kNoToken;
    TokenId pad_id = kNoToken;
    TokenId cls_id = kNoToken;
    TokenId mask_id = kNoToken;
    TokenId prefix_id = kNoToken;
    TokenId middle_id = kNoToken;
    TokenId suffix_id = kNoToken;
    TokenId fim_pre_id = kNoToken;
    TokenId fim_suf_id = kNoToken;
    TokenId fim_mid_id = kNoToken;
    TokenId fim_pad_id = kNoToken;
    TokenId fim_rep_id = kNoToken;
    TokenId fim_sep_id = kNoToken;

    bool add_space_prefix = false;
    bool add_bos = false;
    bool add_eos = false;
    bool add_sep = false;
    bool remove_extra_whitespaces = false;
    bool clean_spaces = false;
    bool ignore_merges = false;
    bool dna_auto_tags = false;
    MetaspacePrependScheme metaspace_prepend_scheme = MetaspacePrependScheme::Never;
    // Upstream impl defaults: escape_whitespaces=true (BPE load clears it);
    // treat_whitespace_as_suffix=false (UGM normalization appends the
    // escaped space instead of prepending it when set).
    bool escape_whitespaces = true;
    bool treat_whitespace_as_suffix = false;
    NormalizerOptions normalizer;

    std::vector<TokenId> suppress_tokens;
    std::vector<char> precompiled_charsmap; // captured verbatim; only the
                                            // unimplemented session family
                                            // would interpret it
    int token_type_count = 0;
    bool byte_encode = true; // BPE session: byte-level encoding on/off
};

// One node of the compact byte trie used by the UGM/RWKV sessions
// (left-child/right-sibling links; node 0 is a trie root).
struct ByteTrieNode {
    uint8_t byte = 0;
    int32_t first_child = -1;
    int32_t next_sibling = -1;
    TokenId value = kNoToken;
};

class Vocab {
public:
    Vocab() = default;
    explicit Vocab(VocabConfig cfg);

    // Build from GGUF-style metadata capture. Reads the exact
    // tokenizer.ggml.* key set (see gguf_min.h). Throws std::runtime_error
    // for unsupported tokenizer models / pre-tokenizer families and for
    // structurally invalid captures (missing tokens, short scores/types).
    static Vocab from_metadata(const MetadataCapture & md);

    VocabType type() const { return cfg_.type; }
    PreType pre_type() const { return cfg_.pre_type; }
    const std::string & tokenizer_model() const { return cfg_.tokenizer_model; }
    const std::string & tokenizer_pre() const { return cfg_.tokenizer_pre; }
    const VocabConfig & config() const { return cfg_; }

    uint32_t n_tokens() const { return static_cast<uint32_t>(cfg_.tokens.size()); }
    int max_token_len() const { return max_token_len_; }

    const TokenData & token_data(TokenId id) const;
    const std::string & token_text(TokenId id) const;
    float token_score(TokenId id) const;
    TokenAttr token_attr(TokenId id) const;

    bool is_normal(TokenId id) const;
    bool is_unknown(TokenId id) const;
    bool is_control(TokenId id) const;
    bool is_byte(TokenId id) const;
    bool is_user_defined(TokenId id) const;
    bool is_unused(TokenId id) const;
    bool is_eog(TokenId id) const;

    uint8_t token_to_byte(TokenId id) const;
    TokenId byte_to_token(uint8_t ch) const;
    TokenId text_to_token(const std::string & text) const;

    TokenId token_bos() const { return cfg_.bos_id; }
    TokenId token_eos() const { return cfg_.eos_id; }
    TokenId token_eot() const { return cfg_.eot_id; }
    TokenId token_eom() const { return cfg_.eom_id; }
    TokenId token_unk() const { return cfg_.unk_id; }
    TokenId token_sep() const { return cfg_.sep_id; }
    TokenId token_pad() const { return cfg_.pad_id; }
    TokenId token_mask() const { return cfg_.mask_id; }
    TokenId token_prefix() const { return cfg_.prefix_id; }
    TokenId token_middle() const { return cfg_.middle_id; }
    TokenId token_suffix() const { return cfg_.suffix_id; }
    TokenId token_fim_pre() const { return cfg_.fim_pre_id; }
    TokenId token_fim_suf() const { return cfg_.fim_suf_id; }
    TokenId token_fim_mid() const { return cfg_.fim_mid_id; }
    TokenId token_fim_pad() const { return cfg_.fim_pad_id; }
    TokenId token_fim_rep() const { return cfg_.fim_rep_id; }
    TokenId token_fim_sep() const { return cfg_.fim_sep_id; }

    bool get_add_space_prefix() const { return cfg_.add_space_prefix; }
    bool get_add_bos() const { return cfg_.add_bos; }
    bool get_add_eos() const { return cfg_.add_eos; }
    bool get_add_sep() const { return cfg_.add_sep; }
    bool get_ignore_merges() const { return cfg_.ignore_merges; }
    bool get_clean_spaces() const { return cfg_.clean_spaces; }
    bool get_escape_whitespaces() const { return cfg_.escape_whitespaces; }
    bool get_treat_whitespace_as_suffix() const { return cfg_.treat_whitespace_as_suffix; }
    MetaspacePrependScheme get_metaspace_prepend_scheme() const { return cfg_.metaspace_prepend_scheme; }
    const NormalizerOptions & get_normalizer_opts() const { return cfg_.normalizer; }
    const std::vector<TokenId> & get_suppress_tokens() const { return cfg_.suppress_tokens; }
    const std::vector<char> & get_precompiled_charsmap() const { return cfg_.precompiled_charsmap; }

    int find_bpe_rank(std::string_view left, std::string_view right) const;
    std::vector<std::string> get_bpe_merges() const;

    std::vector<TokenId> tokenize(const std::string & text, bool add_special, bool parse_special = false) const;
    int32_t tokenize(const char * text, int32_t text_len, TokenId * tokens, int32_t n_tokens_max,
                     bool add_special, bool parse_special) const;

    // Cached detokenized piece for one token (byte tokens decode to their
    // single byte; BPE normal tokens byte-decode; SPM pieces unescape the
    // metaspace marker). This is the piece text grammar matching consumes.
    const std::string & token_to_piece(TokenId token) const;

    std::string detokenize(const std::vector<TokenId> & tokens, bool special) const;

private:
    using BpeRankKey = std::pair<std::string_view, std::string_view>;
    struct BpeRankHash {
        size_t operator()(const BpeRankKey & p) const {
            return std::hash<std::string_view>{}(p.first) ^ (std::hash<std::string_view>{}(p.second) << 1);
        }
    };

    void init_indexes();
    TokenId text_to_token_view(std::string_view text) const;
    std::string piece_for_token(TokenId id) const;
    void tokenize_spm(const std::string & text, std::vector<TokenId> & output) const;
    void tokenize_bpe(const std::string & text, std::vector<TokenId> & output) const;
    void tokenize_wpm(const std::string & text, std::vector<TokenId> & output) const;
    void tokenize_ugm(const std::string & text, std::vector<TokenId> & output) const;
    void tokenize_rwkv(const std::string & text, std::vector<TokenId> & output) const;
    void tokenize_plamo(const std::string & text, std::vector<TokenId> & output) const;
    void tokenize_hybriddna(const std::string & text, std::vector<TokenId> & output) const;
    void tokenize_whitespace(const std::string & text, std::vector<TokenId> & output) const;
    void plamo_encode_cpts(const std::vector<uint32_t> & cpts, std::vector<TokenId> & output) const;
    std::vector<std::string> bpe_regex_exprs() const;

    // UGM normalization (SentencePiece precompiled charmap / XCDA).
    struct UgMNormChunk {
        const char * ptr = nullptr;
        size_t len = 0;
        size_t consumed = 0;
    };
    UgMNormChunk ugm_normalize_prefix(const std::string & input, size_t offset) const;
    void ugm_normalize(const std::string & input, std::string * normalized) const;

    VocabConfig cfg_;
    int max_token_len_ = 0;
    // Transparent string_view hasher so substring searches can use
    // heterogeneous find() without allocating (std::hash<std::string>
    // is not transparent in the MSVC STL).
    struct StrViewHash {
        using is_transparent = void;
        size_t operator()(std::string_view v) const noexcept {
            return std::hash<std::string_view>{}(v);
        }
    };
    struct StrViewEqual {
        using is_transparent = void;
        bool operator()(std::string_view a, std::string_view b) const noexcept { return a == b; }
    };
    std::unordered_map<std::string, TokenId, StrViewHash, StrViewEqual> token_to_id_;
    std::vector<std::string> piece_cache_;
    std::deque<std::string> bpe_rank_strs_; // stable backing for rank keys
    std::unordered_map<BpeRankKey, int, BpeRankHash> bpe_ranks_;
    // OPT-1/OPT-2 (L2): special tokens for parse_special precomputed once
    // at init (longest first), bucketed by first byte, instead of
    // rescanning the whole vocabulary on every tokenize call.
    std::array<std::vector<std::pair<std::string, TokenId>>, 256> specials_by_first_byte_;

    // Compact byte trie (left-child/right-sibling) for UGM token matching,
    // UGM user-defined prefix matching, and RWKV longest match. Node 0 is
    // the root. This replaces upstream's per-node std::map trie: one flat
    // vector, no per-node allocation (performance pass).
    using Trie = std::vector<ByteTrieNode>;
    Trie ugm_trie_;
    Trie ugm_user_trie_;
    Trie rwkv_trie_;
    float ugm_unknown_score_ = 0.0f;
    // UGM precompiled charmap, decoded once at init (little-endian entries;
    // no reinterpret_cast into cfg_.precompiled_charsmap).
    std::vector<uint32_t> ugm_xcda_;
    std::string ugm_replacements_;
    // PLaMo byte-fallback tokens by byte value; built and fully validated
    // at init for Plamo2/Plamo3 (upstream throws when any byte token is
    // missing, and tokenization relies on all 256).
    std::array<TokenId, 256> plamo_bytes_{};
    int plamo_max_cpt_len_ = 0;
    // HybridDNA: id of "<oov>" when present. K-mer tokens after it carry a
    // reserved-marker suffix in their stored text so they stay distinct
    // from identical base tokens in token_to_id_; detokenized pieces strip
    // the marker (and any N padding). Tracked deferral: token_text() still
    // returns the stored marker-suffixed form, where upstream erases the
    // marker (and trailing Ns) from stored token text at load.
    TokenId dna_oov_id_ = kNoToken;
};

} // namespace quant
