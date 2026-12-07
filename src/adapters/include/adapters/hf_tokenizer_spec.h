// ============================================================================
// hf_tokenizer_spec.h — HF fast-tokenizer (tokenizer.json) spec loader
// ----------------------------------------------------------------------------
// Translation notice: C++20 reader for the tokenizer.json document
// semantics (model / normalizer / pre_tokenizer / post_processor /
// decoder / added_tokens) consumed by Fusion vocabularies. The
// tokenizer.json schema is the one written by the HF "tokenizers"
// library and read by HF Transformers (Apache-2.0; see
// THIRD_PARTY_NOTICES.md and docs/hf-transformers-inventory.md). No
// upstream code is copied; field semantics are reimplemented and mapped
// onto Fusion VocabConfig (quant/vocab.h) sessions:
//   BPE       -> VocabType::Bpe   (merges, byte-level alphabet)
//   WordPiece -> VocabType::Wpm   ("bert"; ## continuation prefix is
//                                  translated to the Fusion escaped-space
//                                  surface form GGUF bert storage uses)
//   Unigram   -> VocabType::Ugm   ("t5"; scores preserved for Viterbi)
// Surface-form translation for WordPiece is documented in the .cpp and
// proven by fixture equivalence in test_hf_config.cpp. Structures with
// no Fusion session equivalent (e.g. SentencePiece precompiled charmaps
// in a different binary format) are reported in result notes, never
// silently approximated.
// ============================================================================
#pragma once

#include "adapters/hf_json.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <quant/vocab.h>

namespace quant {
namespace adapters {

enum class HfTokenizerModelKind : uint8_t {
    Unknown = 0,
    Bpe,
    Unigram,
    WordPiece,
};

struct HfAddedToken {
    uint32_t id = 0;
    std::string content;
    bool special = false;
    bool single_word = false;
    bool lstrip = false;
    bool rstrip = false;
    bool normalized = true;
};

struct HfTokenizerSpec {
    HfTokenizerModelKind model_kind = HfTokenizerModelKind::Unknown;
    std::string model_type; // wire string from model.type, e.g. "BPE"

    // Vocabulary indexed by token id (contiguous from 0, as the HF
    // converter requires). Unigram list-form vocabularies keep their
    // scores aligned in `scores`; object-form vocabularies have none.
    std::vector<std::string> tokens_by_id;
    std::vector<double> scores;
    bool has_scores = false;

    // Merges as written ("left right" strings) and as pairs.
    std::vector<std::string> merges_strings;
    std::vector<std::pair<std::string, std::string>> merges_pairs;

    std::vector<HfAddedToken> added_tokens;

    std::string unk_token;
    bool byte_fallback = false;
    bool ignore_merges = false;

    // Pipeline component type strings (as written on disk).
    std::string normalizer_type;
    bool normalizer_lowercase = false;
    bool normalizer_strip_accents = false;
    bool normalizer_nfc = false;
    bool has_precompiled_charmap = false;
    std::string pre_tokenizer_type;
    std::string decoder_type;
    std::string decoder_prefix; // WordPiece decoder prefix, default "##"
    std::string post_processor_type;

    // Special-token ids resolved from post_processor / added_tokens /
    // model vocab (authoritative sources first); kNoToken when absent.
    TokenId bos_id = kNoToken;
    TokenId eos_id = kNoToken;
    TokenId sep_id = kNoToken;
    TokenId cls_id = kNoToken;
    TokenId pad_id = kNoToken;
    TokenId mask_id = kNoToken;
    TokenId unk_id = kNoToken;

    [[nodiscard]] const HfAddedToken* added_token(const std::string& content) const;
    [[nodiscard]] bool has_added_token(const std::string& content) const;
};

// Parse tokenizer.json text. Object-form vocabularies keep the exact
// error strings the HF converter has always produced (duplicate id,
// out-of-range id, non-contiguous ids, malformed merges/added_tokens)
// so converter diagnostics do not change. List-form (Unigram)
// vocabularies are accepted and scored.
bool parse_hf_tokenizer_spec(const std::string& text, HfTokenizerSpec& out, std::string& error);

struct HfTokenizerToVocabResult {
    bool ok = false;
    std::string error;
    VocabConfig config;
    std::vector<std::string> notes; // honest unmapped-structure notes
};

// Map a parsed spec onto a Fusion VocabConfig for the matching session.
HfTokenizerToVocabResult vocab_config_from_hf_tokenizer_spec(const HfTokenizerSpec& spec);

} // namespace adapters
} // namespace quant
