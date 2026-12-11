// ============================================================================
// hf_tokenizer_spec.cpp — tokenizer.json spec loader + VocabConfig mapping
// ----------------------------------------------------------------------------
// Translation notice: C++20 implementation of the semantics in
// hf_tokenizer_spec.h (HF Transformers / tokenizers tokenizer.json
// schema, Apache-2.0 reference checkout; see THIRD_PARTY_NOTICES.md).
// Written from the on-disk document contract; no upstream code copied.
// ============================================================================

#include "adapters/hf_tokenizer_spec.h"

#include <algorithm>
#include <unordered_map>

namespace quant {
namespace adapters {
namespace {

bool component_contains_lowercase(const Json* obj) {
    if (obj == nullptr) return false;
    if (obj->type == Json::Type::Array) {
        for (const Json& item : obj->array) {
            if (component_contains_lowercase(&item)) return true;
        }
        return false;
    }
    if (obj->type != Json::Type::Object) return false;
    const std::string type = json_str(obj->find("type")).value_or("");
    if (type == "Lowercase") return true;
    if (type == "BertNormalizer" || type == "Sequence") {
        if (auto v = obj->find("lowercase")) {
            if (auto b = json_bool(v); b && *b) return true;
        }
        if (const Json* seq = obj->find("normalizers")) return component_contains_lowercase(seq);
        if (const Json* seq = obj->find("sequence")) return component_contains_lowercase(seq);
    }
    return false;
}

bool component_contains_strip_accents(const Json* obj) {
    if (obj == nullptr) return false;
    if (obj->type == Json::Type::Array) {
        for (const Json& item : obj->array) {
            if (component_contains_strip_accents(&item)) return true;
        }
        return false;
    }
    if (obj->type != Json::Type::Object) return false;
    const std::string type = json_str(obj->find("type")).value_or("");
    if (type == "StripAccents") return true;
    if (type == "BertNormalizer" || type == "Sequence") {
        if (auto v = obj->find("strip_accents")) {
            if (auto b = json_bool(v); b && *b) return true;
        }
        if (const Json* seq = obj->find("normalizers")) return component_contains_strip_accents(seq);
        if (const Json* seq = obj->find("sequence")) return component_contains_strip_accents(seq);
    }
    return false;
}

bool component_has_precompiled(const Json* obj) {
    if (obj == nullptr) return false;
    if (obj->type == Json::Type::Array) {
        for (const Json& item : obj->array) {
            if (component_has_precompiled(&item)) return true;
        }
        return false;
    }
    if (obj->type != Json::Type::Object) return false;
    const std::string type = json_str(obj->find("type")).value_or("");
    if (type == "Precompiled") return true;
    if (const Json* seq = obj->find("normalizers")) return component_has_precompiled(seq);
    if (const Json* seq = obj->find("sequence")) return component_has_precompiled(seq);
    return false;
}

std::string component_type(const Json* obj) {
    if (obj == nullptr || obj->type != Json::Type::Object) return "";
    return json_str(obj->find("type")).value_or("");
}

// Resolve a [token, id] pair as used by BertProcessing/TemplateProcessing.
std::optional<TokenId> pair_id(const Json* holder, const char* key,
                               const std::unordered_map<std::string, TokenId>& vocab_ids) {
    const Json* value = holder != nullptr ? holder->find(key) : nullptr;
    if (value == nullptr || value->type != Json::Type::Array || value->array.empty()) {
        return std::nullopt;
    }
    const Json& first = value->array.front();
    if (first.type != Json::Type::String) return std::nullopt;
    auto it = vocab_ids.find(first.str);
    if (it != vocab_ids.end()) return it->second;
    if (value->array.size() >= 2) {
        if (auto id = json_u64(&value->array[1])) return static_cast<TokenId>(*id);
    }
    return std::nullopt;
}

bool is_byte_token(const std::string& text) {
    // ByteLevel alphabet entries look like "<0xXX>".
    if (text.size() != 6 || text[0] != '<' || text[1] != '0' || text[2] != 'x' || text[5] != '>') {
        return false;
    }
    for (size_t i = 3; i < 5; ++i) {
        const char c = text[i];
        const bool hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
        if (!hex) return false;
    }
    return true;
}

const char kEscapedSpace[] = "\xE2\x96\x81"; // U+2581 metaspace marker

} // namespace

const HfAddedToken* HfTokenizerSpec::added_token(const std::string& content) const {
    for (const HfAddedToken& token : added_tokens) {
        if (token.content == content) return &token;
    }
    return nullptr;
}

bool HfTokenizerSpec::has_added_token(const std::string& content) const {
    return added_token(content) != nullptr;
}

bool parse_hf_tokenizer_spec(const std::string& text, HfTokenizerSpec& out, std::string& error) {
    out = HfTokenizerSpec{};
    auto doc = parse_json_text(text);
    if (!doc || doc->type != Json::Type::Object) {
        error = "tokenizer.json is not a valid JSON object";
        return false;
    }
    const Json* model_obj = doc->find("model");
    if (model_obj == nullptr || model_obj->type != Json::Type::Object) {
        error = "tokenizer.json model.vocab is missing or not an object";
        return false;
    }
    out.model_type = json_str(model_obj->find("type")).value_or("");
    if (out.model_type == "BPE") out.model_kind = HfTokenizerModelKind::Bpe;
    else if (out.model_type == "Unigram") out.model_kind = HfTokenizerModelKind::Unigram;
    else if (out.model_type == "WordPiece") out.model_kind = HfTokenizerModelKind::WordPiece;
    else out.model_kind = HfTokenizerModelKind::Unknown;
    out.unk_token = json_str(model_obj->find("unk_token")).value_or("");
    out.byte_fallback = json_bool(model_obj->find("byte_fallback")).value_or(false);
    out.ignore_merges = json_bool(model_obj->find("ignore_merges")).value_or(false);

    const Json* vocab_obj = model_obj->find("vocab");
    if (vocab_obj != nullptr && vocab_obj->type == Json::Type::Object) {
        out.tokens_by_id.assign(vocab_obj->object_entries().size(), "");
        for (const auto& entry : vocab_obj->object_entries()) {
            auto id = json_u64(&entry.second);
            if (!id || *id >= out.tokens_by_id.size()) {
                error = "tokenizer.json vocab id out of range for token: " + entry.first;
                return false;
            }
            if (!out.tokens_by_id[static_cast<size_t>(*id)].empty()) {
                error = "tokenizer.json vocab has duplicate id for token: " + entry.first;
                return false;
            }
            out.tokens_by_id[static_cast<size_t>(*id)] = entry.first;
        }
        for (size_t i = 0; i < out.tokens_by_id.size(); ++i) {
            if (out.tokens_by_id[i].empty()) {
                error = "tokenizer.json vocab ids are not contiguous from 0";
                return false;
            }
        }
    } else if (vocab_obj != nullptr && vocab_obj->type == Json::Type::Array) {
        // Unigram list form: [[token, score], ...] in id order.
        out.tokens_by_id.reserve(vocab_obj->array.size());
        out.scores.reserve(vocab_obj->array.size());
        for (const Json& item : vocab_obj->array) {
            if (item.type != Json::Type::Array || item.array.empty() ||
                item.array.front().type != Json::Type::String) {
                error = "tokenizer.json model.vocab list entry is not a [token, score] pair";
                return false;
            }
            out.tokens_by_id.push_back(item.array.front().str);
            double score = 0.0;
            if (item.array.size() >= 2) score = json_f64(&item.array[1]).value_or(0.0);
            out.scores.push_back(score);
        }
        out.has_scores = true;
    } else {
        error = "tokenizer.json model.vocab is missing or not an object";
        return false;
    }

    if (const Json* merges_obj = model_obj->find("merges")) {
        if (merges_obj->type != Json::Type::Array) {
            error = "tokenizer.json model.merges is not an array";
            return false;
        }
        out.merges_strings.reserve(merges_obj->array.size());
        out.merges_pairs.reserve(merges_obj->array.size());
        for (const Json& m : merges_obj->array) {
            if (m.type == Json::Type::String) {
                out.merges_strings.push_back(m.str);
                const size_t space = m.str.find(' ');
                if (space != std::string::npos) {
                    out.merges_pairs.emplace_back(m.str.substr(0, space), m.str.substr(space + 1));
                } else {
                    out.merges_pairs.emplace_back(m.str, "");
                }
            } else if (m.type == Json::Type::Array && m.array.size() == 2 &&
                       m.array[0].type == Json::Type::String && m.array[1].type == Json::Type::String) {
                out.merges_pairs.emplace_back(m.array[0].str, m.array[1].str);
                out.merges_strings.push_back(m.array[0].str + " " + m.array[1].str);
            } else {
                error = "tokenizer.json model.merges entry is neither a string nor a pair";
                return false;
            }
        }
    }

    if (const Json* added_obj = doc->find("added_tokens")) {
        if (added_obj->type != Json::Type::Array) {
            error = "tokenizer.json added_tokens is not an array";
            return false;
        }
        out.added_tokens.reserve(added_obj->array.size());
        for (const Json& entry : added_obj->array) {
            if (entry.type != Json::Type::Object) {
                error = "tokenizer.json added_tokens entry is not an object";
                return false;
            }
            const Json* content = entry.find("content");
            const auto id = json_u64(entry.find("id"));
            if (content == nullptr || content->type != Json::Type::String || !id) {
                error = "tokenizer.json added_tokens entry lacks string content or integer id";
                return false;
            }
            HfAddedToken token;
            token.id = static_cast<uint32_t>(*id);
            token.content = content->str;
            token.special = json_bool(entry.find("special")).value_or(false);
            token.single_word = json_bool(entry.find("single_word")).value_or(false);
            token.lstrip = json_bool(entry.find("lstrip")).value_or(false);
            token.rstrip = json_bool(entry.find("rstrip")).value_or(false);
            token.normalized = json_bool(entry.find("normalized")).value_or(true);
            out.added_tokens.push_back(std::move(token));
        }
    }

    const Json* normalizer = doc->find("normalizer");
    out.normalizer_type = component_type(normalizer);
    out.normalizer_lowercase = component_contains_lowercase(normalizer);
    out.normalizer_strip_accents = component_contains_strip_accents(normalizer);
    out.has_precompiled_charmap = component_has_precompiled(normalizer);
    if (normalizer != nullptr && normalizer->type == Json::Type::Object &&
        out.normalizer_type == "BertNormalizer") {
        out.normalizer_nfc = false; // BertNormalizer has no NFC flag on disk
    }
    if (normalizer != nullptr && normalizer->type == Json::Type::Object) {
        const std::string type = out.normalizer_type;
        if (type == "NFKC" || type == "NFC" || type == "NFKD" || type == "NFD") {
            out.normalizer_nfc = true;
        }
    }

    out.pre_tokenizer_type = component_type(doc->find("pre_tokenizer"));
    const Json* decoder = doc->find("decoder");
    out.decoder_type = component_type(decoder);
    out.decoder_prefix = "##";
    if (decoder != nullptr && decoder->type == Json::Type::Object && out.decoder_type == "WordPiece") {
        out.decoder_prefix = json_str(decoder->find("prefix")).value_or("##");
    }

    const Json* post = doc->find("post_processor");
    out.post_processor_type = component_type(post);

    std::unordered_map<std::string, TokenId> vocab_ids;
    vocab_ids.reserve(out.tokens_by_id.size());
    for (size_t i = 0; i < out.tokens_by_id.size(); ++i) {
        vocab_ids.emplace(out.tokens_by_id[i], static_cast<TokenId>(i));
    }
    auto by_content = [&](const char* content) -> TokenId {
        auto it = vocab_ids.find(content);
        if (it != vocab_ids.end()) return it->second;
        if (const HfAddedToken* added = out.added_token(content)) return static_cast<TokenId>(added->id);
        return kNoToken;
    };

    // Authoritative post-processor ids first.
    if (post != nullptr && post->type == Json::Type::Object) {
        if (out.post_processor_type == "BertProcessing") {
            if (auto id = pair_id(post, "sep", vocab_ids)) out.sep_id = *id;
            if (auto id = pair_id(post, "cls", vocab_ids)) out.cls_id = *id;
        }
    }
    // Well-known special contents (added tokens / vocab).
    if (out.cls_id == kNoToken) out.cls_id = by_content("[CLS]");
    if (out.cls_id == kNoToken) out.cls_id = by_content("<s>");
    if (out.sep_id == kNoToken) out.sep_id = by_content("[SEP]");
    if (out.pad_id == kNoToken) out.pad_id = by_content("<pad>");
    if (out.pad_id == kNoToken) out.pad_id = by_content("[PAD]");
    if (out.mask_id == kNoToken) out.mask_id = by_content("[MASK]");
    if (out.mask_id == kNoToken) out.mask_id = by_content("<mask>");
    if (!out.unk_token.empty()) out.unk_id = by_content(out.unk_token.c_str());
    if (out.unk_id == kNoToken) out.unk_id = by_content("<unk>");
    if (out.unk_id == kNoToken) out.unk_id = by_content("[UNK]");
    // EOS: </s> is the T5/SPM eos; [SEP] doubles as eos only for WPM.
    out.eos_id = by_content("</s>");
    if (out.eos_id == kNoToken && out.model_kind == HfTokenizerModelKind::WordPiece) {
        out.eos_id = out.sep_id;
    }
    if (out.bos_id == kNoToken) out.bos_id = out.cls_id;
    error.clear();
    return true;
}

HfTokenizerToVocabResult vocab_config_from_hf_tokenizer_spec(const HfTokenizerSpec& spec) {
    HfTokenizerToVocabResult result;
    VocabConfig& cfg = result.config;
    cfg.bos_id = spec.bos_id;
    cfg.eos_id = spec.eos_id;
    cfg.sep_id = spec.sep_id;
    cfg.cls_id = spec.cls_id;
    cfg.pad_id = spec.pad_id;
    cfg.mask_id = spec.mask_id;
    cfg.unk_id = spec.unk_id;
    cfg.ignore_merges = spec.ignore_merges;

    auto is_special_content = [&](const std::string& content) {
        return spec.has_added_token(content) && spec.added_token(content)->special;
    };

    switch (spec.model_kind) {
        case HfTokenizerModelKind::Bpe: {
            cfg.type = VocabType::Bpe;
            cfg.tokenizer_model = "gpt2";
            const bool byte_level = spec.pre_tokenizer_type == "ByteLevel";
            cfg.byte_encode = byte_level;
            cfg.escape_whitespaces = !byte_level;
            cfg.merges = spec.merges_strings;
            cfg.clean_spaces = spec.decoder_type == "ByteLevel";
            for (const std::string& text : spec.tokens_by_id) {
                TokenAttr attr = TokenAttr::Normal;
                if (is_byte_token(text)) attr = TokenAttr::Byte;
                else if (is_special_content(text)) attr = TokenAttr::Control;
                cfg.tokens.push_back(TokenData{text, 0.0f, attr});
            }
            for (const HfAddedToken& added : spec.added_tokens) {
                if (!added.special) continue;
                // Added specials beyond the vocab keep their ids in the
                // spec; VocabConfig tokens are dense by id, so only
                // in-vocab specials change attributes above.
                (void)added;
            }
            result.ok = true;
            return result;
        }
        case HfTokenizerModelKind::WordPiece: {
            cfg.type = VocabType::Wpm;
            cfg.tokenizer_model = "bert";
            cfg.normalizer.lowercase = spec.normalizer_lowercase;
            cfg.normalizer.strip_accents = spec.normalizer_strip_accents;
            cfg.clean_spaces = true;
            cfg.add_bos = spec.cls_id != kNoToken && spec.post_processor_type == "BertProcessing";
            cfg.add_sep = spec.sep_id != kNoToken && spec.post_processor_type == "BertProcessing";
            cfg.add_eos = false;
            // Surface-form translation: HF WordPiece continuation tokens
            // carry the decoder prefix ("##x"); the Fusion WPM session
            // matches against a phantom escaped-space word, so
            // word-initial tokens gain that marker and continuations
            // lose the prefix. Segmentation is unchanged.
            const std::string prefix = spec.decoder_prefix.empty() ? "##" : spec.decoder_prefix;
            for (const std::string& text : spec.tokens_by_id) {
                TokenAttr attr = TokenAttr::Normal;
                std::string surface = text;
                if (text == "[UNK]" || text == "<unk>") {
                    attr = TokenAttr::Unknown;
                } else if (text == "[CLS]" || text == "[SEP]" || text == "[PAD]" || text == "[MASK]" ||
                           is_special_content(text)) {
                    attr = TokenAttr::Control;
                } else if (text.rfind(prefix, 0) == 0 && text.size() > prefix.size()) {
                    surface = text.substr(prefix.size());
                } else {
                    surface = std::string(kEscapedSpace) + text;
                }
                cfg.tokens.push_back(TokenData{surface, 0.0f, attr});
            }
            result.ok = true;
            return result;
        }
        case HfTokenizerModelKind::Unigram: {
            cfg.type = VocabType::Ugm;
            cfg.tokenizer_model = "t5";
            cfg.add_space_prefix = true;
            cfg.add_eos = spec.eos_id != kNoToken;
            cfg.add_bos = false;
            cfg.normalizer.nfc = spec.normalizer_nfc;
            cfg.byte_encode = spec.byte_fallback;
            for (size_t i = 0; i < spec.tokens_by_id.size(); ++i) {
                const std::string& text = spec.tokens_by_id[i];
                TokenAttr attr = TokenAttr::Normal;
                if (static_cast<TokenId>(i) == spec.unk_id) attr = TokenAttr::Unknown;
                else if (static_cast<TokenId>(i) == spec.pad_id || is_special_content(text)) attr = TokenAttr::Control;
                const float score = spec.has_scores ? static_cast<float>(spec.scores[i]) : 0.0f;
                cfg.tokens.push_back(TokenData{text, score, attr});
            }
            if (spec.has_precompiled_charmap) {
                result.notes.push_back(
                    "unigram precompiled charmap (SentencePiece XCDA string) not converted: "
                    "Fusion UGM expects the GGUF precompiled_charsmap blob; normalization "
                    "falls back to identity+NFC handling in Vocab");
            }
            result.ok = true;
            return result;
        }
        case HfTokenizerModelKind::Unknown:
            result.error = "unsupported tokenizer.json model.type '" + spec.model_type +
                           "' (expected BPE, Unigram or WordPiece)";
            return result;
    }
    result.error = "unsupported tokenizer.json model.type";
    return result;
}

} // namespace adapters
} // namespace quant
