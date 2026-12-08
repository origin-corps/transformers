// ============================================================================
// hf_config.h — HF PretrainedConfig / GenerationConfig reader + arch mapping
// ----------------------------------------------------------------------------
// Translation notice: C++20 reader for the config.json /
// generation_config.json field semantics consumed by Fusion converters and
// arch builders. Spec source (field names, defaults, overlay rules):
// Hugging Face Transformers (Apache-2.0; see THIRD_PARTY_NOTICES.md),
// configuration_utils.py (PretrainedConfig) and
// generation/configuration_utils.py (GenerationConfig) in the pinned
// reference checkout documented in docs/hf-transformers-inventory.md.
// No upstream Python code is copied; only the on-disk JSON field semantics
// are reimplemented. HF model_type / architectures strings are wire data
// and are kept byte-identical where the format requires them.
//
// HfConfigView is the non-owning text_config-overlaid view previously
// private to hf_model_converter.cpp (moved here verbatim in semantics so
// the converter and the standalone reader share one implementation).
// HfPretrainedConfig is the owning, extracted form for new consumers.
// ============================================================================
#pragma once

#include "adapters/hf_json.h"

#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string>
#include <vector>

#include <quant/arch_model.h>

namespace quant {
namespace adapters {

inline std::optional<uint64_t> obj_u64(const Json* obj, std::initializer_list<const char*> keys) {
    if (obj == nullptr) return std::nullopt;
    for (const char* key : keys) {
        if (auto v = json_u64(obj->find(key))) return v;
    }
    return std::nullopt;
}

inline std::optional<double> obj_f64(const Json* obj, std::initializer_list<const char*> keys) {
    if (obj == nullptr) return std::nullopt;
    for (const char* key : keys) {
        if (auto v = json_f64(obj->find(key))) return v;
    }
    return std::nullopt;
}

// Non-owning view: root object overlaid by a text_config object (the
// pinned TextModel behaviour for multimodal checkpoints). Pointers must
// outlive the view. This is the former converter-private Cfg type.
struct HfConfigView {
    const Json* root = nullptr;
    const Json* text = nullptr; // text_config object, if any (merged over root)

    HfConfigView() = default;
    HfConfigView(const Json* r, const Json* t) : root(r), text(t) {}

    [[nodiscard]] const Json* find(const std::string& key) const {
        if (text != nullptr) {
            if (const Json* value = text->find(key)) return value;
        }
        return root != nullptr ? root->find(key) : nullptr;
    }
    [[nodiscard]] std::optional<uint64_t> u64(std::initializer_list<const char*> keys) const {
        for (const char* key : keys) {
            if (auto v = json_u64(find(key))) return v;
        }
        return std::nullopt;
    }
    [[nodiscard]] std::optional<uint64_t> u64v(const std::vector<const char*>& keys) const {
        for (const char* key : keys) {
            if (auto v = json_u64(find(key))) return v;
        }
        return std::nullopt;
    }
    [[nodiscard]] std::optional<double> f64(std::initializer_list<const char*> keys) const {
        for (const char* key : keys) {
            if (auto v = json_f64(find(key))) return v;
        }
        return std::nullopt;
    }
    [[nodiscard]] std::optional<bool> boolean(const char* key) const {
        const Json* value = find(key);
        if (value != nullptr && value->type == Json::Type::Bool) return value->boolean;
        return std::nullopt;
    }
    [[nodiscard]] std::optional<std::string> str(const char* key) const {
        return json_str(find(key));
    }
    [[nodiscard]] const Json* rope_obj() const {
        if (const Json* value = find("rope_parameters")) return value;
        return find("rope_scaling");
    }
    // rope_parameters with the pinned full_attention sub-object selected.
    [[nodiscard]] const Json* rope_params() const {
        const Json* obj = rope_obj();
        if (obj != nullptr && obj->type == Json::Type::Object) {
            if (const Json* sub = obj->find("full_attention")) return sub;
        }
        return obj;
    }
    [[nodiscard]] std::optional<double> rope_f64(std::initializer_list<const char*> keys) const {
        return obj_f64(rope_params(), keys);
    }
    [[nodiscard]] std::optional<uint64_t> rope_u64(std::initializer_list<const char*> keys) const {
        return obj_u64(rope_params(), keys);
    }
    [[nodiscard]] std::optional<std::string> rope_str(const char* key) const {
        const Json* obj = rope_obj();
        const Json* value = obj != nullptr ? obj->find(key) : nullptr;
        if (value != nullptr && value->type == Json::Type::String) return value->str;
        return std::nullopt;
    }
    [[nodiscard]] std::optional<std::vector<double>> rope_f64_array(const char* key) const {
        const Json* obj = rope_obj();
        const Json* value = obj != nullptr ? obj->find(key) : nullptr;
        if (value == nullptr || value->type != Json::Type::Array) return std::nullopt;
        std::vector<double> out;
        for (const Json& item : value->array) {
            auto v = json_f64(&item);
            if (!v) return std::nullopt;
            out.push_back(*v);
        }
        return out;
    }
};

// Extracted PretrainedConfig fields Fusion consumes. Every field is
// optional: absent keys stay absent (callers apply arch defaults), which
// mirrors PretrainedConfig semantics where unset attributes are None.
// text_config (or language_config when no text_config exists) overlays
// the root object for the extracted fields.
struct HfPretrainedConfig {
    std::string model_type;
    std::vector<std::string> architectures;
    bool has_text_overlay = false;

    std::optional<uint64_t> vocab_size;
    std::optional<uint64_t> hidden_size;
    std::optional<uint64_t> num_hidden_layers;
    std::optional<uint64_t> num_attention_heads;
    std::optional<uint64_t> num_key_value_heads;
    std::optional<uint64_t> intermediate_size;
    std::optional<uint64_t> num_experts;
    std::optional<uint64_t> num_experts_per_tok;
    std::optional<uint64_t> shared_expert_intermediate_size;
    std::optional<uint64_t> max_position_embeddings;
    std::optional<uint64_t> sliding_window;
    std::optional<uint64_t> head_dim;
    std::optional<uint64_t> rotary_dim;
    std::optional<double> partial_rotary_factor;
    std::optional<double> rope_theta;
    std::string rope_scaling_type; // e.g. "linear", "yarn", "longrope"; empty = none
    std::optional<double> rope_scaling_factor;
    std::optional<uint64_t> rope_original_max_position_embeddings;
    std::optional<double> rms_norm_eps;
    std::optional<bool> tie_word_embeddings;
    std::optional<bool> attention_bias;
    std::string dtype; // "dtype" or legacy "torch_dtype" wire string
    std::vector<uint32_t> bos_token_ids;
    std::vector<uint32_t> eos_token_ids;
    std::optional<uint32_t> pad_token_id;
    std::optional<bool> use_cache;
    std::string hidden_act;
};

// Extracted GenerationConfig fields (generation_config.json semantics:
// bos/eos/pad may be a single id or a list; sampling defaults are null
// when unset upstream, here nullopt means unset).
struct HfGenerationConfig {
    std::vector<uint32_t> bos_token_ids;
    std::vector<uint32_t> eos_token_ids;
    std::optional<uint32_t> pad_token_id;
    std::optional<bool> do_sample;
    std::optional<double> temperature;
    std::optional<double> top_p;
    std::optional<uint64_t> top_k;
    std::optional<double> repetition_penalty;
    std::optional<uint64_t> no_repeat_ngram_size;
    std::optional<uint64_t> num_beams;
    std::optional<double> length_penalty;
    std::optional<uint64_t> max_new_tokens;
    std::optional<uint64_t> max_length;
    std::optional<uint64_t> min_new_tokens;
    std::string early_stopping; // "", "true", "false", "never" as on disk
    std::string transformers_version;
};

struct HfConfigBundle {
    HfPretrainedConfig pretrained;
    HfGenerationConfig generation;
    bool has_generation = false;
};

// Parse config.json text. Returns false with `error` set on malformed
// JSON or a non-object document. Unknown keys are ignored (upstream
// PretrainedConfig retains them; Fusion only reads the fields above).
bool parse_hf_pretrained_config(const std::string& text, HfPretrainedConfig& out, std::string& error);

// Parse generation_config.json text (same failure contract).
bool parse_hf_generation_config(const std::string& text, HfGenerationConfig& out, std::string& error);

// Load <dir>/config.json (required) and <dir>/generation_config.json
// (optional unless require_generation). Directory separator handling
// accepts a trailing '/' or '\\' on `dir`.
bool load_hf_config_bundle(const std::string& dir, HfConfigBundle& out, std::string& error,
                           bool require_generation = false);

// ---- HF config -> Fusion arch hyperparameters ------------------------------
// Result of mapping one HF config onto a Fusion backbone. `hp` is the
// FusionArchHyperparams the arch builders consume; fields with no Fusion
// hyperparameter slot (sliding window, weight tying) are reported
// alongside instead of being silently dropped.
struct HfArchMapping {
    bool ok = false;
    std::string error;
    std::string model_type;
    std::string wire_arch; // Fusion backbone wire name the hp target
    FusionArchHyperparams hp;
    std::optional<uint64_t> sliding_window;
    std::optional<bool> tie_word_embeddings;
    std::string note; // honest limits (unrepresentable fields)
};

// Map an extracted HF config to Fusion hyperparameters for the backbone
// the family fits. Families whose Fusion builder does not exist yet
// still map (catalog-pending or HF-only text decoders); modality
// families (vision/audio/encoder-only/seq2seq) fail with a named reason
// instead of an approximate mapping. No arch-catalog entries are added.
HfArchMapping hf_config_to_arch_hparams(const HfPretrainedConfig& cfg);

} // namespace adapters
} // namespace quant
