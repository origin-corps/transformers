// ============================================================================
// hf_config.cpp — HF config readers + config->FusionArchHyperparams mapping
// ----------------------------------------------------------------------------
// Translation notice: C++20 implementation of the field semantics in
// hf_config.h (HF Transformers, Apache-2.0, pinned reference checkout;
// see THIRD_PARTY_NOTICES.md and docs/hf-transformers-inventory.md).
// Written from the on-disk JSON contract; no upstream Python is copied.
// ============================================================================

#include "adapters/hf_config.h"

#include <algorithm>
#include <cctype>

namespace quant {
namespace adapters {
namespace {

std::string join_dir(const std::string& dir, const char* leaf) {
    if (dir.empty()) return leaf;
    const char last = dir.back();
    if (last == '/' || last == '\\') return dir + leaf;
    return dir + "/" + leaf;
}

std::vector<uint32_t> id_list(const Json* value) {
    std::vector<uint32_t> out;
    if (value == nullptr) return out;
    if (auto single = json_u64(value)) {
        out.push_back(static_cast<uint32_t>(*single));
    } else if (value->type == Json::Type::Array) {
        for (const Json& item : value->array) {
            if (auto one = json_u64(&item)) out.push_back(static_cast<uint32_t>(*one));
        }
    }
    return out;
}

std::optional<uint32_t> id_scalar(const Json* value) {
    auto ids = id_list(value);
    if (!ids.empty()) return ids.front();
    return std::nullopt;
}

std::string lower_ascii(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}

// Strip a trailing "ForCausalLM"-style suffix to get the family base.
std::string family_base(const std::string& name) {
    static const char* kSuffixes[] = {
        "ForConditionalGeneration", "ForCausalLM", "ForMaskedLM", "ForSeq2SeqLM",
        "LMHeadModel", "ForTokenClassification", "Model",
    };
    for (const char* suffix : kSuffixes) {
        const std::string s = suffix;
        if (name.size() > s.size() && name.compare(name.size() - s.size(), s.size(), s) == 0) {
            return name.substr(0, name.size() - s.size());
        }
    }
    return name;
}

} // namespace

bool parse_hf_pretrained_config(const std::string& text, HfPretrainedConfig& out, std::string& error) {
    out = HfPretrainedConfig{};
    auto doc = parse_json_text(text);
    if (!doc || doc->type != Json::Type::Object) {
        error = "config.json is not a valid JSON object";
        return false;
    }
    const Json* overlay = doc->find("text_config");
    if (overlay == nullptr || overlay->type != Json::Type::Object) {
        overlay = doc->find("language_config");
    }
    const bool has_overlay = overlay != nullptr && overlay->type == Json::Type::Object;
    out.has_text_overlay = has_overlay;
    const HfConfigView view(&*doc, has_overlay ? overlay : nullptr);

    out.model_type = view.str("model_type").value_or("");
    if (const Json* archs = view.find("architectures")) {
        if (archs->type == Json::Type::Array) {
            for (const Json& item : archs->array) {
                if (item.type == Json::Type::String) out.architectures.push_back(item.str);
            }
        }
    }
    out.vocab_size = view.u64({"vocab_size"});
    out.hidden_size = view.u64({"hidden_size", "n_embd", "d_model", "embed_dim", "hidden_dim"});
    out.num_hidden_layers = view.u64({"num_hidden_layers", "n_layer", "num_layers", "n_layers"});
    out.num_attention_heads = view.u64({"num_attention_heads", "n_head", "num_heads", "n_heads"});
    out.num_key_value_heads = view.u64({"num_key_value_heads", "num_kv_heads", "n_kv_heads", "num_query_groups"});
    out.intermediate_size = view.u64({"intermediate_size", "n_inner", "ffn_dim", "n_ff"});
    out.num_experts = view.u64({"num_experts", "n_expert", "num_local_experts", "num_expert", "n_routed_experts"});
    out.num_experts_per_tok = view.u64({"num_experts_per_tok", "n_expert_used", "num_selected_experts"});
    out.shared_expert_intermediate_size = view.u64({"shared_expert_intermediate_size", "shared_intermediate_size"});
    out.max_position_embeddings = view.u64({"max_position_embeddings", "max_seq_len", "n_positions", "seq_length"});
    out.sliding_window = view.u64({"sliding_window"});
    out.head_dim = view.u64({"head_dim"});
    out.rotary_dim = view.u64({"rotary_dim"});
    if (auto v = view.find("partial_rotary_factor")) {
        out.partial_rotary_factor = json_f64(v);
    }
    out.rope_theta = view.rope_f64({"rope_theta", "theta"});
    if (!out.rope_theta) out.rope_theta = view.f64({"rope_theta"}); // legacy root location
    if (auto t = view.rope_str("rope_type")) {
        out.rope_scaling_type = lower_ascii(*t);
    } else if (auto t = view.rope_str("type")) {
        out.rope_scaling_type = lower_ascii(*t);
    }
    out.rope_scaling_factor = view.rope_f64({"factor"});
    out.rope_original_max_position_embeddings =
        view.rope_u64({"original_max_position_embeddings"});
    out.rms_norm_eps = view.f64({"rms_norm_eps", "layer_norm_epsilon", "norm_eps"});
    out.tie_word_embeddings = view.boolean("tie_word_embeddings");
    if (!out.tie_word_embeddings) out.tie_word_embeddings = view.boolean("tie_embeddings");
    out.attention_bias = view.boolean("attention_bias");
    out.dtype = view.str("dtype").value_or(view.str("torch_dtype").value_or(""));
    // dtype in newer checkpoints may live only at the root even when a
    // text_config overlay exists; the view already falls back to root.
    out.bos_token_ids = id_list(view.find("bos_token_id"));
    out.eos_token_ids = id_list(view.find("eos_token_id"));
    out.pad_token_id = id_scalar(view.find("pad_token_id"));
    out.use_cache = view.boolean("use_cache");
    out.hidden_act = view.str("hidden_act").value_or("");
    error.clear();
    return true;
}

bool parse_hf_generation_config(const std::string& text, HfGenerationConfig& out, std::string& error) {
    out = HfGenerationConfig{};
    auto doc = parse_json_text(text);
    if (!doc || doc->type != Json::Type::Object) {
        error = "generation_config.json is not a valid JSON object";
        return false;
    }
    const Json& root = *doc;
    out.bos_token_ids = id_list(root.find("bos_token_id"));
    out.eos_token_ids = id_list(root.find("eos_token_id"));
    out.pad_token_id = id_scalar(root.find("pad_token_id"));
    out.do_sample = json_bool(root.find("do_sample"));
    out.temperature = json_f64(root.find("temperature"));
    out.top_p = json_f64(root.find("top_p"));
    if (auto v = json_u64(root.find("top_k"))) out.top_k = *v;
    out.repetition_penalty = json_f64(root.find("repetition_penalty"));
    if (auto v = json_u64(root.find("no_repeat_ngram_size"))) out.no_repeat_ngram_size = *v;
    if (auto v = json_u64(root.find("num_beams"))) out.num_beams = *v;
    out.length_penalty = json_f64(root.find("length_penalty"));
    if (auto v = json_u64(root.find("max_new_tokens"))) out.max_new_tokens = *v;
    if (auto v = json_u64(root.find("max_length"))) out.max_length = *v;
    if (auto v = json_u64(root.find("min_new_tokens"))) out.min_new_tokens = *v;
    if (const Json* es = root.find("early_stopping")) {
        if (es->type == Json::Type::Bool) out.early_stopping = es->boolean ? "true" : "false";
        else if (es->type == Json::Type::String) out.early_stopping = es->str;
    }
    out.transformers_version = json_str(root.find("transformers_version")).value_or("");
    error.clear();
    return true;
}

bool load_hf_config_bundle(const std::string& dir, HfConfigBundle& out, std::string& error,
                           bool require_generation) {
   out = HfConfigBundle{};
    auto config_text = read_text_file(join_dir(dir, "config.json"));
    if (!config_text) {
        error = "missing config.json in input directory: " + dir;
        return false;
    }
    if (!parse_hf_pretrained_config(*config_text, out.pretrained, error)) return false;
    auto gen_text = read_text_file(join_dir(dir, "generation_config.json"));
    if (!gen_text) {
        if (require_generation) {
            error = "missing generation_config.json in input directory: " + dir;
            return false;
        }
        return true;
    }
    if (!parse_hf_generation_config(*gen_text, out.generation, error)) return false;
    out.has_generation = true;
    return true;
}

HfArchMapping hf_config_to_arch_hparams(const HfPretrainedConfig& cfg) {
    HfArchMapping result;
    result.model_type = cfg.model_type;
    result.sliding_window = cfg.sliding_window;
    result.tie_word_embeddings = cfg.tie_word_embeddings;

    std::string family = lower_ascii(cfg.model_type);
    if (family.empty() && !cfg.architectures.empty()) {
        family = lower_ascii(family_base(cfg.architectures.front()));
    }
    if (family.empty()) {
        result.error = "hf config has neither model_type nor architectures[0]";
        return result;
    }

    // Family -> Fusion backbone wire. Text decoders only; encoders,
    // seq2seq, vision and audio families fail loudly (see inventory).
    struct FamilyRule {
        const char* family;
        const char* wire;
        const char* note;
    };
    static const FamilyRule kRules[] = {
        {"llama", "llama", "dense llama backbone"},
        {"mistral", "llama", "mistral runs on the llama backbone; sliding window is recorded but has no Fusion hyperparameter slot yet"},
        {"internlm3", "llama", "internlm3 routes through the llama backbone (as in the HF converter)"},
        {"internlm2", "internlm2", "dense internlm2 backbone"},
        {"mixtral", "llama", "mixtral MoE on the llama MoE branch (num_local_experts/num_experts_per_tok)"},
        {"qwen2", "qwen2", "dense qwen2 backbone"},
        {"qwen3", "qwen3", "dense qwen3 backbone (q/k norms from tensor presence, not config)"},
        {"qwen2_moe", "qwen2moe", "qwen2 MoE backbone"},
        {"qwen3_moe", "qwen3moe", "qwen3 MoE backbone"},
        {"gemma", "gemma", "gemma text backbone"},
        {"gemma2", "gemma2", "gemma2 text backbone (soft-capping read from config by converter, not here)"},
        {"gemma3", "gemma3", "gemma3 text_config backbone; vision tower not mapped"},
        {"gemma3_text", "gemma3", "gemma3 text-only config"},
        {"granite", "granite", "granite backbone"},
        {"olmo2", "olmo2", "olmo2 backbone"},
        {"olmo3", "olmo2", "olmo3 text decoder on the olmo2 backbone (attention-sink/rotary extras have no Fusion slot yet)"},
        {"phi", "phi2", "phi (v1) sizes on the phi2 sequential-GELU backbone family"},
        {"phi2", "phi2", "phi2 backbone"},
        {"gpt_bigcode", "starcoder2", "gpt_bigcode decoder sizes on the starcoder2 backbone family"},
        {"starcoder2", "starcoder2", "starcoder2 backbone"},
        {"bloom", "bloom", "bloom backbone (untied embeddings)"},
        {"falcon", "falcon", "falcon backbone"},
        {"mpt", "mpt", "mpt sizes; attn_config sub-fields beyond geometry not mapped here"},
        {"openelm", "openelm", "openelm sizes (head_dim_v differs in the builder, not config)"},
        {"stablelm", "stablelm", "stablelm backbone family"},
        {"exaone", "exaone", "exaone backbone"},
        {"baichuan", "baichuan", "baichuan backbone"},
        {"arcee", "arcee", "arcee backbone"},
        {"smollm3", "smollm3", "smollm3 backbone"},
        {"olmoe", "olmoe", "olmoe backbone"},
        {"seed_oss", "seed_oss", "seed-oss backbone"},
        {"cohere", "command-r", "cohere parallel-residual layer-norm decoder on the command-r backbone (logit_scale; interleaved rope; layer_norm_eps)"},
        {"command-r", "command-r", "command-r alias for the cohere backbone"},
        {"ministral", "qwen2", "ministral qwen2-style dense decoder (sliding window recorded but has no Fusion SWA slot)"},
        {"helium", "llama", "helium dense llama backbone; checkpoint q/k already in interleaved-rope layout; no +1 norms; untied output"},
        {"granitemoeshared", "granitemoe", "granitemoeshared on the granitemoe backbone (shared expert from shared_intermediate_size; fused gate_up experts split by converter)"},
        {"sarvam_moe", "bailingmoe2", "sarvam_moe shares the bailingmoe2 wire (full rotary; expert-bias zero-mean normalization in converter)"},
        {"granitemoe_swa", "granite_swa", "granitemoe_swa MoE on the granite_swa backbone (sliding window + sinks; shared expert from shared_intermediate_size)"},
        {"granitemoehybrid", "granitehybrid", "granitemoehybrid per-layer Mamba2/attention hybrid (recurrent pattern + ssm sizes have no FusionArchHyperparams slot; converter emits them as metadata)"},
        {"glm", "chatglm", "glm (modern HF modeling) on the chatglm backbone (separate q/k/v, fused gate_up_proj, partial rotary 0.5 default; rms_norm_eps)"},
        {"bamba", "granitehybrid", "bamba dense-MLP hybrid shares the granitehybrid conversion (recurrent pattern from layers_block_type; no FusionArchHyperparams slot)"},
        {"cwm", "llama", "cwm dense llama backbone (llama3 rope scaling via converter rope_freqs; sliding_window/layer_types recorded but no Fusion SWA slot, as for mistral)"},
        {"hyperclovax", "granite", "hyperclovax granite-family decoder with peri-layer post norms (use_post_norm tensors probed by builder; scales via granite metadata)"},
        {"vaultgemma", "gemma2", "vaultgemma gemma2 variant without post-attention/post-ffw norms (builder probes post-norm presence; query_pre_attn_scalar scale + sliding pattern via converter metadata)"},
        {"ministral3", "mistral3", "ministral3 dense decoder on the mistral3 backbone (yarn rope + llama4 temperature scaling + sliding pattern emitted as converter metadata)"},
        {"biogpt", "gpt2", "biogpt decoder on the gpt2 backbone (learned positions, fused qkv on load; embedding scale via converter metadata)"},
        {"qwen3_next", "qwen3next", "qwen3_next gated-delta hybrid on the qwen3next backbone (recurrent pattern + ssm sizes via converter metadata)"},
        {"kimi_linear", "kimi-linear", "kimi_linear hybrid MLA+KDA decoder on the kimi-linear backbone (converter spec landed; builder implemented)"},
        {"muse_spark", "muse-spark", "muse_spark latent-MoE decoder on the muse-spark backbone (residual gates + synthesized qk norms via converter)"},
        {"glm4_moe_lite", "deepseek2", "glm4_moe_lite (DeepseekV2 MLA lineage) on the deepseek2 backbone; converter spec landed in converters waves"},
        {"solar_open", "glm4moe", "solar_open tensor-identical to GLM4_MOE on the glm4moe backbone (builder rope_mode caveat: see inventory row)"},
        {"hunyuan_v1_dense", "hunyuan-dense", "hunyuan_v1_dense on the hunyuan-dense backbone (qk layernorm rules in converter spec)"},
        {"hunyuan_v1_moe", "hunyuan-moe", "hunyuan_v1_moe on the hunyuan-moe backbone (uniform per-layer moe arrays required by spec)"},
        {"youtu", "deepseek2", "youtu MLA dense decoder on the deepseek2 backbone (spec hf_archs alias)"},
        {"glm_moe_dsa", "glm-dsa", "glm_moe_dsa on the glm-dsa wire (converter spec landed; builder pending - see inventory row)"},
        {"mimo_v2_flash", "mimo2", "mimo_v2_flash on the mimo2 wire (converter spec landed; builder pending - see inventory row)"},
        {"zaya", "zaya1", "zaya on the zaya1 wire (converter spec landed; builder pending - see inventory row)"},
    };
    const FamilyRule* rule = nullptr;
    for (const FamilyRule& candidate : kRules) {
        if (family == candidate.family) { rule = &candidate; break; }
    }
    if (rule == nullptr) {
        result.error = "no Fusion text-decoder backbone mapping for HF family '" + family +
                       "' (vision/audio/encoder/seq2seq or not yet mapped; see docs/hf-transformers-inventory.md)";
        return result;
    }
    result.wire_arch = rule->wire;
    result.note = rule->note;

    auto fail = [&](const std::string& message) {
        result.error = message;
        result.ok = false;
    };
    if (!cfg.hidden_size || *cfg.hidden_size == 0) { fail("hf config missing hidden_size"); return result; }
    if (!cfg.num_hidden_layers || *cfg.num_hidden_layers == 0) { fail("hf config missing num_hidden_layers"); return result; }
    if (!cfg.vocab_size || *cfg.vocab_size == 0) { fail("hf config missing vocab_size"); return result; }

    uint64_t n_head = cfg.num_attention_heads.value_or(0);
    uint64_t head_dim = cfg.head_dim.value_or(0);
    if (n_head == 0) {
        fail("hf config missing num_attention_heads");
        return result;
    }
    if (head_dim == 0) {
        if (*cfg.hidden_size % n_head != 0) {
            fail("hf config hidden_size not divisible by num_attention_heads and no head_dim");
            return result;
        }
        head_dim = *cfg.hidden_size / n_head;
    }
    FusionArchHyperparams& hp = result.hp;
    hp.arch_wire = rule->wire;
    hp.n_vocab = static_cast<uint32_t>(*cfg.vocab_size);
    hp.n_embd = static_cast<uint32_t>(*cfg.hidden_size);
    hp.n_layer_all = static_cast<uint32_t>(*cfg.num_hidden_layers);
    hp.n_head_ = static_cast<uint32_t>(n_head);
    hp.n_head_kv_ = static_cast<uint32_t>(cfg.num_key_value_heads.value_or(n_head));
    hp.n_ff = static_cast<uint32_t>(cfg.intermediate_size.value_or(0));
    hp.n_expert = static_cast<uint32_t>(cfg.num_experts.value_or(0));
    hp.n_expert_used = static_cast<uint32_t>(cfg.num_experts_per_tok.value_or(0));
    hp.n_ff_shexp = static_cast<uint32_t>(cfg.shared_expert_intermediate_size.value_or(0));
    hp.n_ctx_train = static_cast<uint32_t>(cfg.max_position_embeddings.value_or(0));
    hp.n_embd_head_k_ = static_cast<uint32_t>(head_dim);
    hp.n_embd_head_v_ = static_cast<uint32_t>(head_dim);
    uint64_t rot = head_dim;
    if (cfg.rotary_dim && *cfg.rotary_dim > 0) {
        rot = *cfg.rotary_dim; // phi-family explicit rotary width
    } else if (cfg.partial_rotary_factor && *cfg.partial_rotary_factor > 0.0 && *cfg.partial_rotary_factor < 1.0) {
        rot = static_cast<uint64_t>(static_cast<double>(head_dim) * *cfg.partial_rotary_factor);
        if (rot == 0) rot = head_dim;
    }
    hp.n_rot_ = static_cast<uint32_t>(rot);
    hp.rope_freq_base_train = static_cast<float>(cfg.rope_theta.value_or(10000.0));
    hp.f_norm_rms_eps = static_cast<float>(cfg.rms_norm_eps.value_or(1e-5));
    hp.f_norm_eps = hp.f_norm_rms_eps;
    if (cfg.rope_scaling_type == "longrope") {
        hp.rope_scaling_type_train = FusionArchHyperparams::kRopeScalingLongrope;
    }
    if (cfg.sliding_window && *cfg.sliding_window > 0) {
        result.note += "; sliding_window=" + std::to_string(*cfg.sliding_window) +
                       " recorded in mapping (no FusionArchHyperparams slot; SWA builders pending)";
    }
    if (cfg.head_dim && *cfg.hidden_size % n_head != 0) {
        result.note += "; explicit head_dim used (hidden_size not divisible by heads)";
    }
    result.ok = true;
    return result;
}

} // namespace adapters
} // namespace quant
