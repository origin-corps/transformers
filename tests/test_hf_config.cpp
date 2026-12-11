// test_hf_config.cpp - HF config/tokenizer spec readers (FINAL WAVE HF slice).
//
// Synthetic in-test fixtures only (no downloaded weights or configs):
//  (a) PretrainedConfig/generation_config parsing + text_config overlay
//  (b) tokenizer.json (BPE / WordPiece / Unigram) -> VocabConfig sessions,
//      with WordPiece/Unigram equivalence against hand-built VocabConfigs
//      in the test_vocab_sessions surface form
//  (c) GAP text-decoder families (mistral, mixtral, internlm3, olmo3, phi,
//      gpt_bigcode) mapped to FusionArchHyperparams; llama-backbone
//      families additionally verified through a mock graph
//      (build_mock_dense_bytes -> make_arch_model_from_bytes ->
//      build_arch_graph, the test_arch_models pattern).
// Never run grammar tests from here; this binary is self-contained.

#include "adapters/hf_config.h"
#include "adapters/hf_json.h"
#include "adapters/hf_tokenizer_spec.h"

#include <quant/arch_models.h>
#include <quant/arch_registry.h>
#include <quant/mock_gguf.h>
#include <quant/vocab.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>

namespace {

int failures = 0;

void check(bool cond, const char * label) {
    if (!cond) {
        std::printf("FAIL: %s\n", label);
        ++failures;
    } else {
        std::printf("ok: %s\n", label);
    }
}

// Named hfconfig_near (not near): <windows.h> via quant/vocab.h ->
// quant/gguf_min.h pulls shared/minwindef.h, which empty-macros the
// identifiers near/far on Windows; a function named near() then fails
// to compile under MSVC/clang-cl (C2062 / expected unqualified-id).
bool hfconfig_near(double a, double b) {
    return std::fabs(a - b) < 1e-9;
}

using namespace quant::adapters;

HfPretrainedConfig parse_ok(const std::string & text, const char * label) {
    HfPretrainedConfig cfg;
    std::string error;
    if (!parse_hf_pretrained_config(text, cfg, error)) {
        std::printf("FAIL: parse pretrained (%s): %s\n", label, error.c_str());
        ++failures;
    }
    return cfg;
}

void test_pretrained_config() {
    // llama-style with yarn rope scaling, tied embeddings, list eos.
    const auto cfg = parse_ok(R"({
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "vocab_size": 32000,
        "hidden_size": 4096,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "intermediate_size": 11008,
        "max_position_embeddings": 131072,
        "rms_norm_eps": 0.00001,
        "tie_word_embeddings": false,
        "rope_scaling": {"type": "yarn", "factor": 2.5, "original_max_position_embeddings": 4096},
        "rope_theta": 500000.0,
        "dtype": "bfloat16",
        "eos_token_id": [128001, 128009],
        "bos_token_id": 128000,
        "pad_token_id": null,
        "use_cache": true
    })",
                              "llama");
    check(cfg.model_type == "llama", "pretrained model_type");
    check(cfg.architectures.size() == 1 && cfg.architectures[0] == "LlamaForCausalLM", "pretrained architectures");
    check(cfg.vocab_size && *cfg.vocab_size == 32000, "pretrained vocab_size");
    check(cfg.hidden_size && *cfg.hidden_size == 4096, "pretrained hidden_size");
    check(cfg.num_hidden_layers && *cfg.num_hidden_layers == 32, "pretrained layers");
    check(cfg.num_key_value_heads && *cfg.num_key_value_heads == 8, "pretrained kv heads");
    check(cfg.rope_theta && hfconfig_near(*cfg.rope_theta, 500000.0), "pretrained rope_theta");
    check(cfg.rope_scaling_type == "yarn", "pretrained rope_scaling type from rope_scaling.type");
    check(cfg.rope_scaling_factor && hfconfig_near(*cfg.rope_scaling_factor, 2.5), "pretrained rope factor");
    check(cfg.rope_original_max_position_embeddings && *cfg.rope_original_max_position_embeddings == 4096,
          "pretrained rope original max pos");
    check(cfg.tie_word_embeddings && !*cfg.tie_word_embeddings, "pretrained tie_word_embeddings false");
    check(cfg.dtype == "bfloat16", "pretrained dtype");
    check(cfg.eos_token_ids.size() == 2 && cfg.eos_token_ids[1] == 128009, "pretrained eos list");
    check(!cfg.pad_token_id, "pretrained null pad stays absent");
    check(!cfg.has_text_overlay, "pretrained no overlay");

    // text_config overlay wins; root supplies missing fields.
    const auto overlay = parse_ok(R"({
        "model_type": "gemma3",
        "architectures": ["Gemma3ForConditionalGeneration"],
        "hidden_size": 9999,
        "vocab_size": 262208,
        "torch_dtype": "bfloat16",
        "text_config": {
            "hidden_size": 2304,
            "num_hidden_layers": 26,
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
            "intermediate_size": 9216,
            "head_dim": 256,
            "sliding_window": 1024,
            "max_position_embeddings": 131072,
            "rope_theta": 1000000.0,
            "rms_norm_eps": 0.000001
        }
    })",
                                  "gemma3 overlay");
    check(overlay.has_text_overlay, "overlay detected");
    check(overlay.hidden_size && *overlay.hidden_size == 2304, "overlay hidden_size wins over root");
    check(overlay.vocab_size && *overlay.vocab_size == 262208, "overlay falls back to root vocab_size");
    check(overlay.head_dim && *overlay.head_dim == 256, "overlay head_dim");
    check(overlay.sliding_window && *overlay.sliding_window == 1024, "overlay sliding_window");
    check(overlay.dtype == "bfloat16", "legacy torch_dtype alias");

    // Malformed document fails loudly.
    HfPretrainedConfig bad;
    std::string error;
    check(!parse_hf_pretrained_config("{not json", bad, error), "malformed config rejected");
    check(!parse_hf_pretrained_config("[1,2]", bad, error), "non-object config rejected");
}

void test_generation_config() {
    HfGenerationConfig gen;
    std::string error;
    const bool ok = parse_hf_generation_config(R"({
        "bos_token_id": 128000,
        "pad_token_id": 128004,
        "eos_token_id": [128001, 128008],
        "do_sample": true,
        "temperature": 0.6,
        "top_p": 0.9,
        "top_k": 40,
        "repetition_penalty": 1.05,
        "no_repeat_ngram_size": 3,
        "num_beams": 4,
        "max_new_tokens": 512,
        "transformers_version": "4.57.0"
    })",
                                               gen, error);
    check(ok, "generation config parses");
    check(gen.bos_token_ids.size() == 1 && gen.bos_token_ids[0] == 128000, "gen bos");
    check(gen.eos_token_ids.size() == 2 && gen.eos_token_ids[1] == 128008, "gen eos list");
    check(gen.pad_token_id && *gen.pad_token_id == 128004, "gen pad");
    check(gen.do_sample && *gen.do_sample, "gen do_sample");
    check(gen.temperature && hfconfig_near(*gen.temperature, 0.6), "gen temperature");
    check(gen.top_p && hfconfig_near(*gen.top_p, 0.9), "gen top_p");
    check(gen.top_k && *gen.top_k == 40, "gen top_k");
    check(gen.repetition_penalty && hfconfig_near(*gen.repetition_penalty, 1.05), "gen repetition_penalty");
    check(gen.max_new_tokens && *gen.max_new_tokens == 512, "gen max_new_tokens");
    check(gen.transformers_version == "4.57.0", "gen transformers_version");

    // Bundle load from a temporary directory (config required, gen optional).
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "fusion_hf_config_test_bundle";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    {
        std::ofstream(dir / "config.json")
            << R"({"model_type":"llama","hidden_size":32,"num_hidden_layers":2,"num_attention_heads":4,"vocab_size":50})";
        std::ofstream(dir / "generation_config.json") << R"({"do_sample":false,"temperature":1.0})";
    }
    HfConfigBundle bundle;
    check(load_hf_config_bundle(dir.string(), bundle, error), "bundle loads");
    check(bundle.pretrained.model_type == "llama", "bundle pretrained model_type");
    check(bundle.has_generation && bundle.generation.do_sample && !*bundle.generation.do_sample, "bundle generation");
    fs::remove_all(dir, ec);
    HfConfigBundle missing;
    check(!load_hf_config_bundle(dir.string(), missing, error), "bundle missing config fails");
}

quant::MockArchSpec mock_spec_from_hparams(const HfArchMapping & mapping) {
    quant::MockArchSpec spec;
    spec.wire = mapping.wire_arch;
    spec.n_vocab = mapping.hp.n_vocab;
    spec.n_layer = mapping.hp.n_layer_all;
    spec.n_embd = mapping.hp.n_embd;
    spec.n_head = mapping.hp.n_head_;
    spec.n_head_kv = mapping.hp.n_head_kv_;
    spec.n_ff = mapping.hp.n_ff;
    spec.n_expert = mapping.hp.n_expert;
    spec.n_expert_used = mapping.hp.n_expert_used;
    spec.n_ff_shexp = mapping.hp.n_ff_shexp;
    return spec;
}

void check_mock_graph(const HfArchMapping & mapping, const char * label, bool expect_moe) {
    const auto spec = mock_spec_from_hparams(mapping);
    auto res = quant::make_arch_model_from_bytes(quant::build_mock_dense_bytes(spec));
    if (!res.model)
        std::printf("  factory error (%s): %s\n", label, res.error.c_str());
    check(res.model != nullptr, label);
    if (!res.model)
        return;
    const quant::FusionUbatch ub{ 3, 3, 1 };
    auto graph = res.model->build_arch_graph(ub, {});
    check(graph != nullptr, "mock graph built");
    if (!graph)
        return;
    check(graph->t_logits.ne_dim(0) == static_cast<int64_t>(mapping.hp.n_vocab), "mock graph logits vocab dim");
    check(graph->t_logits.ne_dim(1) == 3, "mock graph logits batch dim");
    if (expect_moe) {
        check(graph->node_count(quant::FusionOp::kMulMatId) >= 1, "mock graph moe expert nodes");
    } else {
        check(graph->node_count(quant::FusionOp::kAttn) == static_cast<int>(mapping.hp.n_layer_all),
              "mock graph attn nodes per layer");
    }
}

void test_arch_mapping() {
    // GAP family: mistral -> llama backbone, sliding window recorded.
    const auto mistral = hf_config_to_arch_hparams(parse_ok(R"({
        "model_type": "mistral", "architectures": ["MistralForCausalLM"],
        "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "intermediate_size": 64, "vocab_size": 50,
        "max_position_embeddings": 128, "rope_theta": 10000.0,
        "sliding_window": 4096, "rms_norm_eps": 0.00001, "tie_word_embeddings": false
    })",
                                                            "mistral"));
    check(mistral.ok, "mistral (GAP) maps");
    check(mistral.wire_arch == "llama", "mistral backbone wire llama");
    check(mistral.hp.n_embd == 32 && mistral.hp.n_layer_all == 2 && mistral.hp.n_head_ == 4 &&
              mistral.hp.n_head_kv_ == 2 && mistral.hp.n_ff == 64,
          "mistral hparams geometry");
    check(mistral.hp.n_embd_head_k_ == 8 && mistral.hp.n_rot_ == 8, "mistral head/rot dims");
    check(mistral.sliding_window && *mistral.sliding_window == 4096, "mistral sliding window recorded");
    check_mock_graph(mistral, "mistral mock graph (llama backbone)", false);

    // GAP family: mixtral -> llama MoE branch.
    const auto mixtral = hf_config_to_arch_hparams(parse_ok(R"({
        "model_type": "mixtral", "architectures": ["MixtralForCausalLM"],
        "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "intermediate_size": 64, "vocab_size": 50,
        "num_local_experts": 4, "num_experts_per_tok": 2,
        "max_position_embeddings": 128, "rope_theta": 1000000.0
    })",
                                                            "mixtral"));
    check(mixtral.ok && mixtral.wire_arch == "llama", "mixtral (GAP) maps to llama MoE");
    check(mixtral.hp.n_expert == 4 && mixtral.hp.n_expert_used == 2, "mixtral expert counts");
    check_mock_graph(mixtral, "mixtral mock graph (llama MoE)", true);

    // GAP family: internlm3 -> llama backbone.
    const auto internlm3 = hf_config_to_arch_hparams(parse_ok(R"({
        "model_type": "internlm3", "architectures": ["InternLM3ForCausalLM"],
        "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
        "intermediate_size": 64, "vocab_size": 50, "max_position_embeddings": 128
    })",
                                                              "internlm3"));
    check(internlm3.ok && internlm3.wire_arch == "llama", "internlm3 (GAP) maps to llama");
    check(internlm3.hp.n_head_kv_ == 4, "internlm3 kv heads default to attention heads");
    check_mock_graph(internlm3, "internlm3 mock graph (llama backbone)", false);

    // GAP family: olmo3 -> olmo2 backbone (hparams-level; mock bytes are
    // llama/qwen-shaped, so no graph claim is made for olmo2 wire).
    const auto olmo3 = hf_config_to_arch_hparams(parse_ok(R"({
        "model_type": "olmo3", "architectures": ["Olmo3ForCausalLM"],
        "hidden_size": 2048, "num_hidden_layers": 16, "num_attention_heads": 16,
        "num_key_value_heads": 16, "intermediate_size": 8192, "vocab_size": 50304,
        "max_position_embeddings": 8192, "rope_theta": 500000.0
    })",
                                                          "olmo3"));
    check(olmo3.ok && olmo3.wire_arch == "olmo2", "olmo3 (GAP) maps to olmo2");
    check(olmo3.hp.n_embd_head_k_ == 128 && olmo3.hp.n_embd == 2048, "olmo3 head dim");

    // GAP family: phi (v1 fields n_embd/n_inner/rotary_dim) -> phi2.
    const auto phi = hf_config_to_arch_hparams(parse_ok(R"({
        "model_type": "phi", "architectures": ["PhiForCausalLM"],
        "n_embd": 2560, "n_layer": 32, "n_head": 32, "n_inner": 10240,
        "vocab_size": 51200, "rotary_dim": 80, "max_position_embeddings": 2048
    })",
                                                        "phi"));
    check(phi.ok && phi.wire_arch == "phi2", "phi (GAP) maps to phi2");
    check(phi.hp.n_embd == 2560 && phi.hp.n_ff == 10240, "phi geometry from n_embd/n_inner");
    check(phi.hp.n_rot_ == 80, "phi rotary_dim -> n_rot");

    // GAP family: gpt_bigcode -> starcoder2 backbone family.
    const auto bigcode = hf_config_to_arch_hparams(parse_ok(R"({
        "model_type": "gpt_bigcode", "n_embd": 1024, "n_layer": 24, "n_head": 16,
        "n_inner": 4096, "vocab_size": 49152
    })",
                                                            "gpt_bigcode"));
    check(bigcode.ok && bigcode.wire_arch == "starcoder2", "gpt_bigcode (GAP) maps to starcoder2");

    // Explicit head_dim with non-divisible hidden (gemma-style).
    const auto gemma3 = hf_config_to_arch_hparams(parse_ok(R"({
        "model_type": "gemma3", "architectures": ["Gemma3ForConditionalGeneration"],
        "text_config": {"hidden_size": 2304, "num_hidden_layers": 26, "num_attention_heads": 4,
                        "num_key_value_heads": 1, "intermediate_size": 9216, "vocab_size": 262208,
                        "head_dim": 256, "sliding_window": 1024, "max_position_embeddings": 131072}
    })",
                                                           "gemma3 mapping"));
    check(gemma3.ok && gemma3.wire_arch == "gemma3", "gemma3 text config maps");
    check(gemma3.hp.n_embd_head_k_ == 256 && gemma3.hp.n_head_kv_ == 1, "gemma3 head geometry");

    // GAP family: cohere -> command-r backbone (parallel-residual LN decoder).
    const auto cohere = hf_config_to_arch_hparams(parse_ok(R"({
        "model_type": "cohere", "architectures": ["CohereForCausalLM"],
        "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 4, "intermediate_size": 64, "vocab_size": 50,
        "max_position_embeddings": 128, "rope_theta": 8000000.0,
        "layer_norm_eps": 1e-5, "logit_scale": 0.0625, "tie_word_embeddings": true
    })",
                                                           "cohere"));
    check(cohere.ok, "cohere (GAP) maps");
    check(cohere.wire_arch == "command-r", "cohere backbone wire command-r");
    check(cohere.hp.n_embd == 32 && cohere.hp.n_layer_all == 2 && cohere.hp.n_head_ == 4 && cohere.hp.n_head_kv_ == 4 &&
              cohere.hp.n_ff == 64,
          "cohere hparams geometry");
    check(cohere.tie_word_embeddings && *cohere.tie_word_embeddings, "cohere tied embeddings recorded");

    // GAP family: ministral -> qwen2 backbone.
    const auto ministral = hf_config_to_arch_hparams(parse_ok(R"({
        "model_type": "ministral", "architectures": ["MinistralForCausalLM"],
        "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "intermediate_size": 64, "vocab_size": 50,
        "max_position_embeddings": 128, "rope_theta": 10000.0, "sliding_window": 8192
    })",
                                                              "ministral"));
    check(ministral.ok && ministral.wire_arch == "qwen2", "ministral (GAP) maps to qwen2");
    check(ministral.hp.n_head_kv_ == 2 && ministral.hp.n_embd_head_k_ == 8, "ministral geometry");
    check(ministral.sliding_window && *ministral.sliding_window == 8192, "ministral sliding window recorded");
    check_mock_graph(ministral, "ministral mock graph (qwen2 backbone)", false);

    // GAP family: helium -> llama backbone.
    const auto helium = hf_config_to_arch_hparams(parse_ok(R"({
        "model_type": "helium", "architectures": ["HeliumForCausalLM"],
        "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 4, "intermediate_size": 64, "vocab_size": 50,
        "max_position_embeddings": 4096, "rope_theta": 10000.0, "rms_norm_eps": 1e-8
    })",
                                                           "helium"));
    check(helium.ok && helium.wire_arch == "llama", "helium (GAP) maps to llama");
    check(helium.hp.f_norm_rms_eps == 1e-8f, "helium rms norm eps passthrough");
    check_mock_graph(helium, "helium mock graph (llama backbone)", false);

    // GAP family: granitemoeshared -> granitemoe backbone (hparams-level;
    // generic mock bytes lack the wire's logit_scale/qk metadata, so no
    // mock-graph claim is made here; converter+builder covered elsewhere).
    const auto granitemoeshared = hf_config_to_arch_hparams(parse_ok(R"({
        "model_type": "granitemoeshared", "architectures": ["GraniteMoeSharedForCausalLM"],
        "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "intermediate_size": 64, "vocab_size": 50,
        "num_local_experts": 4, "num_experts_per_tok": 2,
        "shared_intermediate_size": 16,
        "max_position_embeddings": 128, "rope_theta": 10000.0, "rms_norm_eps": 0.00001
    })",
                                                                     "granitemoeshared"));
    check(granitemoeshared.ok && granitemoeshared.wire_arch == "granitemoe",
          "granitemoeshared (GAP) maps to granitemoe");
    check(granitemoeshared.hp.n_expert == 4 && granitemoeshared.hp.n_expert_used == 2 &&
              granitemoeshared.hp.n_ff_shexp == 16 && granitemoeshared.hp.n_head_kv_ == 2,
          "granitemoeshared expert geometry");

    // GAP family: sarvam_moe -> bailingmoe2 wire (hparams-level; same mock
    // limitation as above).
    const auto sarvam = hf_config_to_arch_hparams(parse_ok(R"({
        "model_type": "sarvam_moe", "architectures": ["SarvamMoEForCausalLM"],
        "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 1, "intermediate_size": 64, "vocab_size": 50,
        "n_routed_experts": 4, "num_experts_per_tok": 6,
        "max_position_embeddings": 128, "rope_theta": 10000.0, "rms_norm_eps": 0.00001
    })",
                                                           "sarvam_moe"));
    check(sarvam.ok && sarvam.wire_arch == "bailingmoe2", "sarvam_moe (GAP) maps to bailingmoe2");
    check(sarvam.hp.n_expert == 4 && sarvam.hp.n_expert_used == 6 && sarvam.hp.n_head_kv_ == 1,
          "sarvam_moe expert geometry");

    // GAP family: granitemoe_swa -> granite_swa MoE branch (hparams-level).
    const auto granitemoe_swa = hf_config_to_arch_hparams(parse_ok(R"({
        "model_type": "granitemoe_swa", "architectures": ["GraniteMoeSWAForCausalLM"],
        "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "intermediate_size": 64, "vocab_size": 50,
        "num_local_experts": 4, "num_experts_per_tok": 2,
        "shared_intermediate_size": 16, "sliding_window": 4096,
        "max_position_embeddings": 128, "rope_theta": 10000.0, "rms_norm_eps": 0.00001
    })",
                                                                   "granitemoe_swa"));
    check(granitemoe_swa.ok && granitemoe_swa.wire_arch == "granite_swa", "granitemoe_swa (GAP) maps to granite_swa");
    check(granitemoe_swa.hp.n_expert == 4 && granitemoe_swa.hp.n_ff_shexp == 16 && granitemoe_swa.sliding_window &&
              *granitemoe_swa.sliding_window == 4096,
          "granitemoe_swa expert/sliding geometry");

    // GAP family: granitemoehybrid -> granitehybrid (hparams-level; ssm
    // sizes + recurrent pattern have no FusionArchHyperparams slot and are
    // emitted as converter metadata instead).
    const auto granitemoehybrid = hf_config_to_arch_hparams(parse_ok(R"({
        "model_type": "granitemoehybrid", "architectures": ["GraniteMoeHybridForCausalLM"],
        "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "intermediate_size": 64, "vocab_size": 50,
        "num_local_experts": 4, "num_experts_per_tok": 2,
        "shared_intermediate_size": 16,
        "layer_types": ["mamba", "attention"],
        "max_position_embeddings": 128, "rope_theta": 10000.0, "rms_norm_eps": 0.00001
    })",
                                                                     "granitemoehybrid"));
    check(granitemoehybrid.ok && granitemoehybrid.wire_arch == "granitehybrid",
          "granitemoehybrid (GAP) maps to granitehybrid");
    check(granitemoehybrid.hp.n_expert == 4 && granitemoehybrid.hp.n_ff_shexp == 16,
          "granitemoehybrid expert geometry");

    // GAP family: glm (modern HF modeling) -> chatglm backbone (hparams-level).
    const auto glm_new = hf_config_to_arch_hparams(parse_ok(R"({
        "model_type": "glm", "architectures": ["GlmForCausalLM"],
        "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "intermediate_size": 64, "vocab_size": 50,
        "max_position_embeddings": 128, "rope_theta": 10000.0, "rms_norm_eps": 0.00000015625,
        "partial_rotary_factor": 0.5, "attention_bias": true
    })",
                                                            "glm"));
    check(glm_new.ok && glm_new.wire_arch == "chatglm", "glm (GAP) maps to chatglm");
    check(glm_new.hp.n_head_kv_ == 2 && glm_new.hp.n_rot_ == 4, "glm partial rotary dims");
    check(glm_new.hp.f_norm_rms_eps > 0.0f && glm_new.hp.f_norm_rms_eps < 1e-6f, "glm tiny rms eps");

    // GAP family: bamba -> granitehybrid (hparams-level).
    const auto bamba = hf_config_to_arch_hparams(parse_ok(R"({
        "model_type": "bamba", "architectures": ["BambaForCausalLM"],
        "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "intermediate_size": 64, "vocab_size": 50,
        "partial_rotary_factor": 0.5,
        "layers_block_type": ["linear_attention", "full_attention"],
        "max_position_embeddings": 128, "rope_theta": 10000.0, "rms_norm_eps": 0.00001
    })",
                                                          "bamba"));
    check(bamba.ok && bamba.wire_arch == "granitehybrid", "bamba (GAP) maps to granitehybrid");
    check(bamba.hp.n_rot_ == 4 && bamba.hp.n_expert == 0, "bamba dense + partial rotary geometry");

    // GAP family: cwm -> llama backbone (llama3 rope scaling handled by
    // converter rope_freqs; sliding window recorded only).
    const auto cwm = hf_config_to_arch_hparams(parse_ok(R"({
        "model_type": "cwm", "architectures": ["CwmForCausalLM"],
        "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "intermediate_size": 64, "vocab_size": 50,
        "head_dim": 128, "max_position_embeddings": 131072, "rope_theta": 1000000.0,
        "sliding_window": 8192, "rms_norm_eps": 0.00001,
        "rope_parameters": {"rope_type": "llama3", "rope_theta": 1000000.0, "factor": 16.0,
                            "high_freq_factor": 4.0, "low_freq_factor": 1.0,
                            "original_max_position_embeddings": 8192}
    })",
                                                        "cwm"));
    check(cwm.ok && cwm.wire_arch == "llama", "cwm (GAP) maps to llama");
    check(cwm.hp.n_embd_head_k_ == 128 && cwm.hp.n_head_kv_ == 2, "cwm geometry");
    check(cwm.sliding_window && *cwm.sliding_window == 8192, "cwm sliding window recorded");

    // GAP family: hyperclovax -> granite backbone (hparams-level; peri
    // post norms have no FusionArchHyperparams slot, builder probes).
    const auto hyperclovax = hf_config_to_arch_hparams(parse_ok(R"({
        "model_type": "hyperclovax", "architectures": ["HyperCLOVAXForCausalLM"],
        "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 4, "intermediate_size": 64, "vocab_size": 50,
        "max_position_embeddings": 2048, "rope_theta": 10000.0, "rms_norm_eps": 0.000001,
        "tie_word_embeddings": false, "use_post_norm": true
    })",
                                                                "hyperclovax"));
    check(hyperclovax.ok && hyperclovax.wire_arch == "granite", "hyperclovax (GAP) maps to granite");
    check(hyperclovax.hp.n_head_kv_ == 4 && hyperclovax.hp.n_ff == 64, "hyperclovax geometry");

    // GAP family: vaultgemma -> gemma2 backbone (hparams-level).
    const auto vaultgemma = hf_config_to_arch_hparams(parse_ok(R"({
        "model_type": "vaultgemma", "architectures": ["VaultGemmaForCausalLM"],
        "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "intermediate_size": 64, "vocab_size": 50,
        "head_dim": 256, "max_position_embeddings": 8192, "rms_norm_eps": 0.000001,
        "sliding_window": 4096, "query_pre_attn_scalar": 256
    })",
                                                               "vaultgemma"));
    check(vaultgemma.ok && vaultgemma.wire_arch == "gemma2", "vaultgemma (GAP) maps to gemma2");
    check(vaultgemma.hp.n_embd_head_k_ == 256 && vaultgemma.sliding_window && *vaultgemma.sliding_window == 4096,
          "vaultgemma geometry + sliding recorded");

    // GAP family: ministral3 -> mistral3 backbone (hparams-level; yarn +
    // temperature scaling emitted as converter metadata).
    const auto ministral3 = hf_config_to_arch_hparams(parse_ok(R"({
        "model_type": "ministral3", "architectures": ["Ministral3ForCausalLM"],
        "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "intermediate_size": 64, "vocab_size": 50,
        "head_dim": 128, "max_position_embeddings": 262144, "rope_theta": 1000000.0,
        "sliding_window": 4096, "rms_norm_eps": 0.00001,
        "rope_parameters": {"type": "yarn", "rope_theta": 1000000.0, "factor": 16.0,
                            "original_max_position_embeddings": 16384,
                            "llama_4_scaling_beta": 0.1}
    })",
                                                               "ministral3"));
    check(ministral3.ok && ministral3.wire_arch == "mistral3", "ministral3 (GAP) maps to mistral3");
    check(ministral3.hp.n_embd_head_k_ == 128 && ministral3.sliding_window && *ministral3.sliding_window == 4096,
          "ministral3 geometry + sliding recorded");

    // GAP family: biogpt -> gpt2 backbone (hparams-level; learned
    // positions from max_position_embeddings, no rotary).
    const auto biogpt = hf_config_to_arch_hparams(parse_ok(R"({
        "model_type": "biogpt", "architectures": ["BioGptForCausalLM"],
        "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
        "intermediate_size": 64, "vocab_size": 50,
        "max_position_embeddings": 1024, "layer_norm_eps": 0.000000000001,
        "scale_embedding": true, "tie_word_embeddings": true
    })",
                                                           "biogpt"));
    check(biogpt.ok && biogpt.wire_arch == "gpt2", "biogpt (GAP) maps to gpt2");
    check(biogpt.hp.n_ctx_train == 1024 && biogpt.hp.n_head_kv_ == 4, "biogpt geometry (MHA)");

    // Converters-wave families (batch 9): specs landed upstream; hf_config
    // rules added so config->hparams routes to the same wires.
    const auto glm4_moe_lite = hf_config_to_arch_hparams(parse_ok(R"({
        "model_type": "glm4_moe_lite", "architectures": ["Glm4MoeLiteForCausalLM"],
        "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 4, "intermediate_size": 64, "vocab_size": 50,
        "n_routed_experts": 4, "num_experts_per_tok": 2,
        "max_position_embeddings": 128, "rms_norm_eps": 0.00001
    })",
                                                                  "glm4_moe_lite"));
    check(glm4_moe_lite.ok && glm4_moe_lite.wire_arch == "deepseek2", "glm4_moe_lite (GAP) maps to deepseek2");
    check(glm4_moe_lite.hp.n_expert == 4 && glm4_moe_lite.hp.n_expert_used == 2, "glm4_moe_lite experts");

    const auto solar_open = hf_config_to_arch_hparams(parse_ok(R"({
        "model_type": "solar_open", "architectures": ["SolarOpenForCausalLM"],
        "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "intermediate_size": 64, "vocab_size": 50,
        "head_dim": 128, "max_position_embeddings": 128, "rms_norm_eps": 0.00001
    })",
                                                               "solar_open"));
    check(solar_open.ok && solar_open.wire_arch == "glm4moe", "solar_open (GAP) maps to glm4moe");

    const auto hunyuan_dense = hf_config_to_arch_hparams(parse_ok(R"({
        "model_type": "hunyuan_v1_dense", "architectures": ["HunYuanDenseV1ForCausalLM"],
        "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 4, "intermediate_size": 64, "vocab_size": 50,
        "max_position_embeddings": 128, "rms_norm_eps": 0.00001
    })",
                                                                  "hunyuan_v1_dense"));
    check(hunyuan_dense.ok && hunyuan_dense.wire_arch == "hunyuan-dense", "hunyuan_v1_dense (GAP) maps");

    const auto hunyuan_moe = hf_config_to_arch_hparams(parse_ok(R"({
        "model_type": "hunyuan_v1_moe", "architectures": ["HunYuanMoEV1ForCausalLM"],
        "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 4, "intermediate_size": 64, "vocab_size": 50,
        "num_experts": 4, "moe_topk": 2,
        "max_position_embeddings": 128, "rms_norm_eps": 0.00001
    })",
                                                                "hunyuan_v1_moe"));
    check(hunyuan_moe.ok && hunyuan_moe.wire_arch == "hunyuan-moe", "hunyuan_v1_moe (GAP) maps");
    check(hunyuan_moe.hp.n_expert == 4, "hunyuan_v1_moe experts");

    const auto youtu = hf_config_to_arch_hparams(parse_ok(R"({
        "model_type": "youtu", "architectures": ["YoutuForCausalLM"],
        "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 4, "intermediate_size": 64, "vocab_size": 50,
        "qk_nope_head_dim": 128, "qk_rope_head_dim": 64, "v_head_dim": 128,
        "max_position_embeddings": 128, "rms_norm_eps": 0.000001
    })",
                                                          "youtu"));
    check(youtu.ok && youtu.wire_arch == "deepseek2", "youtu (GAP) maps to deepseek2");

    const auto glm_dsa = hf_config_to_arch_hparams(parse_ok(R"({
        "model_type": "glm_moe_dsa", "architectures": ["GlmMoeDsaForCausalLM"],
        "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 4, "intermediate_size": 64, "vocab_size": 50,
        "max_position_embeddings": 128, "rms_norm_eps": 0.00001
    })",
                                                            "glm_moe_dsa"));
    check(glm_dsa.ok && glm_dsa.wire_arch == "glm-dsa", "glm_moe_dsa (GAP) maps to glm-dsa (builder pending)");

    const auto mimo = hf_config_to_arch_hparams(parse_ok(R"({
        "model_type": "mimo_v2_flash", "architectures": ["MiMoV2FlashForCausalLM"],
        "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "intermediate_size": 64, "vocab_size": 50,
        "head_dim": 128, "max_position_embeddings": 128, "rms_norm_eps": 0.00001
    })",
                                                         "mimo_v2_flash"));
    check(mimo.ok && mimo.wire_arch == "mimo2", "mimo_v2_flash (GAP) maps to mimo2 (builder pending)");

    const auto zaya = hf_config_to_arch_hparams(parse_ok(R"({
        "model_type": "zaya", "architectures": ["ZayaForCausalLM"],
        "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "intermediate_size": 64, "vocab_size": 50,
        "head_dim": 128, "max_position_embeddings": 128, "rms_norm_eps": 0.00001
    })",
                                                         "zaya"));
    check(zaya.ok && zaya.wire_arch == "zaya1", "zaya (GAP) maps to zaya1 (builder pending)");

    // Segment-5 families (batch 12): specs/builders landed; hf_config rules.
    const auto qwen3next = hf_config_to_arch_hparams(parse_ok(R"({
        "model_type": "qwen3_next", "architectures": ["Qwen3NextForCausalLM"],
        "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "intermediate_size": 64, "vocab_size": 50,
        "head_dim": 128, "max_position_embeddings": 128, "rms_norm_eps": 0.000001,
        "linear_key_head_dim": 128, "linear_value_head_dim": 128,
        "linear_num_key_heads": 4, "linear_num_value_heads": 16
    })",
                                                              "qwen3_next"));
    check(qwen3next.ok && qwen3next.wire_arch == "qwen3next", "qwen3_next maps to qwen3next");

    const auto kimi = hf_config_to_arch_hparams(parse_ok(R"({
        "model_type": "kimi_linear", "architectures": ["KimiLinearForCausalLM"],
        "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 4, "intermediate_size": 64, "vocab_size": 50,
        "max_position_embeddings": 128, "rms_norm_eps": 0.00001
    })",
                                                         "kimi_linear"));
    check(kimi.ok && kimi.wire_arch == "kimi-linear", "kimi_linear maps to kimi-linear");

    const auto muse = hf_config_to_arch_hparams(parse_ok(R"({
        "model_type": "muse_spark", "architectures": ["MuseSparkForConditionalGeneration"],
        "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "head_dim": 64, "intermediate_size": 64, "vocab_size": 50,
        "moe_hidden_size": 16, "moe_intermediate_size": 64, "num_local_experts": 4,
        "num_experts_per_tok": 2, "max_position_embeddings": 128, "rms_norm_eps": 0.00001,
        "sliding_window": 2048
    })",
                                                         "muse_spark"));
    check(muse.ok && muse.wire_arch == "muse-spark", "muse_spark maps to muse-spark");
    check(muse.hp.n_expert == 4 && muse.sliding_window && *muse.sliding_window == 2048,
          "muse_spark experts + sliding recorded");

    // Negative: encoder-only and vision families must fail, not approximate.
    const auto bert = hf_config_to_arch_hparams(parse_ok(R"({
        "model_type": "bert", "hidden_size": 768, "num_hidden_layers": 12,
        "num_attention_heads": 12, "intermediate_size": 3072, "vocab_size": 30522
    })",
                                                         "bert negative"));
    check(!bert.ok && bert.error.find("bert") != std::string::npos, "bert encoder rejected with reason");
    const auto vit = hf_config_to_arch_hparams(parse_ok(R"({
        "model_type": "vit", "architectures": ["ViTForImageClassification"],
        "hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 12,
        "intermediate_size": 3072, "vocab_size": 1000
    })",
                                                        "vit negative"));
    check(!vit.ok, "vit vision rejected");

    // Negative: missing geometry fields fail.
    const auto missing = hf_config_to_arch_hparams(parse_ok(R"({
        "model_type": "llama", "num_hidden_layers": 2, "vocab_size": 50
    })",
                                                            "missing hidden"));
    check(!missing.ok && missing.error.find("hidden_size") != std::string::npos, "missing hidden_size rejected");
}

const char * kSpaceMark = "\xE2\x96\x81";  // U+2581

void test_tokenizer_bpe() {
    HfTokenizerSpec spec;
    std::string error;
    const bool ok = parse_hf_tokenizer_spec(R"({
        "version": "1.0",
        "normalizer": {"type": "Sequence", "normalizers": [{"type": "NFKC"}]},
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true},
        "post_processor": {"type": "TemplateProcessing", "single": "$A <|endoftext|>:0", "pair": "$A $B <|endoftext|>:0"},
        "decoder": {"type": "ByteLevel"},
        "model": {
            "type": "BPE",
            "vocab": {"<|endoftext|>": 0, "hello": 1, "\u0120world": 2, "<0x41>": 3},
            "merges": [["hello", "\u0120world"], "hello <0x41>"],
            "unk_token": "<|endoftext|>"
        },
        "added_tokens": [{"id": 0, "content": "<|endoftext|>", "special": true}]
    })",
                                            spec, error);
    check(ok, "bpe tokenizer.json parses");
    check(spec.model_kind == HfTokenizerModelKind::Bpe, "bpe model kind");
    check(spec.tokens_by_id.size() == 4 && spec.tokens_by_id[2].size() > 0, "bpe vocab by id");
    check(spec.merges_strings.size() == 2 && spec.merges_pairs.size() == 2, "bpe merges both forms");
    check(spec.unk_id == 0, "bpe unk id from model.unk_token");
    check(spec.pre_tokenizer_type == "ByteLevel", "bpe pre_tokenizer type");

    const auto mapped = vocab_config_from_hf_tokenizer_spec(spec);
    check(mapped.ok, "bpe maps to VocabConfig");
    check(mapped.config.type == quant::VocabType::Bpe, "bpe vocab type");
    check(mapped.config.tokens.size() == 4, "bpe vocab token count");
    check(mapped.config.tokens[3].attr == quant::TokenAttr::Byte, "bpe byte token attr");
    check(!mapped.config.escape_whitespaces, "bpe byte-level clears escape_whitespaces");
    quant::Vocab vocab(mapped.config);
    check(vocab.n_tokens() == 4, "bpe Vocab constructs");
}

quant::VocabConfig make_manual_wpm() {
    quant::VocabConfig cfg;
    cfg.type = quant::VocabType::Wpm;
    cfg.tokenizer_model = "bert";
    cfg.bos_id = 2;
    cfg.eos_id = quant::kNoToken;
    cfg.unk_id = 1;
    cfg.sep_id = 3;
    cfg.pad_id = 0;
    cfg.add_bos = true;
    cfg.add_sep = true;
    cfg.clean_spaces = true;
    cfg.normalizer.lowercase = true;
    cfg.normalizer.strip_accents = true;
    auto T = [&](const std::string & text, quant::TokenAttr attr) {
        cfg.tokens.push_back(quant::TokenData{ text, 0.0f, attr });
    };
    T("<pad>", quant::TokenAttr::Control);
    T("[UNK]", quant::TokenAttr::Unknown);
    T("[CLS]", quant::TokenAttr::Control);
    T("[SEP]", quant::TokenAttr::Control);
    T(std::string(kSpaceMark) + "hello", quant::TokenAttr::Normal);
    T(std::string(kSpaceMark) + "hell", quant::TokenAttr::Normal);
    T("o", quant::TokenAttr::Normal);
    T(std::string(kSpaceMark) + "world", quant::TokenAttr::Normal);
    T(std::string(kSpaceMark) + "!", quant::TokenAttr::Normal);
    return cfg;
}

void test_tokenizer_wordpiece() {
    HfTokenizerSpec spec;
    std::string error;
    const bool ok = parse_hf_tokenizer_spec(R"({
        "normalizer": {"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "strip_accents": true, "lowercase": true},
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": {"type": "BertProcessing", "sep": ["[SEP]", 3], "cls": ["[CLS]", 2]},
        "decoder": {"type": "WordPiece", "prefix": "##"},
        "model": {
            "type": "WordPiece",
            "vocab": {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "hello": 4, "hell": 5, "##o": 6, "world": 7, "!": 8},
            "unk_token": "[UNK]"
        },
        "added_tokens": [
            {"id": 0, "content": "[PAD]", "special": true},
            {"id": 1, "content": "[UNK]", "special": true},
            {"id": 2, "content": "[CLS]", "special": true},
            {"id": 3, "content": "[SEP]", "special": true}
        ]
    })",
                                            spec, error);
    check(ok, "wordpiece tokenizer.json parses");
    check(spec.model_kind == HfTokenizerModelKind::WordPiece, "wordpiece model kind");
    check(spec.cls_id == 2 && spec.sep_id == 3 && spec.unk_id == 1 && spec.pad_id == 0, "wordpiece special ids");
    check(spec.normalizer_lowercase && spec.normalizer_strip_accents, "wordpiece bert normalizer flags");

    const auto mapped = vocab_config_from_hf_tokenizer_spec(spec);
    check(mapped.ok, "wordpiece maps to VocabConfig");
    check(mapped.config.type == quant::VocabType::Wpm, "wordpiece vocab type Wpm");
    check(mapped.config.tokens[4].text == std::string(kSpaceMark) + "hello", "wordpiece word-initial surface form");
    check(mapped.config.tokens[6].text == "o", "wordpiece ## continuation surface form");
    check(mapped.config.add_bos && mapped.config.add_sep, "wordpiece BertProcessing add flags");

    // Equivalence: HF WordPiece fixture == hand-built WPM session.
    quant::Vocab from_hf(mapped.config);
    quant::Vocab manual(make_manual_wpm());
    const std::vector<std::string> probes = { "Hello world", "HELLO", "hello!", "helloz", "zzq" };
    for (const std::string & probe : probes) {
        check(from_hf.tokenize(probe, false) == manual.tokenize(probe, false),
              "wordpiece tokenize equivalence (no special)");
        check(from_hf.tokenize(probe, true) == manual.tokenize(probe, true),
              "wordpiece tokenize equivalence (add_special)");
    }
    check(from_hf.tokenize("Hello world", true) == std::vector<quant::TokenId>{ 2, 4, 7, 3 },
          "wordpiece add_special bos+sep ids");
}

quant::VocabConfig make_manual_ugm() {
    quant::VocabConfig cfg;
    cfg.type = quant::VocabType::Ugm;
    cfg.tokenizer_model = "t5";
    cfg.eos_id = 1;
    cfg.unk_id = 2;
    cfg.pad_id = 0;
    cfg.add_space_prefix = true;
    cfg.add_eos = true;
    auto T = [&](const std::string & text, float score, quant::TokenAttr attr) {
        cfg.tokens.push_back(quant::TokenData{ text, score, attr });
    };
    T("<pad>", 0.0f, quant::TokenAttr::Control);
    T("</s>", 0.0f, quant::TokenAttr::Control);
    T("<unk>", 0.0f, quant::TokenAttr::Unknown);
    T(std::string(kSpaceMark) + "hello", -1.0f, quant::TokenAttr::Normal);
    T(std::string(kSpaceMark) + "hell", -5.0f, quant::TokenAttr::Normal);
    T("o", -5.0f, quant::TokenAttr::Normal);
    T(std::string(kSpaceMark) + "world", -1.5f, quant::TokenAttr::Normal);
    T(std::string(kSpaceMark), -10.0f, quant::TokenAttr::Normal);
    return cfg;
}

void test_tokenizer_unigram() {
    HfTokenizerSpec spec;
    std::string error;
    // U+2581 written as JSON escape so the fixture is pure ASCII on disk.
    const std::string text = R"({
        "normalizer": {"type": "Sequence", "normalizers": [
            {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"},
            {"type": "Precompiled", "precompiled_charsmap": "AAAA"}]},
        "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always"},
        "post_processor": {"type": "TemplateProcessing", "single": "$A </s>:0", "pair": "$A $B </s>:0"},
        "decoder": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always"},
        "model": {
            "type": "Unigram",
            "vocab": [["<pad>", 0.0], ["</s>", 0.0], ["<unk>", 0.0],
                      ["\u2581hello", -1.0], ["\u2581hell", -5.0], ["o", -5.0],
                      ["\u2581world", -1.5], ["\u2581", -10.0]],
            "unk_token": "<unk>",
            "byte_fallback": false
        },
        "added_tokens": [
            {"id": 0, "content": "<pad>", "special": true},
            {"id": 1, "content": "</s>", "special": true, "single_word": false}
        ]
    })";
    const bool ok = parse_hf_tokenizer_spec(text, spec, error);
    check(ok, "unigram tokenizer.json parses");
    check(spec.model_kind == HfTokenizerModelKind::Unigram, "unigram model kind");
    check(spec.has_scores && spec.scores.size() == 8, "unigram scores preserved");
    check(spec.eos_id == 1 && spec.unk_id == 2 && spec.pad_id == 0, "unigram special ids");
    check(spec.has_precompiled_charmap, "unigram precompiled charmap detected");

    const auto mapped = vocab_config_from_hf_tokenizer_spec(spec);
    check(mapped.ok, "unigram maps to VocabConfig");
    check(mapped.config.type == quant::VocabType::Ugm, "unigram vocab type Ugm");
    check(!mapped.notes.empty(), "unigram charmap non-conversion is noted honestly");

    quant::Vocab from_hf(mapped.config);
    quant::Vocab manual(make_manual_ugm());
    const std::vector<std::string> probes = { "hello world", "zz", "hello   world" };
    for (const std::string & probe : probes) {
        check(from_hf.tokenize(probe, false) == manual.tokenize(probe, false),
              "unigram tokenize equivalence (no special)");
        check(from_hf.tokenize(probe, true) == manual.tokenize(probe, true),
              "unigram tokenize equivalence (add_special)");
    }
    check(from_hf.tokenize("hello world", false) == std::vector<quant::TokenId>{ 3, 6 }, "unigram viterbi best path");
    check(from_hf.tokenize("hello world", true) == std::vector<quant::TokenId>{ 3, 6, 1 },
          "unigram add_special appends eos");
}

void test_tokenizer_errors() {
    HfTokenizerSpec spec;
    std::string error;
    check(!parse_hf_tokenizer_spec(R"({"model":{"type":"BPE","vocab":{"a":0,"b":0}}})", spec, error),
          "duplicate vocab id rejected");
    check(error.find("duplicate id") != std::string::npos, "duplicate id message preserved");
    check(!parse_hf_tokenizer_spec(R"({"model":{"type":"BPE","vocab":{"a":0,"b":2}}})", spec, error),
          "non-contiguous vocab rejected");
    check(!parse_hf_tokenizer_spec(R"({"model":{"type":"BPE","vocab":{"a":5}}})", spec, error),
          "out-of-range vocab id rejected");
    check(!parse_hf_tokenizer_spec(R"({"model":{"type":"BPE"}})", spec, error), "missing vocab rejected");
    check(!parse_hf_tokenizer_spec(R"({"model":{"type":"BPE","vocab":{"a":0},"merges":[1]}})", spec, error),
          "malformed merges rejected");

    HfTokenizerSpec unknown;
    check(parse_hf_tokenizer_spec(R"({"model":{"type":"CharLevel","vocab":{"a":0}}})", unknown, error),
          "unknown model type still parses structurally");
    const auto mapped = vocab_config_from_hf_tokenizer_spec(unknown);
    check(!mapped.ok && mapped.error.find("CharLevel") != std::string::npos, "unknown model type mapping fails loudly");
}

void test_shared_json() {
    auto doc = parse_json_text(R"({"b": [1, 2.5, "x\u00e9", true, null], "a": -3})");
    check(doc.has_value() && doc->type == Json::Type::Object, "shared json parses object");
    check(doc && doc->object_entries().size() == 2 && doc->object_entries()[0].first == "b",
          "shared json preserves key order");
    check(doc && !parse_json_text(R"({"a": })"), "shared json rejects malformed");
    check(doc && !parse_json_text(R"({"a": 1} trailing)"), "shared json rejects trailing garbage");
}

}  // namespace

int main() {
    test_shared_json();
    test_pretrained_config();
    test_generation_config();
    test_arch_mapping();
    test_tokenizer_bpe();
    test_tokenizer_wordpiece();
    test_tokenizer_unigram();
    test_tokenizer_errors();
    if (failures != 0) {
        std::printf("test_hf_config: %d check(s) FAILED\n", failures);
        return 1;
    }
    std::printf("test_hf_config: all checks passed\n");
    return 0;
}
