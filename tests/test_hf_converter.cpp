// test_hf_converter.cpp — L8: synthetic tiny HF fixtures (llama + qwen2).
// The fixture writer emits config.json / tokenizer.json / tokenizer_config
// .json / model.safetensors directly (no Python, no downloaded weights),
// runs the C++20 converter, then verifies the wire output through the
// model wire reader: names, reversed dims, llama q/k permutation, qwen2
// bias mapping, vocab export, and loud failure on unmapped tensors.
#include "adapters/hf_model_converter.h"
#include "adapters/model_wire.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const std::string & message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message.c_str());
        ++failures;
    }
}

struct FixtureTensor {
    std::string name;
    std::vector<uint64_t> shape;
    std::vector<float> values;  // row-major, must match shape element count
    std::string dtype = "F32";
    std::vector<int64_t> i64_values;  // payload when dtype == "I64"
};

void write_text(const std::filesystem::path & path, const std::string & text) {
    std::ofstream out(path, std::ios::binary);
    out << text;
}

void write_safetensors(const std::filesystem::path & path, const std::vector<FixtureTensor> & tensors) {
    std::ostringstream header;
    header << "{";
    uint64_t offset = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto & t = tensors[i];
        const uint64_t bytes = t.dtype == "I64" ? static_cast<uint64_t>(t.i64_values.size()) * sizeof(int64_t) :
                                                  static_cast<uint64_t>(t.values.size()) * sizeof(float);
        if (i != 0)
            header << ",";
        header << "\"" << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
        for (size_t d = 0; d < t.shape.size(); ++d)
            header << (d == 0 ? "" : ",") << t.shape[d];
        header << "],\"data_offsets\":[" << offset << "," << (offset + bytes) << "]}";
        offset += bytes;
    }
    header << "}";
    const std::string header_text = header.str();
    std::ofstream out(path, std::ios::binary);
    const uint64_t len = header_text.size();
    out.write(reinterpret_cast<const char *>(&len), sizeof(len));
    out << header_text;
    for (const auto & t : tensors) {
        if (t.dtype == "I64") {
            out.write(reinterpret_cast<const char *>(t.i64_values.data()),
                      static_cast<std::streamsize>(t.i64_values.size() * sizeof(int64_t)));
        } else {
            out.write(reinterpret_cast<const char *>(t.values.data()),
                      static_cast<std::streamsize>(t.values.size() * sizeof(float)));
        }
    }
}

std::vector<float> seq(float start, size_t count) {
    std::vector<float> out(count);
    for (size_t i = 0; i < count; ++i)
        out[i] = start + static_cast<float>(i);
    return out;
}

std::vector<float> read_f32(const quant::adapters::ModelWireTensor & tensor) {
    std::vector<float> out(tensor.bytes.size() / sizeof(float));
    if (!out.empty())
        std::memcpy(out.data(), tensor.bytes.data(), tensor.bytes.size());
    return out;
}

void write_common_tokenizer(const std::filesystem::path & dir) {
    write_text(dir / "tokenizer.json",
               "{\"model\":{\"vocab\":{\"<unk>\":0,\"a\":1,\"b\":2,\"ab\":3,\"<eos>\":4},"
               "\"merges\":[[\"a\",\"b\"]]}}");
    write_text(dir / "tokenizer_config.json", "{\"bos_token\":\"<unk>\",\"eos_token\":\"<eos>\"}");
}

void test_llama() {
    namespace fs = std::filesystem;
    const fs::path dir = "fixture_llama";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    write_text(dir / "config.json",
               "{\"architectures\":[\"LlamaForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
               "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
               "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5}");
    write_common_tokenizer(dir);

    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
        { "model.layers.0.self_attn.k_proj.weight", { 4, 8 }, seq(200, 32) },
        { "model.layers.0.self_attn.v_proj.weight", { 4, 8 }, seq(300, 32) },
        { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
        { "model.layers.0.mlp.gate_proj.weight", { 16, 8 }, seq(500, 128) },
        { "model.layers.0.mlp.down_proj.weight", { 8, 16 }, seq(600, 128) },
        { "model.layers.0.mlp.up_proj.weight", { 16, 8 }, seq(700, 128) },
        { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
        { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
    };
    write_safetensors(dir / "model.safetensors", tensors);

    quant::adapters::HfConversionOptions options;
    quant::adapters::HfConversionReport report;
    quant::adapters::convert_hf_dir_to_model_wire(dir.string(), "fixture_llama.gguf", options, report);
    check(report.ok, "llama conversion succeeds: " + (report.errors.empty() ? std::string{} : report.errors.front()));
    check(report.architecture == "llama", "llama arch detected");
    check(report.mapped.size() == tensors.size(), "llama all tensors mapped");
    check(report.unmapped_tensors.empty(), "llama nothing unmapped");

    quant::adapters::ModelWireFile file;
    quant::adapters::ModelWireIoResult io;
    quant::adapters::read_model_wire_file("fixture_llama.gguf", file, io);
    check(io.ok, "llama output readable: " + io.error);
    if (!io.ok)
        return;

    const auto * embd = file.find_tensor("token_embd.weight");
    check(embd != nullptr, "token_embd.weight present");
    if (embd != nullptr)
        check(embd->dimensions == std::vector<uint64_t>({ 8, 5 }), "embed dims reversed");
    const auto * down = file.find_tensor("blk.0.ffn_down.weight");
    check(down != nullptr, "blk.0.ffn_down.weight present");
    if (down != nullptr)
        check(down->dimensions == std::vector<uint64_t>({ 16, 8 }), "ffn_down dims reversed");
    check(file.find_tensor("output.weight") != nullptr, "output.weight present");
    check(file.find_tensor("output_norm.weight") != nullptr, "output_norm.weight present");
    check(file.find_tensor("blk.0.attn_norm.weight") != nullptr, "attn_norm present");

    // Llama q permutation: reshape(2 heads, 2, 2 rows, 8) axes 1/2 swapped.
    // Row order becomes [0,2, 1,3, 4,6, 5,7] within each head pair block.
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr, "attn_q present");
    if (q != nullptr) {
        const std::vector<float> data = read_f32(*q);
        const float expected_rows[] = { 0, 2, 1, 3, 4, 6, 5, 7 };
        bool rows_ok = data.size() == 64;
        for (size_t r = 0; r < 8 && rows_ok; ++r) {
            for (size_t c = 0; c < 8; ++c) {
                const float expected = expected_rows[r] * 8.0f + static_cast<float>(c);
                if (data[r * 8 + c] != expected)
                    rows_ok = false;
            }
        }
        check(rows_ok, "llama q_proj permuted (n_head=2)");
    }
    // Llama k permutation with kv heads = 1: row order [0,2,1,3].
    const auto * k = file.find_tensor("blk.0.attn_k.weight");
    check(k != nullptr, "attn_k present");
    if (k != nullptr) {
        const std::vector<float> data = read_f32(*k);
        const float expected_rows[] = { 0, 2, 1, 3 };
        bool rows_ok = data.size() == 32;
        for (size_t r = 0; r < 4 && rows_ok; ++r) {
            for (size_t c = 0; c < 8; ++c) {
                const float expected = 200.0f + expected_rows[r] * 8.0f + static_cast<float>(c);
                if (data[r * 8 + c] != expected)
                    rows_ok = false;
            }
        }
        check(rows_ok, "llama k_proj permuted (n_kv=1)");
    }
    // v is not permuted.
    const auto * v = file.find_tensor("blk.0.attn_v.weight");
    check(v != nullptr && read_f32(*v) == seq(300, 32), "llama v_proj untouched");

    const auto * arch = file.find_metadata("general.architecture");
    check(arch != nullptr && arch->as_string().value_or("") == "llama", "metadata arch=llama");
    const auto * tok_model = file.find_metadata("tokenizer.ggml.model");
    check(tok_model != nullptr && tok_model->as_string().value_or("") == "llama", "tokenizer model=llama");
    const auto * tokens_md = file.find_metadata("tokenizer.ggml.tokens");
    const auto tokens = tokens_md != nullptr ? tokens_md->as_string_array() : std::nullopt;
    check(tokens && *tokens == std::vector<std::string>({ "<unk>", "a", "b", "ab", "<eos>" }),
          "vocab exported in id order");
    const auto * merges_md = file.find_metadata("tokenizer.ggml.merges");
    const auto merges = merges_md != nullptr ? merges_md->as_string_array() : std::nullopt;
    check(merges && *merges == std::vector<std::string>({ "a b" }), "merges exported");
    const auto * bos = file.find_metadata("tokenizer.ggml.bos_token_id");
    check(bos != nullptr && bos->as_unsigned().value_or(99) == 0, "bos id from tokenizer_config");
    const auto * ctx = file.find_metadata("llama.context_length");
    check(ctx != nullptr && ctx->as_unsigned().value_or(0) == 128, "context length metadata");
    const auto * heads_kv = file.find_metadata("llama.attention.head_count_kv");
    check(heads_kv != nullptr && heads_kv->as_unsigned().value_or(0) == 1, "head_count_kv metadata");
}

void test_qwen2() {
    namespace fs = std::filesystem;
    const fs::path dir = "fixture_qwen2";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    write_text(dir / "config.json",
               "{\"architectures\":[\"Qwen2ForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
               "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":2,"
               "\"vocab_size\":5,\"max_position_embeddings\":256,\"rope_theta\":1000000.0,"
               "\"tie_word_embeddings\":true}");
    write_common_tokenizer(dir);

    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
        { "model.layers.0.self_attn.q_proj.bias", { 8 }, seq(1000, 8) },
        { "model.layers.0.self_attn.k_proj.weight", { 8, 8 }, seq(200, 64) },
        { "model.layers.0.self_attn.k_proj.bias", { 8 }, seq(1100, 8) },
        { "model.layers.0.self_attn.v_proj.weight", { 8, 8 }, seq(300, 64) },
        { "model.layers.0.self_attn.v_proj.bias", { 8 }, seq(1200, 8) },
        { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
        { "model.layers.0.self_attn.o_proj.bias", { 8 }, seq(1300, 8) },
        { "model.layers.0.mlp.gate_proj.weight", { 16, 8 }, seq(500, 128) },
        { "model.layers.0.mlp.down_proj.weight", { 8, 16 }, seq(600, 128) },
        { "model.layers.0.mlp.up_proj.weight", { 16, 8 }, seq(700, 128) },
        { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
        { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
    };
    write_safetensors(dir / "model.safetensors", tensors);

    quant::adapters::HfConversionOptions options;
    quant::adapters::HfConversionReport report;
    quant::adapters::convert_hf_dir_to_model_wire(dir.string(), "fixture_qwen2.gguf", options, report);
    check(report.ok, "qwen2 conversion succeeds (tied lm_head absent is fine)");
    check(report.architecture == "qwen2", "qwen2 arch detected");

    quant::adapters::ModelWireFile file;
    quant::adapters::ModelWireIoResult io;
    quant::adapters::read_model_wire_file("fixture_qwen2.gguf", file, io);
    check(io.ok, "qwen2 output readable");
    if (!io.ok)
        return;
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && read_f32(*q) == seq(0, 64), "qwen2 q_proj NOT permuted");
    const auto * qb = file.find_tensor("blk.0.attn_q.bias");
    check(qb != nullptr && read_f32(*qb) == seq(1000, 8), "qwen2 q_proj.bias mapped");
    check(file.find_tensor("blk.0.attn_output.bias") != nullptr, "qwen2 o_proj.bias mapped");
    check(file.find_tensor("output.weight") == nullptr, "qwen2 tied embeddings: no output.weight invented");
    const auto * bias_md = file.find_metadata("qwen2.attention.bias");
    check(bias_md != nullptr && bias_md->bool_value, "qwen2 attention.bias metadata true");
    const auto * tok_model = file.find_metadata("tokenizer.ggml.model");
    check(tok_model != nullptr && tok_model->as_string().value_or("") == "gpt2", "qwen2 tokenizer model=gpt2");
}

bool convert_and_read(const std::filesystem::path & dir,
                      const std::string & out,
                      quant::adapters::HfConversionReport & report,
                      quant::adapters::ModelWireFile & file) {
    quant::adapters::HfConversionOptions options;
    quant::adapters::convert_hf_dir_to_model_wire(dir.string(), out, options, report);
    check(report.ok, "conversion succeeds for " + dir.string() + ": " +
                         (report.errors.empty() ? std::string{} : report.errors.front()));
    if (!report.ok)
        return false;
    quant::adapters::ModelWireIoResult io;
    quant::adapters::read_model_wire_file(out, file, io);
    check(io.ok, "output readable for " + dir.string() + ": " + io.error);
    return io.ok;
}

bool meta_is_u32(const quant::adapters::ModelWireFile & file, const char * key, uint64_t expected) {
    const auto * value = file.find_metadata(key);
    return value != nullptr && value->as_unsigned().value_or(99) == expected;
}

bool meta_is_str(const quant::adapters::ModelWireFile & file, const char * key, const char * expected) {
    const auto * value = file.find_metadata(key);
    return value != nullptr && value->as_string().value_or("") == expected;
}

bool meta_is_f32(const quant::adapters::ModelWireFile & file, const char * key, float expected) {
    const auto * value = file.find_metadata(key);
    if (value == nullptr)
        return false;
    const auto actual = value->as_float();
    return actual.has_value() && std::abs(static_cast<float>(*actual) - expected) < 1e-6f;
}

bool meta_is_bool(const quant::adapters::ModelWireFile & file, const char * key, bool expected) {
    const auto * value = file.find_metadata(key);
    return value != nullptr && value->type == quant::adapters::ModelWireValueType::Bool &&
           value->bool_value == expected;
}

bool rows_match(const std::vector<float> & data, size_t cols, size_t row, const std::vector<float> & expected_row) {
    if (data.size() < (row + 1) * cols || expected_row.size() != cols)
        return false;
    for (size_t c = 0; c < cols; ++c) {
        if (data[row * cols + c] != expected_row[c])
            return false;
    }
    return true;
}

// Standard llama-family fixture tensors (hidden 8, heads 2, kv 1, ff 16).
std::vector<FixtureTensor> llama_like_tensors() {
    return {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
        { "model.layers.0.self_attn.k_proj.weight", { 4, 8 }, seq(200, 32) },
        { "model.layers.0.self_attn.v_proj.weight", { 4, 8 }, seq(300, 32) },
        { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
        { "model.layers.0.mlp.gate_proj.weight", { 16, 8 }, seq(500, 128) },
        { "model.layers.0.mlp.down_proj.weight", { 8, 16 }, seq(600, 128) },
        { "model.layers.0.mlp.up_proj.weight", { 16, 8 }, seq(700, 128) },
        { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
        { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
    };
}

const char * kLlamaConfig =
    "{\"architectures\":[\"%s\"],\"hidden_size\":8,\"intermediate_size\":16,"
    "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
    "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5}";

std::filesystem::path
make_fixture_dir(const char * name, const std::string & config_text, const std::vector<FixtureTensor> & tensors) {
    namespace fs = std::filesystem;
    const fs::path dir = name;
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    write_text(dir / "config.json", config_text);
    write_common_tokenizer(dir);
    write_safetensors(dir / "model.safetensors", tensors);
    return dir;
}

void test_qwen3() {
    char config[512];
    std::snprintf(config, sizeof(config),
                  "{\"architectures\":[\"Qwen3ForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                  "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":2,"
                  "\"vocab_size\":5,\"max_position_embeddings\":256,\"rope_theta\":1000000.0}");
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
        { "model.layers.0.self_attn.q_proj.bias", { 8 }, seq(1000, 8) },
        { "model.layers.0.self_attn.k_proj.weight", { 8, 8 }, seq(200, 64) },
        { "model.layers.0.self_attn.v_proj.weight", { 8, 8 }, seq(300, 64) },
        { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
        { "model.layers.0.self_attn.q_norm.weight", { 4 }, seq(1300, 4) },
        { "model.layers.0.self_attn.k_norm.weight", { 4 }, seq(1400, 4) },
        { "model.layers.0.mlp.gate_proj.weight", { 16, 8 }, seq(500, 128) },
        { "model.layers.0.mlp.down_proj.weight", { 8, 16 }, seq(600, 128) },
        { "model.layers.0.mlp.up_proj.weight", { 16, 8 }, seq(700, 128) },
        { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
        { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
    };
    const auto dir = make_fixture_dir("fixture_qwen3", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_qwen3.gguf", report, file))
        return;
    check(report.architecture == "qwen3", "qwen3 arch detected");
    check(meta_is_str(file, "general.architecture", "qwen3"), "qwen3 wire arch metadata");
    check(meta_is_str(file, "tokenizer.ggml.model", "gpt2"), "qwen3 tokenizer model gpt2");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && read_f32(*q) == seq(0, 64), "qwen3 q_proj NOT permuted");
    check(file.find_tensor("blk.0.attn_q_norm.weight") != nullptr, "qwen3 q_norm mapped");
    check(file.find_tensor("blk.0.attn_k_norm.weight") != nullptr, "qwen3 k_norm mapped");
    check(file.find_tensor("blk.0.attn_q.bias") != nullptr, "qwen3 q bias mapped");
    check(file.find_metadata("qwen3.attention.bias") == nullptr,
          "qwen3 has no attention.bias key (pinned writer does not emit one)");
}

// HyperCLOVAX (GAP-TEXT): granite-family decoder with peri-layer post
// norms (post_norm1/post_norm2) and granite scales.
void test_hyperclovax() {
    const std::string cfg =
        std::string("{\"architectures\":[\"HyperCLOVAXForCausalLM\"],\"model_type\":\"hyperclovax\",") +
        "\"hidden_size\":8,\"intermediate_size\":16,\"num_hidden_layers\":1,\"num_attention_heads\":2,"
        "\"num_key_value_heads\":1,\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-6,"
        "\"tie_word_embeddings\":false,\"use_post_norm\":true,"
        "\"embedding_multiplier\":1.0,\"residual_multiplier\":0.5,\"logits_scaling\":2.0,"
        "\"attention_multiplier\":0.25,\"rope_theta\":10000.0}";
    std::vector<FixtureTensor> tensors = llama_like_tensors();
    tensors.push_back({ "model.layers.0.post_norm1.weight", { 8 }, seq(3000, 8) });
    tensors.push_back({ "model.layers.0.post_norm2.weight", { 8 }, seq(3100, 8) });
    const auto dir = make_fixture_dir("fixture_hyperclovax", cfg, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_hyperclovax.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "granite"), "hyperclovax wire arch");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && rows_match(read_f32(*q), 8, 1, seq(16, 8)), "hyperclovax q permuted (granite layout)");
    check(file.find_tensor("blk.0.attn_post_norm.weight") != nullptr, "hyperclovax post_norm1 -> attn_post_norm");
    check(file.find_tensor("blk.0.ffn_post_norm.weight") != nullptr, "hyperclovax post_norm2 -> ffn_post_norm");
    check(file.find_tensor("blk.0.attn_norm.weight") != nullptr, "hyperclovax input_layernorm");
    check(meta_is_f32(file, "granite.attention.scale", 0.25f), "hyperclovax attention scale");
    check(meta_is_f32(file, "granite.residual_scale", 0.5f), "hyperclovax residual scale");
    check(meta_is_f32(file, "granite.logit_scale", 2.0f), "hyperclovax logit scale");
}

// VaultGemma (GAP-TEXT): gemma2 wire variant without post-attention /
// post-feedforward norms; query_pre_attn_scalar attention scale and
// per-layer sliding pattern metadata.
void test_vaultgemma() {
    const std::string cfg =
        std::string("{\"architectures\":[\"VaultGemmaForCausalLM\"],\"model_type\":\"vaultgemma\",") +
        "\"hidden_size\":8,\"intermediate_size\":16,\"num_hidden_layers\":1,\"num_attention_heads\":2,"
        "\"num_key_value_heads\":1,\"head_dim\":4,\"vocab_size\":5,\"max_position_embeddings\":8192,"
        "\"rms_norm_eps\":1e-6,\"tie_word_embeddings\":true,\"hidden_activation\":\"gelu_pytorch_tanh\","
        "\"query_pre_attn_scalar\":256,\"attn_logit_softcapping\":50.0,\"final_logit_softcapping\":30.0,"
        "\"sliding_window\":4096,\"layer_types\":[\"sliding_attention\"]}";
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
        { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
        { "model.layers.0.self_attn.k_proj.weight", { 4, 8 }, seq(200, 32) },
        { "model.layers.0.self_attn.v_proj.weight", { 4, 8 }, seq(300, 32) },
        { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
        { "model.layers.0.pre_feedforward_layernorm.weight", { 8 }, seq(900, 8) },
        { "model.layers.0.mlp.gate_proj.weight", { 16, 8 }, seq(500, 128) },
        { "model.layers.0.mlp.down_proj.weight", { 8, 16 }, seq(600, 128) },
        { "model.layers.0.mlp.up_proj.weight", { 16, 8 }, seq(700, 128) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
    };
    const auto dir = make_fixture_dir("fixture_vaultgemma", cfg, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_vaultgemma.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "gemma2"), "vaultgemma wire arch");
    const auto * an = file.find_tensor("blk.0.attn_norm.weight");
    check(an != nullptr && read_f32(*an).size() == 8 && read_f32(*an)[0] == 801.0f, "vaultgemma attn_norm shifted +1");
    check(file.find_tensor("blk.0.attn_post_norm.weight") == nullptr, "vaultgemma no attn_post_norm");
    check(file.find_tensor("blk.0.ffn_post_norm.weight") == nullptr, "vaultgemma no ffn_post_norm");
    check(file.find_tensor("blk.0.ffn_norm.weight") != nullptr, "vaultgemma pre_feedforward -> ffn_norm");
    check(file.find_tensor("output.weight") == nullptr, "vaultgemma tied (skip lm_head absent is fine)");
    check(meta_is_f32(file, "gemma2.attention.scale", 0.0625f), "vaultgemma attention scale from scalar 256");
    check(meta_is_f32(file, "gemma2.attn_logit_softcapping", 50.0f), "vaultgemma attn softcap");
    check(meta_is_u32(file, "gemma2.attention.sliding_window", 4096), "vaultgemma sliding window");
    const auto * pat = file.find_metadata("gemma2.attention.sliding_window_pattern");
    check(pat != nullptr && pat->array_value.size() == 1 && pat->array_value[0].as_unsigned().value_or(99) == 1,
          "vaultgemma sliding pattern array");
}

// Ministral3 (GAP-TEXT): Mistral-attention dense decoder on mistral3
// wire; yarn rope + llama4 temperature scaling metadata for builder IR.
void test_ministral3() {
    const std::string cfg =
        std::string("{\"architectures\":[\"Ministral3ForCausalLM\"],\"model_type\":\"ministral3\",") +
        "\"hidden_size\":8,\"intermediate_size\":16,\"num_hidden_layers\":1,\"num_attention_heads\":2,"
        "\"num_key_value_heads\":1,\"head_dim\":4,\"vocab_size\":5,\"max_position_embeddings\":262144,"
        "\"rms_norm_eps\":1e-5,\"sliding_window\":4096,\"layer_types\":[\"full_attention\"],"
        "\"rope_parameters\":{\"type\":\"yarn\",\"rope_theta\":10000.0,\"factor\":16.0,"
        "\"original_max_position_embeddings\":8192,\"beta_fast\":32.0,\"beta_slow\":1.0,"
        "\"mscale_all_dim\":1.0,\"llama_4_scaling_beta\":0.1}}";
    std::vector<FixtureTensor> tensors = llama_like_tensors();
    const auto dir = make_fixture_dir("fixture_ministral3", cfg, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_ministral3.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "mistral3"), "ministral3 wire arch");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && rows_match(read_f32(*q), 8, 1, seq(16, 8)), "ministral3 q permuted (mistral layout)");
    check(file.find_tensor("blk.0.attn_norm.weight") != nullptr, "ministral3 input_layernorm");
    check(file.find_tensor("blk.0.ffn_gate.weight") != nullptr, "ministral3 gate mapped");
    check(file.find_tensor("output.weight") != nullptr, "ministral3 lm_head mapped");
    check(meta_is_f32(file, "mistral3.attention.temperature_scale", 0.1f), "ministral3 temperature beta");
    check(meta_is_str(file, "mistral3.rope.scaling.type", "yarn"), "ministral3 yarn type");
    check(meta_is_u32(file, "mistral3.rope.scaling.original_context_length", 8192), "ministral3 yarn orig ctx");
    check(meta_is_f32(file, "mistral3.rope.scaling.beta_fast", 32.0f), "ministral3 yarn beta_fast");
    check(meta_is_u32(file, "mistral3.attention.sliding_window", 4096), "ministral3 sliding window");
    const auto * pat = file.find_metadata("mistral3.attention.sliding_window_pattern");
    check(pat != nullptr && pat->array_value.size() == 1 && pat->array_value[0].as_unsigned().value_or(99) == 0,
          "ministral3 sliding pattern (full first layer)");
}

// BioGpt (GAP-TEXT): BART-derived decoder on the gpt2 wire; separate
// q/k/v fused on load, learned positions, scaled word embedding.
void test_biogpt() {
    const std::string cfg =
        std::string("{\"architectures\":[\"BioGptForCausalLM\"],\"model_type\":\"biogpt\",") +
        "\"hidden_size\":8,\"intermediate_size\":16,\"num_hidden_layers\":1,\"num_attention_heads\":2,"
        "\"vocab_size\":5,\"max_position_embeddings\":16,\"layer_norm_eps\":1e-12,"
        "\"hidden_act\":\"gelu\",\"scale_embedding\":true,\"tie_word_embeddings\":true}";
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.embed_positions.weight", { 16, 8 }, seq(200, 128) },
        { "model.layer_norm.weight", { 8 }, seq(1000, 8) },
        { "model.layers.0.self_attn_layer_norm.weight", { 8 }, seq(800, 8) },
        { "model.layers.0.self_attn_layer_norm.bias", { 8 }, seq(810, 8) },
        { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
        { "model.layers.0.self_attn.q_proj.bias", { 8 }, seq(100, 8) },
        { "model.layers.0.self_attn.k_proj.weight", { 8, 8 }, seq(200, 64) },
        { "model.layers.0.self_attn.k_proj.bias", { 8 }, seq(110, 8) },
        { "model.layers.0.self_attn.v_proj.weight", { 8, 8 }, seq(300, 64) },
        { "model.layers.0.self_attn.v_proj.bias", { 8 }, seq(120, 8) },
        { "model.layers.0.self_attn.out_proj.weight", { 8, 8 }, seq(400, 64) },
        { "model.layers.0.self_attn.out_proj.bias", { 8 }, seq(130, 8) },
        { "model.layers.0.final_layer_norm.weight", { 8 }, seq(900, 8) },
        { "model.layers.0.final_layer_norm.bias", { 8 }, seq(910, 8) },
        { "model.layers.0.fc1.weight", { 16, 8 }, seq(500, 128) },
        { "model.layers.0.fc1.bias", { 16 }, seq(510, 16) },
        { "model.layers.0.fc2.weight", { 8, 16 }, seq(600, 128) },
        { "model.layers.0.fc2.bias", { 8 }, seq(610, 8) },
    };
    const auto dir = make_fixture_dir("fixture_biogpt", cfg, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_biogpt.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "gpt2"), "biogpt wire arch");
    const auto * qkv = file.find_tensor("blk.0.attn_qkv.weight");
    check(qkv != nullptr, "biogpt qkv fused");
    check(qkv != nullptr && read_f32(*qkv).size() == 192 && read_f32(*qkv)[0] == 0.0f && read_f32(*qkv)[64] == 200.0f &&
              read_f32(*qkv)[128] == 300.0f,
          "biogpt qkv fusion order q,k,v");
    check(file.find_tensor("blk.0.attn_qkv.bias") != nullptr, "biogpt qkv bias fused");
    check(file.find_tensor("blk.0.attn_output.weight") != nullptr, "biogpt out_proj mapped");
    check(file.find_tensor("position_embd.weight") != nullptr, "biogpt embed_positions -> position_embd");
    check(file.find_tensor("blk.0.attn_norm.weight") != nullptr, "biogpt self_attn_layer_norm");
    check(file.find_tensor("blk.0.ffn_norm.weight") != nullptr, "biogpt final_layer_norm -> ffn_norm");
    check(file.find_tensor("blk.0.ffn_up.weight") != nullptr, "biogpt fc1 -> ffn_up");
    check(file.find_tensor("blk.0.ffn_down.weight") != nullptr, "biogpt fc2 -> ffn_down");
    check(file.find_tensor("output_norm.weight") != nullptr, "biogpt layer_norm -> output_norm");
    check(meta_is_f32(file, "gpt2.embedding_scale", 2.8284271f), "biogpt embedding scale sqrt(8)");
}

// MuseSpark (segment-5): latent-space MoE with residual alpha/beta
// gates decomposed from _residual_gate.gate, offset norms +1,
// synthesized QK norms, router scale fold, q/k unpermute.
void test_muse_spark() {
    const std::string cfg =
        std::string("{\"architectures\":[\"MuseSparkForConditionalGeneration\"],\"model_type\":\"muse_spark\",") +
        "\"hidden_size\":8,\"intermediate_size\":16,\"num_hidden_layers\":1,\"num_attention_heads\":2,"
        "\"num_key_value_heads\":1,\"head_dim\":4,\"vocab_size\":5,\"max_position_embeddings\":1024,"
        "\"rms_norm_eps\":1e-5,\"post_norm_eps\":1e-8,\"attention_bias\":false,"
        "\"sliding_window\":2048,\"layer_types\":[\"sliding_attention\"],"
        "\"mlp_layer_types\":[\"sparse\"],\"final_logit_softcapping\":20.0,"
        "\"qk_scale_factor\":2.5,\"output_multiplier\":0.5,\"residual_gate_temperature\":0.3,"
        "\"moe_hidden_size\":4,\"moe_intermediate_size\":8,\"num_local_experts\":2,"
        "\"num_experts_per_tok\":1,\"routed_scaling_factor\":1.0,"
        "\"rope_parameters\":{\"rope_theta\":10000.0,\"partial_rotary_factor\":1.0}}";
    const std::string P = "model.language_model.";
    const std::string L = P + "layers.0.";
    std::vector<FixtureTensor> tensors = {
        { P + "embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { P + "norm.weight", { 8 }, seq(9900, 8) },
        { "lm_head.weight", { 5, 8 }, seq(10000, 40) },
        { L + "input_layernorm.weight", { 8 }, seq(800, 8) },
        { L + "self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
        { L + "self_attn.k_proj.weight", { 4, 8 }, seq(200, 32) },
        { L + "self_attn.v_proj.weight", { 4, 8 }, seq(300, 32) },
        { L + "self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
        { L + "self_attn.gate_proj.weight", { 8, 8 }, seq(450, 64) },
        { L + "post_attention_residual_gate.gate", { 8 }, seq(3000, 8) },
        { L + "pre_feedforward_layernorm.weight", { 8 }, seq(900, 8) },
        { L + "post_feedforward_layernorm.weight", { 8 }, seq(950, 8) },
        { L + "post_feedforward_residual_gate.gate", { 8 }, seq(3100, 8) },
        { L + "mlp.gate.weight", { 2, 8 }, seq(1200, 16) },
        { L + "mlp.gate.e_score_correction_bias", { 2 }, seq(1210, 2) },
        { L + "mlp.pre_expert_proj.weight", { 4, 8 }, seq(1300, 32) },
        { L + "mlp.pre_expert_norm.weight", { 4 }, seq(1400, 4) },
        { L + "mlp.experts.gate_up_proj", { 2, 16, 4 }, seq(1500, 128) },
        { L + "mlp.experts.down_proj", { 2, 4, 8 }, seq(1700, 64) },
        { L + "mlp.experts.post_expert_norm.weight", { 4 }, seq(1800, 4) },
        { L + "mlp.post_expert_proj.weight", { 8, 4 }, seq(1900, 32) },
    };
    const auto dir = make_fixture_dir("fixture_muse_spark", cfg, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_muse_spark.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "muse-spark"), "muse-spark wire arch");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && rows_match(read_f32(*q), 8, 1, seq(16, 8)), "muse-spark q unpermuted for rope");
    check(file.find_tensor("blk.0.attn_k.weight") != nullptr, "muse-spark k mapped");
    check(file.find_tensor("blk.0.attn_gate.weight") != nullptr, "muse-spark gate_proj -> attn_gate");
    const auto * qn = file.find_tensor("blk.0.attn_q_norm.weight");
    check(qn != nullptr && read_f32(*qn).size() == 4 && read_f32(*qn)[0] == 2.5f,
          "muse-spark synthesized q_norm scale");
    const auto * kn = file.find_tensor("blk.0.attn_k_norm.weight");
    check(kn != nullptr && read_f32(*kn)[0] == 1.0f, "muse-spark synthesized k_norm ones");
    const auto * an = file.find_tensor("blk.0.attn_norm.weight");
    check(an != nullptr && read_f32(*an)[0] == 801.0f, "muse-spark input norm offset +1");
    const auto * on = file.find_tensor("output_norm.weight");
    check(on != nullptr && read_f32(*on)[0] == 9900.0f, "muse-spark output norm NOT offset");
    const auto * aa = file.find_tensor("blk.0.attn_resid_alpha.weight");
    const auto * ab = file.find_tensor("blk.0.attn_resid_beta.weight");
    check(aa != nullptr && ab != nullptr && read_f32(*ab)[0] == 1.0f && std::abs(read_f32(*aa)[0] - 0.0316228f) < 1e-6f,
          "muse-spark attn resid alpha/beta decomposition");
    check(file.find_tensor("blk.0.ffn_resid_alpha.weight") != nullptr, "muse-spark ffn resid alpha");
    const auto * gate_w = file.find_tensor("blk.0.ffn_gate_inp.weight");
    check(gate_w != nullptr && read_f32(*gate_w)[0] == 600.0f, "muse-spark router scale folded (1200*0.5)");
    check(file.find_tensor("blk.0.exp_probs_b.bias") != nullptr, "muse-spark correction bias");
    const auto * gate_exps = file.find_tensor("blk.0.ffn_gate_exps.weight");
    check(gate_exps != nullptr && gate_exps->dimensions == std::vector<uint64_t>({ 4, 8, 2 }) &&
              rows_match(read_f32(*gate_exps), 4, 0, seq(1500, 4)),
          "muse-spark gate_up split");
    check(file.find_tensor("blk.0.ffn_latent_down.weight") != nullptr, "muse-spark latent down");
    check(file.find_tensor("blk.0.ffn_latent_up.weight") != nullptr, "muse-spark latent up");
    const auto * pre_norm = file.find_tensor("blk.0.ffn_pre_exp_norm.weight");
    check(pre_norm != nullptr && read_f32(*pre_norm)[0] == 1401.0f, "muse-spark pre_exp norm offset +1");
    check(meta_is_u32(file, "muse-spark.moe_latent_size", 4), "muse-spark latent size");
    check(meta_is_f32(file, "muse-spark.logit_scale", 0.5f), "muse-spark logit scale");
    check(meta_is_f32(file, "muse-spark.post_norm_epsilon", 1e-8f), "muse-spark post norm eps");
    check(meta_is_u32(file, "muse-spark.attention.sliding_window", 2048), "muse-spark sliding window");
    const auto * pat = file.find_metadata("muse-spark.attention.sliding_window_pattern");
    check(pat != nullptr && pat->array_value.size() == 1 && pat->array_value[0].as_unsigned().value_or(99) == 1,
          "muse-spark sliding pattern");
}

// CWM (GAP-TEXT): Qwen2-attention/Llama-decoder dense llama layout with
// llama3 rope scaling; converter generates rope_freqs tensors.
void test_cwm() {
    const std::string cfg =
        std::string("{\"architectures\":[\"CwmForCausalLM\"],\"model_type\":\"cwm\",") +
        "\"hidden_size\":8,\"intermediate_size\":16,\"num_hidden_layers\":1,\"num_attention_heads\":2,"
        "\"num_key_value_heads\":1,\"vocab_size\":5,\"max_position_embeddings\":131072,\"rms_norm_eps\":1e-5,"
        "\"sliding_window\":8192,\"head_dim\":4,"
        "\"rope_parameters\":{\"rope_type\":\"llama3\",\"rope_theta\":1000000.0,\"factor\":16.0,"
        "\"high_freq_factor\":4.0,\"low_freq_factor\":1.0,\"original_max_position_embeddings\":8192}}";
    std::vector<FixtureTensor> tensors = llama_like_tensors();
    const auto dir = make_fixture_dir("fixture_cwm", cfg, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_cwm.gguf", report, file))
        return;
    check(report.architecture == "llama", "cwm arch detected");
    check(meta_is_str(file, "general.architecture", "llama"), "cwm wire arch");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && rows_match(read_f32(*q), 8, 1, seq(16, 8)), "cwm q permuted (llama layout)");
    check(file.find_tensor("blk.0.attn_k.weight") != nullptr, "cwm k mapped");
    check(file.find_tensor("blk.0.ffn_gate.weight") != nullptr, "cwm gate mapped");
    check(file.find_tensor("output.weight") != nullptr, "cwm lm_head mapped");
    const auto * rf = file.find_tensor("blk.0.rope_freqs.weight");
    check(rf != nullptr && rf->dimensions == std::vector<uint64_t>({ 2 }), "cwm llama3 rope_freqs generated");
    check(rf != nullptr && read_f32(*rf).size() == 2 && read_f32(*rf)[0] == 1.0f, "cwm rope_freqs[0] == 1");
}

void test_granite() {
    char config[768];
    std::snprintf(config, sizeof(config),
                  "{\"architectures\":[\"GraniteForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                  "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                  "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
                  "\"head_dim\":99,\"attention_multiplier\":1.5,\"embedding_multiplier\":2.0,"
                  "\"residual_multiplier\":0.5,\"logits_scaling\":3.0}");
    const auto dir = make_fixture_dir("fixture_granite", config, llama_like_tensors());
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_granite.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "granite"), "granite arch");
    check(meta_is_u32(file, "granite.rope.dimension_count", 4), "granite rope dim ignores head_dim (8/2)");
    check(meta_is_f32(file, "granite.attention.scale", 1.5f), "granite attention.scale");
    check(meta_is_f32(file, "granite.embedding_scale", 2.0f), "granite embedding_scale");
    check(meta_is_f32(file, "granite.residual_scale", 0.5f), "granite residual_scale");
    check(meta_is_f32(file, "granite.logit_scale", 3.0f), "granite logit_scale");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && rows_match(read_f32(*q), 8, 1, seq(16, 8)), "granite q permuted (llama layout)");
    check(meta_is_str(file, "tokenizer.ggml.model", "llama"), "granite tokenizer model llama");
}

void test_mistral_via_llama() {
    char config[512];
    std::snprintf(config, sizeof(config), kLlamaConfig, "MistralForCausalLM");
    const auto dir = make_fixture_dir("fixture_mistral", config, llama_like_tensors());
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_mistral.gguf", report, file))
        return;
    check(report.architecture == "llama", "mistral dense routes through llama wire arch (pinned registry)");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && rows_match(read_f32(*q), 8, 1, seq(16, 8)), "mistral q permuted");
}

void test_internlm3() {
    char config[512];
    std::snprintf(config, sizeof(config), kLlamaConfig, "InternLM3ForCausalLM");
    const auto dir = make_fixture_dir("fixture_internlm3", config, llama_like_tensors());
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_internlm3.gguf", report, file))
        return;
    check(report.architecture == "llama", "internlm3 wire arch llama");
    check(meta_is_u32(file, "llama.vocab_size", 5), "internlm3 vocab_size metadata");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && rows_match(read_f32(*q), 8, 1, seq(16, 8)), "internlm3 q permuted");
}

void test_gemma() {
    const auto dir =
        make_fixture_dir("fixture_gemma",
                         "{\"architectures\":[\"GemmaForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                         "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":2,"
                         "\"vocab_size\":5,\"max_position_embeddings\":8192,\"rms_norm_eps\":1e-6,\"head_dim\":4}",
                         {
                             { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
                             { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
                             { "model.layers.0.self_attn.k_proj.weight", { 8, 8 }, seq(200, 64) },
                             { "model.layers.0.self_attn.v_proj.weight", { 8, 8 }, seq(300, 64) },
                             { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
                             { "model.layers.0.mlp.gate_proj.weight", { 16, 8 }, seq(500, 128) },
                             { "model.layers.0.mlp.down_proj.weight", { 8, 16 }, seq(600, 128) },
                             { "model.layers.0.mlp.up_proj.weight", { 16, 8 }, seq(700, 128) },
                             { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
                             { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
                             { "model.norm.weight", { 8 }, seq(1000, 8) },
                             { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
                         });
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_gemma.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "gemma"), "gemma arch");
    check(file.find_tensor("output.weight") == nullptr, "gemma lm_head skipped (tied)");
    check(report.skipped_tensors.size() == 1 && report.skipped_tensors[0] == "lm_head.weight",
          "gemma lm_head recorded as skipped");
    const auto * attn_norm = file.find_tensor("blk.0.attn_norm.weight");
    check(attn_norm != nullptr && read_f32(*attn_norm)[0] == 801.0f && read_f32(*attn_norm)[7] == 808.0f,
          "gemma norm weights shifted by +1");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && read_f32(*q) == seq(0, 64), "gemma q NOT permuted");
    check(meta_is_u32(file, "gemma.attention.key_length", 4), "gemma key_length=head_dim");
    check(file.find_metadata("gemma.rope.dimension_count") == nullptr, "gemma has no rope.dimension_count");
    check(meta_is_bool(file, "tokenizer.ggml.add_space_prefix", false), "gemma add_space_prefix=false");
    check(meta_is_str(file, "tokenizer.ggml.model", "llama"), "gemma tokenizer model llama (SPM family)");
}

void test_gemma2() {
    const auto dir =
        make_fixture_dir("fixture_gemma2",
                         "{\"architectures\":[\"Gemma2ForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                         "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":2,"
                         "\"vocab_size\":5,\"max_position_embeddings\":8192,\"rms_norm_eps\":1e-6,\"head_dim\":4,"
                         "\"sliding_window\":4096,\"attn_logit_softcapping\":50.0,\"final_logit_softcapping\":30.0}",
                         {
                             { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
                             { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
                             { "model.layers.0.self_attn.k_proj.weight", { 8, 8 }, seq(200, 64) },
                             { "model.layers.0.self_attn.v_proj.weight", { 8, 8 }, seq(300, 64) },
                             { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
                             { "model.layers.0.mlp.gate_proj.weight", { 16, 8 }, seq(500, 128) },
                             { "model.layers.0.mlp.down_proj.weight", { 8, 16 }, seq(600, 128) },
                             { "model.layers.0.mlp.up_proj.weight", { 16, 8 }, seq(700, 128) },
                             { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
                             { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(810, 8) },
                             { "model.layers.0.pre_feedforward_layernorm.weight", { 8 }, seq(820, 8) },
                             { "model.layers.0.post_feedforward_layernorm.weight", { 8 }, seq(830, 8) },
                             { "model.norm.weight", { 8 }, seq(1000, 8) },
                         });
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_gemma2.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "gemma2"), "gemma2 arch");
    check(file.find_tensor("blk.0.post_attention_norm.weight") != nullptr, "gemma2 post_attention_norm wire");
    const auto * ffn_norm = file.find_tensor("blk.0.ffn_norm.weight");
    check(ffn_norm != nullptr && read_f32(*ffn_norm)[0] == 821.0f, "gemma2 pre_feedforward -> ffn_norm (+1)");
    check(file.find_tensor("blk.0.post_ffw_norm.weight") != nullptr, "gemma2 post_ffw_norm wire");
    check(meta_is_u32(file, "gemma2.attention.sliding_window", 4096), "gemma2 sliding_window");
    check(meta_is_f32(file, "gemma2.attn_logit_softcapping", 50.0f), "gemma2 attn softcap");
    check(meta_is_f32(file, "gemma2.final_logit_softcapping", 30.0f), "gemma2 final softcap");
}

void test_gemma3_defaults() {
    const auto dir =
        make_fixture_dir("fixture_gemma3",
                         "{\"architectures\":[\"Gemma3ForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                         "\"num_hidden_layers\":1,\"vocab_size\":5,\"sliding_window\":1024}",
                         {
                             { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
                             { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
                             { "model.layers.0.self_attn.k_proj.weight", { 8, 8 }, seq(200, 64) },
                             { "model.layers.0.self_attn.v_proj.weight", { 8, 8 }, seq(300, 64) },
                             { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
                             { "model.layers.0.mlp.gate_proj.weight", { 16, 8 }, seq(500, 128) },
                             { "model.layers.0.mlp.down_proj.weight", { 8, 16 }, seq(600, 128) },
                             { "model.layers.0.mlp.up_proj.weight", { 16, 8 }, seq(700, 128) },
                             { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
                             { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(810, 8) },
                             { "model.layers.0.pre_feedforward_layernorm.weight", { 8 }, seq(820, 8) },
                             { "model.layers.0.post_feedforward_layernorm.weight", { 8 }, seq(830, 8) },
                             { "model.norm.weight", { 8 }, seq(1000, 8) },
                             { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
                         });
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_gemma3.gguf", report, file))
        return;
    check(meta_is_u32(file, "gemma3.context_length", 131072), "gemma3 ctx default 131072");
    check(meta_is_u32(file, "gemma3.attention.head_count", 8), "gemma3 heads default 8");
    check(meta_is_u32(file, "gemma3.attention.head_count_kv", 4), "gemma3 kv default 4");
    check(meta_is_u32(file, "gemma3.attention.key_length", 256), "gemma3 key_length default 256");
    check(meta_is_f32(file, "gemma3.rope.freq_base", 1000000.0f), "gemma3 rope freq default 1e6");
    check(meta_is_u32(file, "gemma3.attention.sliding_window", 1024), "gemma3 sliding window");
    check(meta_is_f32(file, "gemma3.attention.layer_norm_rms_epsilon", 1e-6f), "gemma3 rms default 1e-6");
    check(file.find_tensor("output.weight") != nullptr, "gemma3 lm_head maps to output");
    check(meta_is_str(file, "tokenizer.ggml.model", "gpt2"), "gemma3 tokenizer.json export is gpt2");
    const auto * attn_norm = file.find_tensor("blk.0.attn_norm.weight");
    check(attn_norm != nullptr && read_f32(*attn_norm)[0] == 801.0f, "gemma3 norms +1");
}

void test_phi2() {
    const auto dir = make_fixture_dir(
        "fixture_phi2",
        "{\"architectures\":[\"PhiForCausalLM\"],\"n_embd\":8,\"n_head\":2,\"n_layer\":1,"
        "\"n_positions\":2048,\"layer_norm_epsilon\":1e-5,\"partial_rotary_factor\":0.5,\"vocab_size\":5}",
        {
            { "transformer.embd.wte.weight", { 5, 8 }, seq(100, 40) },
            { "lm_head.linear.weight", { 5, 8 }, seq(1100, 40) },
            { "lm_head.ln.weight", { 8 }, seq(1000, 8) },
            { "transformer.h.0.ln.weight", { 8 }, seq(800, 8) },
            { "transformer.h.0.mixer.Wqkv.weight", { 24, 8 }, seq(0, 192) },
            { "transformer.h.0.mixer.Wqkv.bias", { 24 }, seq(1000, 24) },
            { "transformer.h.0.mixer.out_proj.weight", { 8, 8 }, seq(400, 64) },
            { "transformer.h.0.mlp.fc1.weight", { 32, 8 }, seq(500, 256) },
            { "transformer.h.0.mlp.fc2.weight", { 8, 32 }, seq(600, 256) },
        });
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_phi2.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "phi2"), "phi2 arch");
    const auto * qkv = file.find_tensor("blk.0.attn_qkv.weight");
    check(qkv != nullptr && qkv->dimensions == std::vector<uint64_t>({ 8, 24 }), "phi2 fused qkv kept fused");
    check(file.find_tensor("blk.0.ffn_up.weight") != nullptr, "phi2 fc1 -> ffn_up");
    check(meta_is_u32(file, "phi2.rope.dimension_count", 2), "phi2 rope dim int(0.5*8)/2=2");
    check(meta_is_u32(file, "phi2.feed_forward_length", 32), "phi2 ffn=4*n_embd");
    check(meta_is_bool(file, "tokenizer.ggml.add_bos_token", false), "phi2 add_bos_token=false");
    check(meta_is_str(file, "tokenizer.ggml.model", "gpt2"), "phi2 tokenizer gpt2");
}

void test_phi3() {
    const auto dir =
        make_fixture_dir("fixture_phi3",
                         "{\"architectures\":[\"Phi3ForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                         "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                         "\"vocab_size\":5,\"n_positions\":4096,\"rms_norm_eps\":1e-5,"
                         "\"rope_scaling\":{\"rope_type\":\"longrope\",\"original_max_position_embeddings\":2048,"
                         "\"rope_theta\":10000.0,\"partial_rotary_factor\":1.0,"
                         "\"long_factor\":[1.0,2.0],\"short_factor\":[1.0,1.0]}}",
                         {
                             { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
                             { "model.layers.0.self_attn.qkv_proj.weight", { 24, 8 }, seq(0, 192) },
                             { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
                             { "model.layers.0.mlp.gate_up_proj.weight", { 32, 8 }, seq(500, 256) },
                             { "model.layers.0.mlp.down_proj.weight", { 8, 16 }, seq(600, 128) },
                             { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
                             { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
                             { "model.norm.weight", { 8 }, seq(1000, 8) },
                             { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
                         });
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_phi3.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "phi3"), "phi3 arch");
    const auto * qkv = file.find_tensor("blk.0.attn_qkv.weight");
    check(qkv != nullptr && qkv->dimensions == std::vector<uint64_t>({ 8, 24 }), "phi3 qkv_proj fused on wire");
    const auto * up = file.find_tensor("blk.0.ffn_up.weight");
    check(up != nullptr && read_f32(*up) == seq(500, 256), "phi3 gate_up_proj fused into ffn_up");
    check(meta_is_u32(file, "phi3.attention.sliding_window", 0), "phi3 sliding_window defaults to 0");
    check(meta_is_u32(file, "phi3.rope.scaling.original_context_length", 2048), "phi3 orig ctx metadata");
    const double expected_factor = std::sqrt(1.0 + std::log(2.0) / std::log(2048.0));
    check(meta_is_f32(file, "phi3.rope.scaling.attn_factor", static_cast<float>(expected_factor)),
          "phi3 longrope attn_factor");
    const auto * factors = file.find_tensor("rope_factors_long");
    check(factors != nullptr && factors->dimensions == std::vector<uint64_t>({ 2 }) &&
              read_f32(*factors) == std::vector<float>({ 1.0f, 2.0f }),
          "phi3 rope_factors_long generated");
    check(file.find_tensor("rope_factors_short") != nullptr, "phi3 rope_factors_short generated");
}

void test_internlm2() {
    char config[512];
    std::snprintf(config, sizeof(config),
                  "{\"architectures\":[\"InternLM2ForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                  "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                  "\"vocab_size\":5,\"max_position_embeddings\":2048,\"rms_norm_eps\":1e-5}");
    const auto dir = make_fixture_dir("fixture_internlm2", config,
                                      {
                                          { "model.tok_embeddings.weight", { 5, 8 }, seq(100, 40) },
                                          { "output.weight", { 5, 8 }, seq(1100, 40) },
                                          { "model.norm.weight", { 8 }, seq(1000, 8) },
                                          { "model.layers.0.attention_norm.weight", { 8 }, seq(800, 8) },
                                          { "model.layers.0.ffn_norm.weight", { 8 }, seq(900, 8) },
                                          { "model.layers.0.attention.wqkv.weight", { 16, 8 }, seq(0, 128) },
                                          { "model.layers.0.attention.wo.weight", { 8, 8 }, seq(400, 64) },
                                          { "model.layers.0.feed_forward.w1.weight", { 16, 8 }, seq(500, 128) },
                                          { "model.layers.0.feed_forward.w2.weight", { 8, 16 }, seq(600, 128) },
                                          { "model.layers.0.feed_forward.w3.weight", { 16, 8 }, seq(700, 128) },
                                      });
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_internlm2.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "internlm2"), "internlm2 arch");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && rows_match(read_f32(*q), 8, 1, seq(16, 8)), "internlm2 wqkv q part permuted");
    const auto * k = file.find_tensor("blk.0.attn_k.weight");
    check(k != nullptr && rows_match(read_f32(*k), 8, 1, seq(80, 8)), "internlm2 wqkv k part permuted (src row 10)");
    const auto * v = file.find_tensor("blk.0.attn_v.weight");
    check(v != nullptr && read_f32(*v) == seq(96, 32), "internlm2 wqkv v part plain (src rows 12-15)");
    check(file.find_tensor("output.weight") != nullptr, "internlm2 output.weight maps to output");
}

void test_baichuan() {
    const auto dir =
        make_fixture_dir("fixture_baichuan",
                         "{\"architectures\":[\"BaichuanForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                         "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":2,"
                         "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5}",
                         {
                             { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
                             { "model.layers.0.self_attn.W_pack.weight", { 24, 8 }, seq(0, 192) },
                             { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
                             { "model.layers.0.mlp.gate_proj.weight", { 16, 8 }, seq(500, 128) },
                             { "model.layers.0.mlp.down_proj.weight", { 8, 16 }, seq(600, 128) },
                             { "model.layers.0.mlp.up_proj.weight", { 16, 8 }, seq(700, 128) },
                             { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
                             { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
                             { "model.norm.weight", { 8 }, seq(1000, 8) },
                             { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
                         });
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_baichuan.gguf", report, file))
        return;
    // W_pack thirds (MHA): q=rows0-7, k=rows8-15, v=rows16-23.
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && rows_match(read_f32(*q), 8, 1, seq(16, 8)), "baichuan W_pack q permuted");
    const auto * k = file.find_tensor("blk.0.attn_k.weight");
    check(k != nullptr && rows_match(read_f32(*k), 8, 1, seq(80, 8)), "baichuan W_pack k permuted (src row 10)");
    const auto * v = file.find_tensor("blk.0.attn_v.weight");
    check(v != nullptr && read_f32(*v) == seq(128, 64), "baichuan W_pack v plain (src rows 16-23)");
    check(meta_is_str(file, "baichuan.tensor_data_layout", "Meta AI original pth"), "baichuan tensor_data_layout");
    check(meta_is_str(file, "general.architecture", "baichuan"), "baichuan arch");
}

void test_bitnet() {
    std::vector<float> q_values(64);
    for (size_t i = 0; i < 32; ++i)
        q_values[i] = 0.5f;
    for (size_t i = 32; i < 64; ++i)
        q_values[i] = -0.25f;
    std::vector<FixtureTensor> tensors = llama_like_tensors();
    tensors[1].values = q_values;  // q_proj
    char config[512];
    std::snprintf(config, sizeof(config), kLlamaConfig, "BitnetForCausalLM");
    const auto dir = make_fixture_dir("fixture_bitnet", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_bitnet.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "bitnet"), "bitnet arch");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    const std::vector<float> data = q != nullptr ? read_f32(*q) : std::vector<float>{};
    check(data.size() == 64 && std::abs(data[0] - 0.375f) < 1e-6f && std::abs(data[40] + 0.375f) < 1e-6f,
          "bitnet ternary quantize (0.5->0.375, -0.25->-0.375)");
    check(meta_is_str(file, "bitnet.rope.scaling.type", "linear"), "bitnet rope scaling linear");
    check(meta_is_f32(file, "bitnet.rope.scaling.factor", 1.0f), "bitnet rope scaling factor 1.0");
}

void test_stablelm() {
    const auto dir =
        make_fixture_dir("fixture_stablelm",
                         "{\"architectures\":[\"StableLmForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                         "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                         "\"vocab_size\":5,\"max_position_embeddings\":2048,\"partial_rotary_factor\":0.5,"
                         "\"use_parallel_residual\":false,\"layer_norm_eps\":1e-5}",
                         {
                             { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
                             { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
                             { "model.layers.0.self_attn.k_proj.weight", { 4, 8 }, seq(200, 32) },
                             { "model.layers.0.self_attn.v_proj.weight", { 4, 8 }, seq(300, 32) },
                             { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
                             { "model.layers.0.self_attn.q_layernorm.norms.0.weight", { 4 }, seq(800, 4) },
                             { "model.layers.0.self_attn.q_layernorm.norms.1.weight", { 4 }, seq(804, 4) },
                             { "model.layers.0.self_attn.k_layernorm.norms.0.weight", { 4 }, seq(808, 4) },
                             { "model.layers.0.mlp.gate_proj.weight", { 16, 8 }, seq(500, 128) },
                             { "model.layers.0.mlp.down_proj.weight", { 8, 16 }, seq(600, 128) },
                             { "model.layers.0.mlp.up_proj.weight", { 16, 8 }, seq(700, 128) },
                             { "model.layers.0.input_layernorm.weight", { 8 }, seq(900, 8) },
                             { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(1000, 8) },
                             { "model.norm.weight", { 8 }, seq(1100, 8) },
                             { "lm_head.weight", { 5, 8 }, seq(1200, 40) },
                         });
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_stablelm.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "stablelm"), "stablelm arch");
    const auto * q_norm = file.find_tensor("blk.0.attn_q_norm.weight");
    check(q_norm != nullptr && read_f32(*q_norm) == seq(800, 8), "stablelm q norms stacked in head order");
    check(q_norm != nullptr && q_norm->dimensions == std::vector<uint64_t>({ 4, 2 }), "stablelm q_norm stacked dims");
    const auto * k_norm = file.find_tensor("blk.0.attn_k_norm.weight");
    check(k_norm != nullptr && read_f32(*k_norm) == seq(808, 4), "stablelm k norm stacked");
    check(meta_is_u32(file, "stablelm.rope.dimension_count", 2), "stablelm rope dim int(0.5*4)=2");
    check(meta_is_bool(file, "stablelm.use_parallel_residual", false), "stablelm parallel residual false");
    check(meta_is_f32(file, "stablelm.attention.layer_norm_epsilon", 1e-5f), "stablelm layer_norm_eps");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && read_f32(*q) == seq(0, 64), "stablelm q NOT permuted (TextModel)");
}

void test_exaone() {
    const auto dir =
        make_fixture_dir("fixture_exaone",
                         "{\"architectures\":[\"ExaoneForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                         "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                         "\"vocab_size\":5,\"max_position_embeddings\":8192,\"rms_norm_eps\":1e-5,"
                         "\"rope_scaling\":{\"rope_type\":\"llama3\",\"rope_theta\":500000.0,\"factor\":8.0,"
                         "\"low_freq_factor\":1.0,\"high_freq_factor\":4.0,\"original_max_position_embeddings\":8192}}",
                         {
                             { "transformer.wte.weight", { 5, 8 }, seq(100, 40) },
                             { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
                             { "transformer.ln_f.weight", { 8 }, seq(1000, 8) },
                             { "transformer.h.0.ln_1.weight", { 8 }, seq(800, 8) },
                             { "transformer.h.0.ln_2.weight", { 8 }, seq(900, 8) },
                             { "transformer.h.0.attn.attention.q_proj.weight", { 8, 8 }, seq(0, 64) },
                             { "transformer.h.0.attn.attention.k_proj.weight", { 4, 8 }, seq(200, 32) },
                             { "transformer.h.0.attn.attention.v_proj.weight", { 4, 8 }, seq(300, 32) },
                             { "transformer.h.0.attn.attention.out_proj.weight", { 8, 8 }, seq(400, 64) },
                             { "transformer.h.0.mlp.c_fc_0.weight", { 16, 8 }, seq(500, 128) },
                             { "transformer.h.0.mlp.c_fc_1.weight", { 16, 8 }, seq(700, 128) },
                             { "transformer.h.0.mlp.c_proj.weight", { 8, 16 }, seq(600, 128) },
                         });
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_exaone.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "exaone"), "exaone arch");
    check(meta_is_u32(file, "exaone.rope.dimension_count", 4), "exaone rope dim (partial default 1.0)");
    const auto * rope_freqs = file.find_tensor("blk.0.rope_freqs.weight");
    // dim=4, base=500000: freqs=[1, 500000^-0.5]; wavelen(1)=2pi/0.00141...=4442.9,
    // between old/high (2048) and old/low (8192) -> smooth interpolation ~2.695.
    const double wavelen1 = 2 * 3.141592653589793 / (1.0 / std::sqrt(500000.0));
    const double smooth = (8192.0 / wavelen1 - 1.0) / 3.0;
    const float expected_second = static_cast<float>(1.0 / ((1.0 - smooth) / 8.0 + smooth));
    const std::vector<float> rope_values = rope_freqs != nullptr ? read_f32(*rope_freqs) : std::vector<float>{};
    check(rope_values.size() == 2 && rope_values[0] == 1.0f && std::abs(rope_values[1] - expected_second) < 1e-5f,
          "exaone llama3 rope_freqs generated (smooth branch)");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && read_f32(*q) == seq(0, 64), "exaone q NOT permuted");
    check(file.find_tensor("blk.0.ffn_gate.weight") != nullptr, "exaone c_fc_0 -> ffn_gate");
}

void test_olmo2() {
    const auto dir =
        make_fixture_dir("fixture_olmo2",
                         "{\"architectures\":[\"Olmo2ForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                         "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                         "\"vocab_size\":5,\"max_position_embeddings\":4096,\"rms_norm_eps\":1e-5,"
                         "\"sliding_window\":4096,\"layer_types\":[\"full_attention\"]}",
                         {
                             { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
                             { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
                             { "model.layers.0.self_attn.k_proj.weight", { 4, 8 }, seq(200, 32) },
                             { "model.layers.0.self_attn.v_proj.weight", { 4, 8 }, seq(300, 32) },
                             { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
                             { "model.layers.0.self_attn.q_norm.weight", { 4 }, seq(840, 4) },
                             { "model.layers.0.self_attn.k_norm.weight", { 4 }, seq(850, 4) },
                             { "model.layers.0.mlp.gate_proj.weight", { 16, 8 }, seq(500, 128) },
                             { "model.layers.0.mlp.down_proj.weight", { 8, 16 }, seq(600, 128) },
                             { "model.layers.0.mlp.up_proj.weight", { 16, 8 }, seq(700, 128) },
                             { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
                             { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(810, 8) },
                             { "model.layers.0.pre_feedforward_layernorm.weight", { 8 }, seq(820, 8) },
                             { "model.layers.0.post_feedforward_layernorm.weight", { 8 }, seq(830, 8) },
                             { "model.norm.weight", { 8 }, seq(1000, 8) },
                             { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
                         });
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_olmo2.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "olmo2"), "olmo2 arch");
    check(file.find_tensor("blk.0.post_attention_norm.weight") != nullptr, "olmo2 post_attention_norm");
    const auto * ffn_norm = file.find_tensor("blk.0.ffn_norm.weight");
    check(ffn_norm != nullptr && read_f32(*ffn_norm) == seq(820, 8), "olmo2 pre_feedforward plain (no +1 shift)");
    check(file.find_tensor("blk.0.attn_q_norm.weight") != nullptr, "olmo2 q_norm");
    check(meta_is_u32(file, "olmo2.attention.sliding_window", 4096), "olmo2 sliding window");
    const auto * pattern = file.find_metadata("olmo2.attention.sliding_window_pattern");
    check(pattern != nullptr && pattern->array_value.size() == 1 && !pattern->array_value[0].bool_value,
          "olmo2 sliding pattern [false] from layer_types");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && read_f32(*q) == seq(0, 64), "olmo2 q NOT permuted");
}

void test_qwen2moe() {
    const auto dir =
        make_fixture_dir("fixture_qwen2moe",
                         "{\"architectures\":[\"Qwen2MoeForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                         "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                         "\"vocab_size\":5,\"max_position_embeddings\":256,\"rms_norm_eps\":1e-5,"
                         "\"num_experts\":2,\"num_experts_per_tok\":1,\"moe_intermediate_size\":8,"
                         "\"shared_expert_intermediate_size\":8}",
                         {
                             { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
                             { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
                             { "model.layers.0.self_attn.k_proj.weight", { 4, 8 }, seq(200, 32) },
                             { "model.layers.0.self_attn.v_proj.weight", { 4, 8 }, seq(300, 32) },
                             { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
                             { "model.layers.0.mlp.gate.weight", { 2, 8 }, seq(450, 16) },
                             { "model.layers.0.mlp.experts.0.gate_proj.weight", { 8, 8 }, seq(500, 64) },
                             { "model.layers.0.mlp.experts.1.gate_proj.weight", { 8, 8 }, seq(600, 64) },
                             { "model.layers.0.mlp.experts.0.down_proj.weight", { 8, 8 }, seq(700, 64) },
                             { "model.layers.0.mlp.experts.1.down_proj.weight", { 8, 8 }, seq(800, 64) },
                             { "model.layers.0.mlp.experts.0.up_proj.weight", { 8, 8 }, seq(900, 64) },
                             { "model.layers.0.mlp.experts.1.up_proj.weight", { 8, 8 }, seq(1000, 64) },
                             { "model.layers.0.mlp.shared_expert.gate_proj.weight", { 8, 8 }, seq(1100, 64) },
                             { "model.layers.0.mlp.shared_expert.down_proj.weight", { 8, 8 }, seq(1200, 64) },
                             { "model.layers.0.mlp.shared_expert.up_proj.weight", { 8, 8 }, seq(1300, 64) },
                             { "model.layers.0.input_layernorm.weight", { 8 }, seq(1400, 8) },
                             { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(1500, 8) },
                             { "model.norm.weight", { 8 }, seq(1600, 8) },
                             { "lm_head.weight", { 5, 8 }, seq(1700, 40) },
                         });
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_qwen2moe.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "qwen2moe"), "qwen2moe arch");
    const auto * gate_exps = file.find_tensor("blk.0.ffn_gate_exps.weight");
    check(gate_exps != nullptr && gate_exps->dimensions == std::vector<uint64_t>({ 8, 8, 2 }),
          "qwen2moe experts stacked to 3D (wire dims reversed)");
    const std::vector<float> gate_data = gate_exps != nullptr ? read_f32(*gate_exps) : std::vector<float>{};
    check(gate_data.size() == 128 && gate_data[0] == 500.0f && gate_data[64] == 600.0f,
          "qwen2moe expert stack order is eid-major");
    check(file.find_tensor("blk.0.ffn_down_exps.weight") != nullptr, "qwen2moe down_exps stacked");
    check(file.find_tensor("blk.0.ffn_gate_inp.weight") != nullptr, "qwen2moe router -> ffn_gate_inp");
    check(file.find_tensor("blk.0.ffn_gate_shexp.weight") != nullptr, "qwen2moe shared expert gate");
    check(meta_is_u32(file, "qwen2moe.expert_feed_forward_length", 8), "qwen2moe expert_ffn metadata");
    check(meta_is_u32(file, "qwen2moe.expert_shared_feed_forward_length", 8), "qwen2moe shared_ffn metadata");
    check(meta_is_u32(file, "qwen2moe.expert_count", 2), "qwen2moe expert_count");
    check(meta_is_u32(file, "qwen2moe.expert_used_count", 1), "qwen2moe expert_used_count");
}

void test_qwen3moe_gate_up() {
    const auto dir =
        make_fixture_dir("fixture_qwen3moe",
                         "{\"architectures\":[\"Qwen3MoeForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                         "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                         "\"vocab_size\":5,\"max_position_embeddings\":256,\"rms_norm_eps\":1e-5,"
                         "\"num_experts\":2,\"num_experts_per_tok\":1,\"moe_intermediate_size\":8}",
                         {
                             { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
                             { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
                             { "model.layers.0.self_attn.k_proj.weight", { 4, 8 }, seq(200, 32) },
                             { "model.layers.0.self_attn.v_proj.weight", { 4, 8 }, seq(300, 32) },
                             { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
                             { "model.layers.0.self_attn.q_norm.weight", { 4 }, seq(450, 4) },
                             { "model.layers.0.self_attn.k_norm.weight", { 4 }, seq(460, 4) },
                             { "model.layers.0.mlp.gate.weight", { 2, 8 }, seq(470, 16) },
                             { "model.layers.0.mlp.experts.gate_up_proj.weight", { 2, 16, 8 }, seq(0, 256) },
                             { "model.layers.0.mlp.experts.down_proj.weight", { 2, 8, 8 }, seq(1000, 128) },
                             { "model.layers.0.input_layernorm.weight", { 8 }, seq(1400, 8) },
                             { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(1500, 8) },
                             { "model.norm.weight", { 8 }, seq(1600, 8) },
                             { "lm_head.weight", { 5, 8 }, seq(1700, 40) },
                         });
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_qwen3moe.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "qwen3moe"), "qwen3moe arch");
    const auto * gate_exps = file.find_tensor("blk.0.ffn_gate_exps.weight");
    const std::vector<float> gate_data = gate_exps != nullptr ? read_f32(*gate_exps) : std::vector<float>{};
    std::vector<float> expected_gate = seq(0, 64);
    const std::vector<float> second = seq(128, 64);
    expected_gate.insert(expected_gate.end(), second.begin(), second.end());
    check(gate_data == expected_gate, "qwen3moe gate_up split: gate halves per expert");
    const auto * up_exps = file.find_tensor("blk.0.ffn_up_exps.weight");
    const std::vector<float> up_data = up_exps != nullptr ? read_f32(*up_exps) : std::vector<float>{};
    std::vector<float> expected_up = seq(64, 64);
    const std::vector<float> second_up = seq(192, 64);
    expected_up.insert(expected_up.end(), second_up.begin(), second_up.end());
    check(up_data == expected_up, "qwen3moe gate_up split: up halves per expert");
    check(file.find_tensor("blk.0.ffn_down_exps.weight") != nullptr, "qwen3moe aggregated down_exps passthrough");
    check(meta_is_u32(file, "qwen3moe.expert_feed_forward_length", 8), "qwen3moe expert_ffn metadata");
}

void test_mixtral() {
    const auto dir = make_fixture_dir(
        "fixture_mixtral",
        "{\"architectures\":[\"MixtralForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
        "\"num_local_experts\":2,\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5}",
        {
            { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
            { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
            { "model.layers.0.self_attn.k_proj.weight", { 4, 8 }, seq(200, 32) },
            { "model.layers.0.self_attn.v_proj.weight", { 4, 8 }, seq(300, 32) },
            { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
            { "model.layers.0.block_sparse_moe.gate.weight", { 2, 8 }, seq(450, 16) },
            { "model.layers.0.block_sparse_moe.experts.0.w1.weight", { 8, 8 }, seq(500, 64) },
            { "model.layers.0.block_sparse_moe.experts.1.w1.weight", { 8, 8 }, seq(600, 64) },
            { "model.layers.0.block_sparse_moe.experts.0.w2.weight", { 8, 8 }, seq(700, 64) },
            { "model.layers.0.block_sparse_moe.experts.1.w2.weight", { 8, 8 }, seq(800, 64) },
            { "model.layers.0.block_sparse_moe.experts.0.w3.weight", { 8, 8 }, seq(900, 64) },
            { "model.layers.0.block_sparse_moe.experts.1.w3.weight", { 8, 8 }, seq(1000, 64) },
            { "model.layers.0.input_layernorm.weight", { 8 }, seq(1200, 8) },
            { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(1300, 8) },
            { "model.norm.weight", { 8 }, seq(1400, 8) },
            { "lm_head.weight", { 5, 8 }, seq(1500, 40) },
        });
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_mixtral.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "llama"), "mixtral wire arch is llama (pinned registry)");
    const auto * gate_exps = file.find_tensor("blk.0.ffn_gate_exps.weight");
    check(gate_exps != nullptr && gate_exps->dimensions == std::vector<uint64_t>({ 8, 8, 2 }),
          "mixtral w1 experts stacked");
    const std::vector<float> gate_data = gate_exps != nullptr ? read_f32(*gate_exps) : std::vector<float>{};
    check(gate_data.size() == 128 && gate_data[64] == 600.0f, "mixtral expert1 w1 after expert0");
    check(file.find_tensor("blk.0.ffn_gate_inp.weight") != nullptr, "mixtral router -> ffn_gate_inp");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && rows_match(read_f32(*q), 8, 1, seq(16, 8)), "mixtral q permuted (LlamaModel)");
    check(meta_is_u32(file, "llama.expert_count", 2), "mixtral expert_count via num_local_experts");
}

void test_olmoe() {
    const auto dir =
        make_fixture_dir("fixture_olmoe",
                         "{\"architectures\":[\"OlmoeForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                         "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                         "\"num_experts\":2,\"num_experts_per_tok\":1,"
                         "\"vocab_size\":5,\"max_position_embeddings\":2048}",
                         {
                             { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
                             { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
                             { "model.layers.0.self_attn.k_proj.weight", { 4, 8 }, seq(200, 32) },
                             { "model.layers.0.self_attn.v_proj.weight", { 4, 8 }, seq(300, 32) },
                             { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
                             { "model.layers.0.mlp.gate.weight", { 2, 8 }, seq(450, 16) },
                             { "model.layers.0.mlp.experts.0.gate_proj.weight", { 8, 8 }, seq(500, 64) },
                             { "model.layers.0.mlp.experts.1.gate_proj.weight", { 8, 8 }, seq(600, 64) },
                             { "model.layers.0.mlp.experts.0.down_proj.weight", { 8, 8 }, seq(700, 64) },
                             { "model.layers.0.mlp.experts.1.down_proj.weight", { 8, 8 }, seq(800, 64) },
                             { "model.layers.0.mlp.experts.0.up_proj.weight", { 8, 8 }, seq(900, 64) },
                             { "model.layers.0.mlp.experts.1.up_proj.weight", { 8, 8 }, seq(1000, 64) },
                             { "model.layers.0.input_layernorm.weight", { 8 }, seq(1200, 8) },
                             { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(1300, 8) },
                             { "model.norm.weight", { 8 }, seq(1400, 8) },
                             { "lm_head.weight", { 5, 8 }, seq(1500, 40) },
                         });
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_olmoe.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "olmoe"), "olmoe arch");
    check(meta_is_f32(file, "olmoe.attention.layer_norm_rms_epsilon", 1e-5f),
          "olmoe rms eps forced to 1e-5 (pinned class)");
    check(file.find_tensor("blk.0.ffn_gate_exps.weight") != nullptr, "olmoe experts stacked");
    check(meta_is_u32(file, "olmoe.expert_count", 2), "olmoe expert_count");
}

void test_phimoe() {
    const auto dir =
        make_fixture_dir("fixture_phimoe",
                         "{\"architectures\":[\"PhiMoEForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                         "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                         "\"vocab_size\":5,\"n_positions\":4096,\"rms_norm_eps\":1e-5,"
                         "\"num_local_experts\":2,\"num_experts_per_tok\":1,"
                         "\"rope_scaling\":{\"original_max_position_embeddings\":2048,\"rope_theta\":10000.0}}",
                         {
                             { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
                             { "model.layers.0.self_attn.qkv_proj.weight", { 24, 8 }, seq(0, 192) },
                             { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
                             { "model.layers.0.block_sparse_moe.gate.weight", { 2, 8 }, seq(450, 16) },
                             { "model.layers.0.block_sparse_moe.experts.0.w1.weight", { 8, 8 }, seq(500, 64) },
                             { "model.layers.0.block_sparse_moe.experts.1.w1.weight", { 8, 8 }, seq(600, 64) },
                             { "model.layers.0.block_sparse_moe.experts.0.w2.weight", { 8, 8 }, seq(700, 64) },
                             { "model.layers.0.block_sparse_moe.experts.1.w2.weight", { 8, 8 }, seq(800, 64) },
                             { "model.layers.0.block_sparse_moe.experts.0.w3.weight", { 8, 8 }, seq(900, 64) },
                             { "model.layers.0.block_sparse_moe.experts.1.w3.weight", { 8, 8 }, seq(1000, 64) },
                             { "model.layers.0.mlp.down_proj.weight", { 8, 16 }, seq(1100, 128) },
                             { "model.layers.0.input_layernorm.weight", { 8 }, seq(1200, 8) },
                             { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(1300, 8) },
                             { "model.norm.weight", { 8 }, seq(1400, 8) },
                             { "lm_head.weight", { 5, 8 }, seq(1500, 40) },
                         });
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_phimoe.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "phimoe"), "phimoe arch");
    check(file.find_tensor("blk.0.ffn_gate_exps.weight") != nullptr, "phimoe w1 experts stacked");
    check(file.find_tensor("blk.0.ffn_gate_inp.weight") != nullptr, "phimoe router -> ffn_gate_inp");
    check(meta_is_u32(file, "phimoe.expert_count", 2), "phimoe expert_count");
    check(meta_is_u32(file, "phimoe.expert_used_count", 1), "phimoe expert_used_count");
    check(meta_is_u32(file, "phimoe.attention.sliding_window", 0), "phimoe inherits phi3 sliding_window=0 default");
}

void test_unmapped_loud() {
    namespace fs = std::filesystem;
    const fs::path dir = "fixture_unmapped";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    write_text(dir / "config.json",
               "{\"architectures\":[\"LlamaForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
               "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"vocab_size\":5}");
    write_common_tokenizer(dir);
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(0, 40) },
        { "some.unknown.tensor.weight", { 4 }, seq(0, 4) },
    };
    write_safetensors(dir / "model.safetensors", tensors);

    quant::adapters::HfConversionOptions options;
    quant::adapters::HfConversionReport report;
    quant::adapters::convert_hf_dir_to_model_wire(dir.string(), "fixture_unmapped.gguf", options, report);
    check(!report.ok, "unmapped tensor fails conversion loudly");
    check(report.unmapped_tensors.size() == 1 && report.unmapped_tensors[0] == "some.unknown.tensor.weight",
          "unmapped tensor recorded by name");

    options.allow_unmapped = true;
    quant::adapters::convert_hf_dir_to_model_wire(dir.string(), "fixture_unmapped.gguf", options, report);
    check(report.ok, "allow_unmapped proceeds explicitly");
}

void test_gptneox() {
    const auto dir =
        make_fixture_dir("fixture_gptneox",
                         "{\"architectures\":[\"GPTNeoXForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":32,"
                         "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"vocab_size\":5,"
                         "\"max_position_embeddings\":2048,\"rotary_pct\":0.5,\"layer_norm_eps\":1e-5}",
                         {
                             { "gpt_neox.embed_in.weight", { 5, 8 }, seq(100, 40) },
                             { "embed_out.weight", { 5, 8 }, seq(1100, 40) },
                             { "gpt_neox.final_layer_norm.weight", { 8 }, seq(1000, 8) },
                             { "gpt_neox.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
                             { "gpt_neox.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
                             { "gpt_neox.layers.0.attention.query_key_value.weight", { 24, 8 }, seq(0, 192) },
                             { "gpt_neox.layers.0.attention.query_key_value.bias", { 24 }, seq(1000, 24) },
                             { "gpt_neox.layers.0.attention.dense.weight", { 8, 8 }, seq(400, 64) },
                             { "gpt_neox.layers.0.mlp.dense_h_to_4h.weight", { 32, 8 }, seq(500, 256) },
                             { "gpt_neox.layers.0.mlp.dense_4h_to_h.weight", { 8, 32 }, seq(600, 256) },
                         });
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_gptneox.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "gptneox"), "gptneox arch");
    const auto * qkv = file.find_tensor("blk.0.attn_qkv.weight");
    const std::vector<float> data = qkv != nullptr ? read_f32(*qkv) : std::vector<float>{};
    check(rows_match(data, 8, 4, seq(96, 8)), "gptneox qkv regrouped: q block row4 = head1 q (src row12)");
    check(rows_match(data, 8, 8, seq(32, 8)), "gptneox qkv regrouped: k block starts at src row4");
    const auto * bias = file.find_tensor("blk.0.attn_qkv.bias");
    check(bias != nullptr && read_f32(*bias).size() == 24 && read_f32(*bias)[4] == 1012.0f,
          "gptneox qkv bias regrouped");
    check(meta_is_u32(file, "gptneox.rope.dimension_count", 2), "gptneox rope dim int(0.5*4)=2");
    check(meta_is_bool(file, "gptneox.use_parallel_residual", true), "gptneox parallel residual default true");
    check(file.find_metadata("gptneox.attention.head_count_kv") == nullptr, "gptneox has no kv metadata");
}

void test_falcon() {
    const auto dir =
        make_fixture_dir("fixture_falcon",
                         "{\"architectures\":[\"FalconForCausalLM\"],\"hidden_size\":8,"
                         "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_kv_heads\":2,"
                         "\"vocab_size\":5,\"layer_norm_epsilon\":1e-5}",
                         {
                             { "transformer.word_embeddings.weight", { 5, 8 }, seq(100, 40) },
                             { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
                             { "transformer.ln_f.weight", { 8 }, seq(1000, 8) },
                             { "transformer.h.0.input_layernorm.weight", { 8 }, seq(800, 8) },
                             { "transformer.h.0.ln_attn.weight", { 8 }, seq(810, 8) },
                             { "transformer.h.0.self_attention.query_key_value.weight", { 24, 8 }, seq(0, 192) },
                             { "transformer.h.0.self_attention.dense.weight", { 8, 8 }, seq(400, 64) },
                             { "transformer.h.0.mlp.dense_h_to_4h.weight", { 32, 8 }, seq(500, 256) },
                             { "transformer.h.0.mlp.dense_4h_to_h.weight", { 8, 32 }, seq(600, 256) },
                         });
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_falcon.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "falcon"), "falcon arch");
    check(meta_is_u32(file, "falcon.context_length", 2048), "falcon ctx hardcoded 2048");
    check(meta_is_str(file, "falcon.tensor_data_layout", "jploski"), "falcon tensor_data_layout jploski");
    check(meta_is_u32(file, "falcon.attention.head_count_kv", 2), "falcon kv from num_kv_heads");
    check(meta_is_u32(file, "falcon.feed_forward_length", 32), "falcon ffn=4*hidden");
    const auto * qkv = file.find_tensor("blk.0.attn_qkv.weight");
    const std::vector<float> data = qkv != nullptr ? read_f32(*qkv) : std::vector<float>{};
    check(rows_match(data, 8, 4, seq(96, 8)), "falcon qkv regrouped: q block row4 = group1 q (src row12)");
    check(rows_match(data, 8, 8, seq(32, 8)), "falcon qkv regrouped: k block starts at src row4");
    check(file.find_tensor("blk.0.attn_norm_2.weight") != nullptr, "falcon ln_attn -> attn_norm_2");
}

void test_bloom() {
    const auto dir =
        make_fixture_dir("fixture_bloom",
                         "{\"architectures\":[\"BloomForCausalLM\"],\"hidden_size\":8,\"n_head\":2,"
                         "\"num_hidden_layers\":1,\"vocab_size\":5,\"seq_length\":2048,\"layer_norm_epsilon\":1e-5}",
                         {
                             { "word_embeddings.weight", { 5, 8 }, seq(100, 40) },
                             { "word_embeddings_layernorm.weight", { 8 }, seq(900, 8) },
                             { "ln_f.weight", { 8 }, seq(1000, 8) },
                             { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
                             { "h.0.input_layernorm.weight", { 8 }, seq(800, 8) },
                             { "h.0.post_attention_layernorm.weight", { 8 }, seq(810, 8) },
                             { "h.0.self_attention.query_key_value.weight", { 24, 8 }, seq(0, 192) },
                             { "h.0.self_attention.query_key_value.bias", { 24 }, seq(1000, 24) },
                             { "h.0.self_attention.dense.weight", { 8, 8 }, seq(400, 64) },
                             { "h.0.mlp.dense_h_to_4h.weight", { 32, 8 }, seq(500, 256) },
                             { "h.0.mlp.dense_4h_to_h.weight", { 8, 32 }, seq(600, 256) },
                         });
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_bloom.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "bloom"), "bloom arch");
    check(file.find_tensor("token_embd_norm.weight") != nullptr, "bloom word_embeddings_layernorm -> token_embd_norm");
    const auto * qkv = file.find_tensor("blk.0.attn_qkv.weight");
    const std::vector<float> data = qkv != nullptr ? read_f32(*qkv) : std::vector<float>{};
    check(rows_match(data, 8, 4, seq(96, 8)), "bloom qkv regrouped like gptneox");
    check(meta_is_u32(file, "bloom.context_length", 2048), "bloom ctx from seq_length");
    check(meta_is_u32(file, "bloom.attention.head_count_kv", 2), "bloom kv=heads");
}

void test_gpt2() {
    const auto dir =
        make_fixture_dir("fixture_gpt2",
                         "{\"architectures\":[\"GPT2LMHeadModel\"],\"n_embd\":8,\"n_head\":2,\"n_layer\":1,"
                         "\"n_ctx\":1024,\"layer_norm_epsilon\":1e-5,\"vocab_size\":5}",
                         {
                             { "transformer.wte.weight", { 5, 8 }, seq(100, 40) },
                             { "transformer.wpe.weight", { 16, 8 }, seq(200, 128) },
                             { "transformer.ln_f.weight", { 8 }, seq(1000, 8) },
                             { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
                             { "transformer.h.0.ln_1.weight", { 8 }, seq(800, 8) },
                             { "transformer.h.0.ln_2.weight", { 8 }, seq(900, 8) },
                             { "transformer.h.0.attn.c_attn.weight", { 8, 24 }, seq(0, 192) },
                             { "transformer.h.0.attn.c_attn.bias", { 24 }, seq(1000, 24) },
                             { "transformer.h.0.attn.c_proj.weight", { 24, 8 }, seq(2000, 192) },
                             { "transformer.h.0.attn.bias", { 4 }, seq(3000, 4) },
                             { "transformer.h.0.mlp.c_fc.weight", { 8, 32 }, seq(4000, 256) },
                             { "transformer.h.0.mlp.c_proj.weight", { 32, 8 }, seq(5000, 256) },
                         });
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_gpt2.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "gpt2"), "gpt2 arch");
    const auto * pos = file.find_tensor("position_embd.weight");
    check(pos != nullptr && pos->dimensions == std::vector<uint64_t>({ 8, 16 }), "gpt2 wpe -> position_embd");
    const auto * qkv = file.find_tensor("blk.0.attn_qkv.weight");
    const std::vector<float> data = qkv != nullptr ? read_f32(*qkv) : std::vector<float>{};
    check(qkv != nullptr && qkv->dimensions == std::vector<uint64_t>({ 8, 24 }) && data.size() == 192 &&
              data[1] == 24.0f && data[8] == 1.0f,
          "gpt2 c_attn transposed (Conv1D layout)");
    check(file.find_tensor("blk.0.attn_qkv.bias") != nullptr, "gpt2 c_attn bias not transposed");
    check(report.skipped_tensors.size() == 1 && report.skipped_tensors[0] == "transformer.h.0.attn.bias",
          "gpt2 attn.bias buffer skipped and recorded");
    check(meta_is_u32(file, "gpt2.context_length", 1024), "gpt2 ctx from n_ctx");
    check(meta_is_u32(file, "gpt2.feed_forward_length", 32), "gpt2 ffn=4*n_embd");
}

void test_qwen1() {
    const auto dir =
        make_fixture_dir("fixture_qwen1",
                         "{\"architectures\":[\"QWenLMHeadModel\"],\"n_embd\":8,\"n_head\":2,\"n_layer\":1,"
                         "\"n_inner\":16,\"max_position_embeddings\":512,\"vocab_size\":5}",
                         {
                             { "transformer.wte.weight", { 5, 8 }, seq(100, 40) },
                             { "transformer.ln_f.weight", { 8 }, seq(1000, 8) },
                             { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
                             { "transformer.h.0.ln_1.weight", { 8 }, seq(800, 8) },
                             { "transformer.h.0.ln_2.weight", { 8 }, seq(900, 8) },
                             { "transformer.h.0.attn.c_attn.weight", { 24, 8 }, seq(0, 192) },
                             { "transformer.h.0.attn.c_proj.weight", { 8, 8 }, seq(400, 64) },
                             { "transformer.h.0.mlp.w2.weight", { 16, 8 }, seq(500, 128) },
                             { "transformer.h.0.mlp.w1.weight", { 16, 8 }, seq(700, 128) },
                             { "transformer.h.0.mlp.c_proj.weight", { 8, 16 }, seq(600, 128) },
                         });
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_qwen1.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "qwen"), "qwen1 arch");
    const auto * gate = file.find_tensor("blk.0.ffn_gate.weight");
    check(gate != nullptr && read_f32(*gate) == seq(500, 128), "qwen1 mlp.w2 -> ffn_gate");
    const auto * qkv = file.find_tensor("blk.0.attn_qkv.weight");
    check(qkv != nullptr && read_f32(*qkv) == seq(0, 192), "qwen1 c_attn fused, not regrouped");
}

void test_orion() {
    const auto dir =
        make_fixture_dir("fixture_orion",
                         "{\"architectures\":[\"OrionForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                         "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                         "\"vocab_size\":5,\"max_sequence_length\":4096,\"rms_norm_eps\":1e-6}",
                         llama_like_tensors());
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_orion.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "orion"), "orion arch");
    check(meta_is_u32(file, "orion.context_length", 4096), "orion ctx from max_sequence_length");
    check(meta_is_f32(file, "orion.attention.layer_norm_epsilon", 1e-6f),
          "orion rms_norm_eps written as layer_norm_epsilon");
    check(meta_is_str(file, "orion.tensor_data_layout", "Meta AI original pth"), "orion tensor_data_layout");
    check(file.find_metadata("orion.rope.dimension_count") == nullptr, "orion has no rope.dimension_count");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && read_f32(*q) == seq(0, 64), "orion q NOT permuted (TextModel)");
}

void test_maincoder() {
    const auto dir =
        make_fixture_dir("fixture_maincoder",
                         "{\"architectures\":[\"MaincoderForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                         "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":2,"
                         "\"vocab_size\":5,\"max_position_embeddings\":2048,\"rms_norm_eps\":1e-5,\"head_dim\":4}",
                         {
                             { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
                             { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
                             { "model.layers.0.self_attn.k_proj.weight", { 8, 8 }, seq(200, 64) },
                             { "model.layers.0.self_attn.v_proj.weight", { 8, 8 }, seq(300, 64) },
                             { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
                             { "model.layers.0.mlp.gate_proj.weight", { 16, 8 }, seq(500, 128) },
                             { "model.layers.0.mlp.down_proj.weight", { 8, 16 }, seq(600, 128) },
                             { "model.layers.0.mlp.up_proj.weight", { 16, 8 }, seq(700, 128) },
                             { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
                             { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
                             { "model.norm.weight", { 8 }, seq(1000, 8) },
                             { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
                         });
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_maincoder.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "maincoder"), "maincoder arch");
    check(meta_is_u32(file, "maincoder.rope.dimension_count", 4), "maincoder rope dim=head_dim");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && read_f32(*q) == seq(0, 64), "maincoder q NOT permuted (TextModel)");
}

void test_nanbeige() {
    const auto dir =
        make_fixture_dir("fixture_nanbeige",
                         "{\"architectures\":[\"NanbeigeForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                         "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                         "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
                         "\"num_loops\":3,\"skip_loop_final_norm\":true}",
                         llama_like_tensors());
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_nanbeige.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "nanbeige"), "nanbeige arch");
    check(meta_is_u32(file, "nanbeige.num_loops", 3), "nanbeige num_loops");
    check(meta_is_bool(file, "nanbeige.skip_loop_final_norm", true), "nanbeige skip_loop_final_norm");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && rows_match(read_f32(*q), 8, 1, seq(16, 8)), "nanbeige q permuted (LlamaModel)");
}

void test_arcee() {
    char config[512];
    std::snprintf(config, sizeof(config), kLlamaConfig, "ArceeForCausalLM");
    const auto dir = make_fixture_dir("fixture_arcee", config, llama_like_tensors());
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_arcee.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "arcee"), "arcee arch");
    check(meta_is_u32(file, "arcee.vocab_size", 5), "arcee vocab_size metadata");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && rows_match(read_f32(*q), 8, 1, seq(16, 8)), "arcee q permuted");
}

void test_xverse() {
    // hidden 32, heads 4, kv 1, head_dim 8: xverse _reverse_hf_permute uses
    // eff_heads = heads/kv = 4 for k (reshape(4,2,1) = identity here), unlike
    // the llama permute which would use eff=kv=1 (a real row shuffle).
    const auto dir =
        make_fixture_dir("fixture_xverse",
                         "{\"architectures\":[\"XverseForCausalLM\"],\"hidden_size\":32,\"intermediate_size\":64,"
                         "\"num_hidden_layers\":1,\"num_attention_heads\":4,\"num_key_value_heads\":1,"
                         "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5}",
                         {
                             { "model.embed_tokens.weight", { 5, 32 }, seq(100, 160) },
                             { "model.layers.0.self_attn.q_proj.weight", { 32, 32 }, seq(0, 1024) },
                             { "model.layers.0.self_attn.k_proj.weight", { 8, 32 }, seq(2000, 256) },
                             { "model.layers.0.self_attn.v_proj.weight", { 8, 32 }, seq(3000, 256) },
                             { "model.layers.0.self_attn.o_proj.weight", { 32, 32 }, seq(400, 1024) },
                             { "model.layers.0.mlp.gate_proj.weight", { 64, 32 }, seq(500, 2048) },
                             { "model.layers.0.mlp.down_proj.weight", { 32, 64 }, seq(600, 2048) },
                             { "model.layers.0.mlp.up_proj.weight", { 64, 32 }, seq(700, 2048) },
                             { "model.layers.0.input_layernorm.weight", { 32 }, seq(800, 32) },
                             { "model.layers.0.post_attention_layernorm.weight", { 32 }, seq(900, 32) },
                             { "model.norm.weight", { 32 }, seq(1000, 32) },
                             { "lm_head.weight", { 5, 32 }, seq(1100, 160) },
                         });
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_xverse.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "xverse"), "xverse arch");
    check(meta_is_str(file, "xverse.tensor_data_layout", "Meta AI original pth"), "xverse tensor_data_layout");
    check(meta_is_u32(file, "xverse.rope.dimension_count", 8), "xverse rope dim hidden/heads");
    const auto * k = file.find_tensor("blk.0.attn_k.weight");
    check(k != nullptr && read_f32(*k) == seq(2000, 256),
          "xverse k reverse-permute eff=heads/kv (identity at this geometry)");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && rows_match(read_f32(*q), 32, 1, seq(128, 32)), "xverse q permuted (dst row1 = src row4)");
}

void test_minicpm() {
    const auto dir =
        make_fixture_dir("fixture_minicpm",
                         "{\"architectures\":[\"MiniCPMForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                         "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                         "\"vocab_size\":5,\"max_position_embeddings\":2048,\"rms_norm_eps\":1e-5,"
                         "\"scale_emb\":2.5,\"scale_depth\":1.0,\"dim_model_base\":4}",
                         llama_like_tensors());
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_minicpm.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "minicpm"), "minicpm arch");
    check(meta_is_f32(file, "minicpm.embedding_scale", 2.5f), "minicpm embedding_scale=scale_emb");
    check(meta_is_f32(file, "minicpm.residual_scale", 1.0f), "minicpm residual_scale=scale_depth/sqrt(layers)");
    check(meta_is_f32(file, "minicpm.logit_scale", 2.0f), "minicpm logit_scale=hidden/dim_model_base");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && rows_match(read_f32(*q), 8, 1, seq(16, 8)), "minicpm q permuted");
}

void test_mpt() {
    const auto dir =
        make_fixture_dir("fixture_mpt",
                         "{\"architectures\":[\"MPTForCausalLM\"],\"d_model\":8,\"n_heads\":2,\"n_layers\":1,"
                         "\"max_seq_len\":2048,\"vocab_size\":5,"
                         "\"attn_config\":{\"clip_qkv\":10.0,\"alibi\":true,\"alibi_bias_max\":8.0,\"kv_n_heads\":1}}",
                         {
                             { "transformer.wte.weight", { 5, 8 }, seq(100, 40) },
                             { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
                             { "transformer.norm_f.weight", { 8 }, seq(1000, 8) },
                             { "transformer.blocks.0.norm_1.weight", { 8 }, seq(800, 8) },
                             { "transformer.blocks.0.norm_2.weight", { 8 }, seq(900, 8) },
                             { "transformer.blocks.0.attn.Wqkv.weight", { 24, 8 }, seq(0, 192) },
                             { "transformer.blocks.0.attn.Wqkv.bias", { 24 }, seq(1000, 24) },
                             { "transformer.blocks.0.attn.out_proj.weight", { 8, 8 }, seq(400, 64) },
                             { "transformer.blocks.0.ffn.up_proj.weight", { 32, 8 }, seq(500, 256) },
                             { "transformer.blocks.0.ffn.down_proj.weight", { 8, 32 }, seq(600, 256) },
                             { "transformer.blocks.0.ffn.act.scales", { 32 }, seq(700, 32) },
                         });
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_mpt.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "mpt"), "mpt arch");
    check(meta_is_u32(file, "mpt.feed_forward_length", 32), "mpt ffn=4*d_model");
    check(meta_is_u32(file, "mpt.context_length", 2048), "mpt ctx from max_seq_len");
    check(meta_is_f32(file, "mpt.attention.clamp_kqv", 10.0f), "mpt clamp_kqv from attn_config");
    check(meta_is_f32(file, "mpt.attention.max_alibi_bias", 8.0f), "mpt max_alibi_bias");
    check(meta_is_f32(file, "mpt.attention.layer_norm_epsilon", 1e-5f), "mpt layer_norm_eps constant 1e-5");
    check(file.find_tensor("blk.0.ffn.act.scales") != nullptr, "mpt act.scales passthrough");
    check(meta_is_u32(file, "mpt.attention.head_count_kv", 1), "mpt kv from attn_config");
}

void test_refact() {
    const auto dir =
        make_fixture_dir("fixture_refact",
                         "{\"architectures\":[\"GPTRefactForCausalLM\"],\"n_embd\":8,\"n_head\":2,\"n_layer\":1,"
                         "\"n_positions\":2048,\"layer_norm_epsilon\":1e-5,\"vocab_size\":5}",
                         {
                             { "transformer.wte.weight", { 5, 8 }, seq(100, 40) },
                             { "ln_f.weight", { 8 }, seq(1000, 8) },
                             { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
                             { "transformer.h.0.ln_1.weight", { 8 }, seq(800, 8) },
                             { "transformer.h.0.ln_2.weight", { 8 }, seq(900, 8) },
                             { "transformer.h.0.attn.q.weight", { 8, 8 }, seq(0, 64) },
                             { "transformer.h.0.attn.kv.weight", { 8, 8 }, seq(1000, 64) },
                             { "transformer.h.0.attn.c_proj.weight", { 8, 8 }, seq(400, 64) },
                             { "transformer.h.0.mlp.gate_up_proj.weight", { 512, 8 }, seq(0, 4096) },
                             { "transformer.h.0.mlp.c_proj.weight", { 8, 256 }, seq(5000, 2048) },
                         });
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_refact.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "refact"), "refact arch");
    check(meta_is_u32(file, "refact.feed_forward_length", 256), "refact ff_dim formula (256 multiple)");
    check(meta_is_u32(file, "refact.attention.head_count_kv", 1), "refact kv=1");
    const auto * k = file.find_tensor("blk.0.attn_k.weight");
    check(k != nullptr && k->dimensions == std::vector<uint64_t>({ 8, 4 }) && read_f32(*k) == seq(1000, 32),
          "refact kv split: k = first head_dim rows");
    const auto * v = file.find_tensor("blk.0.attn_v.weight");
    check(v != nullptr && read_f32(*v) == seq(1032, 32), "refact kv split: v = remaining rows");
    const auto * gate = file.find_tensor("blk.0.ffn_gate.weight");
    check(gate != nullptr && gate->dimensions == std::vector<uint64_t>({ 8, 256 }) && read_f32(*gate).front() == 0.0f,
          "refact gate_up split: gate first ff_dim rows");
    const auto * up = file.find_tensor("blk.0.ffn_up.weight");
    check(up != nullptr && read_f32(*up).front() == 2048.0f, "refact gate_up split: up second half");
}

void test_openelm() {
    const auto dir = make_fixture_dir("fixture_openelm",
                                      "{\"architectures\":[\"OpenELMForCausalLM\"],\"model_dim\":8,\"head_dim\":4,"
                                      "\"num_transformer_layers\":1,\"num_query_heads\":[2],\"num_kv_heads\":[1],"
                                      "\"ffn_multipliers\":[1.0],\"ffn_dim_divisor\":8,\"max_context_length\":2048,"
                                      "\"rope_freq_constant\":10000.0,\"vocab_size\":5}",
                                      {
                                          { "transformer.token_embeddings.weight", { 5, 8 }, seq(100, 40) },
                                          { "transformer.norm.weight", { 8 }, seq(1000, 8) },
                                          { "transformer.layers.0.attn_norm.weight", { 8 }, seq(800, 8) },
                                          { "transformer.layers.0.ffn_norm.weight", { 8 }, seq(900, 8) },
                                          { "transformer.layers.0.attn.qkv_proj.weight", { 24, 8 }, seq(0, 192) },
                                          { "transformer.layers.0.attn.q_norm.weight", { 4 }, seq(810, 4) },
                                          { "transformer.layers.0.attn.k_norm.weight", { 4 }, seq(820, 4) },
                                          { "transformer.layers.0.attn.out_proj.weight", { 8, 8 }, seq(400, 64) },
                                          { "transformer.layers.0.ffn.proj_1.weight", { 16, 8 }, seq(500, 128) },
                                          { "transformer.layers.0.ffn.proj_2.weight", { 8, 8 }, seq(600, 64) },
                                      });
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_openelm.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "openelm"), "openelm arch");
    const auto * gate = file.find_tensor("blk.0.ffn_gate.weight");
    check(gate != nullptr && read_f32(*gate) == seq(500, 64), "openelm proj_1 split: gate first ffn_dim rows");
    const auto * up = file.find_tensor("blk.0.ffn_up.weight");
    check(up != nullptr && read_f32(*up) == seq(564, 64), "openelm proj_1 split: up second half");
    check(file.find_tensor("blk.0.attn_q_norm.weight") != nullptr, "openelm q_norm");
    const auto * ff = file.find_metadata("openelm.feed_forward_length");
    check(ff != nullptr && ff->array_value.size() == 1 && ff->array_value[0].unsigned_value == 8,
          "openelm feed_forward_length is per-layer array [8]");
    const auto * heads = file.find_metadata("openelm.attention.head_count");
    check(heads != nullptr && heads->array_value.size() == 1 && heads->array_value[0].unsigned_value == 2,
          "openelm head_count is per-layer array [2]");
    check(meta_is_f32(file, "openelm.rope.freq_base", 10000.0f), "openelm rope freq constant");
    check(meta_is_f32(file, "openelm.attention.layer_norm_rms_epsilon", 1e-6f), "openelm rms eps constant 1e-6");
}

void test_sharded_safetensors() {
    namespace fs = std::filesystem;
    const fs::path dir = "fixture_sharded";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    char config[512];
    std::snprintf(config, sizeof(config), kLlamaConfig, "LlamaForCausalLM");
    write_text(dir / "config.json", config);
    write_common_tokenizer(dir);
    const std::vector<FixtureTensor> all = llama_like_tensors();
    const std::vector<FixtureTensor> shard1(all.begin(), all.begin() + 4);
    const std::vector<FixtureTensor> shard2(all.begin() + 4, all.end());
    write_safetensors(dir / "model-00001-of-00002.safetensors", shard1);
    write_safetensors(dir / "model-00002-of-00002.safetensors", shard2);
    std::ostringstream index;
    index << "{\"weight_map\":{";
    bool first = true;
    auto add_entry = [&](const FixtureTensor & tensor, const char * shard) {
        if (!first)
            index << ",";
        first = false;
        index << "\"" << tensor.name << "\":\"" << shard << "\"";
    };
    for (const auto & tensor : shard1)
        add_entry(tensor, "model-00001-of-00002.safetensors");
    for (const auto & tensor : shard2)
        add_entry(tensor, "model-00002-of-00002.safetensors");
    index << "}}";
    write_text(dir / "model.safetensors.index.json", index.str());
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_sharded.gguf", report, file))
        return;
    check(report.mapped.size() == all.size(), "sharded: all tensors mapped across shards");
    check(file.find_tensor("token_embd.weight") != nullptr, "sharded: token_embd present");
}

void test_apertus() {
    const auto dir =
        make_fixture_dir("fixture_apertus",
                         "{\"architectures\":[\"ApertusForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                         "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                         "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5}",
                         {
                             { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
                             { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
                             { "model.layers.0.self_attn.k_proj.weight", { 4, 8 }, seq(200, 32) },
                             { "model.layers.0.self_attn.v_proj.weight", { 4, 8 }, seq(300, 32) },
                             { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
                             { "model.layers.0.attention.query_layernorm.weight", { 4 }, seq(450, 4) },
                             { "model.layers.0.attention.key_layernorm.weight", { 4 }, seq(460, 4) },
                             { "model.layers.0.mlp.gate_proj.weight", { 16, 8 }, seq(500, 128) },
                             { "model.layers.0.mlp.down_proj.weight", { 8, 16 }, seq(600, 128) },
                             { "model.layers.0.mlp.up_proj.weight", { 16, 8 }, seq(700, 128) },
                             { "model.layers.0.attention_layernorm.weight", { 8 }, seq(800, 8) },
                             { "model.layers.0.feedforward_layernorm.weight", { 8 }, seq(900, 8) },
                             { "model.layers.0.mlp.act_fn.alpha_n", {}, { 0.5f } },
                             { "model.layers.0.mlp.act_fn.alpha_p", {}, { 1.5f } },
                             { "model.layers.0.mlp.act_fn.beta", {}, { 2.5f } },
                             { "model.layers.0.mlp.act_fn.eps", {}, { 3.5f } },
                             { "model.norm.weight", { 8 }, seq(1000, 8) },
                             { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
                         });
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_apertus.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "apertus"), "apertus arch");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && read_f32(*q) == seq(0, 64), "apertus q NOT permuted (undo_permute=False)");
    check(file.find_tensor("blk.0.attn_q_norm.weight") != nullptr, "apertus query_layernorm -> attn_q_norm");
    check(file.find_tensor("blk.0.ffn_norm.weight") != nullptr, "apertus feedforward_layernorm -> ffn_norm");
    check(file.find_tensor("blk.0.mlp.act_fn.alpha_n") == nullptr, "apertus xIELU scalars are metadata, not tensors");
    const auto * alpha_n = file.find_metadata("xielu.alpha_n");
    check(alpha_n != nullptr && alpha_n->array_value.size() == 1 && alpha_n->array_value[0].float_value == 0.5,
          "apertus xielu.alpha_n array");
    const auto * eps = file.find_metadata("xielu.eps");
    check(eps != nullptr && eps->array_value.size() == 1 && eps->array_value[0].float_value == 3.5,
          "apertus xielu.eps array");
    check(meta_is_u32(file, "apertus.vocab_size", 5), "apertus vocab_size");
    check(meta_is_u32(file, "apertus.rope.dimension_count", 4), "apertus rope dim");
}

void test_apertus1p5() {
    char config[512];
    std::snprintf(config, sizeof(config),
                  "{\"architectures\":[\"Apertus1p5TextForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                  "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                  "\"vocab_size\":5,\"output_vocab_size\":4,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5}");
    const auto dir = make_fixture_dir("fixture_apertus1p5", config,
                                      {
                                          { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
                                          { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
                                          { "model.layers.0.self_attn.k_proj.weight", { 4, 8 }, seq(200, 32) },
                                          { "model.layers.0.self_attn.v_proj.weight", { 4, 8 }, seq(300, 32) },
                                          { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
                                          { "model.layers.0.attention.query_layernorm.weight", { 4 }, seq(450, 4) },
                                          { "model.layers.0.attention.key_layernorm.weight", { 4 }, seq(460, 4) },
                                          { "model.layers.0.mlp.gate_proj.weight", { 16, 8 }, seq(500, 128) },
                                          { "model.layers.0.mlp.down_proj.weight", { 8, 16 }, seq(600, 128) },
                                          { "model.layers.0.mlp.up_proj.weight", { 16, 8 }, seq(700, 128) },
                                          { "model.layers.0.attention_layernorm.weight", { 8 }, seq(800, 8) },
                                          { "model.layers.0.feedforward_layernorm.weight", { 8 }, seq(900, 8) },
                                          { "model.norm.weight", { 8 }, seq(1000, 8) },
                                          { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
                                      });
    write_text(dir / "tokenizer.json",
               "{\"model\":{\"vocab\":{\"<unk>\":0,\"a\":1,\"b\":2,\"ab\":3,\"<eos>\":4},"
               "\"merges\":[[\"a\",\"b\"]]},"
               "\"added_tokens\":[{\"id\":5,\"content\":\"<|assistant_end|>\"},"
               "{\"id\":6,\"content\":\"<|tools_suffix|>\"}]}");
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_apertus1p5.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "apertus"), "apertus1p5 wire arch apertus");
    check(meta_is_u32(file, "tokenizer.ggml.eot_token_id", 5), "apertus1p5 eot from added_tokens");
    check(meta_is_u32(file, "tokenizer.ggml.eom_token_id", 6), "apertus1p5 eom from added_tokens");
    check(meta_is_u32(file, "apertus.vocab_size_out", 4), "apertus1p5 vocab_size_out");
}

void test_afmoe() {
    const auto dir =
        make_fixture_dir("fixture_afmoe",
                         "{\"architectures\":[\"AfmoeForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                         "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                         "\"vocab_size\":5,\"max_position_embeddings\":256,\"rms_norm_eps\":1e-5,"
                         "\"num_local_experts\":2,\"num_experts_per_tok\":1,\"moe_intermediate_size\":8,"
                         "\"num_shared_experts\":1,\"num_dense_layers\":1,\"route_norm\":true,\"route_scale\":2.5,"
                         "\"sliding_window\":512}",
                         {
                             { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
                             { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
                             { "model.layers.0.self_attn.k_proj.weight", { 4, 8 }, seq(200, 32) },
                             { "model.layers.0.self_attn.v_proj.weight", { 4, 8 }, seq(300, 32) },
                             { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
                             { "model.layers.0.self_attn.q_norm.weight", { 4 }, seq(450, 4) },
                             { "model.layers.0.self_attn.k_norm.weight", { 4 }, seq(460, 4) },
                             { "model.layers.0.self_attn.gate_proj.weight", { 8, 8 }, seq(470, 64) },
                             { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
                             { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(480, 8) },
                             { "model.layers.0.pre_mlp_layernorm.weight", { 8 }, seq(490, 8) },
                             { "model.layers.0.post_mlp_layernorm.weight", { 8 }, seq(495, 8) },
                             { "model.layers.0.mlp.router.gate.weight", { 2, 8 }, seq(510, 16) },
                             { "model.layers.0.mlp.expert_bias", { 2 }, seq(520, 2) },
                             { "model.layers.0.mlp.experts.0.gate_proj.weight", { 8, 8 }, seq(500, 64) },
                             { "model.layers.0.mlp.experts.1.gate_proj.weight", { 8, 8 }, seq(600, 64) },
                             { "model.layers.0.mlp.experts.0.down_proj.weight", { 8, 8 }, seq(700, 64) },
                             { "model.layers.0.mlp.experts.1.down_proj.weight", { 8, 8 }, seq(800, 64) },
                             { "model.layers.0.mlp.experts.0.up_proj.weight", { 8, 8 }, seq(900, 64) },
                             { "model.layers.0.mlp.experts.1.up_proj.weight", { 8, 8 }, seq(1000, 64) },
                             { "model.layers.0.mlp.shared_expert.gate_proj.weight", { 8, 8 }, seq(1100, 64) },
                             { "model.layers.0.mlp.shared_expert.down_proj.weight", { 8, 8 }, seq(1200, 64) },
                             { "model.layers.0.mlp.shared_expert.up_proj.weight", { 8, 8 }, seq(1300, 64) },
                             { "model.norm.weight", { 8 }, seq(1600, 8) },
                             { "lm_head.weight", { 5, 8 }, seq(1700, 40) },
                         });
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_afmoe.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "afmoe"), "afmoe arch");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && read_f32(*q) == seq(0, 64), "afmoe q NOT permuted (ModelBase.modify path)");
    check(file.find_tensor("blk.0.attn_gate.weight") != nullptr, "afmoe self_attn.gate_proj -> attn_gate");
    check(file.find_tensor("blk.0.exp_probs_b.bias") != nullptr, "afmoe expert_bias -> exp_probs_b.bias");
    const auto * ffn_norm = file.find_tensor("blk.0.ffn_norm.weight");
    check(ffn_norm != nullptr && read_f32(*ffn_norm) == seq(490, 8), "afmoe pre_mlp_layernorm -> ffn_norm");
    check(file.find_tensor("blk.0.post_attention_norm.weight") != nullptr, "afmoe post_attention_norm");
    check(file.find_tensor("blk.0.post_ffw_norm.weight") != nullptr, "afmoe post_mlp -> post_ffw_norm");
    const auto * gate_exps = file.find_tensor("blk.0.ffn_gate_exps.weight");
    check(gate_exps != nullptr && gate_exps->dimensions == std::vector<uint64_t>({ 8, 8, 2 }),
          "afmoe experts stacked to 3D");
    check(meta_is_u32(file, "afmoe.leading_dense_block_count", 1), "afmoe leading dense count");
    check(meta_is_u32(file, "afmoe.expert_shared_count", 1), "afmoe shared expert count");
    check(meta_is_f32(file, "afmoe.expert_weights_scale", 2.5f), "afmoe expert weights scale");
    check(meta_is_bool(file, "afmoe.expert_weights_norm", true), "afmoe expert weights norm");
    check(meta_is_u32(file, "afmoe.attention.sliding_window", 512), "afmoe sliding window");
}

void test_kolibri1() {
    const auto dir =
        make_fixture_dir("fixture_kolibri1",
                         "{\"architectures\":[\"Kolibri1ForCausalLM\"],\"hidden_size\":8,"
                         "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                         "\"vocab_size\":5,\"max_position_embeddings\":256,\"rms_norm_eps\":1e-5,"
                         "\"num_experts\":2,\"moe_intermediate_size\":8,\"shared_expert_intermediate_size\":16,"
                         "\"norm_topk_prob\":true,\"sliding_window\":256,\"layer_types\":[\"full_attention\"]}",
                         {
                             { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
                             { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
                             { "model.layers.0.self_attn.k_proj.weight", { 4, 8 }, seq(200, 32) },
                             { "model.layers.0.self_attn.v_proj.weight", { 4, 8 }, seq(300, 32) },
                             { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
                             { "model.layers.0.self_attn.q_norm.weight", { 4 }, seq(450, 4) },
                             { "model.layers.0.self_attn.k_norm.weight", { 4 }, seq(460, 4) },
                             { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
                             { "model.layers.0.post_attn_norm.weight", { 8 }, seq(480, 8) },
                             { "model.layers.0.pre_mlp_layernorm.weight", { 8 }, seq(490, 8) },
                             { "model.layers.0.post_ffn_norm.weight", { 8 }, seq(495, 8) },
                             { "model.layers.0.moe.router.gate.weight", { 2, 8 }, seq(510, 16) },
                             { "model.layers.0.moe.router.expert_bias", { 2 }, seq(520, 2) },
                             { "model.layers.0.mlp.experts.0.gate_proj.weight", { 8, 8 }, seq(500, 64) },
                             { "model.layers.0.mlp.experts.1.gate_proj.weight", { 8, 8 }, seq(600, 64) },
                             { "model.layers.0.mlp.experts.0.down_proj.weight", { 8, 8 }, seq(700, 64) },
                             { "model.layers.0.mlp.experts.1.down_proj.weight", { 8, 8 }, seq(800, 64) },
                             { "model.layers.0.mlp.experts.0.up_proj.weight", { 8, 8 }, seq(900, 64) },
                             { "model.layers.0.mlp.experts.1.up_proj.weight", { 8, 8 }, seq(1000, 64) },
                             { "model.layers.0.mlp.shared_expert.gate_proj.weight", { 8, 8 }, seq(1100, 64) },
                             { "model.layers.0.mlp.shared_expert.down_proj.weight", { 8, 8 }, seq(1200, 64) },
                             { "model.layers.0.mlp.shared_expert.up_proj.weight", { 8, 8 }, seq(1300, 64) },
                             { "model.norm.weight", { 8 }, seq(1600, 8) },
                             { "lm_head.weight", { 5, 8 }, seq(1700, 40) },
                         });
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_kolibri1.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "kolibri1"), "kolibri1 arch");
    check(file.find_tensor("blk.0.exp_probs_b.bias") != nullptr, "kolibri1 moe.router.expert_bias");
    check(file.find_tensor("blk.0.post_ffw_norm.weight") != nullptr, "kolibri1 post_ffn_norm -> post_ffw_norm");
    check(meta_is_u32(file, "kolibri1.expert_gating_func", 2), "kolibri1 gating func SIGMOID=2");
    check(meta_is_u32(file, "kolibri1.expert_shared_count", 1), "kolibri1 shared count alias = 1");
    check(meta_is_u32(file, "kolibri1.expert_shared_feed_forward_length", 16), "kolibri1 shared expert ff");
    check(meta_is_u32(file, "kolibri1.feed_forward_length", 8),
          "kolibri1 intermediate_size alias falls back to moe_intermediate_size");
    check(meta_is_bool(file, "kolibri1.expert_weights_norm", true), "kolibri1 route_norm alias = norm_topk_prob");
    const auto * pattern = file.find_metadata("kolibri1.attention.sliding_window_pattern");
    check(pattern != nullptr && pattern->array_value.size() == 1 && !pattern->array_value[0].bool_value,
          "kolibri1 sliding pattern from layer_types");
}

void test_codeshell() {
    const auto dir =
        make_fixture_dir("fixture_codeshell",
                         "{\"architectures\":[\"CodeShellForCausalLM\"],\"n_embd\":8,\"n_head\":2,\"n_layer\":1,"
                         "\"n_positions\":128,\"layer_norm_epsilon\":1e-5,\"num_query_groups\":1,\"vocab_size\":5}",
                         {
                             { "transformer.wte.weight", { 5, 8 }, seq(100, 40) },
                             { "transformer.wpe.weight", { 16, 8 }, seq(200, 128) },
                             { "transformer.ln_f.weight", { 8 }, seq(1000, 8) },
                             { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
                             { "transformer.h.0.ln_1.weight", { 8 }, seq(800, 8) },
                             { "transformer.h.0.ln_2.weight", { 8 }, seq(900, 8) },
                             { "transformer.h.0.attn.c_attn.weight", { 8, 24 }, seq(0, 192) },
                             { "transformer.h.0.attn.c_proj.weight", { 24, 8 }, seq(400, 192) },
                             { "transformer.h.0.attn.rotary_emb.inv_freq", { 4 }, seq(3000, 4) },
                             { "transformer.h.0.mlp.c_fc.weight", { 8, 32 }, seq(500, 256) },
                             { "transformer.h.0.mlp.c_proj.weight", { 32, 8 }, seq(600, 256) },
                         });
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_codeshell.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "codeshell"), "codeshell arch");
    const auto * qkv = file.find_tensor("blk.0.attn_qkv.weight");
    check(qkv != nullptr && read_f32(*qkv) == seq(0, 192), "codeshell c_attn NOT transposed (TextModel path)");
    check(report.skipped_tensors.size() == 1 && report.skipped_tensors[0] == "transformer.h.0.attn.rotary_emb.inv_freq",
          "codeshell inv_freq buffer skipped and recorded");
    check(meta_is_u32(file, "codeshell.context_length", 128), "codeshell ctx from n_positions");
    check(meta_is_u32(file, "codeshell.attention.head_count_kv", 1), "codeshell kv from num_query_groups");
    check(meta_is_f32(file, "codeshell.rope.freq_base", 10000.0f), "codeshell rope base constant");
    check(meta_is_str(file, "codeshell.rope.scaling.type", "linear"), "codeshell rope scaling linear");
    check(meta_is_f32(file, "codeshell.rope.scaling.factor", 1.0f), "codeshell rope scaling factor");
}

void test_starcoder() {
    const auto dir =
        make_fixture_dir("fixture_starcoder",
                         "{\"architectures\":[\"GPTBigCodeForCausalLM\"],\"n_embd\":8,\"n_head\":2,\"n_layer\":1,"
                         "\"n_positions\":2048,\"layer_norm_epsilon\":1e-5,\"vocab_size\":5}",
                         {
                             { "transformer.wte.weight", { 5, 8 }, seq(100, 40) },
                             { "transformer.wpe.weight", { 16, 8 }, seq(200, 128) },
                             { "transformer.ln_f.weight", { 8 }, seq(1000, 8) },
                             { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
                             { "transformer.h.0.ln_1.weight", { 8 }, seq(800, 8) },
                             { "transformer.h.0.ln_2.weight", { 8 }, seq(900, 8) },
                             { "transformer.h.0.attn.c_attn.weight", { 8, 24 }, seq(0, 192) },
                             { "transformer.h.0.attn.c_proj.weight", { 24, 8 }, seq(400, 192) },
                             { "transformer.h.0.mlp.c_fc.weight", { 8, 32 }, seq(500, 256) },
                             { "transformer.h.0.mlp.c_proj.weight", { 32, 8 }, seq(600, 256) },
                         });
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_starcoder.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "starcoder"), "starcoder arch");
    const auto * qkv = file.find_tensor("blk.0.attn_qkv.weight");
    check(qkv != nullptr && read_f32(*qkv) == seq(0, 192), "starcoder c_attn NOT transposed");
    check(meta_is_u32(file, "starcoder.context_length", 2048), "starcoder ctx from n_positions");
    check(meta_is_u32(file, "starcoder.attention.head_count_kv", 1), "starcoder kv hardcoded 1");
    check(meta_is_u32(file, "starcoder.feed_forward_length", 32), "starcoder ffn=4*n_embd");
}

void test_starcoder2() {
    std::vector<FixtureTensor> tensors = llama_like_tensors();
    tensors.erase(std::remove_if(tensors.begin(), tensors.end(),
                                 [](const FixtureTensor & t) { return t.name.find(".mlp.") != std::string::npos; }),
                  tensors.end());
    tensors.push_back({ "model.layers.0.mlp.c_fc.weight", { 16, 8 }, seq(500, 128) });
    tensors.push_back({ "model.layers.0.mlp.c_proj.weight", { 8, 16 }, seq(600, 128) });
    tensors.push_back({ "model.layers.0.self_attn.rotary_emb.inv_freq", { 2 }, seq(3000, 2) });
    char config[512];
    std::snprintf(config, sizeof(config),
                  "{\"architectures\":[\"Starcoder2ForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                  "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                  "\"vocab_size\":5,\"max_position_embeddings\":8192,\"rms_norm_eps\":1e-5}");
    const auto dir = make_fixture_dir("fixture_starcoder2", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_starcoder2.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "starcoder2"), "starcoder2 arch");
    const auto * up = file.find_tensor("blk.0.ffn_up.weight");
    check(up != nullptr && read_f32(*up) == seq(500, 128), "starcoder2 mlp.c_fc -> ffn_up");
    check(file.find_tensor("blk.0.ffn_down.weight") != nullptr, "starcoder2 mlp.c_proj -> ffn_down");
    check(report.skipped_tensors.size() == 1, "starcoder2 inv_freq buffer skipped");
}

void test_dream() {
    const auto dir = make_fixture_dir(
        "fixture_dream",
        "{\"architectures\":[\"DreamModel\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
        "\"vocab_size\":5,\"max_position_embeddings\":4096,\"rms_norm_eps\":1e-5,\"mask_token_id\":42}",
        llama_like_tensors());
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_dream.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "dream"), "dream arch");
    check(meta_is_bool(file, "dream.attention.causal", false), "dream non-causal attention metadata");
    check(meta_is_u32(file, "tokenizer.ggml.mask_token_id", 42), "dream mask token id");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && read_f32(*q) == seq(0, 64), "dream q NOT permuted");
}

void test_dots1() {
    const auto dir =
        make_fixture_dir("fixture_dots1",
                         "{\"architectures\":[\"Dots1ForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                         "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                         "\"vocab_size\":5,\"max_position_embeddings\":256,\"rms_norm_eps\":1e-5,"
                         "\"n_routed_experts\":2,\"num_experts_per_tok\":1,\"moe_intermediate_size\":8,"
                         "\"shared_expert_intermediate_size\":8,\"first_k_dense_replace\":1,\"n_shared_experts\":1,"
                         "\"routed_scaling_factor\":1.5,\"norm_topk_prob\":true}",
                         {
                             { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
                             { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
                             { "model.layers.0.self_attn.k_proj.weight", { 4, 8 }, seq(200, 32) },
                             { "model.layers.0.self_attn.v_proj.weight", { 4, 8 }, seq(300, 32) },
                             { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
                             { "model.layers.0.mlp.gate.weight", { 2, 8 }, seq(450, 16) },
                             { "model.layers.0.mlp.gate.e_score_correction", { 2 }, seq(480, 2) },
                             { "model.layers.0.mlp.experts.0.gate_proj.weight", { 8, 8 }, seq(500, 64) },
                             { "model.layers.0.mlp.experts.1.gate_proj.weight", { 8, 8 }, seq(600, 64) },
                             { "model.layers.0.mlp.experts.0.down_proj.weight", { 8, 8 }, seq(700, 64) },
                             { "model.layers.0.mlp.experts.1.down_proj.weight", { 8, 8 }, seq(800, 64) },
                             { "model.layers.0.mlp.experts.0.up_proj.weight", { 8, 8 }, seq(900, 64) },
                             { "model.layers.0.mlp.experts.1.up_proj.weight", { 8, 8 }, seq(1000, 64) },
                             { "model.layers.0.mlp.shared_experts.gate_proj.weight", { 8, 8 }, seq(1100, 64) },
                             { "model.layers.0.mlp.shared_experts.down_proj.weight", { 8, 8 }, seq(1200, 64) },
                             { "model.layers.0.mlp.shared_experts.up_proj.weight", { 8, 8 }, seq(1300, 64) },
                             { "model.layers.0.input_layernorm.weight", { 8 }, seq(1400, 8) },
                             { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(1500, 8) },
                             { "model.norm.weight", { 8 }, seq(1600, 8) },
                             { "lm_head.weight", { 5, 8 }, seq(1700, 40) },
                         });
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_dots1.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "dots1"), "dots1 arch");
    check(file.find_tensor("blk.0.exp_probs_b") != nullptr, "dots1 e_score_correction -> exp_probs_b");
    check(file.find_tensor("blk.0.ffn_gate_shexp.weight") != nullptr, "dots1 shared_experts (plural) gate");
    const auto * gate_exps = file.find_tensor("blk.0.ffn_gate_exps.weight");
    check(gate_exps != nullptr && gate_exps->dimensions == std::vector<uint64_t>({ 8, 8, 2 }), "dots1 experts stacked");
    check(meta_is_u32(file, "dots1.leading_dense_block_count", 1), "dots1 leading dense from first_k_dense_replace");
    check(meta_is_u32(file, "dots1.expert_shared_count", 1), "dots1 shared experts from n_shared_experts");
    check(meta_is_f32(file, "dots1.expert_weights_scale", 1.5f), "dots1 routed scaling factor");
    check(meta_is_bool(file, "dots1.expert_weights_norm", true), "dots1 norm_topk_prob");
    check(meta_is_u32(file, "dots1.expert_count", 2), "dots1 expert count from n_routed_experts");
}

void test_maple() {
    const auto dir =
        make_fixture_dir("fixture_maple",
                         "{\"architectures\":[\"MapleForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                         "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":2,"
                         "\"vocab_size\":5,\"max_position_embeddings\":256,\"rms_norm_eps\":1e-5,"
                         "\"num_experts\":2,\"moe_intermediate_size\":8,\"sliding_window\":1024,"
                         "\"layer_types\":[\"sliding_attention\"],\"rope_scaling\":{\"partial_rotary_factor\":0.5}}",
                         {
                             { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
                             { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
                             { "model.layers.0.self_attn.k_proj.weight", { 8, 8 }, seq(200, 64) },
                             { "model.layers.0.self_attn.v_proj.weight", { 8, 8 }, seq(300, 64) },
                             { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
                             { "model.layers.0.self_attn.q_norm.weight", { 4 }, seq(450, 4) },
                             { "model.layers.0.self_attn.k_norm.weight", { 4 }, seq(460, 4) },
                             { "model.layers.0.mlp.gate.weight", { 2, 8 }, seq(470, 16) },
                             { "model.layers.0.mlp.experts.0.gate_proj.weight", { 8, 8 }, seq(500, 64) },
                             { "model.layers.0.mlp.experts.1.gate_proj.weight", { 8, 8 }, seq(600, 64) },
                             { "model.layers.0.mlp.experts.0.down_proj.weight", { 8, 8 }, seq(700, 64) },
                             { "model.layers.0.mlp.experts.1.down_proj.weight", { 8, 8 }, seq(800, 64) },
                             { "model.layers.0.mlp.experts.0.up_proj.weight", { 8, 8 }, seq(900, 64) },
                             { "model.layers.0.mlp.experts.1.up_proj.weight", { 8, 8 }, seq(1000, 64) },
                             { "model.layers.0.input_layernorm.weight", { 8 }, seq(1400, 8) },
                             { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(1500, 8) },
                             { "model.norm.weight", { 8 }, seq(1600, 8) },
                             { "lm_head.weight", { 5, 8 }, seq(1700, 40) },
                         });
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_maple.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "maple"), "maple arch");
    check(file.find_tensor("blk.0.attn_q_norm.weight") != nullptr, "maple q_norm");
    check(file.find_tensor("blk.0.ffn_gate_exps.weight") != nullptr, "maple experts stacked");
    check(meta_is_u32(file, "maple.rope.dimension_count", 2), "maple rope dim int(head_dim*partial_rotary)");
    check(meta_is_u32(file, "maple.attention.sliding_window", 1024), "maple sliding window");
    const auto * pattern = file.find_metadata("maple.attention.sliding_window_pattern");
    check(pattern != nullptr && pattern->array_value.size() == 1 && pattern->array_value[0].bool_value,
          "maple sliding pattern from layer_types");
    const auto * clamp = file.find_metadata("maple.swiglu_clamp_exp");
    check(clamp != nullptr && clamp->array_value.size() == 1 && clamp->array_value[0].float_value == 7.0,
          "maple swiglu clamp exp per layer");
    check(meta_is_u32(file, "maple.expert_feed_forward_length", 8), "maple expert ff");
}

void test_flint() {
    const auto dir =
        make_fixture_dir("fixture_flint",
                         "{\"architectures\":[\"FlintForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                         "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                         "\"vocab_size\":5,\"max_position_embeddings\":256,\"rms_norm_eps\":1e-5,"
                         "\"num_experts\":2,\"num_experts_per_tok\":1,\"moe_intermediate_size\":8,"
                         "\"shared_expert_intermediate_size\":16,\"mlp_only_layers\":[],\"norm_topk_prob\":true,"
                         "\"sliding_window\":512,\"layer_types\":[\"sliding_attention\"],\"no_rope_layer_indices\":[],"
                         "\"router_expert_bias\":true}",
                         {
                             { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
                             { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
                             { "model.layers.0.self_attn.k_proj.weight", { 4, 8 }, seq(200, 32) },
                             { "model.layers.0.self_attn.v_proj.weight", { 4, 8 }, seq(300, 32) },
                             { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
                             { "model.layers.0.self_attn.q_norm.weight", { 4 }, seq(450, 4) },
                             { "model.layers.0.self_attn.k_norm.weight", { 4 }, seq(460, 4) },
                             { "model.layers.0.self_attn.softmax_offset", { 2 }, seq(430, 2) },
                             { "model.layers.0.mlp.gate.weight", { 2, 8 }, seq(470, 16) },
                             { "model.layers.0.mlp.gate.expert_bias", { 2 }, seq(440, 2) },
                             { "model.layers.0.mlp.experts.0.gate_proj.weight", { 8, 8 }, seq(500, 64) },
                             { "model.layers.0.mlp.experts.1.gate_proj.weight", { 8, 8 }, seq(600, 64) },
                             { "model.layers.0.mlp.experts.0.down_proj.weight", { 8, 8 }, seq(700, 64) },
                             { "model.layers.0.mlp.experts.1.down_proj.weight", { 8, 8 }, seq(800, 64) },
                             { "model.layers.0.mlp.experts.0.up_proj.weight", { 8, 8 }, seq(900, 64) },
                             { "model.layers.0.mlp.experts.1.up_proj.weight", { 8, 8 }, seq(1000, 64) },
                             { "model.layers.0.mlp.shared_expert.gate_proj.weight", { 8, 8 }, seq(1100, 64) },
                             { "model.layers.0.mlp.shared_expert.down_proj.weight", { 8, 8 }, seq(1200, 64) },
                             { "model.layers.0.mlp.shared_expert.up_proj.weight", { 8, 8 }, seq(1300, 64) },
                             { "model.layers.0.input_layernorm.weight", { 8 }, seq(1400, 8) },
                             { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(1500, 8) },
                             { "model.norm.weight", { 8 }, seq(1600, 8) },
                             { "lm_head.weight", { 5, 8 }, seq(1700, 40) },
                         });
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_flint.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "flint"), "flint arch");
    const auto * sinks = file.find_tensor("blk.0.attn_sinks.weight");
    check(sinks != nullptr && read_f32(*sinks) == seq(430, 2), "flint softmax_offset -> attn_sinks.weight");
    check(file.find_tensor("blk.0.exp_probs_b.bias") != nullptr, "flint gate.expert_bias -> exp_probs_b.bias");
    check(meta_is_u32(file, "flint.leading_dense_block_count", 0), "flint leading dense from mlp_only_layers");
    check(meta_is_u32(file, "flint.expert_shared_count", 2), "flint shared count = shared_ff/moe_ff");
    check(meta_is_f32(file, "flint.expert_weights_scale", 1.0f), "flint expert weights scale constant 1.0");
    const auto * rope_pattern = file.find_metadata("flint.attention.rope_pattern");
    check(rope_pattern != nullptr && rope_pattern->array_value.size() == 1 && rope_pattern->array_value[0].bool_value,
          "flint rope pattern from no_rope_layer_indices");
}

void test_domynedge() {
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.norm.weight", { 8 }, seq(9000, 8) },
        { "lm_head.weight", { 5, 8 }, seq(9100, 40) },
    };
    for (uint64_t bid = 0; bid < 2; ++bid) {
        const float base = bid == 0 ? 1000.0f : 2000.0f;
        const std::string p = "model.layers." + std::to_string(bid) + ".";
        tensors.push_back({ p + "pre_attention_norm.weight", { 8 }, seq(base, 8) });
        tensors.push_back({ p + "attention.q_proj.weight", { 8, 8 }, seq(base + 100, 64) });
        tensors.push_back({ p + "attention.k_proj.weight", { 4, 8 }, seq(base + 200, 32) });
        tensors.push_back({ p + "attention.v_proj.weight", { 4, 8 }, seq(base + 300, 32) });
        tensors.push_back({ p + "attention.o_proj.weight", { 8, 8 }, seq(base + 400, 64) });
        tensors.push_back({ p + "attention.k_norm.weight", { 4 }, seq(base + 450, 4) });
        tensors.push_back({ p + "post_attention_norm.weight", { 8 }, seq(base + 480, 8) });
        tensors.push_back({ p + "pre_feedforward_norm.weight", { 8 }, seq(base + 490, 8) });
        tensors.push_back({ p + "post_feedforward_norm.weight", { 8 }, seq(base + 495, 8) });
        tensors.push_back({ p + "feedforward.gate_proj.weight", { 16, 8 }, seq(base + 500, 128) });
        tensors.push_back({ p + "feedforward.up_proj.weight", { 16, 8 }, seq(base + 600, 128) });
        tensors.push_back({ p + "feedforward.down_proj.weight", { 8, 16 }, seq(base + 700, 128) });
    }
    const auto dir = make_fixture_dir(
        "fixture_domynedge",
        "{\"architectures\":[\"DomynEdgeForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":2,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
        "\"vocab_size\":5,\"max_position_embeddings\":512,\"rms_norm_eps\":1e-5,"
        "\"position_layers\":[\"rope\",\"nope\"],\"head_sizes\":[4,8],\"window_sizes\":[[511,0],[0,0]]}",
        tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_domynedge.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "domynedge"), "domynedge arch");
    check(file.find_tensor("blk.1.attn_norm.weight") != nullptr, "domynedge pre_attention_norm layer 1");
    check(file.find_tensor("blk.0.attn_k_norm.weight") != nullptr, "domynedge attention.k_norm");
    check(file.find_tensor("blk.0.ffn_gate.weight") != nullptr, "domynedge feedforward.gate_proj");
    const auto * rope_pattern = file.find_metadata("domynedge.attention.rope_pattern");
    check(rope_pattern != nullptr && rope_pattern->array_value.size() == 2 && rope_pattern->array_value[0].bool_value &&
              !rope_pattern->array_value[1].bool_value,
          "domynedge rope pattern from position_layers");
    check(meta_is_u32(file, "domynedge.attention.sliding_window", 512),
          "domynedge sliding window = first rope left + 1");
    check(meta_is_u32(file, "domynedge.attention.key_length", 8), "domynedge full-attention key length");
    check(meta_is_u32(file, "domynedge.attention.key_length_swa", 4), "domynedge swa key length");
    check(meta_is_u32(file, "domynedge.rope.dimension_count_swa", 4), "domynedge swa rope dimension");
}

void test_pangu() {
    char config[512];
    std::snprintf(config, sizeof(config),
                  "{\"architectures\":[\"PanguEmbeddedForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                  "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                  "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
                  "\"tie_word_embeddings\":true}");
    const auto dir = make_fixture_dir("fixture_pangu", config, llama_like_tensors());
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_pangu.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "pangu-embedded"), "pangu arch");
    check(file.find_tensor("output.weight") == nullptr, "pangu tied lm_head skipped");
    check(report.skipped_tensors.size() == 1 && report.skipped_tensors[0] == "lm_head.weight",
          "pangu lm_head skip recorded");
    check(meta_is_u32(file, "pangu-embedded.rope.dimension_count", 4), "pangu rope dim hidden/heads");
    check(meta_is_u32(file, "pangu-embedded.attention.key_length", 4), "pangu key_length emitted when head_dim absent");
}

void test_olmo_v1() {
    const auto dir =
        make_fixture_dir("fixture_olmo",
                         "{\"architectures\":[\"OlmoForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                         "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                         "\"vocab_size\":5,\"max_position_embeddings\":4096,\"clip_qkv\":10.0}",
                         {
                             { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
                             { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
                             { "model.layers.0.self_attn.k_proj.weight", { 4, 8 }, seq(200, 32) },
                             { "model.layers.0.self_attn.v_proj.weight", { 4, 8 }, seq(300, 32) },
                             { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
                             { "model.layers.0.mlp.gate_proj.weight", { 16, 8 }, seq(500, 128) },
                             { "model.layers.0.mlp.down_proj.weight", { 8, 16 }, seq(600, 128) },
                             { "model.layers.0.mlp.up_proj.weight", { 16, 8 }, seq(700, 128) },
                             { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
                         });
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_olmo.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "olmo"), "olmo v1 arch");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && rows_match(read_f32(*q), 8, 1, seq(16, 8)), "olmo v1 q permuted");
    check(meta_is_f32(file, "olmo.attention.layer_norm_epsilon", 1e-5f), "olmo v1 layer norm eps");
    check(meta_is_f32(file, "olmo.attention.clamp_kqv", 10.0f), "olmo v1 clamp_kqv from clip_qkv");
}

void test_seedoss() {
    char config[512];
    std::snprintf(config, sizeof(config),
                  "{\"architectures\":[\"SeedOssForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                  "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                  "\"vocab_size\":5,\"max_position_embeddings\":131072,\"rms_norm_eps\":1e-5}");
    const auto dir = make_fixture_dir("fixture_seedoss", config, llama_like_tensors());
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_seedoss.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "seed_oss"), "seed_oss arch");
    check(file.find_tensor("blk.0.post_attention_norm.weight") != nullptr,
          "seed_oss post_attention_layernorm -> post_attention_norm (not ffn_norm)");
    check(file.find_tensor("blk.0.ffn_norm.weight") == nullptr, "seed_oss has no ffn_norm wire tensor");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && read_f32(*q) == seq(0, 64), "seed_oss q NOT permuted (TextModel path)");
}

void test_rugpt3xl() {
    const auto dir =
        make_fixture_dir("fixture_rugpt3xl",
                         "{\"architectures\":[\"RuGPT3XLForCausalLM\"],\"n_embd\":8,\"n_head\":2,\"n_layer\":1,"
                         "\"n_positions\":1024,\"n_inner\":16,\"intermediate_size\":16,\"vocab_size\":5}",
                         {
                             { "transformer.wte.weight", { 5, 8 }, seq(100, 40) },
                             { "model.embed_positions.weight", { 16, 8 }, seq(200, 128) },
                             { "transformer.ln_f.weight", { 8 }, seq(1000, 8) },
                             { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
                             { "transformer.h.0.ln_1.weight", { 8 }, seq(800, 8) },
                             { "transformer.h.0.ln_2.weight", { 8 }, seq(900, 8) },
                             { "transformer.h.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
                             { "transformer.h.0.self_attn.k_proj.weight", { 4, 8 }, seq(200, 32) },
                             { "transformer.h.0.self_attn.v_proj.weight", { 4, 8 }, seq(300, 32) },
                             { "transformer.h.0.self_attn.q_proj.bias", { 8 }, seq(2000, 8) },
                             { "transformer.h.0.self_attn.k_proj.bias", { 4 }, seq(2100, 4) },
                             { "transformer.h.0.self_attn.v_proj.bias", { 4 }, seq(2200, 4) },
                             { "transformer.h.0.attn.c_proj.weight", { 8, 8 }, seq(400, 64) },
                             { "transformer.h.0.mlp.c_fc.weight", { 16, 8 }, seq(500, 128) },
                             { "transformer.h.0.mlp.c_proj.weight", { 8, 16 }, seq(600, 128) },
                         });
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_rugpt3xl.gguf", report, file))
        return;
    check(report.architecture == "gpt2", "rugpt3xl wire arch gpt2");
    const auto * qkv = file.find_tensor("blk.0.attn_qkv.weight");
    std::vector<float> expected_qkv = seq(0, 64);
    const std::vector<float> k_part = seq(200, 32);
    const std::vector<float> v_part = seq(300, 32);
    expected_qkv.insert(expected_qkv.end(), k_part.begin(), k_part.end());
    expected_qkv.insert(expected_qkv.end(), v_part.begin(), v_part.end());
    check(qkv != nullptr && qkv->dimensions == std::vector<uint64_t>({ 8, 16 }) && read_f32(*qkv) == expected_qkv,
          "rugpt3xl separate q/k/v fused in q,k,v order");
    const auto * qkv_bias = file.find_tensor("blk.0.attn_qkv.bias");
    std::vector<float> expected_bias = seq(2000, 8);
    const std::vector<float> kb = seq(2100, 4);
    const std::vector<float> vb = seq(2200, 4);
    expected_bias.insert(expected_bias.end(), kb.begin(), kb.end());
    expected_bias.insert(expected_bias.end(), vb.begin(), vb.end());
    check(qkv_bias != nullptr && read_f32(*qkv_bias) == expected_bias, "rugpt3xl qkv biases fused");
    check(file.find_tensor("position_embd.weight") != nullptr, "rugpt3xl embed_positions -> position_embd");
    const auto * up = file.find_tensor("blk.0.ffn_up.weight");
    check(up != nullptr && read_f32(*up) == seq(500, 128), "rugpt3xl c_fc NOT transposed");
}

void test_graniteswa() {
    std::vector<FixtureTensor> tensors = llama_like_tensors();
    tensors.push_back({ "model.layers.0.self_attn.sinks", { 2 }, seq(430, 2) });
    char config[640];
    std::snprintf(config, sizeof(config),
                  "{\"architectures\":[\"GraniteSWAForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                  "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                  "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
                  "\"sliding_window\":128,\"layer_types\":[\"sliding_attention\"]}");
    const auto dir = make_fixture_dir("fixture_graniteswa", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_graniteswa.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "granite_swa"), "granite_swa arch");
    const auto * sinks = file.find_tensor("blk.0.attn_sinks.weight");
    check(sinks != nullptr && read_f32(*sinks) == seq(430, 2), "granite_swa sinks -> attn_sinks.weight");
    check(meta_is_u32(file, "granite_swa.attention.sliding_window", 128), "granite_swa sliding window");
    const auto * pattern = file.find_metadata("granite_swa.attention.sliding_window_pattern");
    check(pattern != nullptr && pattern->array_value.size() == 1 && pattern->array_value[0].bool_value,
          "granite_swa sliding pattern from layer_types");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && rows_match(read_f32(*q), 8, 1, seq(16, 8)), "granite_swa q permuted");
}

void test_smollm3() {
    char config[512];
    std::snprintf(config, sizeof(config), kLlamaConfig, "SmolLM3ForCausalLM");
    const auto dir = make_fixture_dir("fixture_smollm3", config, llama_like_tensors());
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_smollm3.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "smollm3"), "smollm3 arch");
    check(meta_is_u32(file, "smollm3.vocab_size", 5), "smollm3 vocab_size");
    check(meta_is_u32(file, "smollm3.rope.dimension_count", 4), "smollm3 rope dim");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && rows_match(read_f32(*q), 8, 1, seq(16, 8)), "smollm3 q permuted");
}

void test_llama_embed() {
    std::vector<FixtureTensor> tensors = llama_like_tensors();
    tensors.push_back({ "model.layers.0.block_sparse_moe.gate.weight", { 2, 8 }, seq(450, 16) });
    tensors.push_back({ "model.layers.0.block_sparse_moe.experts.0.w1.weight", { 8, 8 }, seq(500, 64) });
    tensors.push_back({ "model.layers.0.block_sparse_moe.experts.1.w1.weight", { 8, 8 }, seq(600, 64) });
    tensors.push_back({ "model.layers.0.block_sparse_moe.experts.0.w2.weight", { 8, 8 }, seq(700, 64) });
    tensors.push_back({ "model.layers.0.block_sparse_moe.experts.1.w2.weight", { 8, 8 }, seq(800, 64) });
    tensors.push_back({ "model.layers.0.block_sparse_moe.experts.0.w3.weight", { 8, 8 }, seq(900, 64) });
    tensors.push_back({ "model.layers.0.block_sparse_moe.experts.1.w3.weight", { 8, 8 }, seq(1000, 64) });
    char config[640];
    std::snprintf(config, sizeof(config),
                  "{\"architectures\":[\"LlamaBidirectionalModel\"],\"hidden_size\":8,\"intermediate_size\":16,"
                  "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                  "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
                  "\"num_local_experts\":2}");
    const auto dir = make_fixture_dir("fixture_llama_embed", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_llama_embed.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "llama-embed"), "llama-embed arch");
    check(file.find_tensor("blk.0.ffn_gate_inp.weight") != nullptr, "llama-embed block_sparse_moe gate");
    const auto * gate_exps = file.find_tensor("blk.0.ffn_gate_exps.weight");
    check(gate_exps != nullptr && gate_exps->dimensions == std::vector<uint64_t>({ 8, 8, 2 }),
          "llama-embed w1 experts stacked");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && rows_match(read_f32(*q), 8, 1, seq(16, 8)), "llama-embed q permuted");
}

// Cohere (GAP-TEXT): parallel-residual layer-norm llama layout, interleaved
// rope checkpoint ordering (no permute_qk), no ffn_norm, output tied to
// embeddings, logit_scale + attention.layer_norm_epsilon metadata.
void test_cohere() {
    const std::string cfg =
        std::string("{\"architectures\":[\"CohereForCausalLM\"],\"model_type\":\"cohere\",") +
        "\"hidden_size\":8,\"intermediate_size\":16,\"num_hidden_layers\":1,\"num_attention_heads\":2,"
        "\"num_key_value_heads\":2,\"vocab_size\":5,\"max_position_embeddings\":128,"
        "\"layer_norm_eps\":1e-5,\"logit_scale\":0.0625,\"tie_word_embeddings\":true,"
        "\"rope_theta\":8000000.0}";
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
        { "model.layers.0.self_attn.k_proj.weight", { 8, 8 }, seq(200, 64) },
        { "model.layers.0.self_attn.v_proj.weight", { 8, 8 }, seq(300, 64) },
        { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
        { "model.layers.0.mlp.gate_proj.weight", { 16, 8 }, seq(500, 128) },
        { "model.layers.0.mlp.down_proj.weight", { 8, 16 }, seq(600, 128) },
        { "model.layers.0.mlp.up_proj.weight", { 16, 8 }, seq(700, 128) },
        { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
        { "model.norm.weight", { 8 }, seq(900, 8) },
    };
    const auto dir = make_fixture_dir("fixture_cohere", cfg, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_cohere.gguf", report, file))
        return;
    check(report.architecture == "command-r", "cohere arch detected");
    check(meta_is_str(file, "general.architecture", "command-r"), "cohere wire arch");
    // q/k are stored in interleaved-rope order in HF checkpoints; no permute.
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && read_f32(*q) == seq(0, 64), "cohere q_proj passthrough (interleaved checkpoint layout)");
    check(file.find_tensor("blk.0.attn_qkv.weight") == nullptr, "cohere separate q/k/v (no forced fusion)");
    check(file.find_tensor("blk.0.attn_norm.weight") != nullptr, "cohere input_layernorm -> attn_norm");
    check(file.find_tensor("blk.0.attn_norm.weight")->dimensions == std::vector<uint64_t>({ 8 }),
          "cohere attn_norm dims");
    check(file.find_tensor("blk.0.attn_output.weight") != nullptr, "cohere o_proj -> attn_output");
    check(file.find_tensor("blk.0.ffn_gate.weight") != nullptr, "cohere gate_proj -> ffn_gate");
    check(file.find_tensor("blk.0.ffn_up.weight") != nullptr, "cohere up_proj -> ffn_up");
    check(file.find_tensor("blk.0.ffn_down.weight") != nullptr, "cohere down_proj -> ffn_down");
    check(file.find_tensor("blk.0.ffn_norm.weight") == nullptr, "cohere has no ffn_norm");
    check(file.find_tensor("blk.0.post_attention_norm.weight") == nullptr, "cohere has no post_attention_norm");
    check(file.find_tensor("blk.0.attn_q_norm.weight") == nullptr, "cohere v1 has no qk norms");
    check(file.find_tensor("output_norm.weight") != nullptr, "cohere model.norm -> output_norm");
    check(file.find_tensor("output.weight") == nullptr, "cohere tied embeddings: no output.weight");
    check(meta_is_f32(file, "command-r.logit_scale", 0.0625), "cohere logit_scale metadata");
    check(meta_is_f32(file, "command-r.attention.layer_norm_epsilon", 1e-5), "cohere attention.layer_norm_epsilon");
}

// Ministral (GAP-TEXT): Qwen2-style dense decoder; converter `permute_qk`
// flag unset (false); no attention/mlp bias in HF checkpoints; sliding window
// has no Fusion SWA slot; full tensor map. q/k content passthrough verified;
// HF checkpoint q/k ordering conversion is FusionQwen2's verified domain.
void test_ministral() {
    const std::string cfg =
        std::string("{\"architectures\":[\"MinistralForCausalLM\"],\"model_type\":\"ministral\",") +
        "\"hidden_size\":8,\"intermediate_size\":16,\"num_hidden_layers\":1,\"num_attention_heads\":2,"
        "\"num_key_value_heads\":1,\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-6,"
        "\"sliding_window\":4096}";
    std::vector<FixtureTensor> tensors = llama_like_tensors();
    const auto dir = make_fixture_dir("fixture_ministral", cfg, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_ministral.gguf", report, file))
        return;
    check(report.architecture == "qwen2", "ministral arch detected");
    check(meta_is_str(file, "general.architecture", "qwen2"), "ministral wire arch");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && read_f32(*q) == seq(0, 64), "ministral q_proj NOT permuted");
    check(file.find_tensor("blk.0.attn_q.bias") == nullptr, "ministral no attention bias");
    check(file.find_tensor("blk.0.attn_k.weight") != nullptr, "ministral k_proj mapped");
    check(file.find_tensor("blk.0.attn_v.weight") != nullptr, "ministral v_proj mapped");
    check(file.find_tensor("blk.0.attn_output.weight") != nullptr, "ministral o_proj mapped");
    check(file.find_tensor("blk.0.attn_norm.weight") != nullptr, "ministral input_layernorm");
    check(file.find_tensor("blk.0.ffn_norm.weight") != nullptr, "ministral post_attention_layernorm -> ffn_norm");
    check(file.find_tensor("blk.0.ffn_gate.weight") != nullptr && file.find_tensor("blk.0.ffn_up.weight") != nullptr &&
              file.find_tensor("blk.0.ffn_down.weight") != nullptr,
          "ministral mlp mapped");
    check(file.find_tensor("output_norm.weight") != nullptr, "ministral model.norm -> output_norm");
    check(file.find_tensor("output.weight") != nullptr, "ministral lm_head mapped");
    check(meta_is_f32(file, "qwen2.attention.layer_norm_rms_epsilon", 1e-6), "ministral rms eps");
}

// Helium (GAP-TEXT): plain llama layout but checkpoint q/k already in
// interleaved-rope ordering, so permute_qk must NOT run; no +1 norms; untied.
void test_helium() {
    const std::string cfg =
        std::string("{\"architectures\":[\"HeliumForCausalLM\"],\"model_type\":\"helium\",") +
        "\"hidden_size\":8,\"intermediate_size\":16,\"num_hidden_layers\":1,\"num_attention_heads\":2,"
        "\"num_key_value_heads\":1,\"vocab_size\":5,\"max_position_embeddings\":4096,\"rms_norm_eps\":1e-8}";
    std::vector<FixtureTensor> tensors = llama_like_tensors();  // has lm_head; llama fixture k/v shape ok
    // helium kv heads = 1 in our config; fixture k/v are 4x8. Rebuild k/v 4x8 -> fine since rows are 4.
    const auto dir = make_fixture_dir("fixture_helium", cfg, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_helium.gguf", report, file))
        return;
    check(report.architecture == "llama", "helium arch detected");
    check(meta_is_str(file, "general.architecture", "llama"), "helium wire arch");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && read_f32(*q) == seq(0, 64), "helium q_proj NOT permuted (interleaved checkpoint layout)");
    const auto * k = file.find_tensor("blk.0.attn_k.weight");
    check(k != nullptr && read_f32(*k) == seq(200, 32), "helium k_proj NOT permuted (interleaved checkpoint layout)");
    check(file.find_tensor("blk.0.attn_norm.weight") != nullptr, "helium input_layernorm");
    check(file.find_tensor("blk.0.ffn_norm.weight") != nullptr, "helium post_attention_layernorm -> ffn_norm");
    check(file.find_tensor("blk.0.ffn_gate.weight") != nullptr, "helium gate_proj");
    check(file.find_tensor("output.weight") != nullptr, "helium lm_head (untied output)");
    check(meta_is_f32(file, "llama.attention.layer_norm_rms_epsilon", 1e-8), "helium rms eps");
    // no +1 shift on norm weights (helium uses plain rmsnorm)
    const auto * nw = file.find_tensor("model.layers.0.input_layernorm.weight");
    (void) nw;
    const auto * an = file.find_tensor("blk.0.attn_norm.weight");
    check(an != nullptr && read_f32(*an) == seq(800, 8), "helium attn_norm weights not shifted +1");
}

void test_supported_registry() {
    const std::vector<std::string> supported = quant::adapters::hf_supported_wire_architectures();
    check(supported.size() == 129, "supported wire arch count is 129 (got " + std::to_string(supported.size()) + ")");
    auto contains = [&supported](const char * arch) {
        return std::find(supported.begin(), supported.end(), arch) != supported.end();
    };
    check(contains("llama") && contains("qwen3") && contains("gemma2") && contains("phi3") && contains("gptneox") &&
              contains("openelm") && contains("mpt") && contains("refact") && contains("apertus") &&
              contains("afmoe") && contains("kolibri1") && contains("codeshell") && contains("starcoder") &&
              contains("starcoder2") && contains("dream") && contains("dots1") && contains("maple") &&
              contains("flint") && contains("domynedge") && contains("pangu-embedded") && contains("olmo") &&
              contains("seed_oss") && contains("granite_swa") && contains("smollm3") && contains("llama-embed") &&
              contains("llada") && contains("llada-moe") && contains("smallthinker") && contains("mellum") &&
              contains("grovemoe") && contains("k2-horizon") && contains("laguna") && contains("bailingmoe") &&
              contains("bailingmoe2") && contains("spark2_5") && contains("arctic") && contains("ernie4_5") &&
              contains("ernie4_5-moe") && contains("plm") && contains("ricursive") && contains("hrm_text") &&
              contains("talkie") && contains("jais") && contains("jais2") && contains("granitemoe") &&
              contains("granitehybrid") && contains("mistral3") && contains("muse-spark") && contains("exaone4") &&
              contains("exaone-moe") && contains("minicpm3") && contains("minicpm5_moe") && contains("command-r") &&
              contains("dbrx") && contains("chameleon") && contains("grok") && contains("nemotron") &&
              contains("deci") && contains("jamba") && contains("cohere2") && contains("limite") &&
              contains("gpt-oss") && contains("ergo") && contains("cohere2moe") && contains("chatglm") &&
              contains("mamba") && contains("mamba2") && contains("falcon-h1") && contains("step35") &&
              contains("deepseek") && contains("deepseek2") && contains("deepseek32") && contains("glm4") &&
              contains("glm4moe") && contains("glm-dsa") && contains("hunyuan-dense") && contains("hunyuan-moe") &&
              contains("minimax-01") && contains("minimax-m2") && contains("plamo") && contains("plamo2") &&
              contains("plamo3") && contains("mimo2") && contains("zaya1") && contains("xing4_0") &&
              contains("dots3note") && contains("hy_v4") && contains("bailingmoe3") && contains("beam") &&
              contains("llama4") && contains("qwen3next") && contains("clover_moe") && contains("metis16") &&
              contains("raon1") && contains("kimi-linear") && contains("lfm2") && contains("lfm2moe") &&
              contains("lfm3") && contains("granitehybrid") && contains("graniteswitch") && contains("nemotron_h") &&
              contains("minimax-m3") && contains("qwen35") && contains("qwen35moe") && contains("eagle3"),
          "supported registry contains expected archs");
    std::string wire;
    check(quant::adapters::map_hf_tensor_name("model.layers.3.self_attn.q_norm.weight", "qwen3", wire) &&
              wire == "blk.3.attn_q_norm.weight",
          "name mapping: qwen3 q_norm");
    check(quant::adapters::map_hf_tensor_name("transformer.h.2.mixer.Wqkv.bias", "phi2", wire) &&
              wire == "blk.2.attn_qkv.bias",
          "name mapping: phi2 fused qkv bias");
    check(!quant::adapters::map_hf_tensor_name("model.layers.0.mlp.gate_proj.weight", "phi2", wire),
          "name mapping: phi2 has no llama-style mlp.gate_proj");
    check(!quant::adapters::map_hf_tensor_name("model.embed_tokens.weight", "nosucharch", wire),
          "name mapping: unknown wire arch rejected");
    check(quant::adapters::map_hf_tensor_name("model.layers.3.post_attention_layernorm.weight", "seed_oss", wire) &&
              wire == "blk.3.post_attention_norm.weight",
          "name mapping: seed_oss post_attention_layernorm");
    check(quant::adapters::map_hf_tensor_name("model.layers.3.mlp.act_fn.alpha_n", "apertus", wire) == false,
          "name mapping: apertus xIELU scalars are not wire tensors");
}

// --- synthetic sentencepiece (.model) fixture -------------------------------
// Builds a tiny valid ModelProto by hand (field 1 = repeated piece message;
// piece field 1 = string, field 2 = float score, field 3 = varint type),
// following the pinned sentencepiece proto wire layout.

void append_uvarint(std::string & out, uint64_t value) {
    do {
        uint8_t byte = static_cast<uint8_t>(value & 0x7F);
        value >>= 7;
        if (value != 0)
            byte = static_cast<uint8_t>(byte | 0x80);
        out.push_back(static_cast<char>(byte));
    } while (value != 0);
}

void append_len_field(std::string & out, uint64_t field, const std::string & data) {
    append_uvarint(out, (field << 3) | 2);
    append_uvarint(out, data.size());
    out += data;
}

void append_spm_piece(std::string & out, const std::string & piece, float score, uint64_t type) {
    std::string msg;
    append_len_field(msg, 1, piece);
    append_uvarint(msg, (2 << 3) | 5);
    uint32_t bits = 0;
    std::memcpy(&bits, &score, sizeof(bits));
    for (int i = 0; i < 4; ++i)
        msg.push_back(static_cast<char>((bits >> (8 * i)) & 0xFF));
    append_uvarint(msg, (3 << 3) | 0);
    append_uvarint(msg, type);
    append_len_field(out, 1, msg);
}

void write_binary(const std::filesystem::path & path, const std::string & bytes) {
    std::ofstream out(path, std::ios::binary);
    out << bytes;
}

bool meta_f32_array_eq(const quant::adapters::ModelWireFile & file,
                       const char * key,
                       const std::vector<float> & expected) {
    const auto * value = file.find_metadata(key);
    if (value == nullptr || value->array_value.size() != expected.size())
        return false;
    for (size_t i = 0; i < expected.size(); ++i) {
        const auto actual = value->array_value[i].as_float();
        if (!actual || std::abs(static_cast<float>(*actual) - expected[i]) > 1e-6f)
            return false;
    }
    return true;
}

bool meta_i32_array_eq(const quant::adapters::ModelWireFile & file,
                       const char * key,
                       const std::vector<int32_t> & expected) {
    const auto * value = file.find_metadata(key);
    if (value == nullptr || value->array_value.size() != expected.size())
        return false;
    for (size_t i = 0; i < expected.size(); ++i) {
        const auto actual = value->array_value[i].as_signed();
        if (!actual || *actual != expected[i])
            return false;
    }
    return true;
}

void test_spm_tokenizer() {
    namespace fs = std::filesystem;
    const fs::path dir = "fixture_spm_gemma";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    write_text(dir / "config.json",
               "{\"architectures\":[\"GemmaForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
               "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":2,"
               "\"vocab_size\":10,\"max_position_embeddings\":8192,\"rms_norm_eps\":1e-6,\"head_dim\":4,"
               "\"bos_token_id\":1,\"eos_token_id\":2,\"unk_token_id\":0}");
    // 8 pieces; config vocab_size=10 pads ids 8..9 (pinned [PADi]/UNUSED init).
    std::string model;
    append_spm_piece(model, "<unk>", 0.0f, 2);                     // UNKNOWN
    append_spm_piece(model, "<bos>", 0.0f, 3);                     // CONTROL
    append_spm_piece(model, "<eos>", 0.0f, 3);                     // CONTROL
    append_spm_piece(model, "\xe2\x96\x81hello", -0.5f, 1);        // NORMAL (space-prefixed piece)
    append_spm_piece(model, "<0x41>", -2.0f, 6);                   // BYTE
    append_spm_piece(model, "\xe2\x96\x81unusedpiece", -3.0f, 5);  // UNUSED (overridden below)
    append_spm_piece(model, "userpiece", -0.25f, 4);               // USER_DEFINED piece -> NORMAL
    append_spm_piece(model, "\xe2\x96\x81tail", -4.0f, 1);         // NORMAL (overridden below)
    write_binary(dir / "tokenizer.model", model);
    write_text(dir / "added_tokens.json", "{\"<added>\":7}");
    write_text(dir / "tokenizer_config.json",
               "{\"bos_token\":\"<bos>\",\"eos_token\":\"<eos>\",\"unk_token\":\"<unk>\","
               "\"added_tokens_decoder\":{"
               "\"5\":{\"content\":\"<|special|>\",\"special\":true},"
               "\"6\":{\"content\":\"\\u2581decoded\",\"special\":false},"
               "\"8\":{\"content\":\"<pad>\",\"special\":false}}}");
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 10, 8 }, seq(100, 80) },
        { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
        { "model.layers.0.self_attn.k_proj.weight", { 8, 8 }, seq(200, 64) },
        { "model.layers.0.self_attn.v_proj.weight", { 8, 8 }, seq(300, 64) },
        { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
        { "model.layers.0.mlp.gate_proj.weight", { 16, 8 }, seq(500, 128) },
        { "model.layers.0.mlp.down_proj.weight", { 8, 16 }, seq(600, 128) },
        { "model.layers.0.mlp.up_proj.weight", { 16, 8 }, seq(700, 128) },
        { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
        { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
    };
    write_safetensors(dir / "model.safetensors", tensors);

    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_spm_gemma.gguf", report, file))
        return;
    check(meta_is_str(file, "tokenizer.ggml.model", "llama"), "spm: tokenizer model llama");
    check(meta_is_str(file, "tokenizer.ggml.pre", "default"), "spm: tokenizer pre default");
    const auto * tokens_md = file.find_metadata("tokenizer.ggml.tokens");
    const auto tokens = tokens_md != nullptr ? tokens_md->as_string_array() : std::nullopt;
    const std::vector<std::string> expected_tokens = { "<unk>",  "<bos>",       "<eos>",    "\xe2\x96\x81hello",
                                                       "<0x41>", "<|special|>", " decoded", "<added>",
                                                       "<pad>",  "[PAD9]" };
    check(tokens && *tokens == expected_tokens, "spm: tokens follow pieces + added overrides + padding");
    check(meta_f32_array_eq(file, "tokenizer.ggml.scores",
                            { 0.0f, 0.0f, 0.0f, -0.5f, -2.0f, -1000.0f, -1000.0f, -1000.0f, -1000.0f, -10000.0f }),
          "spm: scores follow pieces/overrides/padding");
    check(meta_i32_array_eq(file, "tokenizer.ggml.token_type", { 2, 3, 3, 1, 6, 3, 4, 4, 3, 5 }),
          "spm: token types follow pieces/overrides/padding");
    check(meta_is_u32(file, "tokenizer.ggml.bos_token_id", 1), "spm: bos id");
    check(meta_is_u32(file, "tokenizer.ggml.eos_token_id", 2), "spm: eos id");
    check(meta_is_u32(file, "tokenizer.ggml.unknown_token_id", 0), "spm: unk id");
    check(file.find_metadata("tokenizer.ggml.merges") == nullptr, "spm: no merges key");

    // Corrupt tokenizer.model (length-delimited piece overruns the file) must
    // fail the conversion loudly, never fall back to a guessed vocab.
    const fs::path bad_dir = "fixture_spm_corrupt";
    fs::remove_all(bad_dir, ec);
    fs::create_directories(bad_dir);
    write_text(bad_dir / "config.json",
               "{\"architectures\":[\"GemmaForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
               "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":2,"
               "\"vocab_size\":10,\"max_position_embeddings\":8192,\"rms_norm_eps\":1e-6,\"head_dim\":4,"
               "\"bos_token_id\":1,\"eos_token_id\":2,\"unk_token_id\":0}");
    std::string corrupt;
    corrupt.push_back(static_cast<char>(0x0A));  // field 1, wire 2
    corrupt.push_back(static_cast<char>(0x05));  // claims 5 bytes follow
    corrupt += "ab";                             // only 2 present
    write_binary(bad_dir / "tokenizer.model", corrupt);
    write_safetensors(bad_dir / "model.safetensors", tensors);
    quant::adapters::HfConversionReport bad_report;
    quant::adapters::convert_hf_dir_to_model_wire(bad_dir.string(), "fixture_spm_corrupt.gguf", {}, bad_report);
    check(!bad_report.ok && !bad_report.errors.empty(), "spm: corrupt tokenizer.model fails loudly");
}

void test_llada() {
    const auto dir = make_fixture_dir(
        "fixture_llada",
        "{\"architectures\":[\"LLaDAModelLM\"],\"d_model\":8,\"n_layers\":1,\"num_attention_heads\":2,"
        "\"num_key_value_heads\":1,\"vocab_size\":5,\"max_sequence_length\":999,\"mlp_hidden_size\":16,"
        "\"head_dim\":4}",
        {
            { "model.transformer.wte.weight", { 5, 8 }, seq(100, 40) },
            { "model.transformer.blocks.0.attn_norm.weight", { 8 }, seq(800, 8) },
            { "model.transformer.blocks.0.q_proj.weight", { 8, 8 }, seq(0, 64) },
            { "model.transformer.blocks.0.k_proj.weight", { 4, 8 }, seq(200, 32) },
            { "model.transformer.blocks.0.v_proj.weight", { 4, 8 }, seq(300, 32) },
            { "model.transformer.blocks.0.attn_out.weight", { 8, 8 }, seq(400, 64) },
            { "model.transformer.blocks.0.ff_norm.weight", { 8 }, seq(900, 8) },
            { "model.transformer.blocks.0.up_proj.weight", { 16, 8 }, seq(500, 128) },
            { "model.transformer.blocks.0.ff_proj.weight", { 16, 8 }, seq(600, 128) },
            { "model.transformer.blocks.0.ff_out.weight", { 8, 16 }, seq(700, 128) },
            { "model.transformer.ln_f.weight", { 8 }, seq(1000, 8) },
            { "model.transformer.ff_out.weight", { 5, 8 }, seq(1100, 40) },
        });
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_llada.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "llada"), "llada arch");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && rows_match(read_f32(*q), 8, 1, seq(16, 8)), "llada q_proj permuted");
    const auto * k = file.find_tensor("blk.0.attn_k.weight");
    check(k != nullptr && rows_match(read_f32(*k), 8, 1, seq(216, 8)), "llada k_proj permuted (row1 = orig row2)");
    check(file.find_tensor("blk.0.ffn_down.weight") != nullptr, "llada ff_out -> ffn_down");
    check(file.find_tensor("output.weight") != nullptr, "llada transformer.ff_out -> output");
    check(meta_is_u32(file, "llada.context_length", 999), "llada context from max_sequence_length");
    check(meta_is_u32(file, "llada.embedding_length", 8), "llada embedding from d_model");
    check(meta_is_u32(file, "llada.feed_forward_length", 16), "llada ff from mlp_hidden_size");
    check(meta_is_u32(file, "llada.rope.dimension_count", 4), "llada rope dim");
    check(meta_is_bool(file, "llada.attention.causal", false), "llada causal=false");
    check(meta_is_bool(file, "diffusion.shift_logits", false), "llada diffusion.shift_logits=false");
    check(meta_is_bool(file, "tokenizer.ggml.add_bos_token", true), "llada add_bos_token=true");
}

void test_llada_moe() {
    char config[768];
    std::snprintf(config, sizeof(config),
                  "{\"architectures\":[\"LLaDAMoEModelLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                  "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                  "\"vocab_size\":5,\"num_local_experts\":2,\"expert_intermediate_size\":16}");
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
        { "model.layers.0.self_attn.k_proj.weight", { 4, 8 }, seq(200, 32) },
        { "model.layers.0.self_attn.v_proj.weight", { 4, 8 }, seq(300, 32) },
        { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
        { "model.layers.0.mlp.gate.weight", { 2, 8 }, seq(450, 16) },
        { "model.layers.0.mlp.experts.0.gate_proj.weight", { 16, 8 }, seq(500, 128) },
        { "model.layers.0.mlp.experts.0.up_proj.weight", { 16, 8 }, seq(700, 128) },
        { "model.layers.0.mlp.experts.0.down_proj.weight", { 8, 16 }, seq(600, 128) },
        { "model.layers.0.mlp.experts.1.gate_proj.weight", { 16, 8 }, seq(1500, 128) },
        { "model.layers.0.mlp.experts.1.up_proj.weight", { 16, 8 }, seq(1700, 128) },
        { "model.layers.0.mlp.experts.1.down_proj.weight", { 8, 16 }, seq(1600, 128) },
        { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
        { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
    };
    const auto dir = make_fixture_dir("fixture_llada_moe", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_llada_moe.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "llada-moe"), "llada-moe arch");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && read_f32(*q) == seq(0, 64), "llada-moe q NOT permuted");
    const auto * gate_exps = file.find_tensor("blk.0.ffn_gate_exps.weight");
    check(gate_exps != nullptr && gate_exps->dimensions == std::vector<uint64_t>({ 8, 16, 2 }),
          "llada-moe experts stacked 3D dims");
    check(gate_exps != nullptr && rows_match(read_f32(*gate_exps), 8, 0, seq(500, 8)) &&
              rows_match(read_f32(*gate_exps), 8, 16, seq(1500, 8)),
          "llada-moe expert order preserved (eid 0 then 1)");
    check(meta_is_u32(file, "tokenizer.ggml.mask_token_id", 156895), "llada-moe mask token id");
    check(meta_is_u32(file, "llada-moe.expert_feed_forward_length", 16), "llada-moe expert ff");
    check(meta_is_bool(file, "llada-moe.attention.causal", false), "llada-moe causal=false");
}

void test_smallthinker() {
    char config[1024];
    std::snprintf(config, sizeof(config),
                  "{\"architectures\":[\"SmallThinkerForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                  "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                  "\"vocab_size\":5,\"moe_num_primary_experts\":2,\"moe_num_active_primary_experts\":1,"
                  "\"moe_ffn_hidden_size\":16,\"moe_primary_router_apply_softmax\":false,"
                  "\"sliding_window_layout\":[0,1,0],\"sliding_window_size\":128}");
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
        { "model.layers.0.self_attn.k_proj.weight", { 4, 8 }, seq(200, 32) },
        { "model.layers.0.self_attn.v_proj.weight", { 4, 8 }, seq(300, 32) },
        { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
        { "model.layers.0.block_sparse_moe.primary_router.weight", { 2, 8 }, seq(450, 16) },
        { "model.layers.0.block_sparse_moe.experts.0.gate.weight", { 16, 8 }, seq(500, 128) },
        { "model.layers.0.block_sparse_moe.experts.0.up.weight", { 16, 8 }, seq(700, 128) },
        { "model.layers.0.block_sparse_moe.experts.0.down.weight", { 8, 16 }, seq(600, 128) },
        { "model.layers.0.block_sparse_moe.experts.1.gate.weight", { 16, 8 }, seq(1500, 128) },
        { "model.layers.0.block_sparse_moe.experts.1.up.weight", { 16, 8 }, seq(1700, 128) },
        { "model.layers.0.block_sparse_moe.experts.1.down.weight", { 8, 16 }, seq(1600, 128) },
        { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
        { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
    };
    const auto dir = make_fixture_dir("fixture_smallthinker", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_smallthinker.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "smallthinker"), "smallthinker arch");
    check(meta_is_u32(file, "smallthinker.expert_count", 2), "smallthinker expert_count");
    check(meta_is_u32(file, "smallthinker.expert_used_count", 1), "smallthinker expert_used_count");
    check(meta_is_u32(file, "smallthinker.expert_gating_func", 2), "smallthinker gating sigmoid");
    check(meta_is_u32(file, "smallthinker.expert_feed_forward_length", 16), "smallthinker expert ff");
    check(meta_is_u32(file, "smallthinker.feed_forward_length", 16), "smallthinker ff override");
    check(meta_is_u32(file, "smallthinker.attention.sliding_window", 128), "smallthinker sliding window");
    const auto * gate_exps = file.find_tensor("blk.0.ffn_gate_exps.weight");
    check(gate_exps != nullptr && gate_exps->dimensions == std::vector<uint64_t>({ 8, 16, 2 }),
          "smallthinker experts stacked");
}

void test_mellum() {
    char config[1024];
    std::snprintf(config, sizeof(config),
                  "{\"architectures\":[\"MellumForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                  "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":2,"
                  "\"vocab_size\":5,\"num_local_experts\":2,\"moe_intermediate_size\":16,"
                  "\"norm_topk_prob\":true,\"sliding_window\":64,\"use_sliding_window\":true,"
                  "\"layer_types\":[\"sliding_attention\"],\"num_nextn_predict_layers\":1}");
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
        { "model.layers.0.self_attn.k_proj.weight", { 8, 8 }, seq(200, 64) },
        { "model.layers.0.self_attn.v_proj.weight", { 8, 8 }, seq(300, 64) },
        { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
        { "model.layers.0.self_attn.q_norm.weight", { 4 }, seq(1300, 4) },
        { "model.layers.0.self_attn.k_norm.weight", { 4 }, seq(1400, 4) },
        { "model.layers.0.mlp.gate.weight", { 2, 8 }, seq(450, 16) },
        { "model.layers.0.mlp.experts.0.gate_proj.weight", { 16, 8 }, seq(500, 128) },
        { "model.layers.0.mlp.experts.0.up_proj.weight", { 16, 8 }, seq(700, 128) },
        { "model.layers.0.mlp.experts.0.down_proj.weight", { 8, 16 }, seq(600, 128) },
        { "model.layers.0.mlp.experts.1.gate_proj.weight", { 16, 8 }, seq(1500, 128) },
        { "model.layers.0.mlp.experts.1.up_proj.weight", { 16, 8 }, seq(1700, 128) },
        { "model.layers.0.mlp.experts.1.down_proj.weight", { 8, 16 }, seq(1600, 128) },
        { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
        { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
        { "mtp.layers.0.input_layernorm.weight", { 8 }, seq(2000, 8) },
        { "mtp.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(2100, 64) },
        { "mtp.fc.weight", { 8, 16 }, seq(2200, 128) },
        { "mtp.pre_fc_norm_embedding.weight", { 8 }, seq(2300, 8) },
        { "mtp.pre_fc_norm_hidden.weight", { 8 }, seq(2400, 8) },
        { "mtp.norm.weight", { 8 }, seq(2500, 8) },
    };
    const auto dir = make_fixture_dir("fixture_mellum", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_mellum.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "mellum"), "mellum arch");
    check(meta_is_u32(file, "mellum.block_count", 2), "mellum block_count includes MTP");
    check(meta_is_u32(file, "mellum.nextn_predict_layers", 1), "mellum nextn_predict_layers");
    check(meta_is_bool(file, "mellum.expert_weights_norm", true), "mellum weights norm");
    const auto * pattern_md = file.find_metadata("mellum.attention.sliding_window_pattern");
    check(pattern_md != nullptr && pattern_md->array_value.size() == 2 && pattern_md->array_value[0].bool_value &&
              pattern_md->array_value[1].bool_value,
          "mellum sliding pattern covers trunk+MTP");
    const auto * mtp_q = file.find_tensor("blk.1.attn_q.weight");
    check(mtp_q != nullptr && read_f32(*mtp_q) == seq(2100, 64), "mellum mtp q remapped to blk.1");
    const auto * eh = file.find_tensor("blk.1.nextn.eh_proj.weight");
    check(eh != nullptr && read_f32(*eh) == seq(2200, 128), "mellum mtp.fc -> blk.1 nextn eh_proj");
    check(file.find_tensor("blk.1.nextn.enorm.weight") != nullptr, "mellum mtp enorm remapped");
    check(file.find_tensor("blk.1.nextn.hnorm.weight") != nullptr, "mellum mtp hnorm remapped");
    check(file.find_tensor("blk.1.nextn.shared_head_norm.weight") != nullptr, "mellum mtp shared_head norm");
}

void test_grovemoe() {
    char config[768];
    std::snprintf(config, sizeof(config),
                  "{\"architectures\":[\"GroveMoeForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                  "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                  "\"vocab_size\":5,\"num_local_experts\":4,\"moe_intermediate_size\":16,\"head_dim\":4}");
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
        { "model.layers.0.self_attn.k_proj.weight", { 4, 8 }, seq(200, 32) },
        { "model.layers.0.self_attn.v_proj.weight", { 4, 8 }, seq(300, 32) },
        { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
        { "model.layers.0.mlp.gate.weight", { 4, 8 }, seq(450, 32) },
        { "model.layers.0.mlp.gate.expert_bias", { 4 }, seq(3000, 4) },
        { "model.layers.0.mlp.experts.0.gate_proj.weight", { 16, 8 }, seq(500, 128) },
        { "model.layers.0.mlp.experts.0.up_proj.weight", { 16, 8 }, seq(700, 128) },
        { "model.layers.0.mlp.experts.0.down_proj.weight", { 8, 16 }, seq(600, 128) },
        { "model.layers.0.mlp.experts.1.gate_proj.weight", { 16, 8 }, seq(1500, 128) },
        { "model.layers.0.mlp.experts.1.up_proj.weight", { 16, 8 }, seq(1700, 128) },
        { "model.layers.0.mlp.experts.1.down_proj.weight", { 8, 16 }, seq(1600, 128) },
        { "model.layers.0.mlp.experts.2.gate_proj.weight", { 16, 8 }, seq(2500, 128) },
        { "model.layers.0.mlp.experts.2.up_proj.weight", { 16, 8 }, seq(2700, 128) },
        { "model.layers.0.mlp.experts.2.down_proj.weight", { 8, 16 }, seq(2600, 128) },
        { "model.layers.0.mlp.experts.3.gate_proj.weight", { 16, 8 }, seq(3500, 128) },
        { "model.layers.0.mlp.experts.3.up_proj.weight", { 16, 8 }, seq(3700, 128) },
        { "model.layers.0.mlp.experts.3.down_proj.weight", { 8, 16 }, seq(3600, 128) },
        { "model.layers.0.mlp.chunk_experts.0.gate_proj.weight", { 16, 8 }, seq(4500, 128) },
        { "model.layers.0.mlp.chunk_experts.0.up_proj.weight", { 16, 8 }, seq(4700, 128) },
        { "model.layers.0.mlp.chunk_experts.0.down_proj.weight", { 8, 16 }, seq(4600, 128) },
        { "model.layers.0.mlp.chunk_experts.1.gate_proj.weight", { 16, 8 }, seq(5500, 128) },
        { "model.layers.0.mlp.chunk_experts.1.up_proj.weight", { 16, 8 }, seq(5700, 128) },
        { "model.layers.0.mlp.chunk_experts.1.down_proj.weight", { 8, 16 }, seq(5600, 128) },
        { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
        { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
    };
    const auto dir = make_fixture_dir("fixture_grovemoe", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_grovemoe.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "grovemoe"), "grovemoe arch");
    check(meta_is_u32(file, "grovemoe.expert_chunk_feed_forward_length", 4), "grovemoe chunk ff = head_dim");
    check(meta_is_u32(file, "grovemoe.experts_per_group", 2), "grovemoe experts_per_group");
    check(meta_is_f32(file, "grovemoe.expert_group_scale", 0.05f), "grovemoe group scale");
    const auto * gate_exps = file.find_tensor("blk.0.ffn_gate_exps.weight");
    check(gate_exps != nullptr && gate_exps->dimensions == std::vector<uint64_t>({ 8, 16, 4 }),
          "grovemoe routed experts stacked x4");
    const auto * gate_chexps = file.find_tensor("blk.0.ffn_gate_chexps.weight");
    check(gate_chexps != nullptr && gate_chexps->dimensions == std::vector<uint64_t>({ 8, 16, 2 }),
          "grovemoe chunk experts stacked x2");
    check(std::find(report.skipped_tensors.begin(), report.skipped_tensors.end(),
                    "model.layers.0.mlp.gate.expert_bias") != report.skipped_tensors.end(),
          "grovemoe expert_bias recorded as skipped");
}

void test_k2horizon() {
    char config[1024];
    std::snprintf(config, sizeof(config),
                  "{\"architectures\":[\"K2HorizonForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                  "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                  "\"vocab_size\":5,\"num_experts\":2,\"moe_intermediate_size\":16,\"num_shared_experts\":1,"
                  "\"norm_topk_prob\":true,\"router_scaling_factor\":2.5,\"decoder_sparse_step\":2,"
                  "\"mlp_only_layers\":[0],\"mova_num_experts\":2,\"mova_num_experts_per_tok\":1,"
                  "\"layernorm_num_groups\":3,\"rope_head_dim\":4,\"attention_gate_func\":\"softplus\"}");
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
        { "model.layers.0.self_attn.k_proj.weight", { 4, 8 }, seq(200, 32) },
        { "model.layers.0.self_attn.v_proj.weight", { 4, 8 }, seq(300, 32) },
        { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
        { "model.layers.0.self_attn.attn_gate_proj.weight", { 8, 8 }, seq(3100, 64) },
        { "model.layers.0.self_attn.v_router.weight", { 2, 8 }, seq(3200, 16) },
        { "model.layers.0.self_attn.v_experts.0.weight", { 8, 8 }, seq(3300, 64) },
        { "model.layers.0.self_attn.v_experts.1.weight", { 8, 8 }, seq(3400, 64) },
        { "model.layers.0.mlp.gate.weight", { 2, 8 }, seq(450, 16) },
        { "model.layers.0.mlp.gate.bias", { 2 }, seq(3000, 2) },
        { "model.layers.0.mlp.gate_proj.weight", { 16, 8 }, seq(500, 128) },
        { "model.layers.0.mlp.up_proj.weight", { 16, 8 }, seq(700, 128) },
        { "model.layers.0.mlp.down_proj.weight", { 8, 16 }, seq(600, 128) },
        { "model.layers.0.mlp.experts.0.gate_proj.weight", { 16, 8 }, seq(1500, 128) },
        { "model.layers.0.mlp.experts.0.up_proj.weight", { 16, 8 }, seq(1700, 128) },
        { "model.layers.0.mlp.experts.0.down_proj.weight", { 8, 16 }, seq(1600, 128) },
        { "model.layers.0.mlp.experts.1.gate_proj.weight", { 16, 8 }, seq(2500, 128) },
        { "model.layers.0.mlp.experts.1.up_proj.weight", { 16, 8 }, seq(2700, 128) },
        { "model.layers.0.mlp.experts.1.down_proj.weight", { 8, 16 }, seq(2600, 128) },
        { "model.layers.0.mlp.shared_experts.gate_proj.weight", { 16, 8 }, seq(3500, 128) },
        { "model.layers.0.mlp.shared_experts.up_proj.weight", { 16, 8 }, seq(3700, 128) },
        { "model.layers.0.mlp.shared_experts.down_proj.weight", { 8, 16 }, seq(3600, 128) },
        { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
        { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
    };
    const auto dir = make_fixture_dir("fixture_k2horizon", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_k2horizon.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "k2-horizon"), "k2-horizon arch");
    check(meta_is_u32(file, "k2-horizon.attention.group_norm_groups", 3), "k2 group norm groups");
    check(meta_is_u32(file, "k2-horizon.leading_dense_block_count", 1), "k2 leading dense from mlp_only_layers");
    check(meta_is_u32(file, "k2-horizon.moe_every_n_layers", 2), "k2 moe_every_n");
    check(meta_is_u32(file, "k2-horizon.expert_shared_count", 1), "k2 shared count");
    check(meta_is_u32(file, "k2-horizon.expert_shared_feed_forward_length", 16), "k2 shared ff");
    check(meta_is_f32(file, "k2-horizon.expert_weights_scale", 2.5f), "k2 weights scale");
    check(meta_is_u32(file, "k2-horizon.attention.value_expert_count", 2), "k2 mova count");
    check(meta_is_u32(file, "k2-horizon.attention.value_expert_used_count", 1), "k2 mova used");
    const auto * probs_b = file.find_tensor("blk.0.exp_probs_b.bias");
    check(probs_b != nullptr && read_f32(*probs_b) == seq(3000, 2), "k2 gate.bias -> exp_probs_b.bias");
    const auto * v_exps = file.find_tensor("blk.0.attn_v_exps.weight");
    check(v_exps != nullptr && v_exps->dimensions == std::vector<uint64_t>({ 8, 8, 2 }) &&
              rows_match(read_f32(*v_exps), 8, 0, seq(3300, 8)),
          "k2 v_experts stacked (mova count)");
    check(file.find_tensor("blk.0.attn_gate.weight") != nullptr, "k2 attn_gate_proj mapped");
    check(file.find_tensor("blk.0.attn_v_gate.weight") != nullptr, "k2 v_router mapped");
}

void test_laguna() {
    char config[1280];
    std::snprintf(config, sizeof(config),
                  "{\"architectures\":[\"LagunaForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                  "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                  "\"num_attention_heads_per_layer\":[2],\"vocab_size\":5,\"head_dim\":4,"
                  "\"moe_intermediate_size\":16,\"shared_expert_intermediate_size\":8,"
                  "\"moe_routed_scaling_factor\":1.5,\"num_experts\":2,\"gating\":true,"
                  "\"mlp_layer_types\":[\"dense\"],\"bos_token_id\":2,\"eos_token_id\":[2,24],"
                  "\"rope_parameters\":{\"full_attention\":{\"partial_rotary_factor\":0.5},"
                  "\"sliding_attention\":{\"partial_rotary_factor\":0.25}}}");
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
        { "model.layers.0.self_attn.k_proj.weight", { 4, 8 }, seq(200, 32) },
        { "model.layers.0.self_attn.v_proj.weight", { 4, 8 }, seq(300, 32) },
        { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
        { "model.layers.0.self_attn.g_proj.weight", { 2, 8 }, seq(3000, 16) },
        { "model.layers.0.mlp.gate.weight", { 2, 8 }, seq(450, 16) },
        { "model.layers.0.mlp.experts.e_score_correction", { 2 }, seq(3100, 2) },
        { "model.layers.0.mlp.experts.0.gate_proj.weight", { 16, 8 }, seq(500, 128) },
        { "model.layers.0.mlp.experts.0.up_proj.weight", { 16, 8 }, seq(700, 128) },
        { "model.layers.0.mlp.experts.0.down_proj.weight", { 8, 16 }, seq(600, 128) },
        { "model.layers.0.mlp.experts.1.gate_proj.weight", { 16, 8 }, seq(1500, 128) },
        { "model.layers.0.mlp.experts.1.up_proj.weight", { 16, 8 }, seq(1700, 128) },
        { "model.layers.0.mlp.experts.1.down_proj.weight", { 8, 16 }, seq(1600, 128) },
        { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
        { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
    };
    const auto dir = make_fixture_dir("fixture_laguna", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_laguna.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "laguna"), "laguna arch");
    const auto * heads_md = file.find_metadata("laguna.attention.head_count");
    check(heads_md != nullptr && heads_md->type == quant::adapters::ModelWireValueType::Array &&
              heads_md->array_value.size() == 1 && heads_md->array_value[0].as_unsigned().value_or(99) == 2,
          "laguna per-layer head_count array");
    check(meta_is_u32(file, "laguna.expert_gating_func", 2), "laguna gating sigmoid");
    check(meta_is_f32(file, "laguna.expert_weights_scale", 1.5f), "laguna weights scale");
    check(meta_is_u32(file, "laguna.leading_dense_block_count", 1), "laguna leading dense");
    check(meta_is_u32(file, "laguna.rope.dimension_count", 2), "laguna rope dim (full partial)");
    check(meta_is_u32(file, "laguna.rope.dimension_count_swa", 1), "laguna rope dim swa");
    check(meta_is_u32(file, "tokenizer.ggml.eot_token_id", 24), "laguna eot from eos list");
    const auto * probs_b = file.find_tensor("blk.0.exp_probs_b");
    check(probs_b != nullptr && read_f32(*probs_b) == seq(3100, 2), "laguna e_score_correction mapped (no suffix)");

    // Gate width contradicting the declared per-head gate fails loudly.
    std::vector<FixtureTensor> bad_tensors = tensors;
    for (auto & t : bad_tensors) {
        if (t.name == "model.layers.0.self_attn.g_proj.weight") {
            t.shape = { 5, 8 };
            t.values = seq(3000, 40);
        }
    }
    const auto bad_dir = make_fixture_dir("fixture_laguna_badgate", config, bad_tensors);
    quant::adapters::HfConversionReport bad_report;
    quant::adapters::convert_hf_dir_to_model_wire(bad_dir.string(), "fixture_laguna_badgate.gguf", {}, bad_report);
    check(!bad_report.ok, "laguna g_proj width mismatch fails");
}

std::vector<FixtureTensor> bailingmoe2_tensors(const std::vector<float> & expert_bias) {
    return {
        { "model.word_embeddings.weight", { 5, 8 }, seq(100, 40) },
        { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
        { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
        { "model.layers.0.attention.query_key_value.weight", { 16, 8 }, seq(0, 128) },
        { "model.layers.0.attention.dense.weight", { 8, 8 }, seq(400, 64) },
        { "model.layers.0.attention.query_layernorm.weight", { 4 }, seq(1300, 4) },
        { "model.layers.0.attention.key_layernorm.weight", { 4 }, seq(1400, 4) },
        { "model.layers.0.final_layernorm.weight", { 8 }, seq(1500, 8) },
        { "model.layers.0.mlp.gate.weight", { 2, 8 }, seq(450, 16) },
        { "model.layers.0.mlp.gate.expert_bias", { 2 }, expert_bias },
        { "model.layers.0.mlp.experts.0.gate_proj.weight", { 16, 8 }, seq(500, 128) },
        { "model.layers.0.mlp.experts.0.up_proj.weight", { 16, 8 }, seq(700, 128) },
        { "model.layers.0.mlp.experts.0.down_proj.weight", { 8, 16 }, seq(600, 128) },
        { "model.layers.0.mlp.experts.1.gate_proj.weight", { 16, 8 }, seq(1500, 128) },
        { "model.layers.0.mlp.experts.1.up_proj.weight", { 16, 8 }, seq(1700, 128) },
        { "model.layers.0.mlp.experts.1.down_proj.weight", { 8, 16 }, seq(1600, 128) },
        { "model.layers.0.mlp.shared_experts.gate_proj.weight", { 16, 8 }, seq(2500, 128) },
        { "model.layers.0.mlp.shared_experts.up_proj.weight", { 16, 8 }, seq(2700, 128) },
        { "model.layers.0.mlp.shared_experts.down_proj.weight", { 8, 16 }, seq(2600, 128) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
    };
}

void test_bailingmoe() {
    char config[1024];
    std::snprintf(config, sizeof(config),
                  "{\"architectures\":[\"BailingMoeForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                  "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                  "\"vocab_size\":5,\"num_local_experts\":2,\"first_k_dense_replace\":1,"
                  "\"moe_intermediate_size\":16,\"num_shared_experts\":1,\"norm_topk_prob\":true,"
                  "\"norm_head\":true}");
    std::vector<FixtureTensor> tensors = {
        { "model.word_embeddings.weight", { 5, 8 }, seq(100, 40) },
        { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
        { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
        { "model.layers.0.attention.query_key_value.weight", { 16, 8 }, seq(0, 128) },
        { "model.layers.0.attention.dense.weight", { 8, 8 }, seq(400, 64) },
        { "model.layers.0.mlp.gate.weight", { 2, 8 }, seq(450, 16) },
        { "model.layers.0.mlp.gate_proj.weight", { 16, 8 }, seq(500, 128) },
        { "model.layers.0.mlp.up_proj.weight", { 16, 8 }, seq(700, 128) },
        { "model.layers.0.mlp.down_proj.weight", { 8, 16 }, seq(600, 128) },
        { "model.layers.0.mlp.experts.0.gate_proj.weight", { 16, 8 }, seq(1500, 128) },
        { "model.layers.0.mlp.experts.0.up_proj.weight", { 16, 8 }, seq(1700, 128) },
        { "model.layers.0.mlp.experts.0.down_proj.weight", { 8, 16 }, seq(1600, 128) },
        { "model.layers.0.mlp.experts.1.gate_proj.weight", { 16, 8 }, seq(2500, 128) },
        { "model.layers.0.mlp.experts.1.up_proj.weight", { 16, 8 }, seq(2700, 128) },
        { "model.layers.0.mlp.experts.1.down_proj.weight", { 8, 16 }, seq(2600, 128) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
    };
    const auto dir = make_fixture_dir("fixture_bailingmoe", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_bailingmoe.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "bailingmoe"), "bailingmoe arch");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && rows_match(read_f32(*q), 8, 1, seq(16, 8)), "bailingmoe qkv split q permuted");
    const auto * k = file.find_tensor("blk.0.attn_k.weight");
    check(k != nullptr && rows_match(read_f32(*k), 8, 1, seq(64 + 16, 8)), "bailingmoe qkv split k permuted");
    const auto * v = file.find_tensor("blk.0.attn_v.weight");
    check(v != nullptr && read_f32(*v) == seq(96, 32), "bailingmoe qkv split v untouched");
    check(meta_is_u32(file, "bailingmoe.leading_dense_block_count", 1), "bailingmoe leading dense");
    check(meta_is_f32(file, "bailingmoe.expert_weights_scale", 1.0f), "bailingmoe weights scale 1.0");
    // norm_head: column 0 of lm_head (values 1100,1108,1116,1124,1132) normalized.
    const auto * out = file.find_tensor("output.weight");
    double col_norm = 0.0;
    for (float x : { 1100.0, 1108.0, 1116.0, 1124.0, 1132.0 })
        col_norm += (double) x * x;
    col_norm = std::sqrt(col_norm) + 1e-7;
    const float expected0 = static_cast<float>(1100.0 / col_norm);
    check(out != nullptr && std::abs(read_f32(*out)[0] - expected0) < 1e-4f, "bailingmoe norm_head column-normalized");
}

void test_bailingmoe2() {
    char config[1024];
    std::snprintf(config, sizeof(config),
                  "{\"architectures\":[\"BailingMoeV2ForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                  "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                  "\"vocab_size\":5,\"num_local_experts\":2,\"first_k_dense_replace\":0,"
                  "\"moe_intermediate_size\":16,\"num_shared_experts\":1,\"routed_scaling_factor\":2.0,"
                  "\"norm_topk_prob\":false,\"rope_parameters\":{\"partial_rotary_factor\":0.5}}");
    const auto dir = make_fixture_dir("fixture_bailingmoe2", config, bailingmoe2_tensors({ 10.0f, 20.0f }));
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_bailingmoe2.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "bailingmoe2"), "bailingmoe2 arch");
    const auto * qkv = file.find_tensor("blk.0.attn_qkv.weight");
    check(qkv != nullptr && read_f32(*qkv) == seq(0, 128), "bailingmoe2 query_key_value kept fused");
    const auto * probs_b = file.find_tensor("blk.0.exp_probs_b.bias");
    check(probs_b != nullptr && read_f32(*probs_b) == std::vector<float>({ 10.0f, 20.0f }),
          "bailingmoe2 expert_bias -> exp_probs_b.bias");
    check(file.find_tensor("blk.0.layer_output_norm.weight") != nullptr, "bailingmoe2 final_layernorm mapped");
    check(meta_is_u32(file, "bailingmoe2.rope.dimension_count", 2), "bailingmoe2 rope dim partial 0.5");
    check(meta_is_u32(file, "bailingmoe2.expert_shared_feed_forward_length", 16), "bailingmoe2 shared ff");
    check(meta_is_f32(file, "bailingmoe2.expert_weights_scale", 2.0f), "bailingmoe2 weights scale");
}

void test_sarvam_moe() {
    char config[1024];
    std::snprintf(config, sizeof(config),
                  "{\"architectures\":[\"SarvamMoEForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                  "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                  "\"vocab_size\":5,\"num_local_experts\":2,\"first_k_dense_replace\":0,"
                  "\"moe_intermediate_size\":16,\"num_shared_experts\":1,\"routed_scaling_factor\":2.0,"
                  "\"norm_topk_prob\":false,\"rope_parameters\":{\"partial_rotary_factor\":0.5}}");
    const auto dir = make_fixture_dir("fixture_sarvam", config, bailingmoe2_tensors({ 1.0f, 3.0f }));
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_sarvam.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "bailingmoe2"), "sarvam wire arch bailingmoe2");
    const auto * probs_b = file.find_tensor("blk.0.exp_probs_b.bias");
    check(probs_b != nullptr && read_f32(*probs_b) == std::vector<float>({ -1.0f, 1.0f }),
          "sarvam expert_bias zero-mean normalized");
    check(meta_is_u32(file, "bailingmoe2.rope.dimension_count", 4), "sarvam rope dim full (no partial)");
}

void test_spark2_5() {
    char config[1024];
    std::snprintf(config, sizeof(config),
                  "{\"architectures\":[\"Spark2_5ForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                  "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                  "\"vocab_size\":5,\"head_dim\":4,\"sliding_window\":128,\"layer_types\":[\"sliding_attention\"],"
                  "\"gate_attn_act_mode\":\"sigmoid\",\"headwise_attn_output_gate\":true,\"hidden_act\":\"gelu\","
                  "\"rope_parameters\":{\"full_attention\":{\"partial_rotary_factor\":0.5},"
                  "\"sliding_attention\":{\"partial_rotary_factor\":0.25}}}");
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.layers.0.self_attn.q_k_v_proj.weight", { 16, 8 }, seq(0, 128) },
        { "model.layers.0.self_attn.g_proj.weight", { 2, 8 }, seq(3000, 16) },
        { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
        { "model.layers.0.mlp.gate_proj.weight", { 16, 8 }, seq(500, 128) },
        { "model.layers.0.mlp.down_proj.weight", { 8, 16 }, seq(600, 128) },
        { "model.layers.0.mlp.up_proj.weight", { 16, 8 }, seq(700, 128) },
        { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
        { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
    };
    const auto dir = make_fixture_dir("fixture_spark25", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_spark25.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "spark2_5"), "spark2_5 arch");
    const auto * qkv = file.find_tensor("blk.0.attn_qkv.weight");
    check(qkv != nullptr && read_f32(*qkv) == seq(0, 128), "spark2_5 fused qkv kept");
    const auto * gate = file.find_tensor("blk.0.attn_gate.weight");
    check(gate != nullptr && gate->dimensions == std::vector<uint64_t>({ 8, 2 }), "spark2_5 g_proj -> attn_gate");
    check(meta_is_u32(file, "spark2_5.attention.sliding_window", 128), "spark2_5 sliding window");
    const auto * pattern_md = file.find_metadata("spark2_5.attention.sliding_window_pattern");
    check(pattern_md != nullptr && pattern_md->array_value.size() == 1 && pattern_md->array_value[0].bool_value,
          "spark2_5 sliding pattern");
    check(meta_is_u32(file, "spark2_5.rope.dimension_count", 2), "spark2_5 rope dim full");
    check(meta_is_u32(file, "spark2_5.rope.dimension_count_swa", 1), "spark2_5 rope dim swa");
}

void test_arctic() {
    namespace fs = std::filesystem;
    const fs::path dir = "fixture_arctic";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    write_text(dir / "config.json",
               "{\"architectures\":[\"ArcticForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
               "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
               "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,\"num_local_experts\":2,"
               "\"bos_token_id\":1,\"eos_token_id\":4,\"unk_token_id\":0}");
    std::string model;
    append_spm_piece(model, "<unk>", 0.0f, 2);
    append_spm_piece(model, "<bos>", 0.0f, 3);
    append_spm_piece(model,
                     "\xe2\x96\x81"
                     "a",
                     -1.0f, 1);
    append_spm_piece(model, "b", -2.0f, 1);
    append_spm_piece(model, "<eos>", 0.0f, 3);
    write_binary(dir / "tokenizer.model", model);
    write_text(dir / "tokenizer_config.json",
               "{\"bos_token\":\"<bos>\",\"eos_token\":\"<eos>\",\"unk_token\":\"<unk>\","
               "\"added_tokens_decoder\":{\"4\":{\"content\":\"<|eos2|>\",\"special\":true}}}");
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
        { "model.layers.0.self_attn.k_proj.weight", { 4, 8 }, seq(200, 32) },
        { "model.layers.0.self_attn.v_proj.weight", { 4, 8 }, seq(300, 32) },
        { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
        { "model.layers.0.residual_mlp.w1.weight", { 16, 8 }, seq(500, 128) },
        { "model.layers.0.residual_mlp.w3.weight", { 16, 8 }, seq(700, 128) },
        { "model.layers.0.residual_mlp.w2.weight", { 8, 16 }, seq(600, 128) },
        { "model.layers.0.block_sparse_moe.gate.weight", { 2, 8 }, seq(450, 16) },
        { "model.layers.0.block_sparse_moe.experts.0.w1.weight", { 16, 8 }, seq(1500, 128) },
        { "model.layers.0.block_sparse_moe.experts.0.w3.weight", { 16, 8 }, seq(1700, 128) },
        { "model.layers.0.block_sparse_moe.experts.0.w2.weight", { 8, 16 }, seq(1600, 128) },
        { "model.layers.0.block_sparse_moe.experts.1.w1.weight", { 16, 8 }, seq(2500, 128) },
        { "model.layers.0.block_sparse_moe.experts.1.w3.weight", { 16, 8 }, seq(2700, 128) },
        { "model.layers.0.block_sparse_moe.experts.1.w2.weight", { 8, 16 }, seq(2600, 128) },
        { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
        { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
    };
    write_safetensors(dir / "model.safetensors", tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_arctic.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "arctic"), "arctic arch");
    const auto * tokens_md = file.find_metadata("tokenizer.ggml.tokens");
    const auto tokens = tokens_md != nullptr ? tokens_md->as_string_array() : std::nullopt;
    check(tokens && tokens->size() == 5 &&
              (*tokens)[2] ==
                  "\xe2\x96\x81"
                  "a" &&
              (*tokens)[4] == "<|eos2|>",
          "arctic spm tokens + decoder override");
    check(meta_f32_array_eq(file, "tokenizer.ggml.scores", { 0.0f, 0.0f, -1.0f, -2.0f, 0.0f }),
          "arctic spm scores (special decoder token score 0.0)");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && rows_match(read_f32(*q), 8, 1, seq(16, 8)), "arctic q permuted");
    const auto * gate = file.find_tensor("blk.0.ffn_gate.weight");
    check(gate != nullptr && read_f32(*gate) == seq(500, 128), "arctic residual_mlp.w1 -> ffn_gate");
    const auto * gate_exps = file.find_tensor("blk.0.ffn_gate_exps.weight");
    check(gate_exps != nullptr && gate_exps->dimensions == std::vector<uint64_t>({ 8, 16, 2 }),
          "arctic experts stacked");
    check(meta_is_u32(file, "tokenizer.ggml.eos_token_id", 4), "arctic eos from config.json numeric");
    check(meta_is_u32(file, "arctic.rope.dimension_count", 4), "arctic rope dim hidden/heads");
    check(meta_is_u32(file, "arctic.vocab_size", 5), "arctic vocab_size metadata");
}

void test_ernie() {
    namespace fs = std::filesystem;
    const fs::path dir = "fixture_ernie";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    write_text(dir / "config.json",
               "{\"architectures\":[\"Ernie4_5ForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
               "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
               "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5}");
    std::string model;
    append_spm_piece(model, "<unk>", 0.0f, 2);
    append_spm_piece(model, "<bos>", 0.0f, 3);
    append_spm_piece(model,
                     "\xe2\x96\x81"
                     "a",
                     -1.0f, 1);
    append_spm_piece(model, "b", -2.0f, 1);
    append_spm_piece(model, "<eos>", 0.0f, 3);
    write_binary(dir / "tokenizer.model", model);
    write_text(dir / "tokenizer_config.json",
               "{\"bos_token\":\"<bos>\",\"eos_token\":\"<eos>\",\"unk_token\":\"<unk>\",\"add_prefix_space\":false}");
    std::vector<FixtureTensor> tensors = {
        { "ernie.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "ernie.layers.0.self_attn.qkv_proj.weight", { 16, 8 }, seq(0, 128) },
        { "ernie.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
        { "ernie.layers.0.mlp.up_gate_proj.weight", { 32, 8 }, seq(500, 256) },
        { "ernie.layers.0.mlp.down_proj.weight", { 8, 16 }, seq(800, 128) },
        { "ernie.layers.0.input_layernorm.weight", { 8 }, seq(900, 8) },
        { "ernie.layers.0.post_attention_layernorm.weight", { 8 }, seq(1000, 8) },
        { "ernie.norm.weight", { 8 }, seq(1100, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1200, 40) },
    };
    write_safetensors(dir / "model.safetensors", tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_ernie.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "ernie4_5"), "ernie arch");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && read_f32(*q) == seq(0, 64), "ernie qkv split q first block (no permute)");
    const auto * k = file.find_tensor("blk.0.attn_k.weight");
    check(k != nullptr && rows_match(read_f32(*k), 8, 0, seq(64, 8)), "ernie qkv split k second block");
    const auto * v = file.find_tensor("blk.0.attn_v.weight");
    check(v != nullptr && rows_match(read_f32(*v), 8, 0, seq(96, 8)), "ernie qkv split v third block");
    const auto * gate = file.find_tensor("blk.0.ffn_gate.weight");
    check(gate != nullptr && read_f32(*gate) == seq(500, 128), "ernie up_gate split gate first half");
    const auto * up = file.find_tensor("blk.0.ffn_up.weight");
    check(up != nullptr && read_f32(*up) == seq(628, 128), "ernie up_gate split up second half");
    check(file.find_tensor("token_embd.weight") != nullptr, "ernie. prefix renamed to model.");
    check(meta_is_bool(file, "tokenizer.ggml.add_space_prefix", false), "ernie add_prefix_space forwarded");
    check(meta_is_str(file, "tokenizer.ggml.pre", "default"), "ernie spm pre default");
}

void test_ernie_moe() {
    namespace fs = std::filesystem;
    const fs::path dir = "fixture_ernie_moe";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    write_text(dir / "config.json",
               "{\"architectures\":[\"Ernie4_5_MoeForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
               "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
               "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
               "\"moe_num_experts\":2,\"moe_k\":1,\"moe_layer_interval\":2,\"moe_layer_start_index\":0,"
               "\"moe_intermediate_size\":16,\"moe_num_shared_experts\":1}");
    std::string model;
    append_spm_piece(model, "<unk>", 0.0f, 2);
    append_spm_piece(model, "<bos>", 0.0f, 3);
    append_spm_piece(model,
                     "\xe2\x96\x81"
                     "a",
                     -1.0f, 1);
    append_spm_piece(model, "b", -2.0f, 1);
    append_spm_piece(model, "<eos>", 0.0f, 3);
    write_binary(dir / "tokenizer.model", model);
    write_text(dir / "tokenizer_config.json",
               "{\"bos_token\":\"<bos>\",\"eos_token\":\"<eos>\",\"unk_token\":\"<unk>\"}");
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.layers.0.self_attn.qkv_proj.weight", { 16, 8 }, seq(0, 128) },
        { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
        { "model.layers.0.mlp.up_gate_proj.weight", { 32, 8 }, seq(500, 256) },
        { "model.layers.0.mlp.down_proj.weight", { 8, 16 }, seq(800, 128) },
        { "model.layers.0.mlp.moe_statics.e_score_correction", { 2 }, seq(3100, 2) },
        { "model.layers.0.mlp.experts.0.gate_proj.weight", { 16, 8 }, seq(1500, 128) },
        { "model.layers.0.mlp.experts.0.up_proj.weight", { 16, 8 }, seq(1700, 128) },
        { "model.layers.0.mlp.experts.0.down_proj.weight", { 8, 16 }, seq(1600, 128) },
        { "model.layers.0.mlp.experts.1.gate_proj.weight", { 16, 8 }, seq(2500, 128) },
        { "model.layers.0.mlp.experts.1.up_proj.weight", { 16, 8 }, seq(2700, 128) },
        { "model.layers.0.mlp.experts.1.down_proj.weight", { 8, 16 }, seq(2600, 128) },
        { "model.layers.0.input_layernorm.weight", { 8 }, seq(900, 8) },
        { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(1000, 8) },
        { "model.norm.weight", { 8 }, seq(1100, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1200, 40) },
        { "model.mtp_block.0.input_layernorm.weight", { 8 }, seq(3000, 8) },
    };
    write_safetensors(dir / "model.safetensors", tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_ernie_moe.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "ernie4_5-moe"), "ernie-moe arch");
    check(meta_is_u32(file, "ernie4_5-moe.expert_count", 2), "ernie-moe expert_count");
    check(meta_is_u32(file, "ernie4_5-moe.expert_used_count", 1), "ernie-moe expert_used");
    check(meta_is_u32(file, "ernie4_5-moe.interleave_moe_layer_step", 2), "ernie-moe interleave step");
    check(meta_is_u32(file, "ernie4_5-moe.expert_shared_count", 1), "ernie-moe shared count");
    check(meta_is_u32(file, "ernie4_5-moe.expert_shared_feed_forward_length", 16), "ernie-moe shared ff");
    const auto * gate_exps = file.find_tensor("blk.0.ffn_gate_exps.weight");
    check(gate_exps != nullptr && gate_exps->dimensions == std::vector<uint64_t>({ 8, 16, 2 }),
          "ernie-moe experts stacked");
    check(file.find_tensor("blk.0.exp_probs_b") != nullptr, "ernie-moe e_score_correction mapped");
    check(std::find(report.skipped_tensors.begin(), report.skipped_tensors.end(),
                    "model.mtp_block.0.input_layernorm.weight") != report.skipped_tensors.end(),
          "ernie-moe MTP tensor recorded as skipped");
}

void test_plm() {
    char config[1024];
    std::snprintf(config, sizeof(config),
                  "{\"architectures\":[\"PLMForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                  "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                  "\"vocab_size\":5,\"kv_lora_rank\":8,\"qk_nope_head_dim\":2,\"qk_rope_head_dim\":2,"
                  "\"v_head_dim\":2}");
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.layers.0.self_attn.q_a_proj.weight", { 8, 8 }, seq(0, 64) },
        { "model.layers.0.self_attn.q_b_proj.weight", { 8, 8 }, seq(200, 64) },
        { "model.layers.0.self_attn.kv_a_proj_with_mqa.weight", { 10, 8 }, seq(300, 80) },
        { "model.layers.0.self_attn.kv_b_proj.weight", { 8, 8 }, seq(400, 64) },
        { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(500, 64) },
        { "model.layers.0.self_attn.q_a_layernorm.weight", { 8 }, seq(600, 8) },
        { "model.layers.0.self_attn.kv_a_layernorm.weight", { 8 }, seq(610, 8) },
        { "model.layers.0.mlp.gate_proj.weight", { 16, 8 }, seq(700, 128) },
        { "model.layers.0.mlp.down_proj.weight", { 8, 16 }, seq(800, 128) },
        { "model.layers.0.mlp.up_proj.weight", { 16, 8 }, seq(900, 128) },
        { "model.layers.0.input_layernorm.weight", { 8 }, seq(1000, 8) },
        { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(1100, 8) },
        { "model.norm.weight", { 8 }, seq(1200, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1300, 40) },
    };
    const auto dir = make_fixture_dir("fixture_plm", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_plm.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "plm"), "plm arch");
    check(file.find_tensor("blk.0.attn_q_a.weight") != nullptr, "plm q_a mapped");
    const auto * kv_a = file.find_tensor("blk.0.attn_kv_a_mqa.weight");
    check(kv_a != nullptr && kv_a->dimensions == std::vector<uint64_t>({ 8, 10 }), "plm kv_a dims");
    check(meta_is_u32(file, "plm.vocab_size", 5), "plm vocab_size");
    check(meta_is_u32(file, "plm.attention.kv_lora_rank", 8), "plm kv_lora_rank");
    check(meta_is_u32(file, "plm.attention.key_length", 4), "plm key_length nope+rope");
    check(meta_is_u32(file, "plm.attention.value_length", 2), "plm value_length");
    check(meta_is_u32(file, "plm.rope.dimension_count", 2), "plm rope dim");
}

void test_ricursive() {
    char config[1024];
    std::snprintf(config, sizeof(config),
                  "{\"architectures\":[\"RicursiveForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                  "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                  "\"vocab_size\":5,\"head_dim\":4,\"sliding_window\":128,\"hidden_act\":\"silu\","
                  "\"layer_types\":[\"sliding_attention\"],\"use_valres\":true,\"use_gated_attention\":true,"
                  "\"embed_scale\":2.0,\"ffn_clamp_threshold\":3.0,\"bos_token_id\":0,\"eos_token_id\":[0,7]}");
    std::vector<FixtureTensor> tensors = llama_like_tensors();
    tensors.push_back({ "model.layers.0.self_attn.g_proj.weight", { 8, 8 }, seq(3000, 64) });
    tensors.push_back({ "model.layers.0.self_attn.value_res_lambda", { 8 }, seq(3100, 8) });
    const auto dir = make_fixture_dir("fixture_ricursive", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_ricursive.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "ricursive"), "ricursive arch");
    const auto * vres = file.find_tensor("blk.0.attn_vres_lambda.weight");
    check(vres != nullptr && read_f32(*vres) == seq(3100, 8), "ricursive value_res_lambda -> attn_vres_lambda.weight");
    check(file.find_tensor("blk.0.attn_gate.weight") != nullptr, "ricursive g_proj -> attn_gate");
    check(meta_is_u32(file, "ricursive.rope.dimension_count", 4), "ricursive rope dim");
    check(meta_is_f32(file, "ricursive.embedding_scale", 2.0f), "ricursive embedding scale");
    check(meta_is_u32(file, "tokenizer.ggml.eot_token_id", 7), "ricursive eot from eos list");
    const auto * pattern_md = file.find_metadata("ricursive.attention.rope_pattern");
    check(pattern_md != nullptr && pattern_md->array_value.size() == 1 && pattern_md->array_value[0].bool_value,
          "ricursive rope_pattern");
    const auto * clamp_md = file.find_metadata("ricursive.swiglu_clamp");
    check(clamp_md != nullptr && clamp_md->array_value.size() == 1 &&
              std::abs(static_cast<float>(clamp_md->array_value[0].as_float().value_or(0)) - 3.0f) < 1e-6f,
          "ricursive swiglu_clamp array");

    // Any bias tensor makes the pinned conversion fail; mirror that loudly.
    std::vector<FixtureTensor> bad_tensors = tensors;
    bad_tensors.push_back({ "model.layers.0.self_attn.q_proj.bias", { 8 }, seq(3200, 8) });
    const auto bad_dir = make_fixture_dir("fixture_ricursive_bias", config, bad_tensors);
    quant::adapters::HfConversionReport bad_report;
    quant::adapters::convert_hf_dir_to_model_wire(bad_dir.string(), "fixture_ricursive_bias.gguf", {}, bad_report);
    check(!bad_report.ok, "ricursive bias tensor fails loudly");
}

void test_hrm_text() {
    char config[1024];
    std::snprintf(config, sizeof(config),
                  "{\"architectures\":[\"HrmTextForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                  "\"num_hidden_layers\":1,\"num_layers_per_stack\":1,\"num_attention_heads\":2,"
                  "\"num_key_value_heads\":1,\"vocab_size\":5,\"head_dim\":4,\"H_cycles\":2,\"L_cycles\":3,"
                  "\"embedding_scale\":1.5}");
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.z_L_init", { 8 }, seq(3000, 8) },
        { "model.L_module.layers.0.attn.gqkv_proj.weight", { 16, 8 }, seq(0, 128) },
        { "model.L_module.layers.0.attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
        { "model.L_module.layers.0.mlp.gate_up_proj.weight", { 32, 8 }, seq(500, 256) },
        { "model.L_module.layers.0.mlp.down_proj.weight", { 8, 16 }, seq(800, 128) },
        { "model.L_module.layers.0.input_layernorm.weight", { 8 }, seq(900, 8) },
        { "model.L_module.layers.0.post_attention_layernorm.weight", { 8 }, seq(910, 8) },
        { "model.H_module.layers.0.input_layernorm.weight", { 8 }, seq(920, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
    };
    const auto dir = make_fixture_dir("fixture_hrm", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_hrm.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "hrm_text"), "hrm arch");
    check(meta_is_u32(file, "hrm_text.block_count", 8), "hrm block_count = per_stack*H*(L+1)");
    check(meta_is_u32(file, "hrm_text.hrm.layers_per_stack", 1), "hrm layers_per_stack");
    check(meta_is_u32(file, "hrm_text.hrm.h_cycles", 2), "hrm h_cycles");
    check(meta_is_u32(file, "hrm_text.hrm.l_cycles", 3), "hrm l_cycles");
    check(meta_is_bool(file, "hrm_text.hrm.prefix_lm", false), "hrm prefix_lm default false");
    check(meta_is_f32(file, "hrm_text.embedding_scale", 1.5f), "hrm embedding scale");
    const auto * zinit = file.find_tensor("hrm.z_l_init");
    check(zinit != nullptr && read_f32(*zinit) == seq(3000, 8), "hrm z_L_init tensor");
    const auto * gate = file.find_tensor("blk.0.attn_gate.weight");
    check(gate != nullptr && read_f32(*gate) == seq(0, 32), "hrm gqkv chunk 0 -> attn_gate");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && read_f32(*q) == seq(32, 32), "hrm gqkv chunk 1 -> attn_q");
    const auto * v = file.find_tensor("blk.0.attn_v.weight");
    check(v != nullptr && read_f32(*v) == seq(96, 32), "hrm gqkv chunk 3 -> attn_v");
    const auto * ffn_gate = file.find_tensor("blk.0.ffn_gate.weight");
    check(ffn_gate != nullptr && read_f32(*ffn_gate) == seq(500, 128), "hrm gate_up split gate");
    const auto * h_norm = file.find_tensor("blk.1.attn_norm.weight");
    check(h_norm != nullptr && read_f32(*h_norm) == seq(920, 8), "hrm H stack offset to blk.1");
}

void test_talkie() {
    char config[768];
    std::snprintf(config, sizeof(config),
                  "{\"architectures\":[\"TalkieForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                  "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":2,"
                  "\"vocab_size\":5,\"head_dim\":4}");
    std::vector<FixtureTensor> tensors = {
        { "model.embed.weight", { 5, 8 }, seq(100, 40) },
        { "model.blocks.0.attn.attn_query.weight", { 8, 8 }, seq(0, 64) },
        { "model.blocks.0.attn.attn_key.weight", { 8, 8 }, seq(200, 64) },
        { "model.blocks.0.attn.attn_value.weight", { 8, 8 }, seq(300, 64) },
        { "model.blocks.0.attn.attn_resid.weight", { 8, 8 }, seq(400, 64) },
        { "model.blocks.0.attn.head_gain.head_g", { 2 }, std::vector<float>({ 2.0f, 3.0f }) },
        { "model.blocks.0.attn.attn_gain.a_g", { 1 }, std::vector<float>({ 600.0f }) },
        { "model.blocks.0.mlp.mlp_gain.a_g", { 1 }, std::vector<float>({ 700.0f }) },
        { "model.blocks.0.mlp.mlp_linear.weight", { 16, 8 }, seq(800, 128) },
        { "model.blocks.0.mlp.mlp_gate.weight", { 16, 8 }, seq(900, 128) },
        { "model.blocks.0.mlp.mlp_resid.weight", { 8, 16 }, seq(1000, 128) },
        { "model.blocks.0.embed_skip.a_g", { 1 }, std::vector<float>({ 1100.0f }) },
        { "lm_head_gain.w_g", { 1 }, std::vector<float>({ 2.5f }) },
        { "lm_head.weight", { 5, 8 }, seq(1200, 40) },
    };
    const auto dir = make_fixture_dir("fixture_talkie", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_talkie.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "talkie"), "talkie arch");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    std::vector<float> expected_q = seq(0, 64);
    for (size_t i = 16; i < 32; ++i)
        expected_q[i] = -expected_q[i];
    for (size_t i = 48; i < 64; ++i)
        expected_q[i] = -expected_q[i];
    check(q != nullptr && read_f32(*q) == expected_q, "talkie q second-half rows negated per head");
    const auto * qnorm = file.find_tensor("blk.0.attn_q_norm.weight");
    check(qnorm != nullptr && qnorm->dimensions == std::vector<uint64_t>({ 1, 2 }) &&
              read_f32(*qnorm) == std::vector<float>({ 2.0f, 3.0f }),
          "talkie head_g -> attn_q_norm with trailing dim");
    check(file.find_tensor("blk.0.attn_output.scale") != nullptr, "talkie attn_gain -> attn_output.scale");
    check(file.find_tensor("blk.0.ffn_down.scale") != nullptr, "talkie mlp_gain -> ffn_down.scale");
    check(file.find_tensor("blk.0.layer_output_scale") != nullptr, "talkie embed_skip -> layer_output_scale");
    check(meta_is_f32(file, "talkie.logit_scale", 2.5f), "talkie logit_scale from lm_head_gain");
    const auto * eps_md = file.find_metadata("talkie.attention.layer_norm_rms_epsilon");
    check(eps_md != nullptr && eps_md->as_float().has_value() && *eps_md->as_float() > 0 && *eps_md->as_float() < 1e-6,
          "talkie rms eps is float32 eps");
}

void test_jais() {
    char config[1024];
    std::snprintf(config, sizeof(config),
                  "{\"architectures\":[\"JAISLMHeadModel\"],\"n_embd\":8,\"n_inner\":16,\"n_layer\":1,"
                  "\"n_head\":2,\"n_positions\":128,\"layer_norm_epsilon\":1e-5,\"vocab_size\":5,"
                  "\"activation_function\":\"swiglu\",\"position_embedding_type\":\"alibi\","
                  "\"embeddings_scale\":2.0,\"width_scale\":3.0}");
    std::vector<FixtureTensor> tensors = {
        { "transformer.wte.weight", { 5, 8 }, seq(100, 40) },
        { "transformer.ln_f.weight", { 8 }, seq(1000, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
        { "transformer.h.0.ln_1.weight", { 8 }, seq(800, 8) },
        { "transformer.h.0.ln_2.weight", { 8 }, seq(900, 8) },
        { "transformer.h.0.attn.c_attn.weight", { 8, 16 }, seq(0, 128) },
        { "transformer.h.0.attn.c_proj.weight", { 8, 8 }, seq(400, 64) },
        { "transformer.h.0.attn.bias", { 8 }, seq(3000, 8) },
        { "transformer.h.0.attn.relative_pe.slopes", { 2 }, std::vector<float>({ 0.5f, 0.25f }) },
        { "transformer.h.0.mlp.c_fc.weight", { 8, 16 }, seq(500, 128) },
        { "transformer.h.0.mlp.c_fc2.weight", { 8, 16 }, seq(700, 128) },
        { "transformer.h.0.mlp.c_proj.weight", { 16, 8 }, seq(600, 128) },
    };
    const auto dir = make_fixture_dir("fixture_jais", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_jais.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "jais"), "jais arch");
    const auto * embd = file.find_tensor("token_embd.weight");
    check(embd != nullptr && read_f32(*embd)[0] == 200.0f, "jais embed scaled x2");
    const auto * out = file.find_tensor("output.weight");
    check(out != nullptr && read_f32(*out)[0] == 3300.0f, "jais output scaled x3");
    const auto * qkv = file.find_tensor("blk.0.attn_qkv.weight");
    check(qkv != nullptr && qkv->dimensions == std::vector<uint64_t>({ 8, 16 }) &&
              rows_match(read_f32(*qkv), 8, 0, std::vector<float>({ 0, 16, 32, 48, 64, 80, 96, 112 })),
          "jais c_attn transposed (Conv1D layout)");
    check(meta_is_f32(file, "jais.attention.max_alibi_bias", 2.0f), "jais max_alibi_bias from slopes");
    check(meta_is_u32(file, "jais.context_length", 128), "jais context from n_positions");
    check(meta_is_u32(file, "jais.feed_forward_length", 16), "jais ff from n_inner");
    check(std::find(report.skipped_tensors.begin(), report.skipped_tensors.end(), "transformer.h.0.attn.bias") !=
              report.skipped_tensors.end(),
          "jais attn.bias recorded as skipped");
}

void test_jais2() {
    char config[768];
    std::snprintf(config, sizeof(config),
                  "{\"architectures\":[\"Jais2ForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                  "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                  "\"vocab_size\":5,\"head_dim\":4,\"layer_norm_epsilon\":1e-5}");
    std::vector<FixtureTensor> tensors = llama_like_tensors();
    tensors.push_back({ "model.layers.0.input_layernorm.bias", { 8 }, seq(2000, 8) });
    tensors.push_back({ "model.layers.0.post_attention_layernorm.bias", { 8 }, seq(2010, 8) });
    tensors.push_back({ "model.norm.bias", { 8 }, seq(2020, 8) });
    tensors.push_back({ "model.layers.0.self_attn.o_proj.bias", { 8 }, seq(2030, 8) });
    const auto dir = make_fixture_dir("fixture_jais2", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_jais2.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "jais2"), "jais2 arch");
    check(file.find_tensor("blk.0.attn_norm.bias") != nullptr, "jais2 attn_norm bias mapped");
    check(file.find_tensor("output_norm.bias") != nullptr, "jais2 output_norm bias mapped");
    check(meta_is_u32(file, "jais2.rope.dimension_count", 4), "jais2 rope dim");
    check(meta_is_f32(file, "jais2.attention.layer_norm_epsilon", 1e-5f), "jais2 layernorm eps");
}

void test_granitemoe() {
    char config[1024];
    std::snprintf(config, sizeof(config),
                  "{\"architectures\":[\"GraniteMoeForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                  "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                  "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
                  "\"num_local_experts\":2,\"shared_intermediate_size\":8,\"attention_multiplier\":1.5}");
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
        { "model.layers.0.self_attn.k_proj.weight", { 4, 8 }, seq(200, 32) },
        { "model.layers.0.self_attn.v_proj.weight", { 4, 8 }, seq(300, 32) },
        { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
        { "model.layers.0.block_sparse_moe.router.layer.weight", { 2, 8 }, seq(450, 16) },
        { "model.layers.0.block_sparse_moe.input_linear.weight", { 2, 32, 8 }, seq(500, 512) },
        { "model.layers.0.block_sparse_moe.output_linear.weight", { 2, 8, 16 }, seq(1500, 256) },
        { "model.layers.0.shared_mlp.input_linear.weight", { 16, 8 }, seq(2000, 128) },
        { "model.layers.0.shared_mlp.output_linear.weight", { 8, 8 }, seq(2100, 64) },
        { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
        { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
    };
    const auto dir = make_fixture_dir("fixture_granitemoe", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_granitemoe.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "granitemoe"), "granitemoe arch");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && rows_match(read_f32(*q), 8, 1, seq(16, 8)), "granitemoe q permuted (granite llama layout)");
    const auto * gate_exps = file.find_tensor("blk.0.ffn_gate_exps.weight");
    check(gate_exps != nullptr && gate_exps->dimensions == std::vector<uint64_t>({ 8, 16, 2 }) &&
              rows_match(read_f32(*gate_exps), 8, 0, seq(500, 8)) &&
              rows_match(read_f32(*gate_exps), 8, 16, seq(756, 8)),
          "granitemoe input_linear split gate experts");
    const auto * up_exps = file.find_tensor("blk.0.ffn_up_exps.weight");
    check(up_exps != nullptr && rows_match(read_f32(*up_exps), 8, 0, seq(628, 8)),
          "granitemoe input_linear split up experts");
    const auto * down_exps = file.find_tensor("blk.0.ffn_down_exps.weight");
    check(down_exps != nullptr && down_exps->dimensions == std::vector<uint64_t>({ 16, 8, 2 }),
          "granitemoe output_linear -> down_exps");
    check(file.find_tensor("blk.0.ffn_gate_shexp.weight") != nullptr, "granitemoe shared gate shexp");
    check(file.find_tensor("blk.0.ffn_down_shexp.weight") != nullptr, "granitemoe shared output shexp");
    check(meta_is_u32(file, "granitemoe.expert_shared_feed_forward_length", 8), "granitemoe shared ff");
    check(meta_is_f32(file, "granitemoe.attention.scale", 1.5f), "granitemoe attention multiplier");
}

// GraniteMoeShared (GAP-TEXT): same granitemoe wire; current HF modeling
// stores routed experts as fused experts.gate_up_proj/down_proj Parameters
// and the router as router.weight (older JetMoe checkpoints use
// input_linear/output_linear + router.layer, covered by test_granitemoe).
void test_granitemoe_shared() {
    char config[1024];
    std::snprintf(config, sizeof(config),
                  "{\"architectures\":[\"GraniteMoeSharedForCausalLM\"],\"model_type\":\"granitemoeshared\","
                  "\"hidden_size\":8,\"intermediate_size\":16,"
                  "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                  "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
                  "\"num_local_experts\":2,\"num_experts_per_tok\":1,\"shared_intermediate_size\":8}");
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
        { "model.layers.0.self_attn.k_proj.weight", { 4, 8 }, seq(200, 32) },
        { "model.layers.0.self_attn.v_proj.weight", { 4, 8 }, seq(300, 32) },
        { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
        { "model.layers.0.block_sparse_moe.router.weight", { 2, 8 }, seq(450, 16) },
        { "model.layers.0.block_sparse_moe.experts.gate_up_proj", { 2, 32, 8 }, seq(500, 512) },
        { "model.layers.0.block_sparse_moe.experts.down_proj", { 2, 8, 16 }, seq(1500, 256) },
        { "model.layers.0.shared_mlp.input_linear.weight", { 16, 8 }, seq(2000, 128) },
        { "model.layers.0.shared_mlp.output_linear.weight", { 8, 8 }, seq(2100, 64) },
        { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
        { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
    };
    const auto dir = make_fixture_dir("fixture_granitemoe_shared", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_granitemoe_shared.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "granitemoe"), "granitemoe-shared wire arch");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && rows_match(read_f32(*q), 8, 1, seq(16, 8)), "granitemoe-shared q permuted (granite layout)");
    check(file.find_tensor("blk.0.ffn_gate_inp.weight") != nullptr, "granitemoe-shared router.weight -> ffn_gate_inp");
    const auto * gate_exps = file.find_tensor("blk.0.ffn_gate_exps.weight");
    check(gate_exps != nullptr && gate_exps->dimensions == std::vector<uint64_t>({ 8, 16, 2 }) &&
              rows_match(read_f32(*gate_exps), 8, 0, seq(500, 8)) &&
              rows_match(read_f32(*gate_exps), 8, 16, seq(756, 8)),
          "granitemoe-shared gate_up_proj split gate experts");
    const auto * up_exps = file.find_tensor("blk.0.ffn_up_exps.weight");
    check(up_exps != nullptr && rows_match(read_f32(*up_exps), 8, 0, seq(628, 8)),
          "granitemoe-shared gate_up_proj split up experts");
    const auto * down_exps = file.find_tensor("blk.0.ffn_down_exps.weight");
    check(down_exps != nullptr && down_exps->dimensions == std::vector<uint64_t>({ 16, 8, 2 }),
          "granitemoe-shared experts.down_proj -> down_exps");
    check(file.find_tensor("blk.0.ffn_gate_shexp.weight") != nullptr, "granitemoe-shared gate shexp");
    check(file.find_tensor("blk.0.ffn_up_shexp.weight") != nullptr, "granitemoe-shared up shexp");
    check(file.find_tensor("blk.0.ffn_down_shexp.weight") != nullptr, "granitemoe-shared down shexp");
    check(meta_is_u32(file, "granitemoe.expert_shared_feed_forward_length", 8), "granitemoe-shared shared ff");
}

// GraniteMoeHybrid (GAP-TEXT): per-layer Mamba2/attention hybrid on the
// granitehybrid wire. Layer 0 is recurrent (mamba.* tensors), layer 1 is
// attention (granite permute_qk); both carry the shared-expert MoE block.
void test_granitemoe_hybrid() {
    const std::string cfg =
        std::string("{\"architectures\":[\"GraniteMoeHybridForCausalLM\"],\"model_type\":\"granitemoehybrid\",") +
        "\"hidden_size\":8,\"intermediate_size\":16,\"num_hidden_layers\":2,\"num_attention_heads\":2,"
        "\"num_key_value_heads\":1,\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-6,"
        "\"num_local_experts\":2,\"num_experts_per_tok\":1,\"shared_intermediate_size\":8,"
        "\"layer_types\":[\"mamba\",\"attention\"],"
        "\"mamba_expand\":2,\"mamba_n_heads\":2,\"mamba_d_state\":2,\"mamba_d_conv\":4,\"mamba_n_groups\":1,"
        "\"mamba_conv_bias\":true,\"mamba_proj_bias\":false,\"attention_bias\":false,"
        "\"embedding_multiplier\":1.0,\"residual_multiplier\":1.0,\"logits_scaling\":1.0,\"attention_multiplier\":1.0}";
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.norm.weight", { 8 }, seq(9900, 8) },
        { "lm_head.weight", { 5, 8 }, seq(10000, 40) },
        // layer 0: mamba (recurrent)
        { "model.layers.0.mamba.in_proj.weight", { 38, 8 }, seq(5000, 304) },
        { "model.layers.0.mamba.conv1d.weight", { 20, 1, 4 }, seq(6000, 80) },
        { "model.layers.0.mamba.conv1d.bias", { 20 }, seq(6100, 20) },
        { "model.layers.0.mamba.A_log", { 2 }, seq(6200, 2) },
        { "model.layers.0.mamba.D", { 2 }, seq(6300, 2) },
        { "model.layers.0.mamba.dt_bias", { 2 }, seq(6400, 2) },
        { "model.layers.0.mamba.norm.weight", { 16 }, seq(6500, 16) },
        { "model.layers.0.mamba.out_proj.weight", { 8, 16 }, seq(6600, 128) },
        // layer 1: attention
        { "model.layers.1.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
        { "model.layers.1.self_attn.k_proj.weight", { 4, 8 }, seq(200, 32) },
        { "model.layers.1.self_attn.v_proj.weight", { 4, 8 }, seq(300, 32) },
        { "model.layers.1.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
    };
    for (int il = 0; il < 2; ++il) {
        const std::string p = "model.layers." + std::to_string(il) + ".";
        tensors.push_back({ p + "input_layernorm.weight", { 8 }, seq(static_cast<float>(800 + il * 100), 8) });
        tensors.push_back(
            { p + "post_attention_layernorm.weight", { 8 }, seq(static_cast<float>(1000 + il * 100), 8) });
        tensors.push_back(
            { p + "block_sparse_moe.router.weight", { 2, 8 }, seq(static_cast<float>(1200 + il * 100), 16) });
        tensors.push_back({ p + "block_sparse_moe.experts.gate_up_proj",
                            { 2, 32, 8 },
                            seq(static_cast<float>(500 + il * 6500), 512) });
        tensors.push_back(
            { p + "block_sparse_moe.experts.down_proj", { 2, 8, 16 }, seq(static_cast<float>(1500 + il * 6500), 256) });
        tensors.push_back(
            { p + "shared_mlp.input_linear.weight", { 16, 8 }, seq(static_cast<float>(2000 + il * 7000), 128) });
        tensors.push_back(
            { p + "shared_mlp.output_linear.weight", { 8, 8 }, seq(static_cast<float>(2100 + il * 7100), 64) });
    }
    const auto dir = make_fixture_dir("fixture_granitemoe_hybrid", cfg, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_granitemoe_hybrid.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "granitehybrid"), "granitemoe-hybrid wire arch");
    const auto * ssm_in = file.find_tensor("blk.0.ssm_in.weight");
    check(ssm_in != nullptr && ssm_in->dimensions == std::vector<uint64_t>({ 8, 38 }), "granitehybrid ssm_in dims");
    const auto * conv = file.find_tensor("blk.0.ssm_conv1d.weight");
    check(conv != nullptr && conv->dimensions == std::vector<uint64_t>({ 4, 20 }), "granitehybrid conv1d dims");
    check(file.find_tensor("blk.0.ssm_conv1d.bias") != nullptr, "granitehybrid conv1d bias");
    const auto * ssm_a = file.find_tensor("blk.0.ssm_a.weight");
    check(ssm_a != nullptr && ssm_a->dimensions == std::vector<uint64_t>({ 1, 2 }), "granitehybrid ssm_a dims");
    const auto * ssm_d = file.find_tensor("blk.0.ssm_d.weight");
    check(ssm_d != nullptr && ssm_d->dimensions == std::vector<uint64_t>({ 1, 2 }), "granitehybrid ssm_d dims");
    check(file.find_tensor("blk.0.ssm_dt.bias") != nullptr, "granitehybrid dt bias");
    const auto * ssm_norm = file.find_tensor("blk.0.ssm_norm.weight");
    check(ssm_norm != nullptr && ssm_norm->dimensions == std::vector<uint64_t>({ 16, 1 }),
          "granitehybrid ssm_norm dims");
    const auto * ssm_out = file.find_tensor("blk.0.ssm_out.weight");
    check(ssm_out != nullptr && ssm_out->dimensions == std::vector<uint64_t>({ 16, 8 }), "granitehybrid ssm_out dims");
    check(file.find_tensor("blk.0.attn_q.weight") == nullptr, "granitehybrid layer0 has no attention");
    check(file.find_tensor("blk.1.ssm_in.weight") == nullptr, "granitehybrid layer1 has no mamba");
    const auto * q = file.find_tensor("blk.1.attn_q.weight");
    check(q != nullptr && rows_match(read_f32(*q), 8, 1, seq(16, 8)), "granitemoe-hybrid q permuted (granite layout)");
    const auto * gate_exps = file.find_tensor("blk.1.ffn_gate_exps.weight");
    check(gate_exps != nullptr && gate_exps->dimensions == std::vector<uint64_t>({ 8, 16, 2 }) &&
              rows_match(read_f32(*gate_exps), 8, 0, seq(7000, 8)),
          "granitemoe-hybrid gate_up_proj split gate experts");
    check(file.find_tensor("blk.1.ffn_down_exps.weight") != nullptr, "granitemoe-hybrid down experts");
    check(file.find_tensor("blk.0.ffn_gate_shexp.weight") != nullptr, "granitemoe-hybrid shared gate shexp");
    check(file.find_tensor("blk.0.ffn_down_shexp.weight") != nullptr, "granitemoe-hybrid shared down shexp");
    check(meta_is_u32(file, "granitehybrid.ssm.conv_kernel", 4), "granitehybrid ssm conv kernel");
    check(meta_is_u32(file, "granitehybrid.ssm.inner_size", 16), "granitehybrid ssm inner size");
    check(meta_is_u32(file, "granitehybrid.ssm.state_size", 2), "granitehybrid ssm state size");
    check(meta_is_u32(file, "granitehybrid.ssm.time_step_rank", 2), "granitehybrid ssm dt rank");
    check(meta_is_u32(file, "granitehybrid.ssm.group_count", 1), "granitehybrid ssm group count");
    const auto * rec = file.find_metadata("granitehybrid.attention.recurrent_layers");
    check(rec != nullptr && rec->array_value.size() == 2 && rec->array_value[0].as_unsigned().value_or(99) == 1 &&
              rec->array_value[1].as_unsigned().value_or(99) == 0,
          "granitehybrid recurrent_layers metadata");
    check(meta_is_u32(file, "granitehybrid.expert_shared_feed_forward_length", 8), "granitehybrid shared ff");
    check(meta_is_u32(file, "granitehybrid.feed_forward_length_shexp", 8), "granitehybrid shared ff (builder key)");
}

void test_granitemoe_swa() {
    char config[1024];
    std::snprintf(config, sizeof(config),
                  "{\"architectures\":[\"GraniteMoeSWAForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                  "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                  "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
                  "\"num_local_experts\":2,\"num_experts_per_tok\":1,"
                  "\"shared_intermediate_size\":8,\"sliding_window\":64,\"layer_types\":[\"sliding_attention\"]}");
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
        { "model.layers.0.self_attn.k_proj.weight", { 4, 8 }, seq(200, 32) },
        { "model.layers.0.self_attn.v_proj.weight", { 4, 8 }, seq(300, 32) },
        { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
        { "model.layers.0.self_attn.sinks", { 8 }, seq(3000, 8) },
        { "model.layers.0.block_sparse_moe.router.weight", { 2, 8 }, seq(450, 16) },
        { "model.layers.0.block_sparse_moe.experts.gate_up_proj", { 2, 32, 8 }, seq(500, 512) },
        { "model.layers.0.block_sparse_moe.experts.down_proj", { 2, 8, 16 }, seq(1500, 256) },
        { "model.layers.0.shared_mlp.input_linear.weight", { 16, 8 }, seq(2000, 128) },
        { "model.layers.0.shared_mlp.output_linear.weight", { 8, 8 }, seq(2100, 64) },
        { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
        { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
    };
    const auto dir = make_fixture_dir("fixture_granitemoe_swa", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_granitemoe_swa.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "granite_swa"), "granitemoe-swa wire arch granite_swa");
    const auto * gate_exps = file.find_tensor("blk.0.ffn_gate_exps.weight");
    check(gate_exps != nullptr && gate_exps->dimensions == std::vector<uint64_t>({ 8, 16, 2 }) &&
              rows_match(read_f32(*gate_exps), 8, 0, seq(500, 8)) &&
              rows_match(read_f32(*gate_exps), 8, 16, seq(756, 8)),
          "granitemoe-swa gate_up_proj split gate experts");
    const auto * up_exps = file.find_tensor("blk.0.ffn_up_exps.weight");
    check(up_exps != nullptr && rows_match(read_f32(*up_exps), 8, 0, seq(628, 8)),
          "granitemoe-swa gate_up_proj split up experts");
    const auto * down_exps = file.find_tensor("blk.0.ffn_down_exps.weight");
    check(down_exps != nullptr && down_exps->dimensions == std::vector<uint64_t>({ 16, 8, 2 }),
          "granitemoe-swa down_proj fused");
    const auto * gate_shexp = file.find_tensor("blk.0.ffn_gate_shexp.weight");
    check(gate_shexp != nullptr && gate_shexp->dimensions == std::vector<uint64_t>({ 8, 8 }) &&
              rows_match(read_f32(*gate_shexp), 8, 0, seq(2000, 8)),
          "granitemoe-swa shared input split gate shexp");
    const auto * up_shexp = file.find_tensor("blk.0.ffn_up_shexp.weight");
    check(up_shexp != nullptr && up_shexp->dimensions == std::vector<uint64_t>({ 8, 8 }) &&
              rows_match(read_f32(*up_shexp), 8, 0, seq(2064, 8)),
          "granitemoe-swa shared input split up shexp");
    check(file.find_tensor("blk.0.attn_sinks.weight") != nullptr, "granitemoe-swa sinks mapped");
    check(meta_is_u32(file, "granite_swa.attention.sliding_window", 64), "granitemoe-swa sliding window");
    check(meta_is_u32(file, "granite_swa.expert_shared_feed_forward_length", 8), "granitemoe-swa shared ff");
    check(meta_is_u32(file, "granite_swa.feed_forward_length_shexp", 8), "granitemoe-swa shared ff (builder key)");
}

void test_exaone4() {
    char config[1024];
    std::snprintf(config, sizeof(config),
                  "{\"architectures\":[\"Exaone4ForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                  "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":2,"
                  "\"vocab_size\":5,\"head_dim\":4,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
                  "\"sliding_window\":64,\"sliding_window_pattern\":\"L\","
                  "\"rope_scaling\":{\"rope_type\":\"llama3\",\"rope_theta\":10000.0,"
                  "\"original_max_position_embeddings\":8192}}");
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
        { "model.layers.0.self_attn.k_proj.weight", { 8, 8 }, seq(200, 64) },
        { "model.layers.0.self_attn.v_proj.weight", { 8, 8 }, seq(300, 64) },
        { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
        { "model.layers.0.self_attn.q_norm.weight", { 4 }, seq(1300, 4) },
        { "model.layers.0.self_attn.k_norm.weight", { 4 }, seq(1400, 4) },
        { "model.layers.0.mlp.gate_proj.weight", { 16, 8 }, seq(500, 128) },
        { "model.layers.0.mlp.down_proj.weight", { 8, 16 }, seq(600, 128) },
        { "model.layers.0.mlp.up_proj.weight", { 16, 8 }, seq(700, 128) },
        { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
        { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
    };
    const auto dir = make_fixture_dir("fixture_exaone4", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_exaone4.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "exaone4"), "exaone4 arch");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && read_f32(*q) == seq(0, 64), "exaone4 q NOT permuted");
    const auto * rope_freqs = file.find_tensor("blk.0.rope_freqs.weight");
    check(rope_freqs != nullptr && rope_freqs->dimensions == std::vector<uint64_t>({ 2 }),
          "exaone4 rope_freqs generated (default factor 16)");
    const auto * pattern_md = file.find_metadata("exaone4.attention.sliding_window_pattern");
    check(pattern_md != nullptr && pattern_md->array_value.size() == 1 && pattern_md->array_value[0].bool_value,
          "exaone4 sliding pattern from string form");
    check(meta_is_u32(file, "exaone4.vocab_size", 5), "exaone4 vocab_size metadata");
}

void test_exaone_moe() {
    char config[1280];
    std::snprintf(config, sizeof(config),
                  "{\"architectures\":[\"ExaoneMoEForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                  "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":2,"
                  "\"vocab_size\":5,\"head_dim\":4,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
                  "\"num_local_experts\":2,\"moe_intermediate_size\":16,\"num_shared_experts\":1,"
                  "\"routed_scaling_factor\":2.0,\"norm_topk_prob\":true,\"num_nextn_predict_layers\":1}");
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
        { "model.layers.0.self_attn.k_proj.weight", { 8, 8 }, seq(200, 64) },
        { "model.layers.0.self_attn.v_proj.weight", { 8, 8 }, seq(300, 64) },
        { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
        { "model.layers.0.self_attn.q_norm.weight", { 4 }, seq(1300, 4) },
        { "model.layers.0.self_attn.k_norm.weight", { 4 }, seq(1400, 4) },
        { "model.layers.0.mlp.gate.weight", { 2, 8 }, seq(450, 16) },
        { "model.layers.0.mlp.experts.0.gate_proj.weight", { 16, 8 }, seq(500, 128) },
        { "model.layers.0.mlp.experts.0.up_proj.weight", { 16, 8 }, seq(700, 128) },
        { "model.layers.0.mlp.experts.0.down_proj.weight", { 8, 16 }, seq(600, 128) },
        { "model.layers.0.mlp.experts.1.gate_proj.weight", { 16, 8 }, seq(1500, 128) },
        { "model.layers.0.mlp.experts.1.up_proj.weight", { 16, 8 }, seq(1700, 128) },
        { "model.layers.0.mlp.experts.1.down_proj.weight", { 8, 16 }, seq(1600, 128) },
        { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
        { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
        { "mtp.layers.0.input_layernorm.weight", { 8 }, seq(3000, 8) },
        { "mtp.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(3100, 64) },
        { "mtp.fc.weight", { 8, 16 }, seq(3200, 128) },
        { "mtp.norm.weight", { 8 }, seq(3300, 8) },
    };
    const auto dir = make_fixture_dir("fixture_exaone_moe", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_exaone_moe.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "exaone-moe"), "exaone-moe arch");
    check(meta_is_u32(file, "exaone-moe.block_count", 2), "exaone-moe block_count includes MTP");
    check(meta_is_u32(file, "exaone-moe.nextn_predict_layers", 1), "exaone-moe nextn");
    check(meta_is_str(file, "exaone-moe.rope.scaling.type", "none"), "exaone-moe rope scaling none");
    check(meta_is_u32(file, "exaone-moe.expert_shared_feed_forward_length", 16), "exaone-moe shared ff");
    const auto * gate_exps = file.find_tensor("blk.0.ffn_gate_exps.weight");
    check(gate_exps != nullptr && gate_exps->dimensions == std::vector<uint64_t>({ 8, 16, 2 }),
          "exaone-moe experts stacked");
    const auto * mtp_q = file.find_tensor("blk.1.attn_q.weight");
    check(mtp_q != nullptr && read_f32(*mtp_q) == seq(3100, 64), "exaone-moe mtp q remapped to blk.1");
    check(file.find_tensor("blk.1.nextn.eh_proj.weight") != nullptr, "exaone-moe mtp fc -> eh_proj");
    check(file.find_tensor("blk.1.nextn.shared_head_norm.weight") != nullptr,
          "exaone-moe mtp norm -> shared_head_norm");
}

void test_minicpm3() {
    namespace fs = std::filesystem;
    const fs::path dir = "fixture_minicpm3";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    write_text(dir / "config.json",
               "{\"architectures\":[\"MiniCPM3ForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
               "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
               "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
               "\"q_lora_rank\":4,\"kv_lora_rank\":8,\"qk_nope_head_dim\":2,\"qk_rope_head_dim\":2,"
               "\"v_head_dim\":2,\"rope_scaling\":{\"long_factor\":[1.5],\"short_factor\":[0.5]}}");
    std::string model;
    append_spm_piece(model, "<unk>", 0.0f, 2);
    append_spm_piece(model, "<bos>", 0.0f, 3);
    append_spm_piece(model, "a", -1.0f, 1);
    append_spm_piece(model, "b", -2.0f, 1);
    append_spm_piece(model, "<eos>", 0.0f, 3);
    write_binary(dir / "tokenizer.model", model);
    write_text(dir / "tokenizer_config.json",
               "{\"bos_token\":\"<bos>\",\"eos_token\":\"<eos>\",\"unk_token\":\"<unk>\"}");
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.layers.0.self_attn.q_a_proj.weight", { 8, 8 }, seq(0, 64) },
        { "model.layers.0.self_attn.q_b_proj.weight", { 8, 8 }, seq(200, 64) },
        { "model.layers.0.self_attn.kv_a_proj_with_mqa.weight", { 10, 8 }, seq(300, 80) },
        { "model.layers.0.self_attn.kv_b_proj.weight", { 8, 8 }, seq(400, 64) },
        { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(500, 64) },
        { "model.layers.0.self_attn.q_a_layernorm.weight", { 8 }, seq(600, 8) },
        { "model.layers.0.self_attn.kv_a_layernorm.weight", { 8 }, seq(610, 8) },
        { "model.layers.0.mlp.gate_proj.weight", { 16, 8 }, seq(700, 128) },
        { "model.layers.0.mlp.down_proj.weight", { 8, 16 }, seq(800, 128) },
        { "model.layers.0.mlp.up_proj.weight", { 16, 8 }, seq(900, 128) },
        { "model.layers.0.input_layernorm.weight", { 8 }, seq(1000, 8) },
        { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(1100, 8) },
        { "model.norm.weight", { 8 }, seq(1200, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1300, 40) },
    };
    write_safetensors(dir / "model.safetensors", tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_minicpm3.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "minicpm3"), "minicpm3 arch");
    check(meta_is_u32(file, "minicpm3.attention.q_lora_rank", 4), "minicpm3 q_lora_rank");
    check(meta_is_u32(file, "minicpm3.attention.kv_lora_rank", 8), "minicpm3 kv_lora_rank");
    check(meta_is_u32(file, "minicpm3.attention.key_length", 4), "minicpm3 key_length");
    check(file.find_metadata("minicpm3.attention.value_length") == nullptr, "minicpm3 has no value_length");
    check(file.find_metadata("minicpm3.rope.freq_base") == nullptr, "minicpm3 has no rope freq base (custom set)");
    const auto * factors_long = file.find_tensor("rope_factors_long");
    check(factors_long != nullptr && read_f32(*factors_long) == std::vector<float>({ 1.5f }),
          "minicpm3 rope_factors_long generated");
    check(file.find_tensor("blk.0.attn_kv_a_mqa.weight") != nullptr, "minicpm3 kv_a mapped (spm vocab)");
}

void test_minicpm5_moe() {
    char config[1024];
    std::snprintf(config, sizeof(config),
                  "{\"architectures\":[\"MiniCPM5MoEForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                  "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                  "\"vocab_size\":5,\"head_dim\":4,\"use_gated_attention\":true,\"n_routed_experts\":2,"
                  "\"moe_intermediate_size\":16,\"n_shared_experts\":1,\"first_k_dense_replace\":0,"
                  "\"routed_scaling_factor\":1.5}");
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.layers.0.self_attn.q_proj.weight", { 16, 8 }, seq(0, 128) },
        { "model.layers.0.self_attn.k_proj.weight", { 4, 8 }, seq(200, 32) },
        { "model.layers.0.self_attn.v_proj.weight", { 4, 8 }, seq(300, 32) },
        { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
        { "model.layers.0.mlp.gate.weight", { 2, 8 }, seq(450, 16) },
        { "model.layers.0.mlp.experts.0.gate_proj.weight", { 16, 8 }, seq(500, 128) },
        { "model.layers.0.mlp.experts.0.up_proj.weight", { 16, 8 }, seq(700, 128) },
        { "model.layers.0.mlp.experts.0.down_proj.weight", { 8, 16 }, seq(600, 128) },
        { "model.layers.0.mlp.experts.1.gate_proj.weight", { 16, 8 }, seq(1500, 128) },
        { "model.layers.0.mlp.experts.1.up_proj.weight", { 16, 8 }, seq(1700, 128) },
        { "model.layers.0.mlp.experts.1.down_proj.weight", { 8, 16 }, seq(1600, 128) },
        { "model.layers.0.mlp.shared_experts.gate_proj.weight", { 16, 8 }, seq(2500, 128) },
        { "model.layers.0.mlp.shared_experts.up_proj.weight", { 16, 8 }, seq(2700, 128) },
        { "model.layers.0.mlp.shared_experts.down_proj.weight", { 8, 16 }, seq(2600, 128) },
        { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
        { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
    };
    const auto dir = make_fixture_dir("fixture_minicpm5moe", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_minicpm5moe.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "minicpm5_moe"), "minicpm5_moe arch");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && rows_match(read_f32(*q), 8, 0, seq(0, 8)) && rows_match(read_f32(*q), 8, 4, seq(64, 8)),
          "minicpm5 q_proj per-head query rows extracted");
    const auto * gate = file.find_tensor("blk.0.attn_gate.weight");
    check(gate != nullptr && rows_match(read_f32(*gate), 8, 0, seq(32, 8)) &&
              rows_match(read_f32(*gate), 8, 4, seq(96, 8)),
          "minicpm5 q_proj per-head gate rows extracted");
    check(meta_is_bool(file, "minicpm5_moe.expert_weights_norm", true), "minicpm5 weights_norm default true");
    check(meta_is_u32(file, "minicpm5_moe.expert_shared_count", 1), "minicpm5 shared count");
    const auto * gate_exps = file.find_tensor("blk.0.ffn_gate_exps.weight");
    check(gate_exps != nullptr && gate_exps->dimensions == std::vector<uint64_t>({ 8, 16, 2 }),
          "minicpm5 experts stacked");
}

void test_dbrx() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"DbrxForCausalLM\"],\"d_model\":4,\"n_heads\":1,\"n_layers\":1,"
        "\"vocab_size\":5,\"max_seq_len\":128,\"norm_epsilon\":1e-5,"
        "\"attn_config\":{\"kv_n_heads\":1,\"rope_theta\":10000.0,\"clip_qkv\":8.0},"
        "\"ffn_config\":{\"ffn_hidden_size\":2,\"moe_num_experts\":2,\"moe_top_k\":1}}";
    // n_expert=2, n_ff=2, n_embd=4. w2 checkpoint per expert viewed as
    // (n_ff, n_embd); output per expert transposed (n_embd, n_ff).
    std::vector<FixtureTensor> tensors = {
        { "transformer.wte.weight", { 5, 4 }, seq(100, 20) },
        { "lm_head.weight", { 5, 4 }, seq(1100, 20) },
        { "transformer.norm_f.weight", { 4 }, seq(50, 4) },
        { "transformer.blocks.0.norm_attn_norm.norm_1.weight", { 4 }, seq(60, 4) },
        { "transformer.blocks.0.norm_attn_norm.attn.Wqkv.weight", { 12, 4 }, seq(0, 48) },
        { "transformer.blocks.0.norm_attn_norm.attn.out_proj.weight", { 4, 4 }, seq(400, 16) },
        { "transformer.blocks.0.norm_attn_norm.norm_2.weight", { 4 }, seq(70, 4) },
        { "transformer.blocks.0.ffn.router.layer.weight", { 2, 4 }, seq(450, 8) },
        { "transformer.blocks.0.ffn.experts.mlp.v1", { 2, 2, 4 }, seq(500, 16) },
        { "transformer.blocks.0.ffn.experts.mlp.w1", { 2, 2, 4 }, seq(600, 16) },
        { "transformer.blocks.0.ffn.experts.mlp.w2", { 2, 2, 4 }, seq(700, 16) },
    };
    const auto dir = make_fixture_dir("fixture_dbrx", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_dbrx.gguf", report, file)) {
        return;
    }
    check(meta_is_str(file, "general.architecture", "dbrx"), "dbrx arch");
    check(meta_is_u32(file, "dbrx.block_count", 1), "dbrx block_count");
    check(meta_is_u32(file, "dbrx.context_length", 128), "dbrx context_length max_seq_len");
    check(meta_is_u32(file, "dbrx.embedding_length", 4), "dbrx embedding_length");
    check(meta_is_u32(file, "dbrx.feed_forward_length", 2), "dbrx feed_forward_length");
    check(meta_is_u32(file, "dbrx.attention.head_count", 1), "dbrx head_count");
    check(meta_is_u32(file, "dbrx.attention.head_count_kv", 1), "dbrx kv_n_heads");
    check(meta_is_f32(file, "dbrx.rope.freq_base", 10000.0f), "dbrx rope_theta");
    check(meta_is_f32(file, "dbrx.attention.clamp_kqv", 8.0f), "dbrx clamp_kqv");
    check(meta_is_u32(file, "dbrx.expert_count", 2), "dbrx expert_count");
    check(meta_is_u32(file, "dbrx.expert_used_count", 1), "dbrx expert_used_count");
    check(meta_is_f32(file, "dbrx.attention.layer_norm_epsilon", 1e-5f), "dbrx layer_norm_epsilon 1e-5");
    check(file.find_tensor("blk.0.attn_qkv.weight") != nullptr, "dbrx fused attn_qkv");
    check(file.find_tensor("blk.0.attn_output_norm.weight") != nullptr, "dbrx attn_output_norm (norm_2)");
    check(file.find_tensor("blk.0.ffn_gate_inp.weight") != nullptr, "dbrx router -> ffn_gate_inp");
    const auto * up = file.find_tensor("blk.0.ffn_up_exps.weight");
    check(up != nullptr && up->dimensions == std::vector<uint64_t>({ 4, 2, 2 }), "dbrx ffn_up_exps dims");
    const auto * gate = file.find_tensor("blk.0.ffn_gate_exps.weight");
    check(gate != nullptr && gate->dimensions == std::vector<uint64_t>({ 4, 2, 2 }), "dbrx ffn_gate_exps dims");
    const auto * down = file.find_tensor("blk.0.ffn_down_exps.weight");
    check(down != nullptr && down->dimensions == std::vector<uint64_t>({ 2, 4, 2 }), "dbrx ffn_down_exps dims");
    // v1 up expert data passthrough: expert 0 [n_ff=2,n_embd=4] identity rows.
    if (up != nullptr) {
        const std::vector<float> data = read_f32(*up);
        check(rows_match(data, 4, 0, { 500.0f, 501.0f, 502.0f, 503.0f }) &&
                  rows_match(data, 4, 1, { 504.0f, 505.0f, 506.0f, 507.0f }),
              "dbrx v1 experts untransposed");
    }
    // w2 expert 0 source viewed (n_ff=2 rows,n_embd=4); output B=A^T per expert.
    // out per expert (n_embd=4,n_ff=2); GGML dims per expert {n_ff,n_embd};
    // read_f32 rows are GGML-major; verify raw per-expert transposed layout.
    if (down != nullptr) {
        const std::vector<float> data = read_f32(*down);
        // per expert output floats contiguous; expert 0 output B row-major (n_embd=4,n_ff=2)
        // B[i][j] = A[j][i]; A row-major (n_ff=2,n_embd=4) base 700.
        const float A[2][4] = { { 700, 701, 702, 703 }, { 704, 705, 706, 707 } };
        bool w2_ok = data.size() >= 8;
        for (int i = 0; i < 4 && w2_ok; ++i)
            for (int j = 0; j < 2 && w2_ok; ++j)
                if (data[static_cast<size_t>(i * 2 + j)] != A[j][i])
                    w2_ok = false;
        check(w2_ok, "dbrx w2 inner transpose per expert");
    }
}

void test_chameleon() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"ChameleonForConditionalGeneration\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":2,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,\"swin_norm\":true}";
    std::vector<FixtureTensor> tensors = llama_like_tensors();
    tensors.push_back({ "model.layers.0.self_attn.q_norm.weight", { 1, 4 }, { 0.0f, 1.0f, 2.0f, 3.0f } });
    tensors.push_back({ "model.layers.0.self_attn.k_norm.weight", { 1, 4 }, { 4.0f, 5.0f, 6.0f, 7.0f } });
    // image tokenizer parts are dropped by pinned filter_tensors
    tensors.push_back({ "model.vqmodel.encoder.weight", { 4 }, seq(2000, 4) });
    // llama_like_tensors uses kv=1; rebuild k/v shapes for kv=2
    for (auto & t : tensors) {
        if (t.name == "model.layers.0.self_attn.k_proj.weight") {
            t.shape = { 8, 8 };
            t.values = seq(200, 64);
        }
        if (t.name == "model.layers.0.self_attn.v_proj.weight") {
            t.shape = { 8, 8 };
            t.values = seq(300, 64);
        }
    }
    const auto dir = make_fixture_dir("fixture_chameleon", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_chameleon.gguf", report, file)) {
        return;
    }
    check(meta_is_str(file, "general.architecture", "chameleon"), "chameleon arch");
    check(meta_is_bool(file, "chameleon.swin_norm", true), "chameleon swin_norm");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && rows_match(read_f32(*q), 8, 1, seq(16, 8)), "chameleon q permuted (llama layout)");
    const auto * k = file.find_tensor("blk.0.attn_k.weight");
    check(k != nullptr, "chameleon k present");
    const auto * q_norm = file.find_tensor("blk.0.attn_q_norm.weight");
    check(q_norm != nullptr, "chameleon q_norm mapped");
    if (q_norm != nullptr) {
        const std::vector<float> data = read_f32(*q_norm);
        // _reverse_hf_permute([0,1,2,3]) -> [0,2,1,3], replicated per head.
        check(rows_match(data, 4, 0, { 0.0f, 2.0f, 1.0f, 3.0f }) && rows_match(data, 4, 1, { 0.0f, 2.0f, 1.0f, 3.0f }),
              "chameleon q_norm reverse-permute + repeat-interleave");
    }
    const auto * k_norm = file.find_tensor("blk.0.attn_k_norm.weight");
    check(k_norm != nullptr, "chameleon k_norm mapped");
    if (k_norm != nullptr) {
        const std::vector<float> data = read_f32(*k_norm);
        check(rows_match(data, 4, 0, { 4.0f, 6.0f, 5.0f, 7.0f }) && rows_match(data, 4, 1, { 4.0f, 6.0f, 5.0f, 7.0f }),
              "chameleon k_norm reverse-permute + repeat-interleave");
    }
}

void test_grok() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"GrokForCausalLM\"],\"hidden_size\":4,\"intermediate_size\":4,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":1,\"num_key_value_heads\":1,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
        "\"num_local_experts\":2,\"num_experts_per_tok\":1,\"moe_intermediate_size\":2,"
        "\"attn_logit_softcapping\":30.0,\"router_logit_softcapping\":30.0,\"final_logit_softcapping\":30.0,"
        "\"embedding_multiplier_scale\":1.5,\"output_multiplier_scale\":0.25,\"attn_output_multiplier\":0.5}";
    std::vector<FixtureTensor> tensors = {
        { "transformer.in_out_embed.weight", { 5, 4 }, seq(100, 20) },
        { "transformer.rms_norm.weight", { 4 }, seq(50, 4) },
        { "lm_head.weight", { 5, 4 }, seq(1100, 20) },
        { "transformer.decoder_layer.0.rms_norm.weight", { 4 }, seq(60, 4) },
        { "transformer.decoder_layer.0.multi_head_attention.query.weight", { 4, 4 }, seq(0, 16) },
        { "transformer.decoder_layer.0.multi_head_attention.key.weight", { 4, 4 }, seq(200, 16) },
        { "transformer.decoder_layer.0.multi_head_attention.value.weight", { 4, 4 }, seq(300, 16) },
        { "transformer.decoder_layer.0.multi_head_attention.linear.weight", { 4, 4 }, seq(400, 16) },
        { "transformer.decoder_layer.0.rms_norm_1.weight", { 4 }, seq(70, 4) },
        { "transformer.decoder_layer.0.rms_norm_2.weight", { 4 }, seq(80, 4) },
        { "transformer.decoder_layer.0.rms_norm_3.weight", { 4 }, seq(90, 4) },
        { "transformer.decoder_layer.0.router.weight", { 2, 4 }, seq(450, 8) },
        { "transformer.decoder_layer.0.moe.0.linear.weight", { 2, 4 }, seq(500, 8) },
        { "transformer.decoder_layer.0.moe.0.linear_1.weight", { 4, 2 }, seq(600, 8) },
        { "transformer.decoder_layer.0.moe.0.linear_v.weight", { 2, 4 }, seq(700, 8) },
        { "transformer.decoder_layer.0.moe.1.linear.weight", { 2, 4 }, seq(800, 8) },
        { "transformer.decoder_layer.0.moe.1.linear_1.weight", { 4, 2 }, seq(900, 8) },
        { "transformer.decoder_layer.0.moe.1.linear_v.weight", { 2, 4 }, seq(1000, 8) },
    };
    const auto dir = make_fixture_dir("fixture_grok", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_grok.gguf", report, file)) {
        return;
    }
    check(meta_is_str(file, "general.architecture", "grok"), "grok arch");
    check(meta_is_f32(file, "grok.attn_logit_softcapping", 30.0f), "grok attn_logit_softcapping");
    check(meta_is_f32(file, "grok.router_logit_softcapping", 30.0f), "grok router_logit_softcapping");
    check(meta_is_f32(file, "grok.final_logit_softcapping", 30.0f), "grok final_logit_softcapping");
    check(meta_is_f32(file, "grok.embedding_scale", 1.5f), "grok embedding_scale");
    check(meta_is_f32(file, "grok.logit_scale", 0.25f), "grok logit_scale");
    check(meta_is_f32(file, "grok.attention.output_scale", 0.5f), "grok attention.output_scale");
    check(meta_is_u32(file, "grok.expert_feed_forward_length", 2), "grok expert_feed_forward_length");
    check(meta_is_u32(file, "grok.expert_count", 2), "grok expert_count");
    const auto * gate = file.find_tensor("blk.0.ffn_gate_exps.weight");
    check(gate != nullptr && gate->dimensions == std::vector<uint64_t>({ 4, 2, 2 }), "grok ffn_gate_exps stacked");
    const auto * down = file.find_tensor("blk.0.ffn_down_exps.weight");
    check(down != nullptr && down->dimensions == std::vector<uint64_t>({ 2, 4, 2 }), "grok ffn_down_exps stacked");
    const auto * up = file.find_tensor("blk.0.ffn_up_exps.weight");
    check(up != nullptr && up->dimensions == std::vector<uint64_t>({ 4, 2, 2 }), "grok ffn_up_exps stacked");
    check(file.find_tensor("blk.0.ffn_gate_inp.weight") != nullptr, "grok router -> ffn_gate_inp");
    check(file.find_tensor("blk.0.layer_output_norm.weight") != nullptr, "grok rms_norm_3 -> layer_output_norm");
    check(file.find_tensor("blk.0.attn_output_norm.weight") != nullptr, "grok rms_norm_1 -> attn_output_norm");
    check(file.find_tensor("blk.0.ffn_norm.weight") != nullptr, "grok rms_norm_2 -> ffn_norm");
}

void test_grok_shard_chunk_concat() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"GrokForCausalLM\"],\"hidden_size\":4,\"intermediate_size\":4,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":1,\"num_key_value_heads\":1,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
        "\"num_local_experts\":2,\"num_experts_per_tok\":1,\"moe_intermediate_size\":2}";
    const fs::path dir = "fixture_grok_shard";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    write_text(dir / "config.json", config);
    write_common_tokenizer(dir);

    const std::string S1 = "shard-00001-of-00002.safetensors";
    const std::string S2 = "shard-00002-of-00002.safetensors";

    std::vector<FixtureTensor> shard1 = {
        { "transformer.in_out_embed.weight", { 5, 4 }, seq(100, 20) },
        { "transformer.rms_norm.weight", { 4 }, seq(50, 4) },
        { "lm_head.weight", { 5, 4 }, seq(1100, 20) },
        { "transformer.decoder_layer.0.rms_norm.weight", { 4 }, seq(60, 4) },
        { "transformer.decoder_layer.0.multi_head_attention.query.weight", { 4, 4 }, seq(0, 16) },
        { "transformer.decoder_layer.0.multi_head_attention.key.weight", { 4, 4 }, seq(200, 16) },
        { "transformer.decoder_layer.0.multi_head_attention.value.weight", { 4, 4 }, seq(300, 16) },
        { "transformer.decoder_layer.0.multi_head_attention.linear.weight", { 4, 4 }, seq(400, 16) },
        { "transformer.decoder_layer.0.rms_norm_1.weight", { 4 }, seq(70, 4) },
        { "transformer.decoder_layer.0.rms_norm_2.weight", { 4 }, seq(80, 4) },
        { "transformer.decoder_layer.0.router.weight", { 2, 4 }, seq(450, 8) },
        // expert 0 `linear` (w1) chunked dim0 into two {1,4} pieces across shards
        { "transformer.decoder_layer.0.moe.0.linear.weight", { 1, 4 }, { 0, 1, 2, 3 } },
        { "transformer.decoder_layer.0.moe.1.linear.weight", { 2, 4 }, seq(800, 8) },
        // expert 0 `linear_1` (w2) chunked dim1 into two {4,1} pieces across shards
        { "transformer.decoder_layer.0.moe.0.linear_1.weight", { 4, 1 }, { 10, 11, 12, 13 } },
        { "transformer.decoder_layer.0.moe.1.linear_1.weight", { 4, 2 }, seq(900, 8) },
        { "transformer.decoder_layer.0.moe.0.linear_v.weight", { 2, 4 }, seq(1000, 8) },
        { "transformer.decoder_layer.0.moe.1.linear_v.weight", { 2, 4 }, seq(1100, 8) },
    };
    std::vector<FixtureTensor> shard2 = {
        { "transformer.decoder_layer.0.moe.0.linear.weight", { 1, 4 }, { 4, 5, 6, 7 } },
        { "transformer.decoder_layer.0.moe.0.linear_1.weight", { 4, 1 }, { 20, 21, 22, 23 } },
    };
    write_safetensors(dir / S1, shard1);
    write_safetensors(dir / S2, shard2);

    // weight map (repeated cross-shard chunk names list one shard; all shards are read)
    std::ostringstream map;
    map << "{";
    bool first = true;
    for (const auto & t : shard1) {
        map << (first ? "" : ",") << "\"" << t.name << "\":\"" << S1 << "\"";
        first = false;
    }
    for (const auto & t : shard2) {
        bool seen = false;
        for (const auto & a : shard1)
            seen = seen || a.name == t.name;
        if (seen)
            continue;
        map << (first ? "" : ",") << "\"" << t.name << "\":\"" << S2 << "\"";
    }
    map << "}";
    write_text(dir / "model.safetensors.index.json", "{\"weight_map\":" + map.str() + "}");

    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_grok_shard.gguf", report, file)) {
        if (!report.errors.empty())
            check(false, "grok shard error: " + report.errors.front());
        return;
    }
    const auto * gate = file.find_tensor("blk.0.ffn_gate_exps.weight");
    check(gate != nullptr, "grok shard ffn_gate_exps present");
    if (gate != nullptr) {
        const std::vector<float> data = read_f32(*gate);
        check(data.size() >= 8, "grok shard expert0 size");
        bool ok = data.size() >= 8;
        for (int i = 0; i < 8 && ok; ++i)
            ok = data[static_cast<size_t>(i)] == static_cast<float>(i);
        check(ok, "grok shard expert0 `linear` dim0 chunks concatenated");
    }
    const auto * down = file.find_tensor("blk.0.ffn_down_exps.weight");
    check(down != nullptr, "grok shard ffn_down_exps present");
    if (down != nullptr) {
        const std::vector<float> data = read_f32(*down);
        // expert0 `linear_1` w2 dim1 chunks {4,1}+{4,1}->{4,2}; per expert raw layout preserved order
        // expert0 output per-expert contiguous; verify merged raw per expert block equals [10,20,11,21,12,22,13,23]?
        // torch.cat dim1 on (4,1)+(4,1)->(4,2); row r has [a_r, b_r]; our chunks a={10,11,12,13}, b={20,21,22,23}
        bool ok = data.size() >= 8;
        const float expected[8] = { 10, 20, 11, 21, 12, 22, 13, 23 };
        // GGML per expert dims reversed; raw contiguous per expert equals HF row-major (4,2)
        for (int i = 0; i < 8 && ok; ++i)
            ok = data[static_cast<size_t>(i)] == expected[i];
        check(ok, "grok shard expert0 `linear_1` dim1 chunks concatenated");
    }
}

void test_nemotron() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"NemotronForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"norm_eps\":1e-5,\"layer_norm_eps\":1e-5,"
        "\"rope_parameters\":{\"partial_rotary_factor\":0.5},\"factor\":1.5}";
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
        { "model.layers.0.self_attn.k_proj.weight", { 4, 8 }, seq(200, 32) },
        { "model.layers.0.self_attn.v_proj.weight", { 4, 8 }, seq(300, 32) },
        { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
        { "model.layers.0.mlp.up_proj.weight", { 16, 8 }, seq(700, 128) },
        { "model.layers.0.mlp.down_proj.weight", { 8, 16 }, seq(600, 128) },
        { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
        { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
    };
    const auto dir = make_fixture_dir("fixture_nemotron", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_nemotron.gguf", report, file)) {
        return;
    }
    check(meta_is_str(file, "general.architecture", "nemotron"), "nemotron arch");
    check(meta_is_u32(file, "nemotron.vocab_size", 5), "nemotron vocab_size");
    check(meta_is_f32(file, "nemotron.attention.layer_norm_epsilon", 1e-5f), "nemotron layer_norm_epsilon");
    check(meta_is_u32(file, "nemotron.rope.dimension_count", 2), "nemotron partial rope dimension count");
    check(meta_is_str(file, "nemotron.rope.scaling.type", "linear"), "nemotron rope scaling type linear");
    check(meta_is_f32(file, "nemotron.rope.scaling.factor", 1.5f), "nemotron rope scaling factor");
    // layernorm1p: norm weights shifted +1 (pinned modify_tensors *norm.weight check).
    const auto * in_norm = file.find_tensor("blk.0.attn_norm.weight");
    check(in_norm != nullptr, "nemotron attn_norm present");
    if (in_norm != nullptr) {
        const std::vector<float> data = read_f32(*in_norm);
        check(!data.empty() && data[0] == 801.0f, "nemotron layernorm1p norm shift +1");
    }
    const auto * out_norm = file.find_tensor("output_norm.weight");
    check(out_norm != nullptr, "nemotron output_norm present");
    check(file.find_tensor("blk.0.ffn_down.weight") != nullptr, "nemotron ffn_down");
    check(file.find_tensor("blk.0.ffn_up.weight") != nullptr, "nemotron ffn_up");
}

void test_nemotron_spm() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"NemotronForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"norm_eps\":1e-5}";
    const fs::path dir = "fixture_nemotron_spm";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    write_text(dir / "config.json", config);
    std::string model;
    append_spm_piece(model, "<unk>", 0.0f, 2);  // UNKNOWN
    append_spm_piece(model, "<pad>", 0.0f, 3);  // CONTROL
    append_spm_piece(model, "a", -1.0f, 1);
    append_spm_piece(model, "b", -2.0f, 1);
    append_spm_piece(model, "<eos>", 0.0f, 3);
    write_binary(dir / "tokenizer.model", model);
    write_text(dir / "tokenizer_config.json", "{\"bos_token\":\"<unk>\",\"eos_token\":\"<eos>\"}");
    write_safetensors(dir / "model.safetensors", llama_like_tensors());
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_nemotron_spm.gguf", report, file))
        return;
    check(meta_is_str(file, "tokenizer.ggml.model", "llama"), "nemotron spm tokenizer model");
    check(meta_is_u32(file, "tokenizer.ggml.padding_token_id", 0), "nemotron spm pad id 0");
    check(meta_is_u32(file, "tokenizer.ggml.unknown_token_id", 1), "nemotron spm unk id 1");
}

void test_deci() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"DeciLMForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":2,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
        "\"block_configs\":["
        "{\"attention\":{\"n_heads_in_group\":2,\"replace_with_linear\":false},\"ffn\":{\"ffn_mult\":2.0}},"
        "{\"attention\":{\"n_heads_in_group\":null,\"replace_with_linear\":true},\"ffn\":{\"ffn_mult\":1.0}}]}";
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
        { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
        { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
        { "model.layers.0.self_attn.k_proj.weight", { 4, 8 }, seq(200, 32) },
        { "model.layers.0.self_attn.v_proj.weight", { 4, 8 }, seq(300, 32) },
        { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
        { "model.layers.0.mlp.gate_proj.weight", { 16, 8 }, seq(500, 128) },
        { "model.layers.0.mlp.down_proj.weight", { 8, 16 }, seq(600, 128) },
        { "model.layers.0.mlp.up_proj.weight", { 16, 8 }, seq(700, 128) },
        { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
        { "model.layers.1.input_layernorm.weight", { 8 }, seq(1800, 8) },
        { "model.layers.1.self_attn.linear_attn.weight", { 8, 8 }, seq(1200, 64) },
        { "model.layers.1.mlp.gate_proj.weight", { 16, 8 }, seq(1500, 128) },
        { "model.layers.1.mlp.down_proj.weight", { 8, 16 }, seq(1600, 128) },
        { "model.layers.1.mlp.up_proj.weight", { 16, 8 }, seq(1700, 128) },
        { "model.layers.1.post_attention_layernorm.weight", { 8 }, seq(1900, 8) },
    };
    const auto dir = make_fixture_dir("fixture_deci", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_deci.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "deci"), "deci arch");
    check(meta_is_u32(file, "deci.vocab_size", 5), "deci vocab_size");
    check(meta_is_u32(file, "deci.rope.dimension_count", 4), "deci rope dimension count");
    check(meta_is_u32(file, "deci.attention.key_length", 4), "deci key_length");
    const auto * heads = file.find_metadata("deci.attention.head_count");
    check(heads != nullptr && heads->array_value.size() == 2 && heads->array_value[0].unsigned_value == 2 &&
              heads->array_value[1].unsigned_value == 2,
          "deci per-layer head_count array");
    const auto * kv = file.find_metadata("deci.attention.head_count_kv");
    check(kv != nullptr && kv->array_value.size() == 2 && kv->array_value[0].unsigned_value == 1 &&
              kv->array_value[1].unsigned_value == 0,
          "deci per-layer head_count_kv array (linear layer 0)");
    const auto * ff = file.find_metadata("deci.feed_forward_length");
    check(ff != nullptr && ff->array_value.size() == 2 && ff->array_value[0].unsigned_value == 256 &&
              ff->array_value[1].unsigned_value == 256,
          "deci per-layer feed_forward_length array");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && rows_match(read_f32(*q), 8, 1, seq(16, 8)), "deci q permuted per-layer heads");
    check(file.find_tensor("blk.1.attn_output.weight") != nullptr, "deci linear_attn -> attn_output");

    // DeciLM-7B shape: per-layer kv array, scalar ffn.
    const std::string config2 =
        "{\"architectures\":[\"DeciLMForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads_per_layer\":[1],"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5}";
    const auto dir2 = make_fixture_dir("fixture_deci7b", config2, llama_like_tensors());
    quant::adapters::ModelWireFile file2;
    if (!convert_and_read(dir2, "fixture_deci7b.gguf", report, file2))
        return;
    const auto * kv2 = file2.find_metadata("deci.attention.head_count_kv");
    check(kv2 != nullptr && kv2->array_value.size() == 1 && kv2->array_value[0].unsigned_value == 1,
          "deci7b head_count_kv array");
    check(meta_is_u32(file2, "deci.feed_forward_length", 16), "deci7b scalar feed_forward_length");
}

void test_jamba() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"JambaForCausalLM\"],\"hidden_size\":4,\"intermediate_size\":8,"
        "\"num_hidden_layers\":2,\"num_attention_heads\":1,\"num_key_value_heads\":1,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
        "\"attn_layer_offset\":1,\"attn_layer_period\":1,"
        "\"expert_layer_offset\":1,\"expert_layer_period\":1,"
        "\"num_local_experts\":2,\"num_experts_per_tok\":1,"
        "\"mamba_expand\":2,\"mamba_d_conv\":4,\"mamba_d_state\":16}";
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 4 }, seq(100, 20) },
        { "model.norm.weight", { 4 }, seq(50, 4) },
        { "lm_head.weight", { 5, 4 }, seq(1100, 20) },
        // layer 0: mamba + dense feed_forward (experts.0 renamed dense)
        { "model.layers.0.input_layernorm.weight", { 4 }, seq(60, 4) },
        { "model.layers.0.mamba.in_proj.weight", { 8, 4 }, seq(0, 32) },
        { "model.layers.0.mamba.conv1d.weight", { 8, 1, 4 }, seq(200, 32) },
        { "model.layers.0.mamba.x_proj.weight", { 8, 4 }, seq(300, 32) },
        { "model.layers.0.mamba.dt_proj.weight", { 8, 4 }, seq(400, 32) },
        { "model.layers.0.mamba.A_log", { 8 }, std::vector<float>(8, 0.0f) },
        { "model.layers.0.mamba.D", { 8 }, seq(500, 8) },
        { "model.layers.0.mamba.out_proj.weight", { 4, 8 }, seq(600, 32) },
        { "model.layers.0.pre_ff_layernorm.weight", { 4 }, seq(70, 4) },
        { "model.layers.0.feed_forward.experts.0.gate_proj.weight", { 8, 4 }, seq(700, 32) },
        { "model.layers.0.feed_forward.experts.0.up_proj.weight", { 8, 4 }, seq(800, 32) },
        { "model.layers.0.feed_forward.experts.0.down_proj.weight", { 4, 8 }, seq(900, 32) },
        // layer 1: attention + MoE feed_forward
        { "model.layers.1.input_layernorm.weight", { 4 }, seq(160, 4) },
        { "model.layers.1.self_attn.q_proj.weight", { 4, 4 }, seq(1000, 16) },
        { "model.layers.1.self_attn.k_proj.weight", { 4, 4 }, seq(1100, 16) },
        { "model.layers.1.self_attn.v_proj.weight", { 4, 4 }, seq(1200, 16) },
        { "model.layers.1.self_attn.o_proj.weight", { 4, 4 }, seq(1300, 16) },
        { "model.layers.1.pre_ff_layernorm.weight", { 4 }, seq(170, 4) },
        { "model.layers.1.feed_forward.router.weight", { 2, 4 }, seq(450, 8) },
        { "model.layers.1.feed_forward.experts.0.gate_proj.weight", { 8, 4 }, seq(1400, 32) },
        { "model.layers.1.feed_forward.experts.0.up_proj.weight", { 8, 4 }, seq(1500, 32) },
        { "model.layers.1.feed_forward.experts.0.down_proj.weight", { 4, 8 }, seq(1600, 32) },
        { "model.layers.1.feed_forward.experts.1.gate_proj.weight", { 8, 4 }, seq(1700, 32) },
        { "model.layers.1.feed_forward.experts.1.up_proj.weight", { 8, 4 }, seq(1800, 32) },
        { "model.layers.1.feed_forward.experts.1.down_proj.weight", { 4, 8 }, seq(1900, 32) },
    };
    const auto dir = make_fixture_dir("fixture_jamba", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_jamba.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "jamba"), "jamba arch");
    check(meta_is_u32(file, "jamba.ssm.conv_kernel", 4), "jamba ssm conv kernel");
    check(meta_is_u32(file, "jamba.ssm.inner_size", 8), "jamba ssm inner size");
    check(meta_is_u32(file, "jamba.ssm.state_size", 16), "jamba ssm state size");
    check(meta_is_u32(file, "jamba.ssm.time_step_rank", 1), "jamba ssm dt rank ceil");
    check(meta_is_u32(file, "jamba.expert_count", 2), "jamba expert_count");
    const auto * kv = file.find_metadata("jamba.attention.head_count_kv");
    check(kv != nullptr && kv->array_value.size() == 2 && kv->array_value[0].unsigned_value == 0 &&
              kv->array_value[1].unsigned_value == 1,
          "jamba per-layer head_count_kv array");
    check(meta_is_bool(file, "tokenizer.ggml.add_space_prefix", false), "jamba add_space_prefix false");
    const auto * conv = file.find_tensor("blk.0.ssm_conv1d.weight");
    check(conv != nullptr && conv->dimensions == std::vector<uint64_t>({ 4, 8 }), "jamba conv1d squeezed");
    const auto * a = file.find_tensor("blk.0.ssm_a");
    check(a != nullptr, "jamba A_log -> ssm_a present");
    if (a != nullptr) {
        const std::vector<float> data = read_f32(*a);
        check(data.size() == 8 && data[0] == -1.0f && data[7] == -1.0f, "jamba A_log -exp transform");
    }
    check(file.find_tensor("blk.0.ffn_gate.weight") != nullptr, "jamba non-MoE dense gate");
    const auto * gate_exps = file.find_tensor("blk.1.ffn_gate_exps.weight");
    check(gate_exps != nullptr && gate_exps->dimensions == std::vector<uint64_t>({ 4, 8, 2 }), "jamba experts stacked");
    check(file.find_tensor("blk.0.ssm_in.weight") != nullptr, "jamba ssm_in");
    check(file.find_tensor("blk.1.attn_q.weight") != nullptr, "jamba attn_q");
}

void test_cohere2() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"Cohere2ForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
        "\"logit_scale\":1.5,\"sliding_window\":4096,\"rotary_pct\":0.5,\"tie_word_embeddings\":true}";
    std::vector<FixtureTensor> tensors = llama_like_tensors();
    tensors.push_back({ "model.layers.0.self_attn.q_proj.bias", { 8 }, std::vector<float>(8, 0.0f) });
    tensors.push_back({ "model.layers.0.self_attn.k_proj.bias", { 4 }, std::vector<float>(4, 0.0f) });
    const auto dir = make_fixture_dir("fixture_cohere2", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_cohere2.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "cohere2"), "cohere2 arch");
    check(meta_is_f32(file, "cohere2.logit_scale", 1.5f), "cohere2 logit_scale");
    check(meta_is_u32(file, "cohere2.attention.sliding_window", 4096), "cohere2 sliding_window");
    check(meta_is_u32(file, "cohere2.rope.dimension_count", 2), "cohere2 rope dimension count rotary_pct");
    check(meta_is_str(file, "cohere2.rope.scaling.type", "none"), "cohere2 rope scaling none");
    check(file.find_tensor("blk.0.attn_q.bias") == nullptr, "cohere2 zero q bias dropped");
    check(file.find_tensor("output.weight") == nullptr, "cohere2 tied lm_head dropped");
    bool q_bias_skipped = false;
    for (const std::string & s : report.skipped_tensors) {
        q_bias_skipped = q_bias_skipped || s == "model.layers.0.self_attn.q_proj.bias";
    }
    check(q_bias_skipped, "cohere2 zero bias recorded skipped");
}

void test_limite() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"LimiteForCausalLM\"],\"hidden_size\":4,\"intermediate_size\":8,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":1,\"num_key_value_heads\":1,\"head_dim\":4,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,"
        "\"pos_mode\":\"rope\",\"qk_norm\":\"rms_pre_rope\","
        "\"rope_style\":\"interleaved_pairs_odd_lane_sign_flip\",\"rope_per_layer\":false,"
        "\"rms_norm_has_weight\":false,\"rms_norm_eps_mode\":\"torch_finfo_default\","
        "\"mlp_type\":\"swiglu\",\"attn_gate_applied\":\"per_head_before_o_proj\","
        "\"ve_head_slice\":\"first_num_key_value_heads\",\"ve_applied_before_qk_norm\":true,"
        "\"global_nope\":true,\"global_window\":-1,\"mudd_r_site\":\"resid\","
        "\"tie_word_embeddings\":true,\"final_softcap\":0.0,"
        "\"softcap_logits\":{\"kind\":\"sigmoid\",\"a\":1.0,\"b\":2.0,\"c\":3.0},"
        "\"rope_base_local\":10000.0,\"rope_n_pairs\":2,\"attention_softmax_scale\":0.5,"
        "\"attn_gate_scale\":2.0,\"sliding_window\":7,\"global_layers\":[0],"
        "\"xsa\":true,\"xsa_layers\":[0],\"xsa_normalize_eps\":0.00001,"
        "\"ve_dim\":2,\"ve_gate_scale\":3.0,"
        "\"mudd\":true,\"mudd_mlp\":true,\"mudd_taps\":1,\"mudd_tap_idx\":{\"0\":[0]},\"mudd_inter\":8}";
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 4 }, seq(100, 20) },
        { "lm_head.weight", { 5, 4 }, seq(1100, 20) },
        { "model.value_embeds.weight", { 5, 2 }, seq(100, 10) },
        { "model.layers.0.self_attn.qkv_scale", { 1 }, { 2.0f } },
        { "model.layers.0.self_attn.q_proj.weight", { 4, 4 }, seq(0, 16) },
        { "model.layers.0.self_attn.k_proj.weight", { 4, 4 }, seq(100, 16) },
        { "model.layers.0.self_attn.v_proj.weight", { 4, 4 }, seq(200, 16) },
        { "model.layers.0.self_attn.o_scale", { 1 }, { 3.0f } },
        { "model.layers.0.post_lambda_attn", { 1 }, { 0.5f } },
        { "model.layers.0.self_attn.o_proj.weight", { 4, 4 }, seq(300, 16) },
        { "model.layers.0.self_attn.attn_gate", { 1, 2 }, { 7.0f, 8.0f } },
        { "model.layers.0.self_attn.ve_gate", { 2, 2 }, { 9.0f, 10.0f, 11.0f, 12.0f } },
        { "model.layers.0.self_attn.xsa_alpha", { 1 }, { 0.0f } },
        { "model.layers.0.resid_lambda_attn", { 1 }, { 0.25f } },
        { "model.layers.0.resid_lambda_mlp", { 1 }, { 0.75f } },
        { "model.layers.0.post_lambda_mlp", { 1 }, { 4.0f } },
        { "model.layers.0.mlp.gate_proj.weight", { 8, 4 }, seq(500, 32) },
        { "model.layers.0.mlp.up_proj.weight", { 8, 4 }, seq(600, 32) },
        { "model.layers.0.mlp.down_proj.weight", { 4, 8 }, seq(400, 32) },
        { "model.mudd.dense1", { 2, 2 }, seq(1000, 4) },
        { "model.mudd.dense2", { 1, 1, 2 }, { 600.0f, 601.0f } },
        { "model.mudd.dense2_mlp", { 1, 1, 2 }, { 700.0f, 701.0f } },
        { "model.mudd.bias", { 1, 1 }, { 800.0f } },
        { "model.mudd.bias_mlp", { 1, 1 }, { 900.0f } },
    };
    const auto dir = make_fixture_dir("fixture_limite", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_limite.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "limite"), "limite arch");
    check(meta_is_u32(file, "limite.attention.key_length", 4), "limite key_length");
    check(meta_is_u32(file, "limite.rope.dimension_count", 4), "limite rope dimension count 2*n_pairs");
    check(meta_is_f32(file, "limite.rope.freq_base", 1.0e8f), "limite rope freq base pow");
    check(meta_is_f32(file, "limite.attention.scale", 0.5f), "limite attention scale");
    check(meta_is_f32(file, "limite.attention.xsa_epsilon", 1.0e-5f), "limite xsa epsilon");
    check(meta_is_u32(file, "limite.attention.sliding_window", 8), "limite sliding window +1");
    const auto * pattern = file.find_metadata("limite.attention.sliding_window_pattern");
    check(pattern != nullptr && pattern->array_value.size() == 1 && !pattern->array_value[0].bool_value,
          "limite sliding window pattern global layer false");
    const auto * cap = file.find_metadata("limite.final_logit_sigmoid_capping");
    check(cap != nullptr && cap->array_value.size() == 3 && cap->array_value[0].float_value == 1.0 &&
              cap->array_value[1].float_value == 2.0 && cap->array_value[2].float_value == 3.0,
          "limite final logit sigmoid capping array");
    check(meta_is_u32(file, "limite.mudd.tap_count", 1), "limite mudd tap count");
    const auto * taps = file.find_metadata("limite.mudd.tap_indices");
    check(taps != nullptr && taps->array_value.size() == 1 && taps->array_value[0].signed_value == 0,
          "limite mudd tap indices");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && rows_match(read_f32(*q), 4, 0, { 8.0f, 10.0f, 12.0f, 14.0f }),
          "limite q scaled + rope pair swap");
    const auto * o = file.find_tensor("blk.0.attn_output.weight");
    check(o != nullptr && rows_match(read_f32(*o), 4, 0, { 900.0f, 903.0f, 906.0f, 909.0f }),
          "limite o_proj scale folding");
    const auto * ve = file.find_tensor("value_embd.weight");
    check(ve != nullptr && rows_match(read_f32(*ve), 4, 0, { 300.0f, 303.0f, 0.0f, 0.0f }),
          "limite value_embd reshape/pad/scale");
    const auto * gate = file.find_tensor("blk.0.attn_gate.weight");
    check(gate != nullptr && rows_match(read_f32(*gate), 4, 0, { 7.0f, 8.0f, 0.0f, 0.0f }),
          "limite attn_gate pad cols");
    check(file.find_tensor("blk.0.attn_ve_gate.weight") != nullptr, "limite ve_gate present");
    check(file.find_tensor("blk.0.attn_xsa_alpha.weight") != nullptr, "limite xsa_alpha present");
    const auto * ra = file.find_tensor("blk.0.attn_resid_scale.weight");
    check(ra != nullptr && read_f32(*ra) == std::vector<float>({ 0.25f }), "limite attn resid scale");
    const auto * mu = file.find_tensor("blk.0.mudd_up.weight");
    check(mu != nullptr && read_f32(*mu) == std::vector<float>({ 600.0f, 601.0f, 700.0f, 701.0f }),
          "limite mudd_up concat");
    const auto * mb = file.find_tensor("blk.0.mudd_up.bias");
    check(mb != nullptr && read_f32(*mb) == std::vector<float>({ 800.0f, 900.0f }), "limite mudd_up bias concat");
    check(file.find_tensor("blk.0.mudd_down.weight") != nullptr, "limite mudd_down present");
    check(file.find_tensor("output.weight") == nullptr, "limite tied lm_head dropped");
}

// ---- checkpoint format adapters (extended): GPTQ synthetic checkpoint ----
// Hand-packed 4-bit GPTQ parts (qweight/qzeros/scales, contiguous groups of
// 4) for q_proj/gate_proj of a llama fixture; every other tensor plain F32.
// Expected wire values are the exact dequantized matrix (llama q rows
// permuted by the converter's existing transform).
struct RawPart {
    std::string name;
    std::vector<uint64_t> shape;
    std::string dtype;
    std::vector<uint8_t> bytes;
};

RawPart raw_part_f32(const std::string & name, std::vector<uint64_t> shape, const std::vector<float> & values) {
    RawPart t;
    t.name = name;
    t.shape = std::move(shape);
    t.dtype = "F32";
    t.bytes.resize(values.size() * sizeof(float));
    if (!values.empty())
        std::memcpy(t.bytes.data(), values.data(), t.bytes.size());
    return t;
}

RawPart raw_part_i32(const std::string & name, std::vector<uint64_t> shape, const std::vector<int32_t> & values) {
    RawPart t;
    t.name = name;
    t.shape = std::move(shape);
    t.dtype = "I32";
    t.bytes.resize(values.size() * sizeof(int32_t));
    if (!values.empty())
        std::memcpy(t.bytes.data(), values.data(), t.bytes.size());
    return t;
}

void write_raw_parts(const std::filesystem::path & path, const std::vector<RawPart> & tensors) {
    std::ostringstream header;
    header << "{";
    uint64_t offset = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto & t = tensors[i];
        if (i != 0)
            header << ",";
        header << "\"" << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
        for (size_t d = 0; d < t.shape.size(); ++d)
            header << (d == 0 ? "" : ",") << t.shape[d];
        header << "],\"data_offsets\":[" << offset << "," << (offset + t.bytes.size()) << "]}";
        offset += t.bytes.size();
    }
    header << "}";
    const std::string header_text = header.str();
    std::ofstream out(path, std::ios::binary);
    const uint64_t len = header_text.size();
    out.write(reinterpret_cast<const char *>(&len), sizeof(len));
    out << header_text;
    for (const auto & t : tensors) {
        if (!t.bytes.empty()) {
            out.write(reinterpret_cast<const char *>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
        }
    }
}

RawPart raw_part_u8(const std::string & name, std::vector<uint64_t> shape, const std::vector<uint8_t> & values) {
    RawPart t;
    t.name = name;
    t.shape = std::move(shape);
    t.dtype = "U8";
    t.bytes = values;
    return t;
}

std::vector<uint8_t> byte_seq(uint8_t start, size_t count) {
    std::vector<uint8_t> out(count);
    for (size_t i = 0; i < count; ++i)
        out[i] = static_cast<uint8_t>(start + i);
    return out;
}

void test_gpt_oss_mxfp4() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"GptOssForCausalLM\"],\"hidden_size\":4,\"intermediate_size\":4,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":1,\"num_key_value_heads\":1,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,\"sliding_window\":128}";
    const fs::path dir = "fixture_gpt_oss_mxfp4";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    write_text(dir / "config.json", config);
    write_common_tokenizer(dir);
    std::vector<RawPart> parts = {
        raw_part_f32("model.embed_tokens.weight", { 5, 4 }, seq(100, 20)),
        raw_part_f32("model.norm.weight", { 4 }, seq(50, 4)),
        raw_part_f32("lm_head.weight", { 5, 4 }, seq(1100, 20)),
        raw_part_f32("model.layers.0.input_layernorm.weight", { 4 }, seq(60, 4)),
        raw_part_f32("model.layers.0.post_attention_layernorm.weight", { 4 }, seq(70, 4)),
        raw_part_f32("model.layers.0.self_attn.q_proj.weight", { 4, 4 }, seq(0, 16)),
        raw_part_f32("model.layers.0.self_attn.k_proj.weight", { 4, 4 }, seq(200, 16)),
        raw_part_f32("model.layers.0.self_attn.v_proj.weight", { 4, 4 }, seq(300, 16)),
        raw_part_f32("model.layers.0.self_attn.o_proj.weight", { 4, 4 }, seq(400, 16)),
        raw_part_f32("model.layers.0.self_attn.sinks", { 1 }, { 0.5f }),
        raw_part_f32("model.layers.0.mlp.gate.weight", { 1, 4 }, seq(450, 4)),
        raw_part_f32("model.layers.0.mlp.experts.down_proj_bias", { 1, 4 }, seq(300, 4)),
        raw_part_f32("model.layers.0.mlp.experts.gate_up_proj_bias", { 1, 4 }, { 310.0f, 311.0f, 312.0f, 313.0f }),
        raw_part_u8("model.layers.0.mlp.experts.down_proj_blocks", { 1, 1, 1, 16 }, byte_seq(0x20, 16)),
        raw_part_u8("model.layers.0.mlp.experts.down_proj_scales", { 1, 1, 1 }, { 0xEE }),
        raw_part_u8("model.layers.0.mlp.experts.gate_up_proj_blocks", { 1, 2, 1, 16 },
                    [&] {
                        std::vector<uint8_t> v = byte_seq(0x10, 16);
                        auto u = byte_seq(0x30, 16);
                        v.insert(v.end(), u.begin(), u.end());
                        return v;
                    }()),
        raw_part_u8("model.layers.0.mlp.experts.gate_up_proj_scales", { 1, 2, 1 }, { 0xAA, 0xBB }),
    };
    write_raw_parts(dir / "model.safetensors", parts);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_gpt_oss_mxfp4.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "gpt-oss"), "gpt-oss arch");
    check(meta_is_u32(file, "gpt-oss.attention.sliding_window", 128), "gpt-oss sliding_window");
    check(meta_is_u32(file, "gpt-oss.expert_feed_forward_length", 4), "gpt-oss expert ff length");
    check(file.find_tensor("blk.0.attn_sinks.weight") != nullptr, "gpt-oss sinks mapped");
    const auto * down_bias = file.find_tensor("blk.0.ffn_down_exps.bias");
    check(down_bias != nullptr && rows_match(read_f32(*down_bias), 4, 0, seq(300, 4)), "gpt-oss down bias");
    const auto * gate_bias = file.find_tensor("blk.0.ffn_gate_exps.bias");
    check(gate_bias != nullptr && read_f32(*gate_bias) == std::vector<float>({ 310.0f, 312.0f }),
          "gpt-oss gate bias split");
    const auto * up_bias = file.find_tensor("blk.0.ffn_up_exps.bias");
    check(up_bias != nullptr && read_f32(*up_bias) == std::vector<float>({ 311.0f, 313.0f }), "gpt-oss up bias split");
    const auto * down = file.find_tensor("blk.0.ffn_down_exps.weight");
    check(down != nullptr && down->data_type == 39, "gpt-oss down MXFP4 wire type 39");
    if (down != nullptr) {
        check(down->dimensions == std::vector<uint64_t>({ 32, 1, 1 }), "gpt-oss down MXFP4 dims");
        const std::vector<uint8_t> expected = { 0xEE, 0x80, 0x22, 0x91, 0x22, 0xA2, 0x22, 0xB3, 0x22,
                                                0xC4, 0x22, 0xD5, 0x22, 0xE6, 0x22, 0xF7, 0x22 };
        check(down->bytes == expected, "gpt-oss down MXFP4 nibble repack bytes");
    }
    const auto * gate = file.find_tensor("blk.0.ffn_gate_exps.weight");
    check(gate != nullptr && gate->data_type == 39, "gpt-oss gate MXFP4 present");
    if (gate != nullptr) {
        const std::vector<uint8_t> expected = { 0xAA, 0x80, 0x11, 0x91, 0x11, 0xA2, 0x11, 0xB3, 0x11,
                                                0xC4, 0x11, 0xD5, 0x11, 0xE6, 0x11, 0xF7, 0x11 };
        check(gate->bytes == expected, "gpt-oss gate slice MXFP4 bytes");
    }
    const auto * up = file.find_tensor("blk.0.ffn_up_exps.weight");
    check(up != nullptr && up->data_type == 39, "gpt-oss up MXFP4 present");
    if (up != nullptr) {
        const std::vector<uint8_t> expected = { 0xBB, 128, 51,  145, 51,  162, 51,  179, 51,
                                                196,  51,  213, 51,  230, 51,  247, 51 };
        check(up->bytes == expected, "gpt-oss up slice MXFP4 bytes");
    }
}

void test_gpt_oss_dense() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"GptOssForCausalLM\"],\"hidden_size\":4,\"intermediate_size\":2,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":1,\"num_key_value_heads\":1,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,\"sliding_window\":128}";
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 4 }, seq(100, 20) },
        { "model.norm.weight", { 4 }, seq(50, 4) },
        { "lm_head.weight", { 5, 4 }, seq(1100, 20) },
        { "model.layers.0.input_layernorm.weight", { 4 }, seq(60, 4) },
        { "model.layers.0.post_attention_layernorm.weight", { 4 }, seq(70, 4) },
        { "model.layers.0.self_attn.q_proj.weight", { 4, 4 }, seq(0, 16) },
        { "model.layers.0.self_attn.k_proj.weight", { 4, 4 }, seq(200, 16) },
        { "model.layers.0.self_attn.v_proj.weight", { 4, 4 }, seq(300, 16) },
        { "model.layers.0.self_attn.o_proj.weight", { 4, 4 }, seq(400, 16) },
        { "model.layers.0.mlp.gate.weight", { 1, 4 }, seq(450, 4) },
        { "model.layers.0.mlp.experts.down_proj", { 1, 4, 2 }, seq(0, 8) },
        { "model.layers.0.mlp.experts.gate_up_proj", { 1, 4, 2 }, seq(100, 8) },
    };
    const auto dir = make_fixture_dir("fixture_gpt_oss_dense", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_gpt_oss_dense.gguf", report, file))
        return;
    const auto * down = file.find_tensor("blk.0.ffn_down_exps.weight");
    check(down != nullptr && down->data_type == 0, "gpt-oss dense down F32");
    if (down != nullptr) {
        check(rows_match(read_f32(*down), 4, 0, { 0.0f, 2.0f, 4.0f, 6.0f }), "gpt-oss dense down transpose rows");
    }
    const auto * gate = file.find_tensor("blk.0.ffn_gate_exps.weight");
    check(gate != nullptr && rows_match(read_f32(*gate), 4, 0, { 100.0f, 102.0f, 104.0f, 106.0f }),
          "gpt-oss dense gate transpose+split");
    const auto * up = file.find_tensor("blk.0.ffn_up_exps.weight");
    check(up != nullptr && rows_match(read_f32(*up), 4, 0, { 101.0f, 103.0f, 105.0f, 107.0f }),
          "gpt-oss dense up transpose+split");
}

void test_ergo() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"ErgoForCausalLM\"],\"hidden_size\":4,\"intermediate_size\":8,"
        "\"num_hidden_layers\":2,\"num_attention_heads\":1,\"num_key_value_heads\":1,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
        "\"first_dense_intermediate_size\":2,\"num_dense_blocks\":1,"
        "\"moe_intermediate_size\":2,\"shared_intermediate_size\":2,\"moe_routed_scaling_factor\":1.5,"
        "\"global_attention_every_n_layers\":2,\"sliding_window\":64}";
    const fs::path dir = "fixture_ergo";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    write_text(dir / "config.json", config);
    std::string spm;
    append_spm_piece(spm, "<unk>", 0.0f, 2);
    append_spm_piece(spm, "<bos>", 0.0f, 3);
    append_spm_piece(spm, "a", -1.0f, 1);
    append_spm_piece(spm, "b", -2.0f, 1);
    append_spm_piece(spm, "<eos>", 0.0f, 3);
    spm.push_back(static_cast<char>(0x1A));  // field 3 (normalizer_spec), LEN
    spm.push_back(static_cast<char>(2));     // inner length 2
    spm.push_back(static_cast<char>(0x18));  // inner field 3 (add_dummy_prefix), varint
    spm.push_back(static_cast<char>(0));     // false
    write_binary(dir / "tokenizer.model", spm);
    write_text(dir / "tokenizer_config.json", "{\"bos_token\":\"<bos>\",\"eos_token\":\"<eos>\"}");
    std::vector<RawPart> parts = {
        raw_part_f32("embed_tokens.weight", { 5, 4 }, seq(100, 20)),
        raw_part_f32("norm.weight", { 4 }, seq(50, 4)),
        raw_part_f32("lm_head.weight", { 5, 4 }, seq(1100, 20)),
        raw_part_f32("layers.0.input_layernorm.weight", { 4 }, seq(60, 4)),
        raw_part_f32("layers.0.ffn_norm.weight", { 4 }, seq(70, 4)),
        raw_part_f32("layers.0.post_attention_norm", { 4 }, seq(80, 4)),
        raw_part_f32("layers.0.post_attention_residual", { 4 }, { 0.0f, 0.0f, 0.0f, 0.0f }),
        raw_part_f32("layers.0.post_ffn_norm", { 4 }, seq(90, 4)),
        raw_part_f32("layers.0.post_ffn_residual", { 4 }, { 0.0f, 0.0f, 0.0f, 0.0f }),
        raw_part_f32("layers.0.feed_forward.gate_kernel", { 4, 2 }, seq(0, 8)),
        raw_part_f32("layers.0.feed_forward.up", { 2, 4 }, seq(100, 8)),
        raw_part_f32("layers.0.feed_forward.down", { 4, 2 }, seq(200, 8)),
        raw_part_f32("layers.1.input_layernorm.weight", { 4 }, seq(160, 4)),
        raw_part_f32("layers.1.attention.wqkv.weight", { 12, 4 }, seq(0, 48)),
        raw_part_f32("layers.1.attention.wo.weight", { 4, 4 }, seq(300, 16)),
        raw_part_f32("layers.1.attention.q_norm.weight", { 4 }, seq(170, 4)),
        raw_part_f32("layers.1.attention.k_norm.weight", { 4 }, seq(180, 4)),
        raw_part_f32("layers.1.ffn_norm.weight", { 4 }, seq(190, 4)),
        raw_part_f32("layers.1.post_attention_norm", { 4 }, seq(200, 4)),
        raw_part_f32("layers.1.post_attention_residual", { 4 }, { 0.0f, 0.0f, 0.0f, 0.0f }),
        raw_part_f32("layers.1.post_ffn_norm", { 4 }, seq(210, 4)),
        raw_part_f32("layers.1.post_ffn_residual", { 4 }, { 0.0f, 0.0f, 0.0f, 0.0f }),
        raw_part_f32("layers.1.feed_forward.gate_kernel", { 4, 2 }, seq(400, 8)),
        raw_part_f32("layers.1.feed_forward.router_bias", { 2 }, seq(450, 2)),
        raw_part_u8("layers.1.feed_forward.up_proj", { 1, 2, 32 },
                    [&] {
                        std::vector<uint8_t> v = byte_seq(0, 32);
                        auto u = byte_seq(32, 32);
                        v.insert(v.end(), u.begin(), u.end());
                        return v;
                    }()),
        raw_part_u8("layers.1.feed_forward.up_proj_scale", { 1, 2, 2 }, { 200, 201, 202, 203 }),
        raw_part_u8("layers.1.feed_forward.down_proj", { 1, 2, 16 },
                    [&] {
                        std::vector<uint8_t> v = byte_seq(0, 16);
                        auto u = byte_seq(16, 16);
                        v.insert(v.end(), u.begin(), u.end());
                        return v;
                    }()),
        raw_part_u8("layers.1.feed_forward.down_proj_scale", { 1, 2, 1 }, { 210, 211 }),
        raw_part_f32("layers.1.feed_forward.shared_up_proj", { 4, 2 }, seq(500, 8)),
        raw_part_f32("layers.1.feed_forward.shared_down_proj", { 2, 4 }, seq(600, 8)),
        raw_part_f32("layers.1.feed_forward.expert_output_norm.weight", { 4 }, seq(700, 4)),
        raw_part_f32("layers.1.feed_forward.shared_expert_output_norm.weight", { 4 }, seq(710, 4)),
    };
    write_raw_parts(dir / "model.safetensors", parts);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_ergo.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "ergo"), "ergo arch");
    check(meta_is_str(file, "tokenizer.ggml.model", "llama"), "ergo tokenizer model llama");
    check(meta_is_bool(file, "tokenizer.ggml.add_space_prefix", false), "ergo add_space_prefix from proto");
    check(meta_is_u32(file, "ergo.feed_forward_length", 2), "ergo feed_forward_length first_dense override");
    check(meta_is_u32(file, "ergo.leading_dense_block_count", 1), "ergo leading_dense_block_count");
    check(meta_is_u32(file, "ergo.expert_feed_forward_length", 2), "ergo expert ff length");
    check(meta_is_u32(file, "ergo.expert_shared_feed_forward_length", 2), "ergo shared ff length");
    check(meta_is_u32(file, "ergo.expert_shared_count", 1), "ergo shared count 1");
    check(meta_is_u32(file, "ergo.expert_gating_func", 2), "ergo gating sigmoid");
    check(meta_is_bool(file, "ergo.expert_weights_norm", true), "ergo weights norm true");
    check(meta_is_f32(file, "ergo.expert_weights_scale", 1.5f), "ergo weights scale");
    check(meta_is_u32(file, "ergo.attention.sliding_window", 64), "ergo sliding window");
    const auto * pattern = file.find_metadata("ergo.attention.sliding_window_pattern");
    check(pattern != nullptr && pattern->array_value.size() == 2 && pattern->array_value[0].bool_value &&
              !pattern->array_value[1].bool_value,
          "ergo sliding pattern [true,false]");
    check(meta_is_bool(file, "tokenizer.ggml.add_space_prefix", false), "ergo add_space_prefix false (proto)");
    const auto * gate_inp = file.find_tensor("blk.0.ffn_gate_inp.weight");
    check(gate_inp != nullptr && rows_match(read_f32(*gate_inp), 4, 0, { 0.0f, 2.0f, 4.0f, 6.0f }),
          "ergo gate_kernel transpose");
    const auto * post_norm = file.find_tensor("blk.0.post_attention_norm.weight");
    check(post_norm != nullptr && rows_match(read_f32(*post_norm), 4, 0, { 40.0f, 40.5f, 41.0f, 41.5f }),
          "ergo residual gate merged post norm (sigmoid 0.5 at w=0)");
    const auto * resid = file.find_tensor("blk.0.attn_resid_scale.weight");
    check(resid != nullptr && read_f32(*resid).size() == 4 && std::abs(read_f32(*resid)[0] - 0.8660254f) < 1e-6f &&
              std::abs(read_f32(*resid)[3] - 0.8660254f) < 1e-6f,
          "ergo attn resid scale sqrt(1.5)*exp(-0.5*log2)");
    check(file.find_tensor("blk.1.ffn_post_norm.weight") == nullptr, "ergo ffn post norm wire name is post_ffw_norm");
    check(file.find_tensor("blk.1.post_ffw_norm.weight") != nullptr, "ergo ffn post norm present");
    check(file.find_tensor("blk.1.exp_probs_b.bias") != nullptr, "ergo router_bias -> exp_probs_b.bias");
    check(file.find_tensor("blk.1.attn_qkv.weight") != nullptr, "ergo fused wqkv");
    check(file.find_tensor("blk.1.attn_q_norm.weight") != nullptr, "ergo q_norm");
    const auto * up_exps = file.find_tensor("blk.1.ffn_up_exps.weight");
    check(up_exps != nullptr && up_exps->data_type == 39, "ergo up MXFP4 wire type 39");
    if (up_exps != nullptr) {
        check(up_exps->dimensions == std::vector<uint64_t>({ 64, 2, 1 }), "ergo up MXFP4 dims");
        const std::vector<uint8_t> expected_head = { 200, 128, 0,   145, 0,   162, 0,   179, 0,   196, 0,   213,
                                                     0,   230, 0,   247, 0,   201, 128, 17,  145, 17,  162, 17,
                                                     179, 17,  196, 17,  213, 17,  230, 17,  247, 17 };
        bool head_ok = up_exps->bytes.size() >= expected_head.size();
        for (size_t i = 0; i < expected_head.size() && head_ok; ++i)
            head_ok = up_exps->bytes[i] == expected_head[i];
        check(head_ok, "ergo up MXFP4 repack bytes row0");
    }
    const auto * shexp = file.find_tensor("blk.1.ffn_up_shexp.weight");
    check(shexp != nullptr && rows_match(read_f32(*shexp), 4, 0, { 500.0f, 502.0f, 504.0f, 506.0f }),
          "ergo shared_up transpose");
    check(file.find_tensor("blk.1.ffn_post_exp_norm.weight") != nullptr, "ergo expert_output_norm mapped");
    check(file.find_tensor("blk.1.ffn_post_shexp_norm.weight") != nullptr, "ergo shared_expert_output_norm mapped");
}

void test_ergo_bf16() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"ErgoForCausalLM\"],\"hidden_size\":4,\"intermediate_size\":8,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":1,\"num_key_value_heads\":1,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
        "\"first_dense_intermediate_size\":2,\"num_dense_blocks\":0,"
        "\"moe_intermediate_size\":2,\"shared_intermediate_size\":2,\"moe_routed_scaling_factor\":1.5,"
        "\"global_attention_every_n_layers\":2,\"sliding_window\":64}";
    const fs::path dir = "fixture_ergo_bf16";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    write_text(dir / "config.json", config);
    std::string spm;
    append_spm_piece(spm, "<unk>", 0.0f, 2);
    append_spm_piece(spm, "<bos>", 0.0f, 3);
    append_spm_piece(spm, "a", -1.0f, 1);
    append_spm_piece(spm, "b", -2.0f, 1);
    append_spm_piece(spm, "<eos>", 0.0f, 3);
    write_binary(dir / "tokenizer.model", spm);
    write_text(dir / "tokenizer_config.json", "{\"bos_token\":\"<bos>\",\"eos_token\":\"<eos>\"}");
    std::vector<RawPart> parts = {
        raw_part_f32("embed_tokens.weight", { 5, 4 }, seq(100, 20)),
        raw_part_f32("norm.weight", { 4 }, seq(50, 4)),
        raw_part_f32("lm_head.weight", { 5, 4 }, seq(1100, 20)),
        raw_part_f32("layers.0.input_layernorm.weight", { 4 }, seq(60, 4)),
        raw_part_f32("layers.0.attention.wqkv.weight", { 12, 4 }, seq(0, 48)),
        raw_part_f32("layers.0.attention.wo.weight", { 4, 4 }, seq(300, 16)),
        raw_part_f32("layers.0.ffn_norm.weight", { 4 }, seq(70, 4)),
        raw_part_f32("layers.0.post_attention_norm", { 4 }, seq(80, 4)),
        raw_part_f32("layers.0.post_attention_residual", { 4 }, { 0.0f, 0.0f, 0.0f, 0.0f }),
        raw_part_f32("layers.0.post_ffn_norm", { 4 }, seq(90, 4)),
        raw_part_f32("layers.0.post_ffn_residual", { 4 }, { 0.0f, 0.0f, 0.0f, 0.0f }),
        raw_part_f32("layers.0.feed_forward.gate_kernel", { 4, 2 }, seq(400, 8)),
        raw_part_f32("layers.0.feed_forward.router_bias", { 2 }, seq(450, 2)),
        raw_part_f32("layers.0.feed_forward.up_proj", { 1, 2, 4 }, seq(0, 8)),
        raw_part_f32("layers.0.feed_forward.down_proj", { 1, 4, 2 }, seq(100, 8)),
        raw_part_f32("layers.0.feed_forward.shared_up_proj", { 4, 2 }, seq(500, 8)),
        raw_part_f32("layers.0.feed_forward.shared_down_proj", { 2, 4 }, seq(600, 8)),
        raw_part_f32("layers.0.feed_forward.expert_output_norm.weight", { 4 }, seq(700, 4)),
        raw_part_f32("layers.0.feed_forward.shared_expert_output_norm.weight", { 4 }, seq(710, 4)),
    };
    write_raw_parts(dir / "model.safetensors", parts);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_ergo_bf16.gguf", report, file))
        return;
    check(meta_is_bool(file, "tokenizer.ggml.add_space_prefix", true), "ergo BF16 no proto field defaults true");
    const auto * up = file.find_tensor("blk.0.ffn_up_exps.weight");
    check(up != nullptr && up->data_type == 0, "ergo BF16 up F32");
    if (up != nullptr) {
        check(rows_match(read_f32(*up), 2, 0, { 0.0f, 4.0f }) && rows_match(read_f32(*up), 2, 1, { 1.0f, 5.0f }),
              "ergo BF16 up_proj transpose(1,2)");
    }
    const auto * down = file.find_tensor("blk.0.ffn_down_exps.weight");
    check(down != nullptr && rows_match(read_f32(*down), 4, 0, { 100.0f, 102.0f, 104.0f, 106.0f }),
          "ergo BF16 down_proj transpose(1,2)");
}

void test_cohere2moe() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"Cohere2MoeForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":2,\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":4,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
        "\"logit_scale\":1.5,\"sliding_window\":4096,"
        "\"layer_types\":[\"sliding_attention\",\"full_attention\"],"
        "\"mlp_layer_types\":[\"dense\",\"sparse\"],\"num_experts\":2,\"num_shared_experts\":1,"
        "\"num_nextn_predict_layers\":1}";
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
        // layer 0: dense
        { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
        { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
        { "model.layers.0.self_attn.k_proj.weight", { 4, 8 }, seq(200, 32) },
        { "model.layers.0.self_attn.v_proj.weight", { 4, 8 }, seq(300, 32) },
        { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
        { "model.layers.0.mlp.gate_proj.weight", { 16, 8 }, seq(500, 128) },
        { "model.layers.0.mlp.down_proj.weight", { 8, 16 }, seq(600, 128) },
        { "model.layers.0.mlp.up_proj.weight", { 16, 8 }, seq(700, 128) },
        { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
        // layer 1: MoE + shared expert
        { "model.layers.1.input_layernorm.weight", { 8 }, seq(1800, 8) },
        { "model.layers.1.self_attn.q_proj.weight", { 8, 8 }, seq(1200, 64) },
        { "model.layers.1.self_attn.k_proj.weight", { 4, 8 }, seq(1300, 32) },
        { "model.layers.1.self_attn.v_proj.weight", { 4, 8 }, seq(1400, 32) },
        { "model.layers.1.self_attn.o_proj.weight", { 8, 8 }, seq(1500, 64) },
        { "model.layers.1.post_attention_layernorm.weight", { 8 }, seq(1900, 8) },
        { "model.layers.1.mlp.gate.weight", { 2, 8 }, seq(450, 16) },
        { "model.layers.1.mlp.experts.0.gate_proj.weight", { 16, 8 }, seq(2000, 128) },
        { "model.layers.1.mlp.experts.0.up_proj.weight", { 16, 8 }, seq(2100, 128) },
        { "model.layers.1.mlp.experts.0.down_proj.weight", { 8, 16 }, seq(2200, 128) },
        { "model.layers.1.mlp.experts.1.gate_proj.weight", { 16, 8 }, seq(2300, 128) },
        { "model.layers.1.mlp.experts.1.up_proj.weight", { 16, 8 }, seq(2400, 128) },
        { "model.layers.1.mlp.experts.1.down_proj.weight", { 8, 16 }, seq(2500, 128) },
        { "model.layers.1.mlp.shared_experts.gate_proj.weight", { 16, 8 }, seq(2600, 128) },
        { "model.layers.1.mlp.shared_experts.up_proj.weight", { 16, 8 }, seq(2700, 128) },
        { "model.layers.1.mlp.shared_experts.down_proj.weight", { 8, 16 }, seq(2800, 128) },
        // layer 2: MTP nextn block
        { "model.layers.2.input_layernorm.weight", { 8 }, seq(2900, 8) },
        { "model.layers.2.self_attn.q_proj.weight", { 8, 8 }, seq(3000, 64) },
        { "model.layers.2.self_attn.k_proj.weight", { 4, 8 }, seq(3100, 32) },
        { "model.layers.2.self_attn.v_proj.weight", { 4, 8 }, seq(3200, 32) },
        { "model.layers.2.self_attn.o_proj.weight", { 8, 8 }, seq(3300, 64) },
        { "model.layers.2.post_attention_layernorm.weight", { 8 }, seq(3400, 8) },
        { "model.layers.2.mlp.gate_proj.weight", { 16, 8 }, seq(3500, 128) },
        { "model.layers.2.mlp.down_proj.weight", { 8, 16 }, seq(3600, 128) },
        { "model.layers.2.mlp.up_proj.weight", { 16, 8 }, seq(3700, 128) },
        { "model.layers.2.eh_proj.weight", { 8, 8 }, seq(3800, 64) },
        { "model.layers.2.enorm.weight", { 8 }, seq(3900, 8) },
        { "model.layers.2.hnorm.weight", { 8 }, seq(3950, 8) },
        { "model.layers.2.shared_head.norm.weight", { 8 }, seq(3980, 8) },
    };
    const auto dir = make_fixture_dir("fixture_cohere2moe", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_cohere2moe.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "cohere2moe"), "cohere2moe arch");
    check(meta_is_u32(file, "cohere2moe.block_count", 3), "cohere2moe block_count includes nextn");
    check(meta_is_u32(file, "cohere2moe.nextn_predict_layers", 1), "cohere2moe nextn layers");
    check(meta_is_u32(file, "cohere2moe.leading_dense_block_count", 1),
          "cohere2moe leading dense from mlp_layer_types");
    check(meta_is_u32(file, "cohere2moe.expert_feed_forward_length", 16), "cohere2moe expert ff length");
    check(meta_is_u32(file, "cohere2moe.expert_shared_count", 1), "cohere2moe shared count");
    check(meta_is_u32(file, "cohere2moe.expert_shared_feed_forward_length", 16), "cohere2moe shared ff length");
    check(meta_is_bool(file, "cohere2moe.expert_weights_norm", false), "cohere2moe weights norm default false");
    check(meta_is_f32(file, "cohere2moe.logit_scale", 1.5f), "cohere2moe logit_scale");
    check(meta_is_u32(file, "cohere2moe.rope.dimension_count", 4), "cohere2moe rope dimension count head_dim");
    check(meta_is_str(file, "cohere2moe.rope.scaling.type", "none"), "cohere2moe rope scaling none");
    const auto * pattern = file.find_metadata("cohere2moe.attention.sliding_window_pattern");
    check(pattern != nullptr && pattern->array_value.size() == 2 && pattern->array_value[0].bool_value &&
              !pattern->array_value[1].bool_value,
          "cohere2moe sliding pattern");
    const auto * gate_exps = file.find_tensor("blk.1.ffn_gate_exps.weight");
    check(gate_exps != nullptr && gate_exps->dimensions == std::vector<uint64_t>({ 8, 16, 2 }),
          "cohere2moe experts stacked");
    check(file.find_tensor("blk.1.ffn_gate_shexp.weight") != nullptr, "cohere2moe shared gate present");
    check(file.find_tensor("blk.2.nextn.eh_proj.weight") != nullptr, "cohere2moe nextn eh_proj present");
    check(file.find_tensor("blk.2.nextn.shared_head_norm.weight") != nullptr,
          "cohere2moe nextn shared_head_norm present");
    check(file.find_tensor("blk.0.ffn_gate.weight") != nullptr, "cohere2moe dense layer0 gate present");
}

// Modern HF `glm` modeling (GAP-TEXT): model.* llama-style tensor names,
// separate q/k/v with biases, fused gate_up_proj MLP, on the chatglm wire.
void test_glm_new() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"GlmForCausalLM\"],\"model_type\":\"glm\","
        "\"hidden_size\":8,\"intermediate_size\":16,\"num_hidden_layers\":1,\"num_attention_heads\":2,"
        "\"num_key_value_heads\":1,\"head_dim\":4,\"vocab_size\":5,\"max_position_embeddings\":128,"
        "\"rms_norm_eps\":1e-6,\"attention_bias\":true,"
        "\"rope_parameters\":{\"rope_theta\":10000.0,\"partial_rotary_factor\":0.5}}";
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
        { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
        { "model.layers.0.self_attn.q_proj.bias", { 8 }, seq(1000, 8) },
        { "model.layers.0.self_attn.k_proj.weight", { 4, 8 }, seq(200, 32) },
        { "model.layers.0.self_attn.k_proj.bias", { 4 }, seq(1100, 4) },
        { "model.layers.0.self_attn.v_proj.weight", { 4, 8 }, seq(300, 32) },
        { "model.layers.0.self_attn.v_proj.bias", { 4 }, seq(1200, 4) },
        { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
        { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
        { "model.layers.0.mlp.gate_up_proj.weight", { 32, 8 }, seq(500, 256) },
        { "model.layers.0.mlp.down_proj.weight", { 8, 16 }, seq(600, 128) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
    };
    const fs::path dir = "fixture_glm_new";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    write_text(dir / "config.json", config);
    write_text(dir / "tokenizer.json",
               "{\"model\":{\"vocab\":{\"<unk>\":0,\"a\":1,\"b\":2,\"ab\":3,\"<eos>\":4},"
               "\"merges\":[[\"a\",\"b\"]]}}");
    write_text(dir / "tokenizer_config.json", "{\"bos_token\":\"<unk>\",\"eos_token\":\"<eos>\"}");
    write_safetensors(dir / "model.safetensors", tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_glm_new.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "chatglm"), "glm-new arch");
    check(report.architecture == "chatglm", "glm-new detected");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && read_f32(*q) == seq(0, 64), "glm-new q_proj passthrough");
    check(file.find_tensor("blk.0.attn_q.bias") != nullptr, "glm-new q bias mapped");
    check(file.find_tensor("blk.0.attn_k.weight") != nullptr, "glm-new k mapped");
    check(file.find_tensor("blk.0.attn_v.weight") != nullptr, "glm-new v mapped");
    check(file.find_tensor("blk.0.attn_output.weight") != nullptr, "glm-new o mapped");
    check(file.find_tensor("blk.0.attn_norm.weight") != nullptr, "glm-new input_layernorm");
    check(file.find_tensor("blk.0.ffn_norm.weight") != nullptr, "glm-new post_attention_layernorm");
    check(file.find_tensor("blk.0.ffn_up.weight") != nullptr, "glm-new gate_up_proj fused up");
    check(file.find_tensor("blk.0.ffn_down.weight") != nullptr, "glm-new down_proj");
    check(file.find_tensor("output_norm.weight") != nullptr, "glm-new model.norm");
    check(file.find_tensor("output.weight") != nullptr, "glm-new lm_head");
    check(meta_is_u32(file, "chatglm.context_length", 128), "glm-new context from max_position_embeddings");
    check(meta_is_f32(file, "chatglm.attention.layer_norm_rms_epsilon", 1e-6), "glm-new rms eps");
    check(meta_is_u32(file, "chatglm.rope.dimension_count", 2), "glm-new rope dim partial 0.5");
    check(meta_is_f32(file, "chatglm.rope.freq_base", 10000.0f), "glm-new rope theta");
}

// Bamba (GAP-TEXT): dense-MLP Mamba2/attention hybrid sharing the
// granitehybrid conversion (final_layernorm, pre_ff_layernorm,
// feed_forward.* dense MLP, layers_block_type recurrent pattern).
void test_bamba() {
    const std::string cfg =
        std::string("{\"architectures\":[\"BambaForCausalLM\"],\"model_type\":\"bamba\",") +
        "\"hidden_size\":8,\"intermediate_size\":16,\"num_hidden_layers\":2,\"num_attention_heads\":2,"
        "\"num_key_value_heads\":1,\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
        "\"tie_word_embeddings\":false,\"partial_rotary_factor\":0.5,"
        "\"layers_block_type\":[\"linear_attention\",\"full_attention\"],"
        "\"mamba_expand\":2,\"mamba_n_heads\":2,\"mamba_d_state\":2,\"mamba_d_conv\":4,\"mamba_n_groups\":1,"
        "\"mamba_conv_bias\":true,\"mamba_proj_bias\":false,\"attention_bias\":false,\"mlp_bias\":false}";
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.final_layernorm.weight", { 8 }, seq(9900, 8) },
        { "lm_head.weight", { 5, 8 }, seq(10000, 40) },
        { "model.layers.0.mamba.in_proj.weight", { 38, 8 }, seq(5000, 304) },
        { "model.layers.0.mamba.conv1d.weight", { 20, 1, 4 }, seq(6000, 80) },
        { "model.layers.0.mamba.conv1d.bias", { 20 }, seq(6100, 20) },
        { "model.layers.0.mamba.A_log", { 2 }, seq(6200, 2) },
        { "model.layers.0.mamba.D", { 2 }, seq(6300, 2) },
        { "model.layers.0.mamba.dt_bias", { 2 }, seq(6400, 2) },
        { "model.layers.0.mamba.norm.weight", { 16 }, seq(6500, 16) },
        { "model.layers.0.mamba.out_proj.weight", { 8, 16 }, seq(6600, 128) },
        { "model.layers.1.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
        { "model.layers.1.self_attn.k_proj.weight", { 4, 8 }, seq(200, 32) },
        { "model.layers.1.self_attn.v_proj.weight", { 4, 8 }, seq(300, 32) },
        { "model.layers.1.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
    };
    for (int il = 0; il < 2; ++il) {
        const std::string p = "model.layers." + std::to_string(il) + ".";
        tensors.push_back({ p + "input_layernorm.weight", { 8 }, seq(static_cast<float>(800 + il * 100), 8) });
        tensors.push_back({ p + "pre_ff_layernorm.weight", { 8 }, seq(static_cast<float>(1000 + il * 100), 8) });
        tensors.push_back(
            { p + "feed_forward.gate_proj.weight", { 16, 8 }, seq(static_cast<float>(1500 + il * 1000), 128) });
        tensors.push_back(
            { p + "feed_forward.up_proj.weight", { 16, 8 }, seq(static_cast<float>(1600 + il * 1000), 128) });
        tensors.push_back(
            { p + "feed_forward.down_proj.weight", { 8, 16 }, seq(static_cast<float>(1700 + il * 1000), 128) });
    }
    const auto dir = make_fixture_dir("fixture_bamba", cfg, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_bamba.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "granitehybrid"), "bamba wire arch");
    check(file.find_tensor("blk.0.ssm_in.weight") != nullptr, "bamba layer0 ssm_in");
    check(file.find_tensor("blk.0.ssm_conv1d.weight") != nullptr, "bamba layer0 conv1d");
    check(file.find_tensor("blk.0.attn_q.weight") == nullptr, "bamba layer0 has no attention");
    check(file.find_tensor("blk.1.ssm_in.weight") == nullptr, "bamba layer1 has no mamba");
    const auto * q = file.find_tensor("blk.1.attn_q.weight");
    check(q != nullptr && rows_match(read_f32(*q), 8, 1, seq(16, 8)), "bamba q permuted (granite layout)");
    check(file.find_tensor("blk.0.ffn_gate.weight") != nullptr, "bamba dense gate");
    check(file.find_tensor("blk.0.ffn_up.weight") != nullptr, "bamba dense up");
    check(file.find_tensor("blk.0.ffn_down.weight") != nullptr, "bamba dense down");
    check(file.find_tensor("blk.0.ffn_gate_inp.weight") == nullptr, "bamba dense (no router)");
    check(file.find_tensor("blk.0.ffn_norm.weight") != nullptr, "bamba pre_ff_layernorm -> ffn_norm (L0)");
    check(file.find_tensor("blk.1.ffn_norm.weight") != nullptr, "bamba pre_ff_layernorm -> ffn_norm (L1)");
    check(file.find_tensor("output_norm.weight") != nullptr, "bamba final_layernorm -> output_norm");
    check(file.find_tensor("output.weight") != nullptr, "bamba lm_head (untied)");
    const auto * rec = file.find_metadata("granitehybrid.attention.recurrent_layers");
    check(rec != nullptr && rec->array_value.size() == 2 && rec->array_value[0].as_unsigned().value_or(99) == 1 &&
              rec->array_value[1].as_unsigned().value_or(99) == 0,
          "bamba recurrent_layers from layers_block_type");
    check(meta_is_u32(file, "granitehybrid.ssm.inner_size", 16), "bamba ssm inner size");
}

void test_chatglm() {
    namespace fs = std::filesystem;
    auto chatglm_tensors = [] {
        return std::vector<FixtureTensor>{
            { "transformer.embedding.word_embeddings.weight", { 5, 8 }, seq(100, 40) },
            { "transformer.final_layer_norm.weight", { 8 }, seq(1000, 8) },
            { "transformer.output_layer.weight", { 5, 8 }, seq(1100, 40) },
            { "transformer.encoder.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
            { "transformer.encoder.layers.0.attention.query_key_value.weight", { 16, 8 }, seq(0, 128) },
            { "transformer.encoder.layers.0.attention.dense.weight", { 8, 8 }, seq(400, 64) },
            { "transformer.encoder.layers.0.attention.rotary_pos_emb.inv_freq", { 2 }, seq(2000, 2) },
            { "transformer.encoder.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
            { "transformer.encoder.layers.0.mlp.dense_h_to_4h.weight", { 16, 8 }, seq(500, 128) },
            { "transformer.encoder.layers.0.mlp.dense_4h_to_h.weight", { 8, 16 }, seq(600, 128) },
        };
    };
    // Non-chatglm3 branch (GPT2 vocab + added-vocab specials).
    {
        const std::string config =
            "{\"architectures\":[\"GlmForCausalLM\"],\"_name_or_path\":\"zai-org/glm-4-9b-chat-hf\","
            "\"hidden_size\":8,\"num_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
            "\"vocab_size\":5,\"seq_length\":128,\"ffn_hidden_size\":16,\"layernorm_epsilon\":1e-5}";
        const fs::path dir = "fixture_chatglm";
        std::error_code ec;
        fs::remove_all(dir, ec);
        fs::create_directories(dir);
        write_text(dir / "config.json", config);
        write_text(dir / "tokenizer.json",
                   "{\"model\":{\"vocab\":{\"<unk>\":0,\"a\":1,\"b\":2,\"ab\":3,\"<eos>\":4},"
                   "\"merges\":[[\"a\",\"b\"]]},"
                   "\"added_tokens\":[{\"content\":\"<|endoftext|>\",\"id\":5,\"special\":true},"
                   "{\"content\":\"<|user|>\",\"id\":6,\"special\":true}]}");
        write_text(dir / "tokenizer_config.json", "{\"bos_token\":\"<unk>\",\"eos_token\":\"<eos>\"}");
        write_safetensors(dir / "model.safetensors", chatglm_tensors());
        quant::adapters::HfConversionReport report;
        quant::adapters::ModelWireFile file;
        if (convert_and_read(dir, "fixture_chatglm.gguf", report, file)) {
            check(meta_is_str(file, "general.architecture", "chatglm"), "chatglm arch");
            check(meta_is_str(file, "tokenizer.ggml.model", "gpt2"), "chatglm gpt2 tokenizer model");
            check(meta_is_u32(file, "chatglm.context_length", 128), "chatglm context seq_length");
            check(meta_is_u32(file, "chatglm.embedding_length", 8), "chatglm embedding length");
            check(meta_is_u32(file, "chatglm.feed_forward_length", 16), "chatglm ff length");
            check(meta_is_u32(file, "chatglm.attention.head_count", 2), "chatglm head count");
            check(meta_is_u32(file, "chatglm.attention.head_count_kv", 1), "chatglm kv head count");
            check(meta_is_u32(file, "chatglm.rope.dimension_count", 2), "chatglm rope dim partial 0.5");
            check(meta_is_f32(file, "chatglm.rope.freq_base", 10000.0f), "chatglm rope base");
            check(meta_is_bool(file, "tokenizer.ggml.add_bos_token", false), "chatglm add_bos false");
            check(meta_is_u32(file, "tokenizer.ggml.eos_token_id", 5), "chatglm eos override endoftext");
            check(meta_is_u32(file, "tokenizer.ggml.unknown_token_id", 5), "chatglm unk override endoftext");
            check(meta_is_u32(file, "tokenizer.ggml.eot_token_id", 6), "chatglm eot override user");
            check(file.find_tensor("blk.0.attn_qkv.weight") != nullptr, "chatglm fused qkv kept");
            check(file.find_tensor("token_embd.weight") != nullptr, "chatglm word_embeddings token_embd");
            bool inv_freq_skipped = false;
            for (const std::string & s : report.skipped_tensors) {
                inv_freq_skipped = inv_freq_skipped || s.find("rotary_pos_emb.inv_freq") != std::string::npos;
            }
            check(inv_freq_skipped, "chatglm rotary inv_freq dropped recorded");
        }
    }
    // chatglm3 branch (SPM vocab with pinned renames/scores/pre).
    {
        const std::string config =
            "{\"architectures\":[\"ChatGLMModel\"],\"_name_or_path\":\"THUDM/chatglm3-6b\","
            "\"hidden_size\":8,\"num_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
            "\"vocab_size\":5,\"seq_length\":128,\"ffn_hidden_size\":16,\"layernorm_epsilon\":1e-5,"
            "\"padded_vocab_size\":5}";
        const fs::path dir = "fixture_chatglm3";
        std::error_code ec;
        fs::remove_all(dir, ec);
        fs::create_directories(dir);
        write_text(dir / "config.json", config);
        std::string spm;
        append_spm_piece(spm, "x", 0.0f, 2);
        append_spm_piece(spm, "y", 0.0f, 3);
        append_spm_piece(spm, "a", -1.0f, 1);
        write_binary(dir / "tokenizer.model", spm);
        write_text(dir / "tokenizer_config.json", "{\"bos_token\":\"<unk>\",\"eos_token\":\"<eos>\"}");
        write_safetensors(dir / "model.safetensors", chatglm_tensors());
        quant::adapters::HfConversionReport report;
        quant::adapters::ModelWireFile file;
        if (convert_and_read(dir, "fixture_chatglm3.gguf", report, file)) {
            check(meta_is_str(file, "tokenizer.ggml.model", "llama"), "chatglm3 tokenizer model llama");
            check(meta_is_str(file, "tokenizer.ggml.pre", "chatglm-spm"), "chatglm3 tokenizer pre");
            const auto * toks = file.find_metadata("tokenizer.ggml.tokens");
            check(toks != nullptr && toks->array_value.size() == 5 && toks->array_value[0].string_value == "<unk>" &&
                      toks->array_value[1].string_value == "<bos>" && toks->array_value[2].string_value == "<eos>",
                  "chatglm3 id0/1/2 renamed specials");
            const auto * scores = file.find_metadata("tokenizer.ggml.scores");
            check(scores != nullptr && scores->array_value.size() == 5 && scores->array_value[3].float_value == 0.0 &&
                      scores->array_value[4].float_value == 0.0,
                  "chatglm3 beyond-sp scores zero");
        }
    }
}

void test_mamba() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"MambaForCausalLM\"],\"hidden_size\":4,\"intermediate_size\":8,"
        "\"num_hidden_layers\":1,\"vocab_size\":5,\"conv_kernel\":4,\"state_size\":16,"
        "\"time_step_rank\":1,\"layer_norm_epsilon\":1e-5}";
    std::vector<FixtureTensor> tensors = {
        { "backbone.embedding.weight", { 5, 4 }, seq(100, 20) },
        { "lm_head.weight", { 5, 4 }, seq(100, 20) },
        { "backbone.norm_f.weight", { 4 }, seq(50, 4) },
        { "backbone.layers.0.norm.weight", { 4 }, seq(60, 4) },
        { "backbone.layers.0.mixer.in_proj.weight", { 8, 4 }, seq(0, 32) },
        { "backbone.layers.0.mixer.conv1d.weight", { 8, 1, 4 }, seq(200, 32) },
        { "backbone.layers.0.mixer.x_proj.weight", { 8, 4 }, seq(300, 32) },
        { "backbone.layers.0.mixer.dt_proj.weight", { 8, 4 }, seq(400, 32) },
        { "backbone.layers.0.mixer.A_log", { 8 }, std::vector<float>(8, 0.0f) },
        { "backbone.layers.0.mixer.D", { 8 }, seq(500, 8) },
        { "backbone.layers.0.mixer.out_proj.weight", { 4, 8 }, seq(600, 32) },
    };
    const auto dir = make_fixture_dir("fixture_mamba", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_mamba.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "mamba"), "mamba arch");
    check(meta_is_u32(file, "mamba.context_length", 1048576), "mamba context 2^20");
    check(meta_is_u32(file, "mamba.feed_forward_length", 0), "mamba ff length 0");
    check(meta_is_u32(file, "mamba.attention.head_count", 0), "mamba head count 0");
    check(meta_is_u32(file, "mamba.ssm.inner_size", 8), "mamba ssm inner");
    check(meta_is_u32(file, "mamba.ssm.time_step_rank", 1), "mamba dt rank");
    check(meta_is_bool(file, "mamba.ssm.dt_b_c_rms", false), "mamba dt_b_c_rms false");
    const auto * toks = file.find_metadata("tokenizer.ggml.tokens");
    check(toks != nullptr && toks->array_value.size() == 8, "mamba vocab padded to multiple of 8");
    const auto * conv = file.find_tensor("blk.0.ssm_conv1d.weight");
    check(conv != nullptr && conv->dimensions == std::vector<uint64_t>({ 4, 8 }), "mamba conv1d squeezed");
    const auto * a = file.find_tensor("blk.0.ssm_a");
    check(a != nullptr && read_f32(*a).size() == 8 && read_f32(*a)[0] == -1.0f, "mamba A_log -exp");
    check(file.find_tensor("output.weight") == nullptr, "mamba tied output dropped");
    bool lm_skipped = false;
    for (const std::string & s : report.skipped_tensors) {
        lm_skipped = lm_skipped || s == "lm_head.weight";
    }
    check(lm_skipped, "mamba tied lm_head recorded skipped");
}

void test_mamba2() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"Mamba2ForCausalLM\"],\"llm_config\":{\"hidden_size\":32,\"n_layer\":1,"
        "\"vocab_size\":5,\"conv_kernel\":4,\"state_size\":64,\"head_dim\":16,\"n_groups\":2,"
        "\"mamba_expand\":2,\"layer_norm_epsilon\":1e-5}}";
    std::vector<FixtureTensor> tensors = {
        { "backbone.embedding.weight", { 5, 32 }, seq(100, 160) },
        { "lm_head.weight", { 5, 32 }, seq(1100, 160) },
        { "backbone.norm_f.weight", { 32 }, seq(50, 32) },
        { "backbone.layers.0.norm.weight", { 32 }, seq(60, 32) },
        { "backbone.layers.0.mixer.in_proj.weight", { 64, 32 }, seq(0, 2048) },
        { "backbone.layers.0.mixer.conv1d.weight", { 64, 1, 4 }, seq(200, 256) },
        { "backbone.layers.0.mixer.dt_proj.bias", { 32 }, seq(300, 32) },
        { "backbone.layers.0.mixer.dt_proj.weight", { 64, 32 }, seq(400, 2048) },
        { "backbone.layers.0.mixer.A_log", { 64 }, std::vector<float>(64, 0.0f) },
        { "backbone.layers.0.mixer.D", { 64 }, seq(500, 64) },
        { "backbone.layers.0.mixer.norm.weight", { 64 }, seq(600, 64) },
        { "backbone.layers.0.mixer.out_proj.weight", { 32, 64 }, seq(700, 2048) },
    };
    const auto dir = make_fixture_dir("fixture_mamba2", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_mamba2.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "mamba2"), "mamba2 arch");
    check(meta_is_u32(file, "mamba2.embedding_length", 32), "mamba2 embedding from llm_config");
    check(meta_is_u32(file, "mamba2.ssm.inner_size", 64), "mamba2 inner expand*d_model");
    check(meta_is_u32(file, "mamba2.ssm.state_size", 64), "mamba2 state size");
    check(meta_is_u32(file, "mamba2.ssm.time_step_rank", 4), "mamba2 dt rank inner/head_dim");
    check(meta_is_u32(file, "mamba2.ssm.group_count", 2), "mamba2 group count");
    const auto * a = file.find_tensor("blk.0.ssm_a");
    check(a != nullptr && a->dimensions == std::vector<uint64_t>({ 1, 64 }), "mamba2 A unsqueezed");
    const auto * norm = file.find_tensor("blk.0.ssm_norm.weight");
    check(norm != nullptr && norm->dimensions == std::vector<uint64_t>({ 32, 2 }), "mamba2 norm reshaped per group");
    const auto * dtb = file.find_tensor("blk.0.ssm_dt.bias");
    check(dtb != nullptr, "mamba2 dt_bias renamed dt_proj.bias mapped");
}

void test_falcon_h1() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"FalconH1ForCausalLM\"],\"hidden_size\":4,\"intermediate_size\":8,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":1,\"num_key_value_heads\":1,\"head_dim\":4,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,\"hidden_act\":\"silu\","
        "\"rope_theta\":10000.0,"
        "\"mamba\":{\"n_groups\":1,\"d_ssm\":8,\"d_state\":16,\"d_head\":4,\"d_conv\":4},"
        "\"attention_in_multiplier\":2.0,\"attention_out_multiplier\":3.0,"
        "\"key_multiplier\":0.5,\"ssm_in_multiplier\":2.0,\"ssm_out_multiplier\":0.5,"
        "\"mlp_multipliers\":[2.0,3.0],\"ssm_multipliers\":[1.0,2.0,3.0,4.0,5.0],"
        "\"lm_head_multiplier\":2.0,\"embedding_multiplier\":0.5}";
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 4 }, seq(100, 20) },
        { "model.norm.weight", { 4 }, seq(50, 4) },
        { "lm_head.weight", { 5, 4 }, seq(1100, 20) },
        { "model.layers.0.input_layernorm.weight", { 4 }, seq(60, 4) },
        { "model.layers.0.self_attn.q_proj.weight", { 4, 4 }, seq(0, 16) },
        { "model.layers.0.self_attn.k_proj.weight", { 4, 4 }, seq(200, 16) },
        { "model.layers.0.self_attn.v_proj.weight", { 4, 4 }, seq(300, 16) },
        { "model.layers.0.self_attn.o_proj.weight", { 4, 4 }, seq(400, 16) },
        { "model.layers.0.mamba.in_proj.weight", { 40, 4 }, seq(0, 160) },
        { "model.layers.0.mamba.conv1d.weight", { 8, 1, 4 }, seq(200, 32) },
        { "model.layers.0.mamba.dt_proj.weight", { 8, 4 }, seq(300, 32) },
        { "model.layers.0.mamba.A_log", { 8 }, std::vector<float>(8, 0.0f) },
        { "model.layers.0.mamba.D", { 8 }, seq(500, 8) },
        { "model.layers.0.mamba.norm.weight", { 8 }, seq(600, 8) },
        { "model.layers.0.mamba.out_proj.weight", { 4, 8 }, seq(700, 32) },
        { "model.layers.0.pre_feedforward_layernorm.weight", { 4 }, seq(70, 4) },
        { "model.layers.0.mlp.gate_proj.weight", { 8, 4 }, seq(800, 32) },
        { "model.layers.0.mlp.up_proj.weight", { 8, 4 }, seq(900, 32) },
        { "model.layers.0.mlp.down_proj.weight", { 4, 8 }, seq(1000, 32) },
    };
    const auto dir = make_fixture_dir("fixture_falcon_h1", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_falcon_h1.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "falcon-h1"), "falcon-h1 arch");
    check(meta_is_u32(file, "falcon-h1.feed_forward_length", 8), "falcon-h1 ff length");
    check(meta_is_u32(file, "falcon-h1.attention.head_count", 1), "falcon-h1 head count");
    check(meta_is_u32(file, "falcon-h1.attention.key_length", 4), "falcon-h1 key length");
    check(meta_is_u32(file, "falcon-h1.ssm.inner_size", 8), "falcon-h1 ssm inner from mamba.d_ssm");
    check(meta_is_u32(file, "falcon-h1.ssm.time_step_rank", 2), "falcon-h1 dt rank inner/d_head");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && rows_match(read_f32(*q), 4, 0, { 0.0f, 2.0f, 4.0f, 6.0f }), "falcon-h1 q scaled x2");
    const auto * k = file.find_tensor("blk.0.attn_k.weight");
    check(k != nullptr && rows_match(read_f32(*k), 4, 0, { 200.0f, 201.0f, 202.0f, 203.0f }),
          "falcon-h1 k scaled x1 (key 0.5 * attn_in 2), permuted row0");
    const auto * gate = file.find_tensor("blk.0.ffn_gate.weight");
    check(gate != nullptr && rows_match(read_f32(*gate), 4, 0, { 1600.0f, 1602.0f, 1604.0f, 1606.0f }),
          "falcon-h1 gate scaled x2 (mlp_multipliers[0])");
    const auto * embd = file.find_tensor("token_embd.weight");
    check(embd != nullptr && rows_match(read_f32(*embd), 4, 0, { 50.0f, 50.5f, 51.0f, 51.5f }),
          "falcon-h1 embed scaled x0.5");
}

void test_step35() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"Step3p5ForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_attention_groups\":1,\"head_dim\":4,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
        "\"rope_theta\":[10000.0,5000.0],"
        "\"layer_types\":[\"sliding_attention\",\"full_attention\"],"
        "\"partial_rotary_factors\":[1.0,0.5],"
        "\"sliding_window\":128,\"moe_num_experts\":2,\"moe_top_k\":1,\"moe_intermediate_size\":16,"
        "\"share_expert_dim\":16,\"num_nextn_predict_layers\":1,\"moe_layers_enum\":\"1\","
        "\"moe_every_n_layer\":2,\"swiglu_limits\":[0.0,null]}";
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
        { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
        { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
        { "model.layers.0.self_attn.k_proj.weight", { 4, 8 }, seq(200, 32) },
        { "model.layers.0.self_attn.v_proj.weight", { 4, 8 }, seq(300, 32) },
        { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
        { "model.layers.0.self_attn.g_proj.weight", { 2, 8 }, seq(450, 16) },
        { "model.layers.0.self_attn.q_norm.weight", { 4 }, seq(1300, 4) },
        { "model.layers.0.self_attn.k_norm.weight", { 4 }, seq(1400, 4) },
        { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
        { "model.layers.0.moe.gate.weight", { 2, 8 }, seq(460, 16) },
        { "model.layers.0.moe.router_bias", { 2 }, seq(470, 2) },
        { "model.layers.0.moe.experts.0.gate_proj.weight", { 16, 8 }, seq(500, 128) },
        { "model.layers.0.moe.experts.0.up_proj.weight", { 16, 8 }, seq(700, 128) },
        { "model.layers.0.moe.experts.0.down_proj.weight", { 8, 16 }, seq(600, 128) },
        { "model.layers.0.moe.experts.1.gate_proj.weight", { 16, 8 }, seq(1500, 128) },
        { "model.layers.0.moe.experts.1.up_proj.weight", { 16, 8 }, seq(1700, 128) },
        { "model.layers.0.moe.experts.1.down_proj.weight", { 8, 16 }, seq(1600, 128) },
        { "model.layers.0.share_expert.gate_proj.weight", { 16, 8 }, seq(1800, 128) },
        { "model.layers.0.share_expert.up_proj.weight", { 16, 8 }, seq(1900, 128) },
        { "model.layers.0.share_expert.down_proj.weight", { 8, 16 }, seq(2000, 128) },
        { "model.layers.1.input_layernorm.weight", { 8 }, seq(2800, 8) },
        { "model.layers.1.self_attn.q_proj.weight", { 8, 8 }, seq(2100, 64) },
        { "model.layers.1.self_attn.k_proj.weight", { 4, 8 }, seq(2200, 32) },
        { "model.layers.1.self_attn.v_proj.weight", { 4, 8 }, seq(2300, 32) },
        { "model.layers.1.self_attn.o_proj.weight", { 8, 8 }, seq(2400, 64) },
        { "model.layers.1.post_attention_layernorm.weight", { 8 }, seq(2900, 8) },
        { "model.layers.1.moe.gate.weight", { 2, 8 }, seq(2500, 16) },
        { "model.layers.1.moe.experts.0.gate_proj.weight", { 16, 8 }, seq(3000, 128) },
        { "model.layers.1.moe.experts.0.up_proj.weight", { 16, 8 }, seq(3100, 128) },
        { "model.layers.1.moe.experts.0.down_proj.weight", { 8, 16 }, seq(3200, 128) },
        { "model.layers.1.moe.experts.1.gate_proj.weight", { 16, 8 }, seq(3300, 128) },
        { "model.layers.1.moe.experts.1.up_proj.weight", { 16, 8 }, seq(3400, 128) },
        { "model.layers.1.moe.experts.1.down_proj.weight", { 8, 16 }, seq(3500, 128) },
        { "model.layers.1.transformer.shared_head.output.weight", { 5, 8 }, seq(3600, 40) },
        { "model.layers.1.transformer.shared_head.norm.weight", { 8 }, seq(3700, 8) },
    };
    const auto dir = make_fixture_dir("fixture_step35", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_step35.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "step35"), "step35 arch");
    check(meta_is_u32(file, "step35.block_count", 2), "step35 block_count includes nextn");
    check(meta_is_u32(file, "step35.nextn_predict_layers", 1), "step35 nextn layers");
    check(meta_is_u32(file, "step35.leading_dense_block_count", 1), "step35 leading dense from moe_layers_enum");
    check(meta_is_u32(file, "step35.moe_every_n_layers", 2), "step35 moe every n");
    check(meta_is_f32(file, "step35.rope.freq_base", 10000.0f), "step35 rope base list[0]");
    check(meta_is_f32(file, "step35.rope.freq_base_swa", 5000.0f), "step35 rope base swa list[1]");
    const auto * heads = file.find_metadata("step35.attention.head_count");
    check(heads != nullptr && heads->array_value.size() == 2 && heads->array_value[0].unsigned_value == 2 &&
              heads->array_value[1].unsigned_value == 2,
          "step35 per-layer head array");
    const auto * clamp = file.find_metadata("step35.swiglu_clamp_exp");
    check(clamp != nullptr && clamp->array_value.size() == 2 && clamp->array_value[1].float_value == 0.0f,
          "step35 swiglu clamp padded");
    const auto * in_norm = file.find_tensor("blk.0.attn_norm.weight");
    check(in_norm != nullptr && read_f32(*in_norm)[0] == 801.0f, "step35 norm+1 shift");
    check(file.find_tensor("blk.0.attn_gate.weight") != nullptr, "step35 attn_gate present");
    check(file.find_tensor("blk.0.exp_probs_b.bias") != nullptr, "step35 router_bias -> exp_probs_b.bias");
    check(file.find_tensor("blk.0.ffn_gate_shexp.weight") != nullptr, "step35 shared gate present");
    const auto * gate_exps = file.find_tensor("blk.0.ffn_gate_exps.weight");
    check(gate_exps != nullptr && gate_exps->dimensions == std::vector<uint64_t>({ 8, 16, 2 }),
          "step35 experts stacked");
    check(file.find_tensor("blk.1.nextn.shared_head_head.weight") != nullptr, "step35 nextn shared head");
    check(file.find_tensor("blk.1.nextn.shared_head_norm.weight") != nullptr, "step35 nextn shared norm");
    check(file.find_tensor("blk.1.ffn_gate_inp.weight") != nullptr, "step35 nextn gate_inp present");
}

void test_deepseek() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"DeepseekForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
        "\"first_k_dense_replace\":1,\"moe_intermediate_size\":16,\"n_routed_experts\":2,"
        "\"n_shared_experts\":1,\"moe_top_k\":1}";
    std::vector<FixtureTensor> tensors = llama_like_tensors();
    tensors.push_back({ "model.layers.0.mlp.gate.weight", { 2, 8 }, seq(450, 16) });
    tensors.push_back({ "model.layers.0.mlp.shared_experts.gate_proj.weight", { 16, 8 }, seq(2500, 128) });
    tensors.push_back({ "model.layers.0.mlp.shared_experts.up_proj.weight", { 16, 8 }, seq(2700, 128) });
    tensors.push_back({ "model.layers.0.mlp.shared_experts.down_proj.weight", { 8, 16 }, seq(2600, 128) });
    tensors.push_back({ "model.layers.0.mlp.experts.0.gate_proj.weight", { 16, 8 }, seq(500, 128) });
    tensors.push_back({ "model.layers.0.mlp.experts.0.up_proj.weight", { 16, 8 }, seq(700, 128) });
    tensors.push_back({ "model.layers.0.mlp.experts.0.down_proj.weight", { 8, 16 }, seq(600, 128) });
    tensors.push_back({ "model.layers.0.mlp.experts.1.gate_proj.weight", { 16, 8 }, seq(1500, 128) });
    tensors.push_back({ "model.layers.0.mlp.experts.1.up_proj.weight", { 16, 8 }, seq(1700, 128) });
    tensors.push_back({ "model.layers.0.mlp.experts.1.down_proj.weight", { 8, 16 }, seq(1600, 128) });
    const auto dir = make_fixture_dir("fixture_deepseek", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_deepseek.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "deepseek"), "deepseek arch");
    check(meta_is_u32(file, "deepseek.leading_dense_block_count", 1), "deepseek leading dense");
    check(meta_is_u32(file, "deepseek.expert_feed_forward_length", 16), "deepseek expert ff length");
    check(meta_is_f32(file, "deepseek.expert_weights_scale", 1.0f), "deepseek weights scale 1.0 pinned");
    check(meta_is_u32(file, "deepseek.expert_shared_count", 1), "deepseek shared count");
    check(meta_is_str(file, "deepseek.rope.scaling.type", "none"), "deepseek rope scaling none");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && rows_match(read_f32(*q), 8, 1, seq(16, 8)), "deepseek q permuted");
    const auto * gate_exps = file.find_tensor("blk.0.ffn_gate_exps.weight");
    check(gate_exps != nullptr && gate_exps->dimensions == std::vector<uint64_t>({ 8, 16, 2 }),
          "deepseek experts stacked");
    check(file.find_tensor("blk.0.ffn_gate_shexp.weight") != nullptr, "deepseek shared gate present");
}

void test_deepseek2() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"DeepseekV3ForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":2,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-6,"
        "\"q_lora_rank\":4,\"kv_lora_rank\":4,\"qk_rope_head_dim\":2,\"qk_nope_head_dim\":2,"
        "\"v_head_dim\":2,\"first_k_dense_replace\":1,\"moe_intermediate_size\":16,"
        "\"n_routed_experts\":2,\"n_shared_experts\":1,\"moe_top_k\":1,"
        "\"routed_scaling_factor\":2.5,\"norm_topk_prob\":true,\"tie_word_embeddings\":true}";
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
        { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
        { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
        { "model.layers.0.self_attn.q_a_proj.weight", { 8, 8 }, seq(0, 64) },
        { "model.layers.0.self_attn.q_b_proj.weight", { 8, 8 }, seq(100, 64) },
        { "model.layers.0.self_attn.kv_a_proj_with_mqa.weight", { 6, 8 }, seq(200, 48) },
        { "model.layers.0.self_attn.kv_b_proj.weight", { 8, 4 }, seq(0, 32) },
        { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
        { "model.layers.0.self_attn.q_a_layernorm.weight", { 8 }, seq(600, 8) },
        { "model.layers.0.self_attn.kv_a_layernorm.weight", { 8 }, seq(610, 8) },
        { "model.layers.0.mlp.gate.weight", { 2, 8 }, seq(450, 16) },
        { "model.layers.0.mlp.gate.e_score_correction", { 2 }, seq(470, 2) },
        { "model.layers.0.mlp.experts.0.gate_proj.weight", { 16, 8 }, seq(500, 128) },
        { "model.layers.0.mlp.experts.0.up_proj.weight", { 16, 8 }, seq(700, 128) },
        { "model.layers.0.mlp.experts.0.down_proj.weight", { 8, 16 }, seq(600, 128) },
        { "model.layers.0.mlp.experts.1.gate_proj.weight", { 16, 8 }, seq(1500, 128) },
        { "model.layers.0.mlp.experts.1.up_proj.weight", { 16, 8 }, seq(1700, 128) },
        { "model.layers.0.mlp.experts.1.down_proj.weight", { 8, 16 }, seq(1600, 128) },
        { "model.layers.0.mlp.shared_experts.gate_proj.weight", { 16, 8 }, seq(2500, 128) },
        { "model.layers.0.mlp.shared_experts.up_proj.weight", { 16, 8 }, seq(2700, 128) },
        { "model.layers.0.mlp.shared_experts.down_proj.weight", { 8, 16 }, seq(2600, 128) },
        { "model.layers.1.input_layernorm.weight", { 8 }, seq(1800, 8) },
    };
    const auto dir = make_fixture_dir("fixture_deepseek2", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_deepseek2.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "deepseek2"), "deepseek2 arch");
    check(meta_is_u32(file, "deepseek2.attention.head_count_kv", 1), "deepseek2 kv forced 1 (MQA)");
    check(meta_is_u32(file, "deepseek2.leading_dense_block_count", 1), "deepseek2 leading dense");
    check(meta_is_u32(file, "deepseek2.attention.q_lora_rank", 4), "deepseek2 q_lora");
    check(meta_is_u32(file, "deepseek2.attention.kv_lora_rank", 4), "deepseek2 kv_lora");
    check(meta_is_u32(file, "deepseek2.attention.key_length", 6), "deepseek2 key_length kv_lora+rope");
    check(meta_is_u32(file, "deepseek2.attention.value_length", 4), "deepseek2 value_length kv_lora");
    check(meta_is_u32(file, "deepseek2.attention.key_length_mla", 4), "deepseek2 key_length_mla nope+rope");
    check(meta_is_u32(file, "deepseek2.attention.value_length_mla", 2), "deepseek2 value_length_mla");
    check(meta_is_u32(file, "deepseek2.rope.dimension_count", 2), "deepseek2 rope dim");
    check(meta_is_u32(file, "deepseek2.expert_count", 2), "deepseek2 expert count");
    check(meta_is_f32(file, "deepseek2.expert_weights_scale", 2.5f), "deepseek2 weights scale");
    check(meta_is_bool(file, "deepseek2.expert_weights_norm", true), "deepseek2 weights norm");
    check(file.find_tensor("output.weight") == nullptr, "deepseek2 tied lm_head dropped");
    check(file.find_tensor("blk.0.exp_probs_b") != nullptr, "deepseek2 e_score_correction present");
    const auto * kb = file.find_tensor("blk.0.attn_k_b.weight");
    check(kb != nullptr && kb->dimensions == std::vector<uint64_t>({ 2, 4, 2 }), "deepseek2 k_b 3D transposed dims");
    if (kb != nullptr) {
        // kv_b rows [nope(0,1), v(2,3)] per head (n_kv=2, cols=4); k_b[h] = transpose of rows 0..1.
        const std::vector<float> d = read_f32(*kb);
        check(d.size() == 16 && d[0] == 0.0f && d[1] == 4.0f && d[2] == 1.0f && d[3] == 5.0f,
              "deepseek2 k_b transpose values");
    }
    const auto * vb = file.find_tensor("blk.0.attn_v_b.weight");
    check(vb != nullptr && rows_match(read_f32(*vb), 4, 0, { 8.0f, 9.0f, 10.0f, 11.0f }), "deepseek2 v_b split rows");
    const auto * gate_exps = file.find_tensor("blk.0.ffn_gate_exps.weight");
    check(gate_exps != nullptr && gate_exps->dimensions == std::vector<uint64_t>({ 8, 16, 2 }),
          "deepseek2 experts stacked");
    bool mtp_skipped = false;
    for (const std::string & s : report.skipped_tensors) {
        mtp_skipped = mtp_skipped || s == "model.layers.1.input_layernorm.weight";
    }
    check(mtp_skipped, "deepseek2 MTP layer dropped recorded");
}

void test_deepseek32() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"DeepseekV32ForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":2,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-6,"
        "\"q_lora_rank\":4,\"kv_lora_rank\":4,\"qk_rope_head_dim\":2,\"qk_nope_head_dim\":2,"
        "\"v_head_dim\":2,\"first_k_dense_replace\":0,\"moe_intermediate_size\":16,"
        "\"n_routed_experts\":1,\"n_shared_experts\":0,\"moe_top_k\":1,"
        "\"num_nextn_predict_layers\":1,"
        "\"index_n_heads\":4,\"index_head_dim\":128,\"index_topk\":2048}";
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
        { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
        { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
        { "model.layers.0.self_attn.q_a_proj.weight", { 8, 8 }, seq(0, 64) },
        { "model.layers.0.self_attn.q_b_proj.weight", { 8, 8 }, seq(100, 64) },
        { "model.layers.0.self_attn.kv_a_proj_with_mqa.weight", { 6, 8 }, seq(200, 48) },
        { "model.layers.0.self_attn.kv_b_proj.weight", { 8, 4 }, seq(0, 32) },
        { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
        { "model.layers.0.self_attn.q_a_layernorm.weight", { 8 }, seq(600, 8) },
        { "model.layers.0.self_attn.kv_a_layernorm.weight", { 8 }, seq(610, 8) },
        { "model.layers.0.self_attn.indexer.k_norm.weight", { 8 }, seq(620, 8) },
        { "model.layers.0.self_attn.indexer.weights_proj.weight", { 4, 8 }, seq(630, 32) },
        { "model.layers.0.self_attn.indexer.wk.weight", { 8, 8 }, seq(700, 64) },
        { "model.layers.0.self_attn.indexer.wq_b.weight", { 8, 8 }, seq(800, 64) },
        { "model.layers.0.mlp.gate.weight", { 1, 8 }, seq(450, 8) },
        { "model.layers.0.mlp.gate.e_score_correction_bias", { 1 }, { 0.5f } },
        { "model.layers.0.mlp.experts.0.gate_proj.weight", { 16, 8 }, seq(500, 128) },
        { "model.layers.0.mlp.experts.0.up_proj.weight", { 16, 8 }, seq(700, 128) },
        { "model.layers.0.mlp.experts.0.down_proj.weight", { 8, 16 }, seq(600, 128) },
        { "model.layers.1.input_layernorm.weight", { 8 }, seq(1800, 8) },
        { "model.layers.1.self_attn.q_a_proj.weight", { 8, 8 }, seq(1900, 64) },
        { "model.layers.1.self_attn.q_b_proj.weight", { 8, 8 }, seq(2000, 64) },
        { "model.layers.1.self_attn.kv_a_proj_with_mqa.weight", { 6, 8 }, seq(2100, 48) },
        { "model.layers.1.self_attn.kv_b_proj.weight", { 8, 4 }, seq(2200, 32) },
        { "model.layers.1.self_attn.o_proj.weight", { 8, 8 }, seq(2300, 64) },
        { "model.layers.1.post_attention_layernorm.weight", { 8 }, seq(2400, 8) },
        { "model.layers.1.mlp.gate.weight", { 1, 8 }, seq(2500, 8) },
        { "model.layers.1.mlp.experts.0.gate_proj.weight", { 16, 8 }, seq(2600, 128) },
        { "model.layers.1.mlp.experts.0.up_proj.weight", { 16, 8 }, seq(2700, 128) },
        { "model.layers.1.mlp.experts.0.down_proj.weight", { 8, 16 }, seq(2800, 128) },
        { "model.layers.1.eh_proj.weight", { 8, 8 }, seq(2900, 64) },
        { "model.layers.1.enorm.weight", { 8 }, seq(3000, 8) },
        { "model.layers.1.hnorm.weight", { 8 }, seq(3010, 8) },
        { "model.layers.1.shared_head.norm.weight", { 8 }, seq(3020, 8) },
    };
    const auto dir = make_fixture_dir("fixture_deepseek32", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_deepseek32.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "deepseek32"), "deepseek32 arch");
    check(meta_is_u32(file, "deepseek32.block_count", 2), "deepseek32 block_count includes nextn");
    check(meta_is_u32(file, "deepseek32.nextn_predict_layers", 1), "deepseek32 nextn layers");
    check(meta_is_u32(file, "deepseek32.attention.indexer.head_count", 4), "deepseek32 indexer heads");
    check(meta_is_u32(file, "deepseek32.attention.indexer.key_length", 128), "deepseek32 indexer key length");
    check(meta_is_u32(file, "deepseek32.attention.indexer.top_k", 2048), "deepseek32 indexer topk");
    check(file.find_tensor("blk.0.indexer.k_norm.weight") != nullptr, "deepseek32 indexer k_norm present");
    check(file.find_tensor("blk.0.indexer.proj.weight") != nullptr, "deepseek32 indexer proj present");
    check(file.find_tensor("blk.1.nextn.eh_proj.weight") != nullptr, "deepseek32 nextn eh_proj present");
    check(file.find_tensor("blk.1.nextn.shared_head_norm.weight") != nullptr, "deepseek32 nextn shared norm present");
    const auto * gate_exps = file.find_tensor("blk.1.ffn_gate_exps.weight");
    check(gate_exps != nullptr && gate_exps->dimensions == std::vector<uint64_t>({ 8, 16, 1 }),
          "deepseek32 nextn experts stacked");
}

void test_glm4() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"Glm4ForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
        "\"partial_rotary_factor\":0.5,\"rope_parameters\":{\"mrope_section\":[2,2,2,2]}}";
    const fs::path dir = "fixture_glm4";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    write_text(dir / "config.json", config);
    write_text(dir / "tokenizer.json",
               "{\"model\":{\"vocab\":{\"<unk>\":0,\"a\":1,\"b\":2,\"ab\":3,\"<eos>\":4},"
               "\"merges\":[[\"a\",\"b\"]]},"
               "\"added_tokens\":[{\"content\":\"[gMASK]\",\"id\":5,\"special\":true},"
               "{\"content\":\"<|user|>\",\"id\":6,\"special\":true},"
               "{\"content\":\"<|endoftext|>\",\"id\":7,\"special\":true},"
               "{\"content\":\"<|observation|>\",\"id\":8,\"special\":true}]}");
    write_text(dir / "tokenizer_config.json", "{\"bos_token\":\"<unk>\",\"eos_token\":\"<eos>\"}");
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
        { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
        { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
        { "model.layers.0.self_attn.k_proj.weight", { 4, 8 }, seq(200, 32) },
        { "model.layers.0.self_attn.v_proj.weight", { 4, 8 }, seq(300, 32) },
        { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
        { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
        { "model.layers.0.pre_feedforward_layernorm.weight", { 8 }, seq(910, 8) },
        { "model.layers.0.mlp.gate_proj.weight", { 16, 8 }, seq(500, 128) },
        { "model.layers.0.mlp.up_proj.weight", { 16, 8 }, seq(700, 128) },
        { "model.layers.0.mlp.down_proj.weight", { 8, 16 }, seq(600, 128) },
        { "model.layers.0.post_feedforward_layernorm.weight", { 8 }, seq(920, 8) },
    };
    write_safetensors(dir / "model.safetensors", tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_glm4.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "glm4"), "glm4 arch");
    check(meta_is_u32(file, "glm4.rope.dimension_count", 2), "glm4 partial rope dim");
    check(meta_is_u32(file, "tokenizer.ggml.bos_token_id", 5), "glm4 bos [gMASK]");
    check(meta_is_u32(file, "tokenizer.ggml.eot_token_id", 6), "glm4 eot <|user|>");
    check(meta_is_u32(file, "tokenizer.ggml.unknown_token_id", 7), "glm4 unk <|endoftext|>");
    check(meta_is_u32(file, "tokenizer.ggml.eom_token_id", 8), "glm4 eom <|observation|>");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    // head_dim=4, rotary_dim=2: rotary rows [0,1] -> evens then odds = identity on rotary part.
    check(q != nullptr && rows_match(read_f32(*q), 8, 0, seq(0, 8)) && rows_match(read_f32(*q), 8, 1, seq(8, 8)) &&
              rows_match(read_f32(*q), 8, 2, seq(16, 8)),
          "glm4 mrope neox permute (rotary_dim=2 identity)");
    check(file.find_tensor("blk.0.post_attention_norm.weight") != nullptr, "glm4 post attn norm");
    check(file.find_tensor("blk.0.post_ffw_norm.weight") != nullptr, "glm4 post ffn norm");
}

void test_glm4moe() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"Glm4MoeForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":4,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
        "\"partial_rotary_factor\":0.5,\"n_routed_experts\":2,\"moe_intermediate_size\":16,"
        "\"n_shared_experts\":1,\"first_k_dense_replace\":1,\"routed_scaling_factor\":2.5,"
        "\"norm_topk_prob\":true,\"num_nextn_predict_layers\":1}";
    std::vector<FixtureTensor> tensors = llama_like_tensors();
    tensors.push_back({ "model.layers.0.pre_feedforward_layernorm.weight", { 8 }, seq(910, 8) });
    tensors.push_back({ "model.layers.0.self_attn.q_norm.weight", { 4 }, seq(1300, 4) });
    tensors.push_back({ "model.layers.0.self_attn.k_norm.weight", { 4 }, seq(1400, 4) });
    tensors.push_back({ "model.layers.0.mlp.gate.weight", { 2, 8 }, seq(450, 16) });
    tensors.push_back({ "model.layers.0.mlp.experts.0.gate_proj.weight", { 16, 8 }, seq(500, 128) });
    tensors.push_back({ "model.layers.0.mlp.experts.0.up_proj.weight", { 16, 8 }, seq(700, 128) });
    tensors.push_back({ "model.layers.0.mlp.experts.0.down_proj.weight", { 8, 16 }, seq(600, 128) });
    tensors.push_back({ "model.layers.0.mlp.experts.1.gate_proj.weight", { 16, 8 }, seq(1500, 128) });
    tensors.push_back({ "model.layers.0.mlp.experts.1.up_proj.weight", { 16, 8 }, seq(1700, 128) });
    tensors.push_back({ "model.layers.0.mlp.experts.1.down_proj.weight", { 8, 16 }, seq(1600, 128) });
    tensors.push_back({ "model.layers.0.mlp.shared_experts.gate_proj.weight", { 16, 8 }, seq(2500, 128) });
    tensors.push_back({ "model.layers.0.mlp.shared_experts.up_proj.weight", { 16, 8 }, seq(2700, 128) });
    tensors.push_back({ "model.layers.0.mlp.shared_experts.down_proj.weight", { 8, 16 }, seq(2600, 128) });
    tensors.push_back({ "model.layers.1.eh_proj.weight", { 8, 8 }, seq(2900, 64) });
    const auto dir = make_fixture_dir("fixture_glm4moe", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_glm4moe.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "glm4moe"), "glm4moe arch");
    check(meta_is_u32(file, "glm4moe.block_count", 2), "glm4moe block_count includes nextn");
    check(meta_is_u32(file, "glm4moe.leading_dense_block_count", 1), "glm4moe leading dense");
    check(meta_is_u32(file, "glm4moe.expert_gating_func", 2), "glm4moe sigmoid gating");
    check(meta_is_f32(file, "glm4moe.expert_weights_scale", 2.5f), "glm4moe weights scale");
    check(meta_is_bool(file, "glm4moe.expert_weights_norm", true), "glm4moe weights norm");
    check(meta_is_u32(file, "glm4moe.rope.dimension_count", 2), "glm4moe partial rope dim");
    const auto * gate_exps = file.find_tensor("blk.0.ffn_gate_exps.weight");
    check(gate_exps != nullptr && gate_exps->dimensions == std::vector<uint64_t>({ 8, 16, 2 }),
          "glm4moe experts stacked");
    check(file.find_tensor("blk.0.ffn_gate_shexp.weight") != nullptr, "glm4moe shared gate present");
    check(file.find_tensor("blk.1.nextn.eh_proj.weight") != nullptr, "glm4moe nextn eh_proj present");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && rows_match(read_f32(*q), 8, 1, seq(8, 8)), "glm4moe q NOT permuted (Neox)");
}

void test_glm_dsa() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"GlmMoeDsaForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":2,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-6,"
        "\"q_lora_rank\":4,\"kv_lora_rank\":4,\"qk_rope_head_dim\":2,\"qk_nope_head_dim\":2,"
        "\"v_head_dim\":2,\"moe_intermediate_size\":16,\"n_routed_experts\":1,\"n_shared_experts\":0,"
        "\"moe_top_k\":1,\"num_nextn_predict_layers\":1,"
        "\"index_n_heads\":4,\"index_head_dim\":128,\"index_topk\":2048,"
        "\"indexer_types\":[\"full\",\"sparse\"]}";
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
        { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
        { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
        { "model.layers.0.self_attn.q_a_proj.weight", { 8, 8 }, seq(0, 64) },
        { "model.layers.0.self_attn.q_b_proj.weight", { 8, 8 }, seq(100, 64) },
        { "model.layers.0.self_attn.kv_a_proj_with_mqa.weight", { 6, 8 }, seq(200, 48) },
        { "model.layers.0.self_attn.kv_b_proj.weight", { 8, 4 }, seq(0, 32) },
        { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
        { "model.layers.0.self_attn.q_a_layernorm.weight", { 8 }, seq(600, 8) },
        { "model.layers.0.self_attn.kv_a_layernorm.weight", { 8 }, seq(610, 8) },
        { "model.layers.0.self_attn.indexer.k_norm.weight", { 8 }, seq(620, 8) },
        { "model.layers.0.self_attn.indexer.weights_proj.weight", { 4, 8 }, seq(630, 32) },
        { "model.layers.0.self_attn.indexer.wk.weight", { 8, 8 }, seq(700, 64) },
        { "model.layers.0.self_attn.indexer.wq_b.weight", { 8, 8 }, seq(800, 64) },
        { "model.layers.0.mlp.gate.weight", { 1, 8 }, seq(450, 8) },
        { "model.layers.0.mlp.experts.0.gate_proj.weight", { 16, 8 }, seq(500, 128) },
        { "model.layers.0.mlp.experts.0.up_proj.weight", { 16, 8 }, seq(700, 128) },
        { "model.layers.0.mlp.experts.0.down_proj.weight", { 8, 16 }, seq(600, 128) },
        { "model.layers.1.eh_proj.weight", { 8, 8 }, seq(2900, 64) },
    };
    const auto dir = make_fixture_dir("fixture_glm_dsa", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_glm_dsa.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "glm-dsa"), "glm-dsa arch");
    check(meta_is_u32(file, "glm-dsa.attention.indexer.head_count", 4), "glm-dsa indexer heads");
    check(meta_is_u32(file, "glm-dsa.attention.indexer.top_k", 2048), "glm-dsa indexer topk");
    const auto * types = file.find_metadata("glm-dsa.attention.indexer.types");
    check(types != nullptr && types->array_value.size() == 2 && types->array_value[0].bool_value &&
              !types->array_value[1].bool_value,
          "glm-dsa indexer types");
    check(meta_is_u32(file, "glm-dsa.block_count", 2), "glm-dsa block_count includes nextn");
    check(file.find_tensor("blk.0.indexer.k_norm.weight") != nullptr, "glm-dsa indexer k_norm present");
    check(file.find_tensor("blk.1.nextn.eh_proj.weight") != nullptr, "glm-dsa nextn eh_proj present");
    const auto * kb = file.find_tensor("blk.0.attn_k_b.weight");
    check(kb != nullptr && kb->dimensions == std::vector<uint64_t>({ 2, 4, 2 }), "glm-dsa k_b split dims");
}

void test_hunyuan() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"HunYuanDenseV1ForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":4,"
        "\"vocab_size\":5,\"max_position_embeddings\":32768,\"rms_norm_eps\":1e-5,"
        "\"rope_parameters\":{\"rope_type\":\"dynamic\",\"rope_theta\":10000.0,\"alpha\":50},"
        "\"tie_word_embeddings\":true}";
    std::vector<FixtureTensor> tensors = llama_like_tensors();
    tensors.push_back({ "model.layers.0.self_attn.query_layernorm.weight", { 4 }, seq(1300, 4) });
    tensors.push_back({ "model.layers.0.self_attn.key_layernorm.weight", { 4 }, seq(1400, 4) });
    const auto dir = make_fixture_dir("fixture_hunyuan", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_hunyuan.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "hunyuan-dense"), "hunyuan-dense arch");
    check(meta_is_u32(file, "hunyuan-dense.context_length", 262144), "hunyuan dynamic ctx 256k");
    check(meta_is_u32(file, "hunyuan-dense.rope.scaling.original_context_length", 262144), "hunyuan dynamic orig ctx");
    check(meta_is_str(file, "hunyuan-dense.rope.scaling.type", "none"), "hunyuan scaling none");
    check(file.find_metadata("hunyuan-dense.expert_count") == nullptr, "hunyuan-dense no expert count");
    check(file.find_tensor("output.weight") == nullptr, "hunyuan tied lm_head dropped");
    check(file.find_tensor("blk.0.attn_q_norm.weight") != nullptr, "hunyuan query_layernorm mapped");
}

void test_hunyuan_moe() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"HunYuanMoEV1ForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":4,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
        "\"moe_intermediate_size\":[16],\"moe_topk\":[1],\"num_local_experts\":2,\"num_shared_expert\":[1]}";
    std::vector<FixtureTensor> tensors = llama_like_tensors();
    tensors.erase(std::remove_if(tensors.begin(), tensors.end(),
                                 [](const FixtureTensor & t) { return t.name.find("mlp.") != std::string::npos; }),
                  tensors.end());
    tensors.push_back({ "model.layers.0.self_attn.query_layernorm.weight", { 4 }, seq(1300, 4) });
    tensors.push_back({ "model.layers.0.self_attn.key_layernorm.weight", { 4 }, seq(1400, 4) });
    tensors.push_back({ "model.layers.0.mlp.gate.wg.weight", { 2, 8 }, seq(450, 16) });
    tensors.push_back({ "model.layers.0.mlp.shared_mlp.gate_proj.weight", { 16, 8 }, seq(2500, 128) });
    tensors.push_back({ "model.layers.0.mlp.shared_mlp.up_proj.weight", { 16, 8 }, seq(2700, 128) });
    tensors.push_back({ "model.layers.0.mlp.shared_mlp.down_proj.weight", { 8, 16 }, seq(2600, 128) });
    tensors.push_back({ "model.layers.0.mlp.experts.0.gate_proj.weight", { 16, 8 }, seq(500, 128) });
    tensors.push_back({ "model.layers.0.mlp.experts.0.up_proj.weight", { 16, 8 }, seq(700, 128) });
    tensors.push_back({ "model.layers.0.mlp.experts.0.down_proj.weight", { 8, 16 }, seq(600, 128) });
    tensors.push_back({ "model.layers.0.mlp.experts.1.gate_proj.weight", { 16, 8 }, seq(1500, 128) });
    tensors.push_back({ "model.layers.0.mlp.experts.1.up_proj.weight", { 16, 8 }, seq(1700, 128) });
    tensors.push_back({ "model.layers.0.mlp.experts.1.down_proj.weight", { 8, 16 }, seq(1600, 128) });
    const auto dir = make_fixture_dir("fixture_hunyuan_moe", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_hunyuan_moe.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "hunyuan-moe"), "hunyuan-moe arch");
    check(meta_is_u32(file, "hunyuan-moe.expert_feed_forward_length", 16), "hunyuan-moe expert ff");
    check(meta_is_u32(file, "hunyuan-moe.expert_shared_feed_forward_length", 16), "hunyuan-moe shared ff");
    check(meta_is_u32(file, "hunyuan-moe.expert_shared_count", 1), "hunyuan-moe shared count");
    check(meta_is_u32(file, "hunyuan-moe.expert_used_count", 1), "hunyuan-moe used count");
    const auto * gate_exps = file.find_tensor("blk.0.ffn_gate_exps.weight");
    check(gate_exps != nullptr && gate_exps->dimensions == std::vector<uint64_t>({ 8, 16, 2 }),
          "hunyuan-moe experts stacked");
    check(file.find_tensor("blk.0.ffn_gate_shexp.weight") != nullptr, "hunyuan-moe shared gate present");
}

void test_minimax() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"MiniMaxText01ForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,\"rotary_dim\":4,"
        "\"num_local_experts\":2,"
        "\"layernorm_full_attention_alpha\":0.5,\"layernorm_linear_attention_alpha\":0.5,"
        "\"layernorm_mlp_alpha\":0.5,\"layernorm_full_attention_beta\":1.0,"
        "\"layernorm_linear_attention_beta\":1.0,\"layernorm_mlp_beta\":1.0}";
    std::vector<FixtureTensor> tensors;
    {
        std::vector<float> embd = seq(100, 40);
        embd.resize(6 * 8, 0.0f);  // vocab 5 from tokenizer + 1 zero row at id 5
        for (size_t i = 0; i < 40; ++i)
            embd[i] = 100.0f + static_cast<float>(i);
        tensors.push_back({ "model.embed_tokens.weight", { 6, 8 }, embd });
    }
    tensors.push_back({ "model.norm.weight", { 8 }, seq(1000, 8) });
    tensors.push_back({ "lm_head.weight", { 5, 8 }, seq(1100, 40) });
    tensors.push_back({ "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) });
    tensors.push_back({ "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) });
    tensors.push_back({ "model.layers.0.self_attn.k_proj.weight", { 4, 8 }, seq(200, 32) });
    tensors.push_back({ "model.layers.0.self_attn.v_proj.weight", { 4, 8 }, seq(300, 32) });
    tensors.push_back({ "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) });
    tensors.push_back({ "model.layers.0.self_attn.norm.weight", { 8 }, seq(810, 8) });
    tensors.push_back({ "model.layers.0.self_attn.output_gate.weight", { 1, 8 }, seq(820, 8) });
    tensors.push_back({ "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) });
    tensors.push_back({ "model.layers.0.block_sparse_moe.gate.weight", { 2, 8 }, seq(450, 16) });
    tensors.push_back({ "model.layers.0.block_sparse_moe.experts.0.w1.weight", { 16, 8 }, seq(500, 128) });
    tensors.push_back({ "model.layers.0.block_sparse_moe.experts.0.w3.weight", { 16, 8 }, seq(700, 128) });
    tensors.push_back({ "model.layers.0.block_sparse_moe.experts.0.w2.weight", { 8, 16 }, seq(600, 128) });
    tensors.push_back({ "model.layers.0.block_sparse_moe.experts.1.w1.weight", { 16, 8 }, seq(1500, 128) });
    tensors.push_back({ "model.layers.0.block_sparse_moe.experts.1.w3.weight", { 16, 8 }, seq(1700, 128) });
    tensors.push_back({ "model.layers.0.block_sparse_moe.experts.1.w2.weight", { 8, 16 }, seq(1600, 128) });
    const auto dir = make_fixture_dir("fixture_minimax01", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_minimax01.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "minimax-01"), "minimax-01 arch");
    check(meta_is_f32(file, "minimax-01.residual_scale", 0.5f), "minimax residual scale alpha");
    check(meta_is_u32(file, "minimax-01.rope.dimension_count", 4), "minimax rotary dim");
    const auto * supp = file.find_metadata("tokenizer.ggml.suppress_tokens");
    check(supp != nullptr && supp->array_value.size() == 1 && supp->array_value[0].unsigned_value == 5,
          "minimax suppress zero-embedding token 5");
    check(file.find_tensor("blk.0.attn_norm_2.weight") != nullptr, "minimax attn_norm_2 present");
    check(file.find_tensor("blk.0.attn_gate.weight") != nullptr, "minimax attn_gate present");
    const auto * gate_exps = file.find_tensor("blk.0.ffn_gate_exps.weight");
    check(gate_exps != nullptr && gate_exps->dimensions == std::vector<uint64_t>({ 8, 16, 2 }),
          "minimax experts stacked");

    const std::string config2 =
        "{\"architectures\":[\"MiniMaxM2ForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":4,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,\"rotary_dim\":4,"
        "\"num_local_experts\":2}";
    std::vector<FixtureTensor> tensors2 = llama_like_tensors();
    tensors2.push_back({ "model.layers.0.self_attn.q_norm.weight", { 4 }, seq(1300, 4) });
    tensors2.push_back({ "model.layers.0.self_attn.k_norm.weight", { 4 }, seq(1400, 4) });
    tensors2.push_back({ "model.layers.0.block_sparse_moe.gate.weight", { 2, 8 }, seq(450, 16) });
    tensors2.push_back({ "model.layers.0.block_sparse_moe.e_score_correction", { 2 }, seq(470, 2) });
    tensors2.push_back({ "model.layers.0.block_sparse_moe.experts.0.w1.weight", { 16, 8 }, seq(500, 128) });
    tensors2.push_back({ "model.layers.0.block_sparse_moe.experts.0.w3.weight", { 16, 8 }, seq(700, 128) });
    tensors2.push_back({ "model.layers.0.block_sparse_moe.experts.0.w2.weight", { 8, 16 }, seq(600, 128) });
    tensors2.push_back({ "model.layers.0.block_sparse_moe.experts.1.w1.weight", { 16, 8 }, seq(1500, 128) });
    tensors2.push_back({ "model.layers.0.block_sparse_moe.experts.1.w3.weight", { 16, 8 }, seq(1700, 128) });
    tensors2.push_back({ "model.layers.0.block_sparse_moe.experts.1.w2.weight", { 8, 16 }, seq(1600, 128) });
    const auto dir2 = make_fixture_dir("fixture_minimaxm2", config2, tensors2);
    quant::adapters::ModelWireFile file2;
    if (!convert_and_read(dir2, "fixture_minimaxm2.gguf", report, file2))
        return;
    check(meta_is_str(file2, "general.architecture", "minimax-m2"), "minimax-m2 arch");
    check(meta_is_u32(file2, "minimax-m2.expert_feed_forward_length", 16), "minimax-m2 expert ff");
    check(meta_is_u32(file2, "minimax-m2.rope.dimension_count", 4), "minimax-m2 rotary dim");
    check(file2.find_tensor("blk.0.exp_probs_b") != nullptr, "minimax-m2 e_score_correction present");
    const auto * gate2 = file2.find_tensor("blk.0.ffn_gate_exps.weight");
    check(gate2 != nullptr && gate2->dimensions == std::vector<uint64_t>({ 8, 16, 2 }), "minimax-m2 experts stacked");
}

void test_plamo() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"PlamoForCausalLM\"],\"hidden_size\":5120,\"intermediate_size\":16,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":40,\"num_key_value_heads\":5,"
        "\"vocab_size\":5,\"max_position_embeddings\":4096,\"rms_norm_eps\":1e-5}";
    const fs::path dir = "fixture_plamo";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    write_text(dir / "config.json", config);
    {
        std::string spm;
        append_spm_piece(spm, "<unk>", 0.0f, 2);
        append_spm_piece(spm, "<bos>", 0.0f, 3);
        append_spm_piece(spm, "a", -1.0f, 1);
        append_spm_piece(spm, "b", -2.0f, 1);
        append_spm_piece(spm, "<eos>", 0.0f, 3);
        write_binary(dir / "tokenizer.model", spm);
    }
    write_text(dir / "tokenizer_config.json", "{\"bos_token\":\"<bos>\",\"eos_token\":\"<eos>\"}");
    std::vector<float> qvals(5120ull * 5120ull, 0.0f);
    // mark (row 128, col 0) = 1 and (row 0, col 0) = 7 to probe shuffle
    qvals[static_cast<size_t>(128 * 5120)] = 1.0f;
    qvals[0] = 7.0f;
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 5120 }, seq(100, 25600) },
        { "model.norm.weight", { 5120 }, seq(50, 5120) },
        { "lm_head.weight", { 5, 5120 }, seq(1100, 25600) },
        { "model.layers.layers.0.norm.weight", { 5120 }, seq(60, 5120) },
        { "model.layers.layers.0.self_attn.q_proj.weight", { 5120, 5120 }, qvals },
        { "model.layers.layers.0.self_attn.k_proj.weight", { 640, 5120 }, seq(200, 640 * 5120) },
        { "model.layers.layers.0.self_attn.v_proj.weight", { 640, 5120 }, seq(300, 640 * 5120) },
        { "model.layers.layers.0.self_attn.o_proj.weight", { 5120, 5120 }, seq(400, 5120ull * 5120ull) },
        { "model.layers.layers.0.mlp.gate_proj.weight", { 16, 5120 }, seq(500, 16 * 5120) },
        { "model.layers.layers.0.mlp.up_proj.weight", { 16, 5120 }, seq(600, 16 * 5120) },
        { "model.layers.layers.0.mlp.down_proj.weight", { 5120, 16 }, seq(700, 5120 * 16) },
    };
    write_safetensors(dir / "model.safetensors", tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_plamo.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "plamo"), "plamo arch");
    check(meta_is_u32(file, "plamo.context_length", 4096), "plamo hardcoded context 4096");
    check(meta_is_u32(file, "plamo.attention.head_count_kv", 5), "plamo hardcoded kv 5");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr, "plamo q present");
    if (q != nullptr) {
        const std::vector<float> d = read_f32(*q);
        // src (q=0,g=1,r=0) row128 -> dst (g=1,q=0,r=0) row 1024; src (0,0) stays (0,0)
        check(d[0] == 7.0f && d[static_cast<size_t>(1024 * 5120)] == 1.0f, "plamo q shuffle probe");
    }
}

void test_plamo2() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"Plamo2ForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":2,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
        "\"vocab_size\":6,\"max_position_embeddings\":2048,\"rms_norm_eps\":1e-6,"
        "\"mamba_step\":2,\"mamba_enabled\":true,\"hidden_size_per_head\":4}";
    const fs::path dir = "fixture_plamo2";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    write_text(dir / "config.json", config);
    write_text(dir / "tokenizer.jsonl",
               "[\"<unk>\",0.0,\"UNKNOWN\"]\n[\"<bos>\",0.0,\"CONTROL\"]\n"
               "[\"a\",-1.0,\"NORMAL\"]\n[\"b\",-2.0,\"NORMAL\"]\n"
               "[\"<|plamo:op|>\",0.0,\"CONTROL\"]\n");
    write_text(dir / "tokenizer_config.json", "{\"tokenizer_class\":\"Plamo2Tokenizer\",\"bos_token\":\"<bos>\"}");
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 6, 8 }, seq(100, 48) },
        { "model.norm.weight", { 8 }, seq(50, 8) },
        { "lm_head.weight", { 6, 8 }, seq(1100, 48) },
        { "model.layers.layers.0.pre_mixer_norm.weight", { 8 }, seq(60, 8) },
        { "model.layers.layers.0.mixer.in_proj.weight", { 16, 8 }, seq(0, 128) },
        { "model.layers.layers.0.mixer.conv1d.weight", { 16, 1, 4 }, seq(200, 64) },
        { "model.layers.layers.0.mixer.bcdt_proj.weight", { 16, 8 }, seq(300, 128) },
        { "model.layers.layers.0.mixer.dt_proj.weight", { 16, 8 }, seq(400, 128) },
        { "model.layers.layers.0.mixer.dt_norm_weight", { 8 }, seq(410, 8) },
        { "model.layers.layers.0.mixer.A_log", { 8 }, std::vector<float>(8, 0.0f) },
        { "model.layers.layers.0.mixer.B_norm_weight", { 8 }, seq(420, 8) },
        { "model.layers.layers.0.mixer.C_norm_weight", { 8 }, seq(430, 8) },
        { "model.layers.layers.0.mixer.D", { 8 }, seq(440, 8) },
        { "model.layers.layers.0.mixer.out_proj.weight", { 8, 16 }, seq(500, 128) },
        { "model.layers.layers.0.post_mixer_norm.weight", { 8 }, seq(70, 8) },
        { "model.layers.layers.0.pre_mlp_norm.weight", { 8 }, seq(80, 8) },
        { "model.layers.layers.0.mlp.gate_up_proj.weight", { 32, 8 }, seq(600, 256) },
        { "model.layers.layers.0.mlp.down_proj.weight", { 8, 16 }, seq(700, 128) },
        { "model.layers.layers.0.post_mlp_norm.weight", { 8 }, seq(90, 8) },
        { "model.layers.layers.1.pre_mixer_norm.weight", { 8 }, { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f } },
        { "model.layers.layers.1.mixer.qkv_proj.weight", { 16, 8 }, seq(800, 128) },
        { "model.layers.layers.1.mixer.o_proj.weight", { 8, 8 }, seq(900, 64) },
        { "model.layers.layers.1.post_mixer_norm.weight", { 8 }, seq(170, 8) },
        { "model.layers.layers.1.pre_mlp_norm.weight", { 8 }, seq(180, 8) },
        { "model.layers.layers.1.mlp.gate_up_proj.weight", { 32, 8 }, seq(1000, 256) },
        { "model.layers.layers.1.mlp.down_proj.weight", { 8, 16 }, seq(1100, 128) },
        { "model.layers.layers.1.post_mlp_norm.weight", { 8 }, seq(190, 8) },
    };
    write_safetensors(dir / "model.safetensors", tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_plamo2.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "plamo2"), "plamo2 arch");
    check(meta_is_str(file, "tokenizer.ggml.model", "plamo2"), "plamo2 tokenizer model");
    check(meta_is_u32(file, "tokenizer.ggml.eot_token_id", 4), "plamo2 eot <|plamo:op|>");
    check(meta_is_bool(file, "tokenizer.ggml.add_space_prefix", false), "plamo2 add_space_prefix false");
    const auto * kv = file.find_metadata("plamo2.attention.head_count_kv");
    check(kv != nullptr && kv->array_value.size() == 2 && kv->array_value[0].unsigned_value == 0 &&
              kv->array_value[1].unsigned_value == 1,
          "plamo2 per-layer kv array [0,1]");
    check(meta_is_u32(file, "plamo2.ssm.group_count", 0), "plamo2 ssm group count 0 pinned");
    check(meta_is_u32(file, "plamo2.ssm.inner_size", 256), "plamo2 ssm inner heads*per_head");
    const auto * pre = file.find_tensor("blk.1.attn_norm.weight");
    check(pre != nullptr && read_f32(*pre)[0] == 1.0f, "plamo2 pre_mixer_norm +1 shift");
    const auto * post = file.find_tensor("blk.1.post_attention_norm.weight");
    check(post != nullptr, "plamo2 post_mixer_norm present");
    const auto * conv = file.find_tensor("blk.0.ssm_conv1d.weight");
    check(conv != nullptr && conv->dimensions == std::vector<uint64_t>({ 4, 16 }), "plamo2 conv1d squeezed");
    check(file.find_tensor("blk.0.attn_qkv.weight") == nullptr, "plamo2 layer0 has no attn_qkv (mamba)");
    check(file.find_tensor("blk.1.attn_qkv.weight") != nullptr, "plamo2 layer1 attn_qkv present");
}

void test_plamo3() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"Plamo3ForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
        "\"vocab_size\":6,\"max_position_embeddings\":8192,\"rms_norm_eps\":1e-5,"
        "\"rope_scaling_factor\":2.0,\"initial_context_length\":4096}";
    const fs::path dir = "fixture_plamo3";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    write_text(dir / "config.json", config);
    write_text(dir / "tokenizer.jsonl",
               "[\"<unk>\",0.0,\"UNKNOWN\"]\n[\"<bos>\",0.0,\"CONTROL\"]\n"
               "[\"<|plamo:begin_text|>\",0.0,\"NORMAL\"]\n[\"a\",-1.0,\"NORMAL\"]\n"
               "[\"<|plamo:tag|>\",0.0,\"CONTROL\"]\n");
    write_text(dir / "tokenizer_config.json", "{\"tokenizer_class\":\"Plamo3Tokenizer\"}");
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 6, 8 }, seq(100, 48) },
        { "model.norm.weight", { 8 }, seq(50, 8) },
        { "lm_head.weight", { 6, 8 }, seq(1100, 48) },
        { "model.layers.layers.0.pre_mixer_norm.weight", { 8 }, seq(60, 8) },
        { "model.layers.layers.0.mixer.qkv_proj.weight", { 16, 8 }, seq(0, 128) },
        { "model.layers.layers.0.mixer.o_proj.weight", { 8, 8 }, seq(200, 64) },
        { "model.layers.layers.0.mixer.q_norm.weight", { 4 }, seq(210, 4) },
        { "model.layers.layers.0.mixer.k_norm.weight", { 4 }, seq(220, 4) },
        { "model.layers.layers.0.post_mixer_norm.weight", { 8 }, seq(70, 8) },
        { "model.layers.layers.0.pre_mlp_norm.weight", { 8 }, seq(80, 8) },
        { "model.layers.layers.0.mlp.gate_up_proj.weight", { 32, 8 }, seq(300, 256) },
        { "model.layers.layers.0.mlp.down_proj.weight", { 8, 16 }, seq(400, 128) },
        { "model.layers.layers.0.post_mlp_norm.weight", { 8 }, seq(90, 8) },
    };
    write_safetensors(dir / "model.safetensors", tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_plamo3.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "plamo3"), "plamo3 arch");
    check(meta_is_str(file, "tokenizer.ggml.model", "plamo3"), "plamo3 tokenizer model");
    check(meta_is_u32(file, "tokenizer.ggml.eot_token_id", 4), "plamo3 eot <|plamo:tag|>");
    check(meta_is_str(file, "plamo3.rope.scaling.type", "yarn"), "plamo3 yarn from flat factor");
    check(meta_is_f32(file, "plamo3.rope.scaling.factor", 2.0f), "plamo3 rope factor");
    check(meta_is_u32(file, "plamo3.rope.scaling.original_context_length", 4096), "plamo3 orig ctx");
    check(meta_is_f32(file, "plamo3.rope.scaling.yarn_beta_fast", 32.0f), "plamo3 beta_fast pinned");
    const auto * qn = file.find_tensor("blk.0.attn_q_norm.weight");
    check(qn != nullptr && read_f32(*qn)[0] == 211.0f, "plamo3 q_norm +1 shift");
}

void test_mimo2() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"MiMoV2FlashForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":2,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
        "\"swa_num_key_value_heads\":1,\"head_dim\":4,\"swa_head_dim\":4,\"v_head_dim\":2,"
        "\"swa_v_head_dim\":2,\"swa_num_attention_heads\":2,\"topk_method\":\"noaux_tc\","
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
        "\"sliding_window\":128,\"hybrid_layer_pattern\":[1,0],"
        "\"moe_intermediate_size\":16,\"n_routed_experts\":2,\"layernorm_epsilon\":1e-5,"
        "\"partial_rotary_factor\":0.5,\"attention_value_scale\":0.25}";
    auto layer_tensors = [](uint64_t base, bool swa_layer) {
        (void) swa_layer;
        return std::vector<FixtureTensor>{
            { "model.layers." + std::to_string(base) + ".input_layernorm.weight", { 8 }, seq(800 + base * 100, 8) },
            { "model.layers." + std::to_string(base) + ".self_attn.qkv_proj.weight", { 14, 8 }, seq(base * 1000, 112) },
            { "model.layers." + std::to_string(base) + ".self_attn.o_proj.weight",
              { 8, 8 },
              seq(400 + base * 100, 64) },
            { "model.layers." + std::to_string(base) + ".self_attn.attention_sink_bias",
              { 2 },
              seq(450 + base * 100, 2) },
            { "model.layers." + std::to_string(base) + ".post_attention_layernorm.weight",
              { 8 },
              seq(900 + base * 100, 8) },
            { "model.layers." + std::to_string(base) + ".mlp.gate.weight", { 2, 8 }, seq(460 + base * 100, 16) },
            { "model.layers." + std::to_string(base) + ".mlp.experts.0.gate_proj.weight",
              { 16, 8 },
              seq(500 + base * 1000, 128) },
            { "model.layers." + std::to_string(base) + ".mlp.experts.0.up_proj.weight",
              { 16, 8 },
              seq(700 + base * 1000, 128) },
            { "model.layers." + std::to_string(base) + ".mlp.experts.0.down_proj.weight",
              { 8, 16 },
              seq(600 + base * 1000, 128) },
            { "model.layers." + std::to_string(base) + ".mlp.experts.1.gate_proj.weight",
              { 16, 8 },
              seq(1500 + base * 1000, 128) },
            { "model.layers." + std::to_string(base) + ".mlp.experts.1.up_proj.weight",
              { 16, 8 },
              seq(1700 + base * 1000, 128) },
            { "model.layers." + std::to_string(base) + ".mlp.experts.1.down_proj.weight",
              { 8, 16 },
              seq(1600 + base * 1000, 128) },
        };
    };
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
    };
    for (auto & t : layer_tensors(0, true))
        tensors.push_back(std::move(t));
    for (auto & t : layer_tensors(1, false))
        tensors.push_back(std::move(t));
    // MTP block 0 under model.mtp.layers.0.*
    {
        auto mtp = layer_tensors(0, true);
        for (auto & t : mtp) {
            const std::string old = "model.layers.0.";
            t.name = "model.mtp.layers.0." + t.name.substr(old.size());
        }
        for (auto & t : mtp)
            tensors.push_back(std::move(t));
        tensors.push_back({ "model.mtp.layers.0.eh_proj.weight", { 8, 8 }, seq(2900, 64) });
        tensors.push_back({ "model.mtp.layers.0.enorm.weight", { 8 }, seq(3000, 8) });
        tensors.push_back({ "model.mtp.layers.0.hnorm.weight", { 8 }, seq(3010, 8) });
        tensors.push_back({ "model.mtp.layers.0.shared_head.norm.weight", { 8 }, seq(3020, 8) });
    }
    const auto dir = make_fixture_dir("fixture_mimo2", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_mimo2.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "mimo2"), "mimo2 arch");
    check(meta_is_u32(file, "mimo2.block_count", 5), "mimo2 block_count includes hardcoded 3 mtp (pinned)");
    check(meta_is_u32(file, "mimo2.nextn_predict_layers", 3), "mimo2 nextn layers hardcoded 3 (pinned)");
    check(meta_is_f32(file, "mimo2.attention.value_scale", 0.25f), "mimo2 attn value scale");
    check(meta_is_u32(file, "mimo2.rope.dimension_count", 2), "mimo2 partial rope dim");
    check(meta_is_u32(file, "mimo2.attention.value_length", 2), "mimo2 value length v_head_dim");
    const auto * kv = file.find_metadata("mimo2.attention.head_count_kv");
    check(kv != nullptr && kv->array_value.size() == 5 && kv->array_value[2].unsigned_value == 1,
          "mimo2 kv array extended for mtp");
    const auto * pattern = file.find_metadata("mimo2.attention.sliding_window_pattern");
    check(pattern != nullptr && pattern->array_value.size() == 5 && pattern->array_value[0].bool_value &&
              !pattern->array_value[1].bool_value && pattern->array_value[2].bool_value,
          "mimo2 sliding pattern [swa,full,swa-mtp...]");
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && q->dimensions == std::vector<uint64_t>({ 8, 8 }), "mimo2 q split dims");
    const auto * v = file.find_tensor("blk.0.attn_v.weight");
    check(v != nullptr && v->dimensions == std::vector<uint64_t>({ 8, 2 }), "mimo2 v split dims v_head_dim");
    check(file.find_tensor("blk.0.attn_sinks.weight") != nullptr, "mimo2 attention sinks mapped");
    const auto * gate_exps = file.find_tensor("blk.0.ffn_gate_exps.weight");
    check(gate_exps != nullptr && gate_exps->dimensions == std::vector<uint64_t>({ 8, 16, 2 }),
          "mimo2 experts stacked");
    check(file.find_tensor("blk.2.nextn.eh_proj.weight") != nullptr, "mimo2 mtp remapped eh_proj");
    check(file.find_tensor("blk.2.ffn_gate_exps.weight") != nullptr, "mimo2 mtp experts stacked");
}

void test_zaya1() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"ZayaForCausalLM\"],\"hidden_size\":4,\"intermediate_size\":8,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":1,\"num_key_value_heads\":1,\"head_dim\":4,"
        "\"vocab_size\":6,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
        "\"moe_intermediate_size\":8,\"cca_time0\":4,\"router_hidden_size\":16,"
        "\"rope_parameters\":{\"hybrid\":{\"partial_rotary_factor\":0.5}}}";
    const fs::path dir = "fixture_zaya1";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    write_text(dir / "config.json", config);
    write_text(dir / "tokenizer.json",
               "{\"model\":{\"vocab\":{\"<unk>\":0,\"a\":1,\"b\":2,\"ab\":3,\"<eos>\":4},"
               "\"merges\":[[\"a\",\"b\"]]}}");
    write_text(dir / "tokenizer_config.json", "{\"bos_token\":\"<unk>\",\"eos_token\":\"<eos>\"}");
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 6, 4 }, seq(100, 24) },
        { "model.input_hidden_states_scale", { 4 }, seq(50, 4) },
        { "model.norm.weight", { 4 }, seq(60, 4) },
        { "lm_head.weight", { 6, 4 }, seq(1100, 24) },
        { "model.layers.0.input_layernorm.weight", { 4 }, seq(800, 4) },
        { "model.layers.0.post_attention_layernorm.weight", { 4 }, seq(900, 4) },
        { "model.layers.0.self_attn.qkv_proj.q_proj.weight", { 4, 4 }, seq(0, 16) },
        { "model.layers.0.self_attn.qkv_proj.k_proj.weight", { 4, 4 }, seq(200, 16) },
        { "model.layers.0.self_attn.qkv_proj.v_proj_current.weight", { 2, 4 }, seq(300, 8) },
        { "model.layers.0.self_attn.qkv_proj.v_proj_delayed.weight", { 2, 4 }, seq(400, 8) },
        { "model.layers.0.self_attn.qkv_proj.conv_qk_depthwise.weight", { 8, 1, 4 }, seq(500, 32) },
        { "model.layers.0.self_attn.qkv_proj.conv_qk_grouped.weight", { 2, 2, 2 }, seq(0, 8) },
        { "model.layers.0.self_attn.qk_norm.temp.weight", { 4 }, seq(600, 4) },
        { "model.layers.0.self_attn.o_proj.weight", { 4, 4 }, seq(700, 16) },
        { "model.layers.0.post_attention_residual_scale.hidden_states_scale", { 4 }, { 2.0f, 2.0f, 2.0f, 2.0f } },
        { "model.layers.0.post_attention_residual_scale.hidden_states_bias", { 4 }, { 1.0f, 1.0f, 1.0f, 1.0f } },
        { "model.layers.0.post_attention_residual_scale.residual_scale", { 4 }, { 3.0f, 3.0f, 3.0f, 3.0f } },
        { "model.layers.0.post_attention_residual_scale.residual_bias", { 4 }, { 0.5f, 0.5f, 0.5f, 0.5f } },
        { "model.layers.0.post_mlp_residual_scale.hidden_states_scale", { 4 }, { 4.0f, 4.0f, 4.0f, 4.0f } },
        { "model.layers.0.post_mlp_residual_scale.hidden_states_bias", { 4 }, { 5.0f, 5.0f, 5.0f, 5.0f } },
        { "model.layers.0.post_mlp_residual_scale.residual_scale", { 4 }, { 6.0f, 6.0f, 6.0f, 6.0f } },
        { "model.layers.0.post_mlp_residual_scale.residual_bias", { 4 }, { 7.0f, 7.0f, 7.0f, 7.0f } },
        { "model.layers.0.mlp.gate.down_proj.weight", { 2, 4 }, seq(450, 8) },
        { "model.layers.0.mlp.gate.balancing_biases", { 2 }, seq(460, 2) },
        { "model.layers.0.mlp.gate_proj.weight", { 8, 4 }, seq(800, 32) },
        { "model.layers.0.mlp.up_proj.weight", { 8, 4 }, seq(900, 32) },
        { "model.layers.0.mlp.down_proj.weight", { 4, 8 }, seq(1000, 32) },
        { "model.layers.0.mlp.experts.gate_up_proj.weight", { 2, 16, 4 }, seq(2000, 128) },
        { "model.layers.0.mlp.experts.down_proj.weight", { 2, 4, 8 }, seq(3000, 64) },
    };
    write_safetensors(dir / "model.safetensors", tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_zaya1.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "zaya1"), "zaya1 arch");
    check(meta_is_u32(file, "zaya1.rope.dimension_count", 2), "zaya1 hybrid partial rope dim");
    check(meta_is_u32(file, "zaya1.expert_feed_forward_length", 8), "zaya1 expert ff");
    check(meta_is_u32(file, "zaya1.router_hidden_size", 16), "zaya1 router hidden");
    check(meta_is_u32(file, "zaya1.ssm.conv_kernel", 4), "zaya1 cca_time0 conv kernel");
    const auto * embd = file.find_tensor("token_embd.weight");
    check(embd != nullptr && embd->dimensions == std::vector<uint64_t>({ 4, 5 }), "zaya1 token_embd cropped to vocab");
    check(file.find_tensor("res_scale_in.weight") != nullptr, "zaya1 res_scale_in present");
    const auto * v = file.find_tensor("blk.0.attn_v.weight");
    check(v != nullptr && v->dimensions == std::vector<uint64_t>({ 4, 4 }) &&
              rows_match(read_f32(*v), 4, 2, seq(400, 4)),
          "zaya1 delayed v concatenated");
    const auto * conv = file.find_tensor("blk.0.ssm_conv1d.weight");
    check(conv != nullptr && conv->dimensions == std::vector<uint64_t>({ 4, 8 }), "zaya1 conv squeeze(1)");
    const auto * grp = file.find_tensor("blk.0.cca_conv_grp.weight");
    check(grp != nullptr && grp->dimensions == std::vector<uint64_t>({ 2, 1, 2, 2 }),
          "zaya1 cca grp permuted dims (ggml reversed)");
    const auto * hs = file.find_tensor("blk.0.attn_res_scale_hs.weight");
    check(hs != nullptr && read_f32(*hs) == std::vector<float>({ 2.0f, 2.0f, 2.0f, 2.0f }), "zaya1 attn hs scale");
    const auto * rb = file.find_tensor("blk.0.attn_resid_scale.bias");
    check(rb != nullptr && read_f32(*rb)[0] == 3.5f, "zaya1 resid bias folded (1*2+0.5*3)");
    const auto * fb = file.find_tensor("blk.0.ffn_resid_scale.bias");
    check(fb != nullptr && read_f32(*fb)[0] == 62.0f, "zaya1 ffn resid bias folded (5*4+7*6)");
    check(file.find_tensor("blk.0.exp_probs_b.bias") != nullptr, "zaya1 balancing_biases present");
    check(file.find_tensor("blk.0.ffn_gate_up_exps.weight") != nullptr, "zaya1 fused gate_up exps present");
}

void test_sarashina2() {
    namespace fs = std::filesystem;
    std::vector<FixtureTensor> tensors;
    for (auto & t : llama_like_tensors()) {
        if (t.name == "model.embed_tokens.weight")
            t.name = "llm.model.embed_tokens.weight";
        else if (t.name == "model.norm.weight")
            t.name = "llm.model.norm.weight";
        else if (t.name == "lm_head.weight")
            t.name = "llm.lm_head.weight";
        else
            t.name = "llm." + t.name;
        tensors.push_back(std::move(t));
    }
    tensors.push_back({ "norm.weight", { 8 }, seq(9999, 8) });
    tensors.push_back({ "model.vision_tower.patch_embed.weight", { 4 }, seq(8888, 4) });
    const auto dir = make_fixture_dir("fixture_sarashina2",
                                      std::string("{\"architectures\":[\"Sarashina2VisionForCausalLM\"],"
                                                  "\"hidden_size\":8,\"intermediate_size\":16,"
                                                  "\"num_hidden_layers\":1,\"num_attention_heads\":2,"
                                                  "\"num_key_value_heads\":1,\"vocab_size\":5,"
                                                  "\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5}"),
                                      tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_sarashina2.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "llama"), "sarashina2 wire llama");
    check(file.find_tensor("token_embd.weight") != nullptr, "sarashina2 llm. stripped token_embd");
    check(file.find_tensor("blk.0.attn_q.weight") != nullptr, "sarashina2 attn_q present");
    bool norm_dropped = false;
    for (const std::string & s : report.skipped_tensors) {
        norm_dropped = norm_dropped || s == "norm.weight";
    }
    check(norm_dropped, "sarashina2 norm. tensor dropped recorded");
}

void test_xing40() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"Xing4_0ForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":2,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-6,"
        "\"q_lora_rank\":4,\"kv_lora_rank\":4,\"qk_rope_head_dim\":2,\"qk_nope_head_dim\":2,"
        "\"v_head_dim\":2,\"first_k_dense_replace\":0,\"moe_intermediate_size\":16,"
        "\"n_routed_experts\":1,\"n_shared_experts\":0,\"moe_top_k\":1,\"num_nextn_predict_layers\":1,"
        "\"hc_mult\":4,\"hc_sinkhorn_iters\":10,\"hc_eps\":0.000001}";
    const fs::path dir = "fixture_xing40";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    write_text(dir / "config.json", config);
    {
        std::string spm;
        append_spm_piece(spm, "<unk>", 0.0f, 2);
        append_spm_piece(spm, "<bos>", 0.0f, 3);
        append_spm_piece(spm, "a", -1.0f, 1);
        append_spm_piece(spm, "b", -2.0f, 1);
        append_spm_piece(spm, "<eos>", 0.0f, 3);
        write_binary(dir / "tokenizer.model", spm);
    }
    write_text(dir / "tokenizer_config.json", "{\"bos_token\":\"<bos>\",\"eos_token\":\"<eos>\"}");
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
        { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
        { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
        { "model.layers.0.self_attn.q_a_proj.weight", { 8, 8 }, seq(0, 64) },
        { "model.layers.0.self_attn.q_b_proj.weight", { 8, 8 }, seq(100, 64) },
        { "model.layers.0.self_attn.kv_a_proj_with_mqa.weight", { 6, 8 }, seq(200, 48) },
        { "model.layers.0.self_attn.kv_b_proj.weight", { 8, 4 }, seq(0, 32) },
        { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
        { "model.layers.0.self_attn.q_a_layernorm.weight", { 8 }, seq(600, 8) },
        { "model.layers.0.self_attn.kv_a_layernorm.weight", { 8 }, seq(610, 8) },
        { "model.layers.0.attn_hc.hc_fn.weight", { 16, 4 }, seq(700, 64) },
        { "model.layers.0.attn_hc.hc_base", { 16 }, seq(710, 16) },
        { "model.layers.0.attn_hc.hc_scale", { 1 }, { 0.5f } },
        { "model.layers.0.ffn_hc.hc_fn.weight", { 16, 4 }, seq(800, 64) },
        { "model.layers.0.ffn_hc.hc_base", { 16 }, seq(810, 16) },
        { "model.layers.0.ffn_hc.hc_scale", { 1 }, { 0.5f } },
        { "model.layers.0.mlp.gate.weight", { 1, 8 }, seq(450, 8) },
        { "model.layers.0.mlp.experts.0.gate_proj.weight", { 16, 8 }, seq(500, 128) },
        { "model.layers.0.mlp.experts.0.up_proj.weight", { 16, 8 }, seq(700, 128) },
        { "model.layers.0.mlp.experts.0.down_proj.weight", { 8, 16 }, seq(600, 128) },
        { "model.layers.1.eh_proj.weight", { 8, 8 }, seq(2900, 64) },
    };
    write_safetensors(dir / "model.safetensors", tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_xing40.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "xing4_0"), "xing4_0 arch");
    check(meta_is_str(file, "tokenizer.ggml.model", "llama"), "xing4_0 SPM tokenizer");
    check(meta_is_u32(file, "xing4_0.hyper_connection.count", 4), "xing hc count");
    check(meta_is_u32(file, "xing4_0.hyper_connection.sinkhorn_iterations", 10), "xing hc sinkhorn iters");
    check(meta_is_f32(file, "xing4_0.hyper_connection.epsilon", 1.0e-6f), "xing hc epsilon");
    check(meta_is_u32(file, "xing4_0.block_count", 2), "xing block_count includes nextn");
    check(file.find_tensor("blk.0.hc_attn_fn.weight") != nullptr, "xing hc attn fn present");
    check(file.find_tensor("blk.0.hc_attn_scale.weight") != nullptr, "xing hc attn scale present");
    check(file.find_tensor("blk.0.hc_ffn_base.weight") != nullptr, "xing hc ffn base present");
    check(file.find_tensor("blk.1.nextn.eh_proj.weight") != nullptr, "xing nextn eh_proj present");
}

void test_dots3note() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"Dots3NoteForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":2,"
        "\"swa_num_attention_heads\":1,\"vocab_size\":5,\"max_position_embeddings\":128,"
        "\"rms_norm_eps\":1e-6,\"q_lora_rank\":4,\"swa_q_lora_rank\":4,"
        "\"kv_lora_rank\":4,\"swa_kv_lora_rank\":2,\"qk_rope_head_dim\":2,\"swa_qk_rope_head_dim\":2,"
        "\"qk_nope_head_dim\":2,\"swa_qk_nope_head_dim\":1,\"v_head_dim\":2,\"swa_v_head_dim\":1,"
        "\"swa_head_dim\":3,\"sliding_window_size\":128,"
        "\"layer_types\":[\"sliding_attention\"],\"use_dsa\":true,\"k_rope_only_layernorm\":true,"
        "\"topk_method\":\"noaux_tc\",\"scoring_func\":\"sigmoid\","
        "\"first_k_dense_replace\":0,\"moe_intermediate_size\":16,\"n_routed_experts\":1,"
        "\"n_shared_experts\":0,\"moe_top_k\":1,\"num_nextn_predict_layers\":1,"
        "\"index_n_heads\":4,\"index_head_dim\":128,\"index_topk\":2048,"
        "\"apply_mla_qkv_lora_rescale\":true}";
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
        { "model.mtp.embed_tokens.weight", { 5, 8 }, seq(1200, 40) },
        { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
        { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
        { "model.layers.0.self_attn.q_a_proj.weight", { 8, 8 }, seq(0, 64) },
        { "model.layers.0.self_attn.q_b_proj.weight", { 4, 8 }, seq(100, 32) },
        { "model.layers.0.self_attn.kv_a_proj_with_mqa.weight", { 4, 8 }, seq(200, 32) },
        { "model.layers.0.self_attn.kv_b_proj.weight", { 2, 4 }, seq(0, 8) },
        { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
        { "model.layers.0.self_attn.q_a_layernorm.weight", { 8 }, seq(600, 8) },
        { "model.layers.0.self_attn.kv_a_layernorm.weight", { 4 }, seq(620, 4) },
        { "model.layers.0.self_attn.k_rope_only_layernorm.weight", { 2 }, seq(630, 2) },
        { "model.layers.0.self_attn.gate_proj.weight", { 1, 8 }, seq(640, 8) },
        { "model.layers.0.self_attn.indexer.k_norm.weight", { 8 }, seq(650, 8) },
        { "model.layers.0.self_attn.indexer.weights_proj.weight", { 4, 8 }, seq(660, 32) },
        { "model.layers.0.self_attn.indexer.wk.weight", { 8, 8 }, seq(700, 64) },
        { "model.layers.0.self_attn.indexer.wq_b.weight", { 8, 8 }, seq(800, 64) },
        { "model.layers.0.mlp.gate.weight", { 1, 8 }, seq(450, 8) },
        { "model.layers.0.mlp.experts.0.gate_proj.weight", { 16, 8 }, seq(500, 128) },
        { "model.layers.0.mlp.experts.0.up_proj.weight", { 16, 8 }, seq(700, 128) },
        { "model.layers.0.mlp.experts.0.down_proj.weight", { 8, 16 }, seq(600, 128) },
        { "model.layers.1.eh_proj.weight", { 8, 8 }, seq(2900, 64) },
    };
    const auto dir = make_fixture_dir("fixture_dots3note", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_dots3note.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "dots3note"), "dots3note arch");
    check(meta_is_u32(file, "dots3note.block_count", 2), "dots3note block_count includes mtp");
    check(meta_is_u32(file, "dots3note.attention.kv_lora_rank_swa", 2), "dots3note swa kv lora");
    check(meta_is_u32(file, "dots3note.attention.key_length_swa", 4), "dots3note swa key length");
    check(meta_is_u32(file, "dots3note.attention.key_length_mla_swa", 3), "dots3note swa key mla");
    check(meta_is_u32(file, "dots3note.attention.indexer.top_k", 2048), "dots3note indexer topk");
    const auto * heads = file.find_metadata("dots3note.attention.head_count");
    check(heads != nullptr && heads->array_value.size() == 2 && heads->array_value[0].unsigned_value == 1 &&
              heads->array_value[1].unsigned_value == 1,
          "dots3note per-layer head array (swa=1)");
    const auto * pattern = file.find_metadata("dots3note.attention.sliding_window_pattern");
    check(pattern != nullptr && pattern->array_value.size() == 2 && pattern->array_value[0].bool_value,
          "dots3note sliding pattern swa");
    check(file.find_tensor("blk.1.nextn.embed_tokens.weight") != nullptr,
          "dots3note mtp embed remapped to nextn.embed_tokens");
    check(file.find_tensor("blk.0.attn_gate.weight") != nullptr, "dots3note attn gate present");
    check(file.find_tensor("blk.0.attn_k_norm.weight") != nullptr, "dots3note k_rope norm present");
    const auto * qn = file.find_tensor("blk.0.attn_q_a_norm.weight");
    check(qn != nullptr && read_f32(*qn)[0] > 600.0f, "dots3note q_a norm lora rescale folded");
}

void test_hy_v4() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"HYV4ForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":2,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-6,"
        "\"q_lora_rank\":4,\"kv_lora_rank\":4,\"qk_rope_head_dim\":2,\"qk_nope_head_dim\":2,"
        "\"v_head_dim\":2,\"mlp_layer_types\":[\"dense\",\"sparse\"],\"first_k_dense_replace\":1,"
        "\"moe_intermediate_size\":16,\"n_routed_experts\":2,\"n_shared_experts\":1,\"moe_top_k\":1,"
        "\"n_group\":1,\"topk_group\":1,"
        "\"index_n_heads\":4,\"index_head_dim\":128,\"index_topk\":2048,"
        "\"indexer_types\":[\"full\"]}";
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
        { "model.hc_head.hc_head_fn", { 16, 4 }, seq(50, 64) },
        { "model.hc_head.hc_head_base", { 16 }, seq(60, 16) },
        { "model.hc_head.hc_head_scale", { 1 }, { 0.5f } },
        { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
        { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
        { "model.layers.0.self_attn.q_a_proj.weight", { 8, 8 }, seq(0, 64) },
        { "model.layers.0.self_attn.q_b_proj.weight", { 8, 8 }, seq(100, 64) },
        { "model.layers.0.self_attn.kv_a_proj_with_mqa.weight", { 6, 8 }, seq(200, 48) },
        { "model.layers.0.self_attn.kv_b_proj.weight", { 8, 4 }, seq(0, 32) },
        { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
        { "model.layers.0.self_attn.linear_gate.weight", { 2, 8 }, seq(410, 16) },
        { "model.layers.0.self_attn.learnable_sink_param", { 2 }, seq(420, 2) },
        { "model.layers.0.self_attn.q_a_layernorm.weight", { 8 }, seq(600, 8) },
        { "model.layers.0.self_attn.kv_a_layernorm.weight", { 8 }, seq(610, 8) },
        { "model.layers.0.self_attn.indexer.k_norm.weight", { 8 }, seq(620, 8) },
        { "model.layers.0.self_attn.indexer.weights_proj.weight", { 4, 8 }, seq(630, 32) },
        { "model.layers.0.self_attn.indexer.wk.weight", { 8, 8 }, seq(700, 64) },
        { "model.layers.0.self_attn.indexer.wq_b.weight", { 8, 8 }, seq(800, 64) },
        { "model.layers.0.hc_attn_layer.hc_pre.hc_fn", { 16, 4 }, seq(900, 64) },
        { "model.layers.0.hc_attn_layer.hc_pre.hc_base", { 16 }, seq(910, 16) },
        { "model.layers.0.hc_attn_layer.hc_pre.hc_scale", { 1 }, { 0.5f } },
        { "model.layers.0.hc_mlp_layer.hc_pre.hc_fn", { 16, 4 }, seq(1000, 64) },
        { "model.layers.0.hc_mlp_layer.hc_pre.hc_base", { 16 }, seq(1010, 16) },
        { "model.layers.0.hc_mlp_layer.hc_pre.hc_scale", { 1 }, { 0.5f } },
        { "model.layers.0.mlp.gate.weight", { 2, 8 }, seq(450, 16) },
        { "model.layers.0.mlp.gate.e_score_correction", { 2 }, seq(470, 2) },
        { "model.layers.0.mlp.experts.down_proj", { 2, 8, 16 }, seq(600, 256) },
        { "model.layers.0.mlp.experts.gate_up_proj", { 2, 32, 8 }, seq(2000, 512) },
        { "model.layers.0.mlp.shared_experts.gate_proj.weight", { 16, 8 }, seq(2500, 128) },
        { "model.layers.0.mlp.shared_experts.up_proj.weight", { 16, 8 }, seq(2700, 128) },
        { "model.layers.0.mlp.shared_experts.down_proj.weight", { 8, 16 }, seq(2600, 128) },
        { "model.layers.1.input_layernorm.weight", { 8 }, seq(1800, 8) },
    };
    const auto dir = make_fixture_dir("fixture_hy_v4", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_hy_v4.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "hy_v4"), "hy_v4 arch");
    check(meta_is_u32(file, "hy_v4.leading_dense_block_count", 1), "hy_v4 leading dense derived");
    check(file.find_metadata("hy_v4.expert_group_count") == nullptr, "hy_v4 group count popped");
    check(meta_is_u32(file, "hy_v4.attention.indexer.head_count", 4), "hy_v4 indexer heads");
    check(file.find_tensor("output_hc_fn.weight") != nullptr, "hy_v4 hc_head_fn present");
    check(file.find_tensor("blk.0.attn_sinks.weight") != nullptr, "hy_v4 learnable sink present");
    check(file.find_tensor("blk.0.attn_gate.weight") != nullptr, "hy_v4 linear gate present");
    check(file.find_tensor("blk.0.hc_attn_fn.weight") != nullptr, "hy_v4 hc attn fn present");
    check(file.find_tensor("blk.0.hc_ffn_scale.weight") != nullptr, "hy_v4 hc ffn scale present");
    const auto * gate = file.find_tensor("blk.0.ffn_gate_exps.weight");
    check(gate != nullptr && gate->dimensions == std::vector<uint64_t>({ 8, 16, 2 }),
          "hy_v4 gate_up split gate stacked shape");
    if (gate != nullptr) {
        check(rows_match(read_f32(*gate), 8, 0, seq(2000, 8)), "hy_v4 gate half rows");
    }
    const auto * up = file.find_tensor("blk.0.ffn_up_exps.weight");
    check(up != nullptr && rows_match(read_f32(*up), 8, 0, seq(2128, 8)), "hy_v4 gate_up split up half");
    check(file.find_tensor("blk.0.ffn_down_exps.weight") != nullptr, "hy_v4 down stacked present");
    bool mtp_dropped = false;
    for (const std::string & s : report.skipped_tensors) {
        mtp_dropped = mtp_dropped || s == "model.layers.1.input_layernorm.weight";
    }
    check(mtp_dropped, "hy_v4 MTP layer dropped recorded");
}

void test_bailingmoe3() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"BailingMoeV3ForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":2,\"num_attention_heads\":2,\"num_key_value_heads\":2,\"head_dim\":4,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
        "\"layer_group_size\":2,\"short_conv_kernel_size\":4,\"kv_lora_rank\":4,"
        "\"qk_rope_head_dim\":2,\"qk_nope_head_dim\":2,\"v_head_dim\":2,\"q_lora_rank\":4,"
        "\"moe_intermediate_size\":16,\"moe_shared_expert_intermediate_size\":16,\"num_shared_experts\":1,"
        "\"first_k_dense_replace\":1,\"routed_scaling_factor\":2.5,\"norm_topk_prob\":true,"
        "\"num_experts\":2,\"kda_safe_gate\":true,\"kda_lower_bound\":-5.0,"
        "\"gated_attention_proj_granularity_type\":\"head_wise\",\"num_nextn_predict_layers\":1,"
        "\"expert_swiglu_limit_list\":[1.0,null]}";
    auto layer = [](uint64_t bid, bool full) {
        std::vector<FixtureTensor> out = {
            { "model.layers." + std::to_string(bid) + ".input_layernorm.weight", { 8 }, seq(800 + bid * 100, 8) },
            { "model.layers." + std::to_string(bid) + ".post_attention_layernorm.weight",
              { 8 },
              seq(900 + bid * 100, 8) },
            { "model.layers." + std::to_string(bid) + ".attention.q_conv1d.weight",
              { 8, 4 },
              seq(100 + bid * 1000, 32) },
            { "model.layers." + std::to_string(bid) + ".attention.k_conv1d.weight",
              { 8, 4 },
              seq(200 + bid * 1000, 32) },
            { "model.layers." + std::to_string(bid) + ".attention.v_conv1d.weight",
              { 8, 4 },
              seq(300 + bid * 1000, 32) },
            { "model.layers." + std::to_string(bid) + ".attention.dt_proj.weight",
              { 8, 8 },
              seq(400 + bid * 1000, 64) },
            { "model.layers." + std::to_string(bid) + ".attention.A_log", { 8 }, std::vector<float>(8, 0.0f) },
            { "model.layers." + std::to_string(bid) + ".attention.b_proj.weight", { 8, 8 }, seq(500 + bid * 1000, 64) },
            { "model.layers." + std::to_string(bid) + ".attention.o_norm.weight", { 8 }, seq(600 + bid * 100, 8) },
            { "model.layers." + std::to_string(bid) + ".attention.g_proj.weight", { 2, 8 }, seq(700 + bid * 100, 16) },
            { "model.layers." + std::to_string(bid) + ".mlp.gate.weight", { 2, 8 }, seq(450 + bid * 100, 16) },
            { "model.layers." + std::to_string(bid) + ".mlp.expert_bias", { 2 }, seq(470 + bid * 100, 2) },
            { "model.layers." + std::to_string(bid) + ".mlp.experts.0.gate_proj.weight",
              { 16, 8 },
              seq(2000 + bid * 1000, 128) },
            { "model.layers." + std::to_string(bid) + ".mlp.experts.0.up_proj.weight",
              { 16, 8 },
              seq(2200 + bid * 1000, 128) },
            { "model.layers." + std::to_string(bid) + ".mlp.experts.0.down_proj.weight",
              { 8, 16 },
              seq(2100 + bid * 1000, 128) },
            { "model.layers." + std::to_string(bid) + ".mlp.experts.1.gate_proj.weight",
              { 16, 8 },
              seq(3000 + bid * 1000, 128) },
            { "model.layers." + std::to_string(bid) + ".mlp.experts.1.up_proj.weight",
              { 16, 8 },
              seq(3200 + bid * 1000, 128) },
            { "model.layers." + std::to_string(bid) + ".mlp.experts.1.down_proj.weight",
              { 8, 16 },
              seq(3100 + bid * 1000, 128) },
            { "model.layers." + std::to_string(bid) + ".mlp.shared_experts.gate_proj.weight",
              { 16, 8 },
              seq(4000 + bid * 1000, 128) },
            { "model.layers." + std::to_string(bid) + ".mlp.shared_experts.up_proj.weight",
              { 16, 8 },
              seq(4200 + bid * 1000, 128) },
            { "model.layers." + std::to_string(bid) + ".mlp.shared_experts.down_proj.weight",
              { 8, 16 },
              seq(4100 + bid * 1000, 128) },
        };
        if (!full) {
            out.push_back({ "model.layers." + std::to_string(bid) + ".attention.f_proj.weight",
                            { 8, 8 },
                            seq(800 + bid * 1000, 64) });
        } else {
            out.push_back({ "model.layers." + std::to_string(bid) + ".attention.q_a_proj.weight",
                            { 8, 8 },
                            seq(900 + bid * 1000, 64) });
            out.push_back({ "model.layers." + std::to_string(bid) + ".attention.q_b_proj.weight",
                            { 8, 8 },
                            seq(1000 + bid * 1000, 64) });
            out.push_back({ "model.layers." + std::to_string(bid) + ".attention.kv_a_proj_with_mqa.weight",
                            { 6, 8 },
                            seq(1100 + bid * 1000, 48) });
            out.push_back(
                { "model.layers." + std::to_string(bid) + ".attention.kv_b_proj.weight", { 8, 4 }, seq(0, 32) });
            out.push_back({ "model.layers." + std::to_string(bid) + ".attention.o_proj.weight",
                            { 8, 8 },
                            seq(1200 + bid * 1000, 64) });
            out.push_back({ "model.layers." + std::to_string(bid) + ".attention.q_a_layernorm.weight",
                            { 8 },
                            seq(1300 + bid * 100, 8) });
            out.push_back({ "model.layers." + std::to_string(bid) + ".attention.kv_a_layernorm.weight",
                            { 8 },
                            seq(1310 + bid * 100, 8) });
        }
        return out;
    };
    std::vector<FixtureTensor> tensors = {
        { "model.word_embeddings.weight", { 5, 8 }, seq(100, 40) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
    };
    for (auto & t : layer(0, false))
        tensors.push_back(std::move(t));
    for (auto & t : layer(1, true))
        tensors.push_back(std::move(t));
    tensors.push_back({ "model.layers.2.eh_proj.weight", { 8, 8 }, seq(2900, 64) });
    const auto dir = make_fixture_dir("fixture_bailingmoe3", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_bailingmoe3.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "bailingmoe3"), "bailingmoe3 arch");
    check(meta_is_u32(file, "bailingmoe3.block_count", 3), "bailingmoe3 block_count includes nextn");
    check(meta_is_u32(file, "bailingmoe3.kda.head_dim", 4), "bailingmoe3 kda head dim");
    check(meta_is_bool(file, "bailingmoe3.kda.safe_gate", true), "bailingmoe3 kda safe gate");
    check(meta_is_f32(file, "bailingmoe3.kda.gate_lower_bound", -5.0f), "bailingmoe3 kda lower bound");
    check(meta_is_u32(file, "bailingmoe3.ssm.conv_kernel", 4), "bailingmoe3 conv kernel");
    const auto * kv = file.find_metadata("bailingmoe3.attention.head_count_kv");
    check(kv != nullptr && kv->array_value.size() == 3 && kv->array_value[0].unsigned_value == 0 &&
              kv->array_value[1].unsigned_value == 1 && kv->array_value[2].unsigned_value == 1,
          "bailingmoe3 per-layer kv array [0,1,1]");
    const auto * clamp = file.find_metadata("bailingmoe3.swiglu_clamp_exp");
    check(clamp != nullptr && clamp->array_value.size() == 3 && clamp->array_value[1].float_value == 0.0f,
          "bailingmoe3 swiglu clamp padded");
    const auto * a = file.find_tensor("blk.0.ssm_a");
    check(a != nullptr && a->dimensions == std::vector<uint64_t>({ 1, 8 }) && read_f32(*a)[0] == 1.0f,
          "bailingmoe3 A_log exp reshape");
    const auto * conv = file.find_tensor("blk.0.ssm_conv1d_q.weight");
    check(conv != nullptr && conv->dimensions == std::vector<uint64_t>({ 4, 1, 8, 1 }), "bailingmoe3 q conv1d view");
    check(file.find_tensor("blk.0.ssm_f_a.weight") != nullptr, "bailingmoe3 f_proj on linear layer");
    check(file.find_tensor("blk.0.ssm_g_a.weight") != nullptr, "bailingmoe3 g_proj on linear layer -> ssm_g_a");
    check(file.find_tensor("blk.1.attn_gate.weight") != nullptr, "bailingmoe3 g_proj on full layer -> attn_gate");
    check(file.find_tensor("blk.0.exp_probs_b.bias") != nullptr, "bailingmoe3 expert_bias -> exp_probs_b.bias");
    const auto * kb = file.find_tensor("blk.1.attn_k_b.weight");
    check(kb != nullptr && kb->dimensions == std::vector<uint64_t>({ 2, 4, 2 }), "bailingmoe3 k_b split dims");
    check(file.find_tensor("blk.2.nextn.eh_proj.weight") != nullptr, "bailingmoe3 nextn eh_proj present");
}

void test_beam() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"BeamForCausalLM\"],\"hidden_size\":4,\"intermediate_size\":8,"
        "\"num_hidden_layers\":2,\"num_attention_heads\":1,\"num_key_value_heads\":1,\"head_dim\":4,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
        "\"rope_parameters\":{\"full_attention\":null,\"sliding_attention\":{\"rope_theta\":10000.0}},"
        "\"layer_types\":[\"sliding_attention\",\"full_attention\"],"
        "\"mlp_layer_types\":[\"dense\",\"sparse\"],\"sliding_window\":128,"
        "\"moe_intermediate_size\":8,\"num_experts\":2,\"routed_scaling_factor\":1.5}";
    const fs::path dir = "fixture_beam";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    write_text(dir / "config.json", config);
    write_text(dir / "tokenizer.json",
               "{\"model\":{\"vocab\":{\"<unk>\":0,\"a\":1,\"b\":2,\"ab\":3,\"<eos>\":4},"
               "\"merges\":[[\"a\",\"b\"]]},"
               "\"added_tokens\":[{\"content\":\"<|return|>\",\"id\":5,\"special\":true}]}");
    write_text(dir / "tokenizer_config.json", "{\"bos_token\":\"<unk>\",\"eos_token\":\"<eos>\"}");
    auto layer = [](uint64_t bid, bool sparse) {
        std::vector<FixtureTensor> out = {
            { "model.layers." + std::to_string(bid) + ".input_layernorm.weight", { 4 }, seq(800 + bid * 100, 4) },
            { "model.layers." + std::to_string(bid) + ".self_attn.q_proj.weight", { 4, 4 }, seq(bid * 1000, 16) },
            { "model.layers." + std::to_string(bid) + ".self_attn.k_proj.weight", { 4, 4 }, seq(200 + bid * 1000, 16) },
            { "model.layers." + std::to_string(bid) + ".self_attn.v_proj.weight", { 4, 4 }, seq(300 + bid * 1000, 16) },
            { "model.layers." + std::to_string(bid) + ".self_attn.o_proj.weight", { 4, 4 }, seq(400 + bid * 1000, 16) },
            { "model.layers." + std::to_string(bid) + ".self_attn.q_norm.weight", { 4 }, seq(1300 + bid * 100, 4) },
            { "model.layers." + std::to_string(bid) + ".self_attn.k_norm.weight", { 4 }, seq(1400 + bid * 100, 4) },
            { "model.layers." + std::to_string(bid) + ".self_attn.gate_bias", { 1 }, { 0.25f } },
            { "model.layers." + std::to_string(bid) + ".self_attn.gate_proj.weight",
              { 4, 4 },
              seq(500 + bid * 1000, 16) },
            { "model.layers." + std::to_string(bid) + ".post_attention_layernorm.weight",
              { 4 },
              seq(900 + bid * 100, 4) },
            { "model.layers." + std::to_string(bid) + ".pre_feedforward_layernorm.weight",
              { 4 },
              seq(910 + bid * 100, 4) },
            { "model.layers." + std::to_string(bid) + ".post_feedforward_layernorm.weight",
              { 4 },
              seq(920 + bid * 100, 4) },
        };
        if (!sparse) {
            out.push_back({ "model.layers." + std::to_string(bid) + ".mlp.gate_proj.weight",
                            { 8, 4 },
                            seq(600 + bid * 1000, 32) });
            out.push_back(
                { "model.layers." + std::to_string(bid) + ".mlp.up_proj.weight", { 8, 4 }, seq(700 + bid * 1000, 32) });
            out.push_back({ "model.layers." + std::to_string(bid) + ".mlp.down_proj.weight",
                            { 4, 8 },
                            seq(800 + bid * 1000, 32) });
        } else {
            out.push_back(
                { "model.layers." + std::to_string(bid) + ".mlp.gate.weight", { 2, 4 }, seq(450 + bid * 100, 8) });
            out.push_back({ "model.layers." + std::to_string(bid) + ".mlp.gate.e_score_correction.bias",
                            { 2 },
                            seq(460 + bid * 100, 2) });
            out.push_back({ "model.layers." + std::to_string(bid) + ".mlp.experts.0.gate_proj.weight",
                            { 8, 4 },
                            seq(2000 + bid * 1000, 32) });
            out.push_back({ "model.layers." + std::to_string(bid) + ".mlp.experts.0.up_proj.weight",
                            { 8, 4 },
                            seq(2100 + bid * 1000, 32) });
            out.push_back({ "model.layers." + std::to_string(bid) + ".mlp.experts.0.down_proj.weight",
                            { 4, 8 },
                            seq(2200 + bid * 1000, 32) });
            out.push_back({ "model.layers." + std::to_string(bid) + ".mlp.experts.1.gate_proj.weight",
                            { 8, 4 },
                            seq(2300 + bid * 1000, 32) });
            out.push_back({ "model.layers." + std::to_string(bid) + ".mlp.experts.1.up_proj.weight",
                            { 8, 4 },
                            seq(2400 + bid * 1000, 32) });
            out.push_back({ "model.layers." + std::to_string(bid) + ".mlp.experts.1.down_proj.weight",
                            { 4, 8 },
                            seq(2500 + bid * 1000, 32) });
        }
        return out;
    };
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 4 }, seq(100, 20) },
        { "model.norm.weight", { 4 }, seq(1000, 4) },
        { "lm_head.weight", { 5, 4 }, seq(1100, 20) },
    };
    for (auto & t : layer(0, false))
        tensors.push_back(std::move(t));
    for (auto & t : layer(1, true))
        tensors.push_back(std::move(t));
    write_safetensors(dir / "model.safetensors", tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_beam.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "beam"), "beam arch");
    check(meta_is_u32(file, "beam.leading_dense_block_count", 1), "beam leading dense");
    check(meta_is_f32(file, "beam.attention.temperature_scale", 0.1f), "beam temperature scale NoPE");
    check(meta_is_u32(file, "beam.attention.temperature_length", 2048), "beam temperature length");
    check(meta_is_u32(file, "tokenizer.ggml.eot_token_id", 5), "beam eot <|return|>");
    check(meta_is_u32(file, "beam.expert_gating_func", 2), "beam sigmoid gating");
    const auto * pattern = file.find_metadata("beam.attention.sliding_window_pattern");
    check(pattern != nullptr && pattern->array_value.size() == 2 && pattern->array_value[0].bool_value &&
              !pattern->array_value[1].bool_value,
          "beam sliding pattern");
    check(file.find_tensor("blk.0.attn_gate.weight") != nullptr, "beam attn_gate present");
    check(file.find_tensor("blk.0.attn_gate.bias") != nullptr, "beam gate_bias renamed to gate_proj.bias");
    check(file.find_tensor("blk.1.exp_probs_b.bias") != nullptr, "beam e_score_correction present");
    const auto * gate_exps = file.find_tensor("blk.1.ffn_gate_exps.weight");
    check(gate_exps != nullptr && gate_exps->dimensions == std::vector<uint64_t>({ 4, 8, 2 }), "beam experts stacked");
}

void test_llama4() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"Llama4ForConditionalGeneration\"],\"hidden_size\":8,"
        "\"intermediate_size\":16,\"intermediate_size_mlp\":16,\"interleave_moe_layer_step\":2,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
        "\"layer_types\":[\"sliding_attention\"]}";
    std::vector<FixtureTensor> tensors = llama_like_tensors();
    tensors.push_back({ "model.layers.0.mlp.gate.weight", { 2, 8 }, seq(450, 16) });
    tensors.push_back({ "model.layers.0.mlp.shared_experts.gate_proj.weight", { 16, 8 }, seq(2500, 128) });
    tensors.push_back({ "model.layers.0.mlp.shared_experts.up_proj.weight", { 16, 8 }, seq(2700, 128) });
    tensors.push_back({ "model.layers.0.mlp.shared_experts.down_proj", { 8, 16 }, seq(2600, 128) });
    tensors.push_back({ "model.layers.0.mlp.experts.0.gate_up_proj", { 8, 16 }, seq(0, 128) });
    tensors.push_back({ "model.layers.0.mlp.experts.0.down_proj.weight", { 8, 16 }, seq(600, 128) });
    tensors.push_back({ "model.layers.0.mlp.experts.1.gate_up_proj", { 8, 16 }, seq(1000, 128) });
    tensors.push_back({ "model.layers.0.mlp.experts.1.down_proj.weight", { 8, 16 }, seq(1600, 128) });
    // Remove dense gate/up/down from llama_like (MoE layer instead).
    tensors.erase(std::remove_if(tensors.begin(), tensors.end(),
                                 [](const FixtureTensor & t) {
                                     return t.name.find(".mlp.gate_proj") != std::string::npos ||
                                            t.name.find(".mlp.up_proj") != std::string::npos ||
                                            t.name.find(".mlp.down_proj") != std::string::npos;
                                 }),
                  tensors.end());
    const auto dir = make_fixture_dir("fixture_llama4", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_llama4.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "llama4"), "llama4 arch");
    check(meta_is_u32(file, "llama4.interleave_moe_layer_step", 2), "llama4 interleave step");
    check(meta_is_u32(file, "llama4.expert_feed_forward_length", 16), "llama4 expert ff = intermediate_size");
    check(meta_is_u32(file, "llama4.feed_forward_length", 16), "llama4 ff length = intermediate_size_mlp");
    const auto * gate = file.find_tensor("blk.0.ffn_gate_exps.weight");
    check(gate != nullptr && gate->dimensions == std::vector<uint64_t>({ 8, 8, 2 }),
          "llama4 gate_up split+transpose gate dims");
    check(file.find_tensor("blk.0.ffn_gate_shexp.weight") != nullptr, "llama4 shared gate present");
    const auto * down = file.find_tensor("blk.0.ffn_down_exps.weight");
    check(down != nullptr && down->dimensions == std::vector<uint64_t>({ 16, 8, 2 }),
          "llama4 down stacked dims (transposed inputs)");
}

void test_qwen3next() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"Qwen3NextForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":2,\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":4,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
        "\"layer_types\":[\"linear_attention\",\"full_attention\"],"
        "\"linear_conv_kernel_dim\":4,\"linear_key_head_dim\":2,\"linear_value_head_dim\":4,"
        "\"linear_num_key_heads\":1,\"linear_num_value_heads\":2,"
        "\"moe_intermediate_size\":16,\"num_experts\":2}";
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
    };
    auto add_layer = [&tensors](uint64_t bid, bool linear) {
        tensors.push_back(
            { "model.layers." + std::to_string(bid) + ".input_layernorm.weight", { 8 }, seq(800 + bid * 100, 8) });
        tensors.push_back({ "model.layers." + std::to_string(bid) + ".post_attention_layernorm.weight",
                            { 8 },
                            seq(900 + bid * 100, 8) });
        if (linear) {
            tensors.push_back({ "model.layers." + std::to_string(bid) + ".linear_attn.in_proj_qkvz.weight",
                                { 20, 8 },
                                seq(bid * 1000, 160) });
            tensors.push_back({ "model.layers." + std::to_string(bid) + ".linear_attn.conv1d.weight",
                                { 12, 1, 4 },
                                seq(200 + bid * 1000, 48) });
            tensors.push_back({ "model.layers." + std::to_string(bid) + ".linear_attn.dt_proj.weight",
                                { 8, 8 },
                                seq(300 + bid * 1000, 64) });
            tensors.push_back({ "model.layers." + std::to_string(bid) + ".linear_attn.A_log", { 2 }, { 0.0f, 0.0f } });
            tensors.push_back(
                { "model.layers." + std::to_string(bid) + ".linear_attn.norm.weight", { 8 }, seq(400 + bid * 100, 8) });
            tensors.push_back({ "model.layers." + std::to_string(bid) + ".linear_attn.out_proj.weight",
                                { 8, 8 },
                                seq(500 + bid * 1000, 64) });
            tensors.push_back({ "model.layers." + std::to_string(bid) + ".linear_attn.in_proj_ba.weight",
                                { 4, 8 },
                                seq(600 + bid * 1000, 32) });
        } else {
            tensors.push_back(
                { "model.layers." + std::to_string(bid) + ".self_attn.q_proj.weight", { 8, 8 }, seq(bid * 1000, 64) });
            tensors.push_back({ "model.layers." + std::to_string(bid) + ".self_attn.k_proj.weight",
                                { 4, 8 },
                                seq(200 + bid * 1000, 32) });
            tensors.push_back({ "model.layers." + std::to_string(bid) + ".self_attn.v_proj.weight",
                                { 4, 8 },
                                seq(300 + bid * 1000, 32) });
            tensors.push_back({ "model.layers." + std::to_string(bid) + ".self_attn.o_proj.weight",
                                { 8, 8 },
                                seq(400 + bid * 1000, 64) });
            tensors.push_back({ "model.layers." + std::to_string(bid) + ".self_attn.q_norm.weight",
                                { 4 },
                                seq(1300 + bid * 100, 4) });
            tensors.push_back({ "model.layers." + std::to_string(bid) + ".self_attn.k_norm.weight",
                                { 4 },
                                seq(1400 + bid * 100, 4) });
        }
        tensors.push_back(
            { "model.layers." + std::to_string(bid) + ".mlp.gate.weight", { 2, 8 }, seq(450 + bid * 100, 16) });
        tensors.push_back({ "model.layers." + std::to_string(bid) + ".mlp.experts.0.gate_proj.weight",
                            { 16, 8 },
                            seq(2000 + bid * 1000, 128) });
        tensors.push_back({ "model.layers." + std::to_string(bid) + ".mlp.experts.0.up_proj.weight",
                            { 16, 8 },
                            seq(2100 + bid * 1000, 128) });
        tensors.push_back({ "model.layers." + std::to_string(bid) + ".mlp.experts.0.down_proj.weight",
                            { 8, 16 },
                            seq(2200 + bid * 1000, 128) });
        tensors.push_back({ "model.layers." + std::to_string(bid) + ".mlp.experts.1.gate_proj.weight",
                            { 16, 8 },
                            seq(2300 + bid * 1000, 128) });
        tensors.push_back({ "model.layers." + std::to_string(bid) + ".mlp.experts.1.up_proj.weight",
                            { 16, 8 },
                            seq(2400 + bid * 1000, 128) });
        tensors.push_back({ "model.layers." + std::to_string(bid) + ".mlp.experts.1.down_proj.weight",
                            { 8, 16 },
                            seq(2500 + bid * 1000, 128) });
    };
    add_layer(0, true);
    add_layer(1, false);
    const auto dir = make_fixture_dir("fixture_qwen3next", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_qwen3next.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "qwen3next"), "qwen3next arch");
    check(meta_is_u32(file, "qwen3next.ssm.conv_kernel", 4), "qwen3next conv kernel");
    check(meta_is_u32(file, "qwen3next.ssm.state_size", 2), "qwen3next state size = key head dim");
    check(meta_is_u32(file, "qwen3next.full_attention_interval", 4), "qwen3next full attn interval default");
    const auto * recurrent = file.find_metadata("qwen3next.attention.recurrent_layers");
    check(recurrent != nullptr && recurrent->array_value.size() == 2 && recurrent->array_value[0].bool_value &&
              !recurrent->array_value[1].bool_value,
          "qwen3next recurrent layers [true,false]");
    const auto * qkv = file.find_tensor("blk.0.attn_qkv.weight");
    check(qkv != nullptr && qkv->dimensions == std::vector<uint64_t>({ 8, 12 }), "qwen3next qkvz split qkv dims");
    check(file.find_tensor("blk.0.attn_gate.weight") != nullptr, "qwen3next qkvz split gate present");
    check(file.find_tensor("blk.0.ssm_ba.weight") != nullptr, "qwen3next in_proj_ba present");
    const auto * in_norm = file.find_tensor("blk.0.attn_norm.weight");
    check(in_norm != nullptr && read_f32(*in_norm)[0] == 801.0f, "qwen3next norm+1 shift");
    const auto * lin_norm = file.find_tensor("blk.0.ssm_norm.weight");
    check(lin_norm != nullptr && read_f32(*lin_norm)[0] == 400.0f, "qwen3next linear_attn norm NOT shifted");
    const auto * gate_exps = file.find_tensor("blk.0.ffn_gate_exps.weight");
    check(gate_exps != nullptr && gate_exps->dimensions == std::vector<uint64_t>({ 8, 16, 2 }),
          "qwen3next experts stacked");
}

void test_clover_moe() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"CloverMoeModelLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":4,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
        "\"layer_types\":[\"linear_attention\"],\"full_attention_interval\":4,"
        "\"linear_conv_kernel_dim\":4,\"linear_key_head_dim\":2,\"linear_value_head_dim\":2,"
        "\"linear_num_key_heads\":1,\"linear_num_value_heads\":2,"
        "\"moe_intermediate_size\":16,\"num_experts\":2,\"num_shared_experts\":1}";
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
        { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
        { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
        { "model.layers.0.linear_attn.in_proj_qkv.weight", { 8, 8 }, seq(0, 64) },
        { "model.layers.0.linear_attn.in_proj_z.weight", { 4, 8 }, seq(100, 32) },
        { "model.layers.0.linear_attn.conv1d.weight", { 8, 1, 4 }, seq(200, 32) },
        { "model.layers.0.linear_attn.dt_proj.weight", { 2, 8 }, seq(300, 16) },
        { "model.layers.0.linear_attn.A_log", { 2 }, { 0.0f, 0.0f } },
        { "model.layers.0.linear_attn.norm.weight", { 8 }, seq(400, 8) },
        { "model.layers.0.linear_attn.out_proj.weight", { 8, 4 }, seq(500, 32) },
        { "model.layers.0.linear_attn.in_proj_a.weight", { 2, 8 }, seq(600, 16) },
        { "model.layers.0.linear_attn.in_proj_b.weight", { 2, 8 }, seq(700, 16) },
        { "model.layers.0.linear_attn.conv_right_weight", { 8, 4 }, seq(800, 32) },
        { "model.layers.0.mlp.gate.weight", { 2, 8 }, seq(450, 16) },
        { "model.layers.0.mlp.experts.0.gate_proj.weight", { 16, 8 }, seq(2000, 128) },
        { "model.layers.0.mlp.experts.0.up_proj.weight", { 16, 8 }, seq(2100, 128) },
        { "model.layers.0.mlp.experts.0.down_proj.weight", { 8, 16 }, seq(2200, 128) },
        { "model.layers.0.mlp.experts.1.gate_proj.weight", { 16, 8 }, seq(2300, 128) },
        { "model.layers.0.mlp.experts.1.up_proj.weight", { 16, 8 }, seq(2400, 128) },
        { "model.layers.0.mlp.experts.1.down_proj.weight", { 8, 16 }, seq(2500, 128) },
    };
    const auto dir = make_fixture_dir("fixture_clover", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_clover.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "clover_moe"), "clover_moe arch");
    check(meta_is_u32(file, "clover_moe.expert_shared_count", 1), "clover shared count");
    bool bd_dropped = false;
    for (const std::string & s : report.skipped_tensors) {
        bd_dropped = bd_dropped || s.find("conv_right_weight") != std::string::npos;
    }
    check(bd_dropped, "clover conv_right_weight dropped recorded");
    const auto * qkv = file.find_tensor("blk.0.attn_qkv.weight");
    check(qkv != nullptr, "clover qkv present");
    if (qkv != nullptr) {
        // V rows (rows 4..7: heads grouped [k0v0,k0v1] single k) tiled identical for 1 k-head.
        check(rows_match(read_f32(*qkv), 8, 4, seq(32, 8)), "clover qkv v rows preserved (1 k-head)");
    }
    check(file.find_tensor("blk.0.ssm_alpha.weight") != nullptr, "clover in_proj_a -> ssm_alpha");
    check(file.find_tensor("blk.0.ssm_beta.weight") != nullptr, "clover in_proj_b -> ssm_beta");
    const auto * gate_exps = file.find_tensor("blk.0.ffn_gate_exps.weight");
    check(gate_exps != nullptr && gate_exps->dimensions == std::vector<uint64_t>({ 8, 16, 2 }),
          "clover experts stacked");
}

void test_metis16() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"Metis16ForCausalLM\"],\"hidden_size\":4,\"num_hidden_layers\":1,"
        "\"num_attention_heads\":1,\"num_key_value_heads\":1,\"vocab_size\":5,"
        "\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
        "\"num_passes\":2,\"n_streams\":2,\"attention_layer_indices\":[0],"
        "\"expert_intermediate_size\":8,\"shared_expert_intermediate_size\":8,\"latent_dim\":4,"
        "\"mamba_expand\":2,\"mamba_d_conv\":4,\"mamba_d_state\":16,\"mamba_head_dim\":8,"
        "\"mamba_n_groups\":1,\"mamba_norm_eps\":1e-5,"
        "\"memory_dim\":4,\"route_feature_dim\":2,\"continuation_logit_limit\":10.0,"
        "\"attention_pass_lora_rank\":2,\"mhc_sinkhorn_iterations\":2,"
        "\"num_experts\":2,\"n_routed_experts\":2,\"num_experts_per_tok\":1,\"max_routed_k\":2,\"eos_token_id\":[4,5]}";
    std::vector<FixtureTensor> tensors = {
        { "embedding.weight", { 5, 4 }, seq(100, 20) },
        { "norm.weight", { 4 }, seq(60, 4) },
        { "lm_head.weight", { 5, 4 }, seq(1100, 20) },
        { "stream_embeddings", { 2, 5, 4 }, seq(200, 40) },
        { "pass_embeddings", { 2, 4 }, { 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f } },
        { "depth_budget.multiplier", { 1 }, { 1.0f } },
        { "depth_memory.pass_embeddings", { 2, 4 }, seq(300, 8) },
        { "depth_memory.anchor_embeddings", { 2, 4 }, seq(400, 8) },
        { "depth_memory.state_write.weight", { 4, 4 }, seq(500, 16) },
        { "depth_memory.state_write.bias", { 4 }, seq(600, 4) },
        { "depth_memory.metadata_write.weight", { 4, 4 }, seq(700, 16) },
        { "depth_memory.metadata_write.bias", { 4 }, seq(800, 4) },
        { "depth_memory.query.weight", { 4, 4 }, seq(900, 16) },
        { "depth_memory.key.weight", { 4, 4 }, seq(1000, 16) },
        { "depth_memory.value.weight", { 4, 4 }, seq(1100, 16) },
        { "depth_memory.output.weight", { 4, 4 }, seq(1200, 16) },
        { "depth_memory.route_projection.weight", { 4, 13 }, seq(1300, 52) },
        { "depth_memory.stream_gate", { 4, 4 }, seq(1400, 16) },
        { "depth_memory.stream_gate_bias", { 4 }, seq(1500, 4) },
        { "continuation.hidden.weight", { 4, 13 }, seq(1600, 52) },
        { "continuation.output.weight", { 5, 4 }, seq(1700, 20) },
        { "layers.0.mixer_connection.norm.weight", { 4 }, seq(60, 4) },
        { "layers.0.mixer_connection.controller.weight", { 8, 4 }, { 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1,
                                                                     1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1 } },
        { "layers.0.mixer_connection.controller.bias", { 8 }, std::vector<float>(8, 0.0f) },
        { "layers.0.mixer_connection.mix_logits", { 4 }, { 0.0f, 0.0f, 0.0f, 0.0f } },
        { "layers.0.mixer_connection.read_logits", { 4 }, { 0.0f, 0.0f, 0.0f, 0.0f } },
        { "layers.0.mixer_connection.write_logits", { 4 }, { 0.0f, 0.0f, 0.0f, 0.0f } },
        { "layers.0.mixer.impl.mixer.in_proj.weight", { 8, 4 }, seq(0, 32) },
        { "layers.0.mixer.qkv.weight", { 12, 4 }, seq(0, 48) },
        { "layers.0.mixer.out.weight", { 4, 4 }, seq(400, 16) },
        { "layers.0.mixer.pass_lora_down.weight", { 2, 4 }, seq(500, 8) },
        { "layers.0.mixer.pass_lora_up.weight", { 4, 2 }, seq(600, 8) },
        { "layers.0.mixer.pass_gates", { 4, 4 }, seq(700, 16) },
        { "layers.0.mixer.impl.mixer.conv1d.weight", { 8, 1, 4 }, seq(200, 32) },
        { "layers.0.mixer.impl.mixer.dt_bias", { 8 }, seq(300, 8) },
        { "layers.0.mixer.impl.mixer.A_log", { 8 }, std::vector<float>(8, 0.0f) },
        { "layers.0.mixer.impl.mixer.D", { 8 }, seq(500, 8) },
        { "layers.0.mixer.impl.mixer.norm.weight", { 8 }, seq(600, 8) },
        { "layers.0.mixer.impl.mixer.out_proj.weight", { 4, 8 }, seq(700, 32) },
        { "layers.0.moe_connection.norm.weight", { 4 }, seq(70, 4) },
        { "layers.0.moe_connection.controller.weight", { 8, 4 }, { 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1,
                                                                   1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1 } },
        { "layers.0.moe_connection.controller.bias", { 8 }, std::vector<float>(8, 0.0f) },
        { "layers.0.moe_connection.mix_logits", { 4 }, std::vector<float>(4, 0.0f) },
        { "layers.0.moe_connection.read_logits", { 4 }, std::vector<float>(4, 0.0f) },
        { "layers.0.moe_connection.write_logits", { 4 }, std::vector<float>(4, 0.0f) },
        { "layers.0.moe.expert_router.weight", { 2, 4 }, seq(450, 8) },
        { "layers.0.moe.selection_bias", { 2 }, seq(460, 2) },
        { "layers.0.moe.expert_embeddings", { 2, 8 }, seq(470, 16) },
        { "layers.0.moe.latent_down.weight", { 4, 4 }, seq(800, 16) },
        { "layers.0.moe.latent_up.weight", { 4, 4 }, seq(900, 16) },
        { "layers.0.moe.local_experts.down.weight", { 4, 8 }, seq(1000, 32) },
        { "layers.0.moe.local_experts.gate_up.weight", { 16, 4 }, seq(2000, 64) },
        { "layers.0.moe.shared_expert.gate_up.weight", { 16, 4 }, seq(2100, 64) },
        { "layers.0.moe.shared_expert.down.weight", { 4, 8 }, seq(2200, 32) },
    };
    const auto dir = make_fixture_dir("fixture_metis16", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_metis16.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "metis16"), "metis16 arch");
    check(meta_is_u32(file, "metis16.block_count", 2), "metis16 expanded block_count passes*layers");
    check(meta_is_u32(file, "metis16.metis.pass_count", 2), "metis16 pass count");
    check(meta_is_u32(file, "metis16.hyper_connection.count", 2), "metis16 hc count n_streams");
    check(meta_is_u32(file, "metis16.attention.pass_lora_rank", 2), "metis16 pass lora rank");
    check(meta_is_u32(file, "tokenizer.ggml.eot_token_id", 4), "metis16 eot first eos entry");
    const auto * mix = file.find_tensor("blk.0.hc_attn_mix.weight");
    check(mix != nullptr, "metis16 hc attn mix generated");
    if (mix != nullptr) {
        const std::vector<float> d = read_f32(*mix);
        check(d.size() == 8 && std::abs(d[0] + d[1] - 1.0f) < 2e-2f && d[0] > 0.5f && d[0] < 0.95f,
              "metis16 sinkhorn rows ~sum to 1, diagonal-biased");
    }
    check(file.find_tensor("depth_mem_entry_bias") != nullptr, "metis16 entry bias generated");
    check(file.find_tensor("stream_embd.weight") != nullptr, "metis16 stream_embd present");
    const auto * conv = file.find_tensor("blk.0.ssm_conv1d.weight");
    check(conv != nullptr && conv->dimensions == std::vector<uint64_t>({ 4, 8 }), "metis16 conv squeeze(1)");
    const auto * route0 = file.find_tensor("depth_mem_route_state.weight");
    check(route0 != nullptr && route0->dimensions == std::vector<uint64_t>({ 4, 4 }), "metis16 route split state dims");
    check(file.find_tensor("depth_mem_route_hist.weight") != nullptr, "metis16 route split hist present");
    check(file.find_tensor("cont_hidden_route.weight") != nullptr, "metis16 continuation split present");
    check(file.find_tensor("blk.0.ffn_gate_shexp.weight") != nullptr, "metis16 shared gate_up split gate");
}

void test_raon1() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"Raon1MiniForCausalLM\"],\"hidden_size\":4,\"intermediate_size\":8,"
        "\"num_hidden_layers\":2,\"num_attention_heads\":1,\"num_key_value_heads\":1,\"head_dim\":4,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
        "\"rda_config\":{\"num_heads\":1,\"head_dim\":4,\"conv_kernel_size\":4,\"full_rank_gate\":true,"
        "\"mla_layers\":[2],\"rda_layers\":[1],\"gate_lower_bound\":-5.0},"
        "\"mla_use_nope\":true,\"mla_use_output_gate\":true,\"hidden_act\":\"situ\","
        "\"moe_router_activation_func\":\"sigmoid\",\"moe_layer_freq\":1,"
        "\"q_lora_rank\":4,\"kv_lora_rank\":4,\"qk_rope_head_dim\":2,\"qk_nope_head_dim\":2,"
        "\"v_head_dim\":2,\"moe_intermediate_size\":8,\"num_shared_experts\":1,"
        "\"first_k_dense_replace\":0,\"routed_scaling_factor\":1.5,\"moe_renormalize\":true,"
        "\"activation_situ_beta\":0.5,\"activation_situ_linear_beta\":0.25,\"num_experts\":2}";
    auto mhc_tensors = [](uint64_t bid) {
        std::vector<FixtureTensor> out;
        const std::string pre = "model.layers." + std::to_string(bid) + ".";
        const char * sites[] = { "self_attn_raon_mhc", "mlp_raon_mhc" };
        int s = 0;
        for (const char * site : sites) {
            const std::string p = pre + site + ".";
            out.push_back({ p + "phi_pre.weight", { 2, 4 }, seq(100 * s + bid * 10, 8) });
            out.push_back({ p + "phi_post.weight", { 2, 4 }, seq(200 * s + bid * 10, 8) });
            out.push_back({ p + "res.phi_z.weight", { 2, 4 }, seq(300 * s + bid * 10, 8) });
            out.push_back({ p + "b_pre.weight", { 2 }, seq(400 * s + bid * 10, 2) });
            out.push_back({ p + "b_post.weight", { 2 }, seq(500 * s + bid * 10, 2) });
            out.push_back({ p + "res.b_z.weight", { 2 }, seq(600 * s + bid * 10, 2) });
            out.push_back({ p + "alpha_pre.weight", { 1 }, { 0.1f } });
            out.push_back({ p + "alpha_post.weight", { 1 }, { 0.2f } });
            out.push_back({ p + "res.alpha_z.weight", { 1 }, { 0.3f } });
            out.push_back({ p + "res.eta.weight", { 1 }, { 0.4f } });
            ++s;
        }
        return out;
    };
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 4 }, seq(100, 20) },
        { "model.norm.weight", { 4 }, seq(60, 4) },
        { "lm_head.weight", { 5, 4 }, seq(1100, 20) },
        // layer 0: RDA linear attention
        { "model.layers.0.input_layernorm.weight", { 4 }, seq(800, 4) },
        { "model.layers.0.post_attention_layernorm.weight", { 4 }, seq(900, 4) },
        { "model.layers.0.self_attn.q_conv1d.weight", { 8, 4 }, seq(200, 32) },
        { "model.layers.0.self_attn.k_conv1d.weight", { 8, 4 }, seq(300, 32) },
        { "model.layers.0.self_attn.v_conv1d.weight", { 8, 4 }, seq(400, 32) },
        { "model.layers.0.self_attn.dt_proj.weight", { 4, 4 }, seq(500, 16) },
        { "model.layers.0.self_attn.A_log", { 4 }, std::vector<float>(4, 0.0f) },
        { "model.layers.0.self_attn.b_proj.weight", { 4, 4 }, seq(600, 16) },
        { "model.layers.0.self_attn.f_a_proj.weight", { 4, 4 }, seq(700, 16) },
        { "model.layers.0.self_attn.f_b_proj.weight", { 4, 4 }, seq(800, 16) },
        { "model.layers.0.self_attn.rda_w_proj.weight", { 4, 4 }, seq(900, 16) },
        { "model.layers.0.self_attn.o_norm.weight", { 4 }, seq(950, 4) },
        { "model.layers.0.self_attn.g_proj.weight", { 4, 4 }, seq(1000, 16) },
        // layer 1: MLA full attention
        { "model.layers.1.input_layernorm.weight", { 4 }, seq(1800, 4) },
        { "model.layers.1.post_attention_layernorm.weight", { 4 }, seq(1900, 4) },
        { "model.layers.1.self_attn.q_a_proj.weight", { 4, 4 }, seq(0, 16) },
        { "model.layers.1.self_attn.q_b_proj.weight", { 4, 4 }, seq(100, 16) },
        { "model.layers.1.self_attn.kv_a_proj_with_mqa.weight", { 4, 4 }, seq(200, 16) },
        { "model.layers.1.self_attn.kv_b_proj.weight", { 4, 4 }, seq(0, 16) },
        { "model.layers.1.self_attn.o_proj.weight", { 4, 4 }, seq(400, 16) },
        { "model.layers.1.self_attn.q_a_layernorm.weight", { 4 }, seq(1600, 4) },
        { "model.layers.1.self_attn.kv_a_layernorm.weight", { 4 }, seq(1610, 4) },
        { "model.layers.1.self_attn.g_proj.weight", { 4, 4 }, seq(1700, 16) },
    };
    for (uint64_t bid = 0; bid < 2; ++bid) {
        for (auto & t : mhc_tensors(bid))
            tensors.push_back(std::move(t));
        tensors.push_back(
            { "model.layers." + std::to_string(bid) + ".moe.gate.weight", { 2, 4 }, seq(450 + bid * 100, 8) });
        tensors.push_back(
            { "model.layers." + std::to_string(bid) + ".moe.gate.e_score_correction", { 2 }, seq(460 + bid * 100, 2) });
        tensors.push_back({ "model.layers." + std::to_string(bid) + ".moe.experts.0.gate_proj.weight",
                            { 8, 4 },
                            seq(2000 + bid * 1000, 32) });
        tensors.push_back({ "model.layers." + std::to_string(bid) + ".moe.experts.0.up_proj.weight",
                            { 8, 4 },
                            seq(2100 + bid * 1000, 32) });
        tensors.push_back({ "model.layers." + std::to_string(bid) + ".moe.experts.0.down_proj.weight",
                            { 4, 8 },
                            seq(2200 + bid * 1000, 32) });
        tensors.push_back({ "model.layers." + std::to_string(bid) + ".moe.experts.1.gate_proj.weight",
                            { 8, 4 },
                            seq(2300 + bid * 1000, 32) });
        tensors.push_back({ "model.layers." + std::to_string(bid) + ".moe.experts.1.up_proj.weight",
                            { 8, 4 },
                            seq(2400 + bid * 1000, 32) });
        tensors.push_back({ "model.layers." + std::to_string(bid) + ".moe.experts.1.down_proj.weight",
                            { 4, 8 },
                            seq(2500 + bid * 1000, 32) });
        tensors.push_back({ "model.layers." + std::to_string(bid) + ".moe.shared_experts.gate_proj.weight",
                            { 8, 4 },
                            seq(2600 + bid * 1000, 32) });
        tensors.push_back({ "model.layers." + std::to_string(bid) + ".moe.shared_experts.up_proj.weight",
                            { 8, 4 },
                            seq(2700 + bid * 1000, 32) });
        tensors.push_back({ "model.layers." + std::to_string(bid) + ".moe.shared_experts.down_proj.weight",
                            { 4, 8 },
                            seq(2800 + bid * 1000, 32) });
        tensors.push_back(
            { "model.layers." + std::to_string(bid) + ".mlp.gate_proj.weight", { 8, 4 }, seq(3000 + bid * 1000, 32) });
        tensors.push_back(
            { "model.layers." + std::to_string(bid) + ".mlp.up_proj.weight", { 8, 4 }, seq(3100 + bid * 1000, 32) });
        tensors.push_back(
            { "model.layers." + std::to_string(bid) + ".mlp.down_proj.weight", { 4, 8 }, seq(3200 + bid * 1000, 32) });
    }
    tensors.push_back({ "model.layers.2.input_layernorm.weight", { 4 }, seq(9999, 4) });
    const auto dir = make_fixture_dir("fixture_raon1", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_raon1.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "raon1"), "raon1 arch");
    check(meta_is_u32(file, "raon1.ssm.conv_kernel", 4), "raon1 conv kernel");
    check(meta_is_u32(file, "raon1.ssm.time_step_rank", 128), "raon1 decay rank default");
    check(meta_is_f32(file, "raon1.kda.gate_lower_bound", -5.0f), "raon1 gate lower bound");
    check(meta_is_f32(file, "raon1.activation.situ_beta", 0.5f), "raon1 situ beta");
    check(meta_is_u32(file, "raon1.hyper_connection.count", 4), "raon1 hc streams default");
    const auto * kv = file.find_metadata("raon1.attention.head_count_kv");
    check(kv != nullptr && kv->array_value.size() == 2 && kv->array_value[0].unsigned_value == 0 &&
              kv->array_value[1].unsigned_value == 1,
          "raon1 per-layer kv array [0,1]");
    check(file.find_tensor("blk.0.hc_attn_fn.weight") != nullptr, "raon1 hc attn fn generated");
    check(file.find_tensor("blk.0.hc_attn_scale.weight") != nullptr, "raon1 hc attn scale generated");
    check(file.find_tensor("blk.1.hc_ffn_base.weight") != nullptr, "raon1 hc ffn base generated");
    check(file.find_tensor("blk.0.ssm_g.weight") != nullptr, "raon1 g_proj on RDA layer -> ssm_g");
    check(file.find_tensor("blk.1.attn_gate.weight") != nullptr, "raon1 g_proj on MLA layer -> attn_gate");
    const auto * conv = file.find_tensor("blk.0.ssm_conv1d_q.weight");
    check(conv != nullptr && conv->dimensions == std::vector<uint64_t>({ 4, 1, 8, 1 }), "raon1 conv view dims");
    const auto * kb = file.find_tensor("blk.1.attn_k_b.weight");
    check(kb != nullptr && kb->dimensions == std::vector<uint64_t>({ 2, 4, 1 }), "raon1 k_b split dims");
    check(file.find_tensor("blk.0.ffn_gate_shexp.weight") != nullptr, "raon1 shared gate present");
    bool mtp_dropped = false;
    for (const std::string & s : report.skipped_tensors) {
        mtp_dropped = mtp_dropped || s == "model.layers.2.input_layernorm.weight";
    }
    check(mtp_dropped, "raon1 MTP layer dropped recorded");
}

void test_kimi_linear() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"KimiLinearForCausalLM\"],\"hidden_size\":4,\"intermediate_size\":16,"
        "\"num_hidden_layers\":2,\"num_attention_heads\":1,\"num_key_value_heads\":1,\"head_dim\":4,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
        "\"linear_attn_config\":{\"full_attn_layers\":[2],\"short_conv_kernel_size\":4,\"head_dim\":4},"
        "\"q_lora_rank\":4,\"kv_lora_rank\":4,\"qk_nope_head_dim\":2,\"qk_rope_head_dim\":2,"
        "\"v_head_dim\":2,\"moe_intermediate_size\":16,\"num_shared_experts\":1,"
        "\"first_k_dense_replace\":1,\"routed_scaling_factor\":2.446,\"num_experts\":2}";
    auto mlp_tensors = [](uint64_t bid) {
        return std::vector<FixtureTensor>{
            { "model.layers." + std::to_string(bid) + ".block_sparse_moe.gate.weight",
              { 2, 4 },
              seq(450 + bid * 100, 8) },
            { "model.layers." + std::to_string(bid) + ".block_sparse_moe.gate.e_score_correction",
              { 2 },
              seq(460 + bid * 100, 2) },
            { "model.layers." + std::to_string(bid) + ".block_sparse_moe.experts.0.w1.weight",
              { 8, 4 },
              seq(2000 + bid * 1000, 32) },
            { "model.layers." + std::to_string(bid) + ".block_sparse_moe.experts.0.w3.weight",
              { 8, 4 },
              seq(2100 + bid * 1000, 32) },
            { "model.layers." + std::to_string(bid) + ".block_sparse_moe.experts.0.w2.weight",
              { 4, 8 },
              seq(2200 + bid * 1000, 32) },
            { "model.layers." + std::to_string(bid) + ".block_sparse_moe.experts.1.w1.weight",
              { 8, 4 },
              seq(2300 + bid * 1000, 32) },
            { "model.layers." + std::to_string(bid) + ".block_sparse_moe.experts.1.w3.weight",
              { 8, 4 },
              seq(2400 + bid * 1000, 32) },
            { "model.layers." + std::to_string(bid) + ".block_sparse_moe.experts.1.w2.weight",
              { 4, 8 },
              seq(2500 + bid * 1000, 32) },
            { "model.layers." + std::to_string(bid) + ".block_sparse_moe.shared_experts.gate_proj.weight",
              { 8, 4 },
              seq(2600 + bid * 1000, 32) },
            { "model.layers." + std::to_string(bid) + ".block_sparse_moe.shared_experts.up_proj.weight",
              { 8, 4 },
              seq(2700 + bid * 1000, 32) },
            { "model.layers." + std::to_string(bid) + ".block_sparse_moe.shared_experts.down_proj.weight",
              { 4, 8 },
              seq(2800 + bid * 1000, 32) },
        };
    };
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 4 }, seq(100, 20) },
        { "model.norm.weight", { 4 }, seq(60, 4) },
        { "lm_head.weight", { 5, 4 }, seq(1100, 20) },
        { "model.layers.0.input_layernorm.weight", { 4 }, seq(800, 4) },
        { "model.layers.0.post_attention_layernorm.weight", { 4 }, seq(900, 4) },
        { "model.layers.0.self_attn.q_conv1d.weight", { 8, 4 }, seq(200, 32) },
        { "model.layers.0.self_attn.k_conv1d.weight", { 8, 4 }, seq(300, 32) },
        { "model.layers.0.self_attn.v_conv1d.weight", { 8, 4 }, seq(400, 32) },
        { "model.layers.0.self_attn.dt_proj.weight", { 4, 4 }, seq(500, 16) },
        { "model.layers.0.self_attn.A_log", { 4 }, std::vector<float>(4, 0.0f) },
        { "model.layers.0.self_attn.b_proj.weight", { 4, 4 }, seq(600, 16) },
        { "model.layers.0.self_attn.f_a_proj.weight", { 4, 4 }, seq(700, 16) },
        { "model.layers.0.self_attn.f_b_proj.weight", { 4, 4 }, seq(800, 16) },
        { "model.layers.0.self_attn.o_norm.weight", { 4 }, seq(900, 4) },
        { "model.layers.1.input_layernorm.weight", { 4 }, seq(1800, 4) },
        { "model.layers.1.post_attention_layernorm.weight", { 4 }, seq(1900, 4) },
        { "model.layers.1.self_attn.q_a_proj.weight", { 4, 4 }, seq(0, 16) },
        { "model.layers.1.self_attn.q_b_proj.weight", { 4, 4 }, seq(100, 16) },
        { "model.layers.1.self_attn.kv_a_proj_with_mqa.weight", { 4, 4 }, seq(200, 16) },
        { "model.layers.1.self_attn.kv_b_proj.weight", { 4, 4 }, seq(0, 16) },
        { "model.layers.1.self_attn.o_proj.weight", { 4, 4 }, seq(400, 16) },
        { "model.layers.1.self_attn.q_a_layernorm.weight", { 4 }, seq(1600, 4) },
        { "model.layers.1.self_attn.kv_a_layernorm.weight", { 4 }, seq(1610, 4) },
    };
    for (uint64_t bid = 0; bid < 2; ++bid) {
        for (auto & t : mlp_tensors(bid))
            tensors.push_back(std::move(t));
    }
    const auto dir = make_fixture_dir("fixture_kimi_linear", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_kimi_linear.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "kimi-linear"), "kimi-linear arch");
    check(meta_is_u32(file, "kimi-linear.ssm.conv_kernel", 4), "kimi conv kernel");
    check(meta_is_u32(file, "kimi-linear.kda.head_dim", 4), "kimi kda head dim");
    check(meta_is_u32(file, "kimi-linear.attention.kv_lora_rank", 4), "kimi kv lora");
    check(meta_is_u32(file, "kimi-linear.leading_dense_block_count", 1), "kimi leading dense");
    check(meta_is_f32(file, "kimi-linear.expert_weights_scale", 2.446f), "kimi weights scale");
    const auto * kv = file.find_metadata("kimi-linear.attention.head_count_kv");
    check(kv != nullptr && kv->array_value.size() == 2 && kv->array_value[0].unsigned_value == 0 &&
              kv->array_value[1].unsigned_value == 1,
          "kimi per-layer kv array [0,1]");
    const auto * conv = file.find_tensor("blk.0.ssm_conv1d_q.weight");
    check(conv != nullptr && conv->dimensions == std::vector<uint64_t>({ 4, 1, 8, 1 }), "kimi conv view dims");
    const auto * a = file.find_tensor("blk.0.ssm_a");
    check(a != nullptr && read_f32(*a)[0] == -1.0f, "kimi A_log -exp");
    check(file.find_tensor("blk.0.ssm_beta.weight") != nullptr, "kimi b_proj -> ssm_beta");
    check(file.find_tensor("blk.0.ssm_f_a.weight") != nullptr, "kimi f_a present");
    const auto * kb = file.find_tensor("blk.1.attn_k_b.weight");
    check(kb != nullptr && kb->dimensions == std::vector<uint64_t>({ 2, 4, 1 }), "kimi k_b split dims");
    const auto * gate_exps = file.find_tensor("blk.0.ffn_gate_exps.weight");
    check(gate_exps != nullptr && gate_exps->dimensions == std::vector<uint64_t>({ 4, 8, 2 }), "kimi experts stacked");
    check(file.find_tensor("blk.0.ffn_gate_shexp.weight") != nullptr, "kimi shared gate present");
}

void test_lfm2() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"Lfm2ForCausalLM\"],\"hidden_size\":4,\"intermediate_size\":8,"
        "\"block_ff_dim\":12,\"block_auto_adjust_ff_dim\":true,\"block_ffn_dim_multiplier\":null,"
        "\"block_multiple_of\":256,"
        "\"num_hidden_layers\":2,\"num_attention_heads\":1,\"num_key_value_heads\":1,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"norm_eps\":1e-5,\"conv_L_cache\":4,"
        "\"layer_types\":[\"conv\",\"full\"]}";
    auto layer = [](uint64_t bid, bool conv) {
        std::vector<FixtureTensor> out = {
            { "model.layers." + std::to_string(bid) + ".operator_norm.weight", { 4 }, seq(800 + bid * 100, 4) },
            { "model.layers." + std::to_string(bid) + ".feed_forward.w1.weight", { 8, 4 }, seq(bid * 1000, 32) },
            { "model.layers." + std::to_string(bid) + ".feed_forward.w3.weight", { 8, 4 }, seq(100 + bid * 1000, 32) },
            { "model.layers." + std::to_string(bid) + ".feed_forward.w2.weight", { 4, 8 }, seq(200 + bid * 1000, 32) },
        };
        if (conv) {
            out.push_back({ "model.layers." + std::to_string(bid) + ".conv.conv.weight",
                            { 8, 1, 4 },
                            seq(300 + bid * 1000, 32) });
            out.push_back({ "model.layers." + std::to_string(bid) + ".conv.in_proj.weight",
                            { 8, 4 },
                            seq(400 + bid * 1000, 32) });
            out.push_back({ "model.layers." + std::to_string(bid) + ".conv.out_proj.weight",
                            { 4, 8 },
                            seq(500 + bid * 1000, 32) });
        } else {
            out.push_back({ "model.layers." + std::to_string(bid) + ".self_attn.q_proj.weight",
                            { 4, 4 },
                            seq(300 + bid * 1000, 16) });
            out.push_back({ "model.layers." + std::to_string(bid) + ".self_attn.k_proj.weight",
                            { 4, 4 },
                            seq(400 + bid * 1000, 16) });
            out.push_back({ "model.layers." + std::to_string(bid) + ".self_attn.v_proj.weight",
                            { 4, 4 },
                            seq(500 + bid * 1000, 16) });
            out.push_back({ "model.layers." + std::to_string(bid) + ".self_attn.out_proj.weight",
                            { 4, 4 },
                            seq(600 + bid * 1000, 16) });
            out.push_back(
                { "model.layers." + std::to_string(bid) + ".self_attn.q_norm.weight", { 4 }, seq(700 + bid * 100, 4) });
            out.push_back(
                { "model.layers." + std::to_string(bid) + ".self_attn.k_norm.weight", { 4 }, seq(710 + bid * 100, 4) });
        }
        return out;
    };
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 4 }, seq(100, 20) },
        { "model.embedding_norm.weight", { 4 }, seq(50, 4) },
        { "model.norm.weight", { 4 }, seq(60, 4) },
        { "lm_head.weight", { 5, 4 }, seq(1100, 20) },
        { "conformer.layers.0.self_attn.linear_q.weight", { 4 }, seq(9999, 4) },
    };
    for (auto & t : layer(0, true))
        tensors.push_back(std::move(t));
    for (auto & t : layer(1, false))
        tensors.push_back(std::move(t));
    const auto dir = make_fixture_dir("fixture_lfm2", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_lfm2.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "lfm2"), "lfm2 arch");
    check(meta_is_u32(file, "lfm2.feed_forward_length", 256), "lfm2 ff length auto-adjusted to multiple");
    check(meta_is_u32(file, "lfm2.shortconv.l_cache", 4), "lfm2 shortconv cache");
    const auto * kv = file.find_metadata("lfm2.attention.head_count_kv");
    check(kv != nullptr && kv->array_value.size() == 2 && kv->array_value[0].unsigned_value == 0 &&
              kv->array_value[1].unsigned_value == 1,
          "lfm2 per-layer kv array [0,1]");
    const auto * conv = file.find_tensor("blk.0.shortconv.conv.weight");
    check(conv != nullptr && conv->dimensions == std::vector<uint64_t>({ 4, 8 }), "lfm2 conv squeeze dims");
    check(file.find_tensor("token_embd_norm.weight") != nullptr, "lfm2 embedding_norm present");
    check(file.find_tensor("blk.1.attn_q.weight") != nullptr, "lfm2 attn layer q present");
    bool audio_dropped = false;
    for (const std::string & s : report.skipped_tensors) {
        audio_dropped = audio_dropped || s.find("conformer.") != std::string::npos;
    }
    check(audio_dropped, "lfm2 audio tensors dropped recorded");
}

void test_lfm2moe() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"Lfm2MoeForCausalLM\"],\"hidden_size\":4,\"intermediate_size\":8,"
        "\"block_ff_dim\":12,\"block_auto_adjust_ff_dim\":false,\"block_ffn_dim_multiplier\":null,"
        "\"block_multiple_of\":256,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":1,\"num_key_value_heads\":1,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"norm_eps\":1e-5,\"conv_L_cache\":4,"
        "\"layer_types\":[\"full\"],\"num_experts\":2}";
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 4 }, seq(100, 20) },
        { "model.embedding_norm.weight", { 4 }, seq(50, 4) },
        { "model.norm.weight", { 4 }, seq(60, 4) },
        { "lm_head.weight", { 5, 4 }, seq(1100, 20) },
        { "model.layers.0.operator_norm.weight", { 4 }, seq(800, 4) },
        { "model.layers.0.self_attn.q_proj.weight", { 4, 4 }, seq(0, 16) },
        { "model.layers.0.self_attn.k_proj.weight", { 4, 4 }, seq(200, 16) },
        { "model.layers.0.self_attn.v_proj.weight", { 4, 4 }, seq(300, 16) },
        { "model.layers.0.self_attn.out_proj.weight", { 4, 4 }, seq(400, 16) },
        { "model.layers.0.self_attn.q_norm.weight", { 4 }, seq(1300, 4) },
        { "model.layers.0.self_attn.k_norm.weight", { 4 }, seq(1400, 4) },
        { "model.layers.0.feed_forward.gate.weight", { 2, 4 }, seq(450, 8) },
        { "model.layers.0.feed_forward.expert_bias", { 2 }, seq(460, 2) },
        { "model.layers.0.feed_forward.experts.0.w1.weight", { 8, 4 }, seq(2000, 32) },
        { "model.layers.0.feed_forward.experts.0.w3.weight", { 8, 4 }, seq(2100, 32) },
        { "model.layers.0.feed_forward.experts.0.w2.weight", { 4, 8 }, seq(2200, 32) },
        { "model.layers.0.feed_forward.experts.1.w1.weight", { 8, 4 }, seq(2300, 32) },
        { "model.layers.0.feed_forward.experts.1.w3.weight", { 8, 4 }, seq(2400, 32) },
        { "model.layers.0.feed_forward.experts.1.w2.weight", { 4, 8 }, seq(2500, 32) },
    };
    const auto dir = make_fixture_dir("fixture_lfm2moe", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_lfm2moe.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "lfm2moe"), "lfm2moe arch");
    const auto * gate_exps = file.find_tensor("blk.0.ffn_gate_exps.weight");
    check(gate_exps != nullptr && gate_exps->dimensions == std::vector<uint64_t>({ 4, 8, 2 }),
          "lfm2moe experts stacked");
    check(file.find_tensor("blk.0.exp_probs_b") != nullptr, "lfm2moe expert_bias present");
}

void test_lfm3() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"Lfm3ForCausalLM\"],\"hidden_size\":4,\"intermediate_size\":8,"
        "\"num_hidden_layers\":2,\"num_attention_heads\":1,\"num_key_value_heads\":1,\"head_dim\":4,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,\"conv_L_cache\":4,"
        "\"sliding_window\":128,\"layer_types\":[\"conv\",\"sliding_attention\"],"
        "\"rope_parameters\":{\"full_attention\":{\"partial_rotary_factor\":0.5}}}";
    auto layer = [](uint64_t bid, bool conv) {
        std::vector<FixtureTensor> out = {
            { "model.layers." + std::to_string(bid) + ".operator_norm.weight", { 4 }, seq(800 + bid * 100, 4) },
            { "model.layers." + std::to_string(bid) + ".feed_forward.w1.weight", { 8, 4 }, seq(bid * 1000, 32) },
            { "model.layers." + std::to_string(bid) + ".feed_forward.w3.weight", { 8, 4 }, seq(100 + bid * 1000, 32) },
            { "model.layers." + std::to_string(bid) + ".feed_forward.w2.weight", { 4, 8 }, seq(200 + bid * 1000, 32) },
        };
        if (conv) {
            out.push_back({ "model.layers." + std::to_string(bid) + ".conv.conv.weight",
                            { 8, 1, 4 },
                            seq(300 + bid * 1000, 32) });
            out.push_back({ "model.layers." + std::to_string(bid) + ".conv.in_proj.weight",
                            { 8, 4 },
                            seq(400 + bid * 1000, 32) });
            out.push_back({ "model.layers." + std::to_string(bid) + ".conv.out_proj.weight",
                            { 4, 8 },
                            seq(500 + bid * 1000, 32) });
        } else {
            out.push_back({ "model.layers." + std::to_string(bid) + ".self_attn.q_proj.weight",
                            { 4, 4 },
                            seq(300 + bid * 1000, 16) });
            out.push_back({ "model.layers." + std::to_string(bid) + ".self_attn.k_proj.weight",
                            { 4, 4 },
                            seq(400 + bid * 1000, 16) });
            out.push_back({ "model.layers." + std::to_string(bid) + ".self_attn.v_proj.weight",
                            { 4, 4 },
                            seq(500 + bid * 1000, 16) });
            out.push_back({ "model.layers." + std::to_string(bid) + ".self_attn.out_proj.weight",
                            { 4, 4 },
                            seq(600 + bid * 1000, 16) });
            out.push_back(
                { "model.layers." + std::to_string(bid) + ".self_attn.q_norm.weight", { 4 }, seq(700 + bid * 100, 4) });
            out.push_back(
                { "model.layers." + std::to_string(bid) + ".self_attn.k_norm.weight", { 4 }, seq(710 + bid * 100, 4) });
            out.push_back({ "model.layers." + std::to_string(bid) + ".post_operator_norm.weight",
                            { 4 },
                            seq(720 + bid * 100, 4) });
            out.push_back(
                { "model.layers." + std::to_string(bid) + ".post_ffn_norm.weight", { 4 }, seq(730 + bid * 100, 4) });
        }
        return out;
    };
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 4 }, seq(100, 20) },
        { "model.embedding_norm.weight", { 4 }, seq(50, 4) },
        { "lm_head.weight", { 5, 4 }, seq(1100, 20) },
        { "encoder.layers.0.self_attn.q_proj.weight", { 4, 4 }, seq(9999, 16) },
    };
    for (auto & t : layer(0, true))
        tensors.push_back(std::move(t));
    for (auto & t : layer(1, false))
        tensors.push_back(std::move(t));
    const auto dir = make_fixture_dir("fixture_lfm3", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_lfm3.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "lfm3"), "lfm3 arch");
    check(meta_is_u32(file, "lfm3.rope.dimension_count", 4), "lfm3 rope dim head_dim");
    check(meta_is_u32(file, "lfm3.shortconv.l_cache", 4), "lfm3 shortconv cache");
    const auto * freqs = file.find_tensor("rope_freqs");
    check(freqs != nullptr && read_f32(*freqs) == std::vector<float>({ 1.0f, 1.0e30f }),
          "lfm3 partial rope freqs generated");
    const auto * pattern = file.find_metadata("lfm3.attention.sliding_window_pattern");
    check(pattern != nullptr && pattern->array_value.size() == 2 && !pattern->array_value[0].bool_value &&
              pattern->array_value[1].bool_value,
          "lfm3 sliding pattern [false,true]");
    bool media_dropped = false;
    for (const std::string & s : report.skipped_tensors) {
        media_dropped = media_dropped || s.find("encoder.") != std::string::npos;
    }
    check(media_dropped, "lfm3 media encoder tensors dropped recorded");
    check(file.find_tensor("blk.1.post_attention_norm.weight") != nullptr, "lfm3 post_operator_norm present");
}

void test_granite_hybrid() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"BambaForCausalLM\"],\"hidden_size\":4,\"intermediate_size\":8,"
        "\"num_hidden_layers\":2,\"num_attention_heads\":1,\"num_key_value_heads\":1,\"head_dim\":4,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
        "\"layer_types\":[\"mamba\",\"attention\"],"
        "\"mamba_expand\":2,\"mamba_n_groups\":1,\"mamba_d_state\":16,\"mamba_d_conv\":4,\"mamba_n_heads\":2,"
        "\"attn_rotary_emb\":4,\"shared_intermediate_size\":8,\"num_local_experts\":2}";
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 4 }, seq(100, 20) },
        { "model.norm.weight", { 4 }, seq(60, 4) },
        { "lm_head.weight", { 5, 4 }, seq(1100, 20) },
        { "model.layers.0.input_layernorm.weight", { 4 }, seq(800, 4) },
        { "model.layers.0.mamba.in_proj.weight", { 8, 4 }, seq(0, 32) },
        { "model.layers.0.mamba.conv1d.weight", { 8, 1, 4 }, seq(200, 32) },
        { "model.layers.0.mamba.A_log", { 8 }, std::vector<float>(8, 0.0f) },
        { "model.layers.0.mamba.D", { 8 }, seq(500, 8) },
        { "model.layers.0.mamba.norm.weight", { 8 }, seq(600, 8) },
        { "model.layers.0.mamba.out_proj.weight", { 4, 8 }, seq(700, 32) },
        { "model.layers.0.block_sparse_moe.router.layer.weight", { 2, 4 }, seq(450, 8) },
        { "model.layers.0.block_sparse_moe.input_linear.weight", { 2, 16, 4 }, seq(2000, 128) },
        { "model.layers.0.block_sparse_moe.output_linear.weight", { 2, 4, 8 }, seq(3000, 64) },
        { "model.layers.0.shared_mlp.input_linear.weight", { 16, 4 }, seq(3100, 64) },
        { "model.layers.0.shared_mlp.output_linear.weight", { 4, 8 }, seq(3200, 32) },
        { "model.layers.1.input_layernorm.weight", { 4 }, seq(1800, 4) },
        { "model.layers.1.attention.qkv_proj", { 12, 4 }, seq(0, 48) },
        { "model.layers.1.attention.dense.weight", { 4, 4 }, seq(400, 16) },
        { "model.layers.1.block_sparse_moe.router.layer.weight", { 2, 4 }, seq(1450, 8) },
        { "model.layers.1.block_sparse_moe.input_linear.weight", { 2, 16, 4 }, seq(4000, 128) },
        { "model.layers.1.block_sparse_moe.output_linear.weight", { 2, 4, 8 }, seq(5000, 64) },
        { "model.layers.1.shared_mlp.input_linear.weight", { 16, 4 }, seq(5100, 64) },
        { "model.layers.1.shared_mlp.output_linear.weight", { 4, 8 }, seq(5200, 32) },
    };
    const auto dir = make_fixture_dir("fixture_granite_hybrid", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_granite_hybrid.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "granitehybrid"), "granitehybrid arch");
    check(meta_is_u32(file, "granitehybrid.ssm.inner_size", 8), "granitehybrid ssm inner expand*d_model");
    check(meta_is_u32(file, "granitehybrid.ssm.time_step_rank", 2), "granitehybrid dt rank num_heads");
    check(meta_is_bool(file, "granitehybrid.rope.scaling.finetuned", true), "granitehybrid rope finetuned (Bamba)");
    const auto * kv = file.find_metadata("granitehybrid.attention.head_count_kv");
    check(kv != nullptr && kv->array_value.size() == 2 && kv->array_value[0].unsigned_value == 0 &&
              kv->array_value[1].unsigned_value == 1,
          "granitehybrid per-layer kv array [0,1]");
    const auto * conv = file.find_tensor("blk.0.ssm_conv1d.weight");
    check(conv != nullptr && conv->dimensions == std::vector<uint64_t>({ 4, 8 }), "granitehybrid conv squeezed");
    const auto * gate_exps = file.find_tensor("blk.1.ffn_gate_exps.weight");
    check(gate_exps != nullptr && gate_exps->dimensions == std::vector<uint64_t>({ 4, 8, 2 }),
          "granitehybrid experts split from input_linear");
    check(file.find_tensor("blk.0.ffn_gate_shexp.weight") != nullptr, "granitehybrid shared gate present");
}

void test_granite_switch() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"GraniteSwitchForCausalLM\"],\"hidden_size\":4,\"intermediate_size\":8,"
        "\"shared_intermediate_size\":8,"
        "\"num_hidden_layers\":3,\"num_attention_heads\":1,\"num_key_value_heads\":1,\"head_dim\":4,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
        "\"num_adapters\":2,\"max_lora_rank\":2,\"adapter_token_ids\":[3,4],"
        "\"adapter_substitute_token_ids\":[5,6],\"adapter_names\":[\"decision\"],\"control_token_gain\":15.0}";
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 4 }, seq(100, 20) },
        { "model.norm.weight", { 4 }, seq(60, 4) },
        { "lm_head.weight", { 5, 4 }, seq(1100, 20) },
        { "model.switch.weight", { 4 }, seq(9999, 4) },
        { "model.layers.0.input_layernorm.weight", { 4 }, seq(800, 4) },
        { "model.layers.0.post_attention_layernorm.weight", { 4 }, seq(900, 4) },
        { "model.layers.0.self_attn.qkv_proj.base_layer.weight", { 12, 4 }, seq(0, 48) },
        { "model.layers.0.self_attn.qkv_proj.lora_A_slices.0", { 2, 1, 2, 4 }, seq(200, 16) },
        { "model.layers.0.self_attn.qkv_proj.lora_B_slices.0", { 2, 1, 4, 2 }, seq(300, 16) },
        { "model.layers.0.self_attn.qkv_proj.lora_A_slices.1", { 2, 1, 2, 4 }, seq(400, 16) },
        { "model.layers.0.self_attn.qkv_proj.lora_B_slices.1", { 2, 1, 4, 2 }, seq(500, 16) },
        { "model.layers.0.self_attn.qkv_proj.lora_A_slices.2", { 2, 1, 2, 4 }, seq(600, 16) },
        { "model.layers.0.self_attn.qkv_proj.lora_B_slices.2", { 2, 1, 4, 2 }, seq(700, 16) },
        { "model.layers.0.self_attn.o_proj.base_layer.weight", { 4, 4 }, seq(800, 16) },
        { "model.layers.0.self_attn.o_proj.lora_A", { 2, 1, 2, 4 }, seq(900, 16) },
        { "model.layers.0.self_attn.o_proj.lora_B", { 2, 1, 4, 2 }, seq(1000, 16) },
        { "model.layers.0.shared_mlp.input_linear.base_layer.weight", { 16, 4 }, seq(2000, 64) },
        { "model.layers.0.shared_mlp.input_linear.lora_A_slices.0", { 2, 1, 2, 4 }, seq(2100, 16) },
        { "model.layers.0.shared_mlp.input_linear.lora_A_slices.1", { 2, 1, 2, 4 }, seq(2200, 16) },
        { "model.layers.0.shared_mlp.input_linear.lora_B_slices.0", { 2, 1, 8, 2 }, seq(2300, 32) },
        { "model.layers.0.shared_mlp.input_linear.lora_B_slices.1", { 2, 1, 8, 2 }, seq(2400, 32) },
        { "model.layers.0.shared_mlp.output_linear.base_layer.weight", { 4, 8 }, seq(2500, 32) },
        { "model.layers.0.shared_mlp.output_linear.lora_A", { 2, 1, 2, 8 }, seq(2600, 32) },
        { "model.layers.0.shared_mlp.output_linear.lora_B", { 2, 1, 4, 2 }, seq(2700, 16) },
        { "model.layers.0.adapter_token_ids", { 2 }, seq(2800, 2) },
    };
    const auto dir = make_fixture_dir("fixture_granite_switch", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_granite_switch.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "graniteswitch"), "graniteswitch arch");
    check(meta_is_u32(file, "graniteswitch.adapters.count", 2), "graniteswitch adapter count");
    check(meta_is_u32(file, "graniteswitch.adapters.lora_rank", 2), "graniteswitch lora rank");
    check(meta_is_str(file, "graniteswitch.decision.type", "granite-switch"), "graniteswitch decision type");
    check(meta_is_f32(file, "graniteswitch.adapters.router_gain", 15.0f), "graniteswitch router gain");
    check(meta_is_u32(file, "graniteswitch.block_count", 1), "graniteswitch derived block count");
    check(file.find_tensor("blk.0.attn_qkv.weight") != nullptr, "graniteswitch fused qkv present");
    const auto * la = file.find_tensor("blk.0.attn_q.lora_a.weight");
    check(la != nullptr && la->dimensions == std::vector<uint64_t>({ 4, 2, 3 }), "graniteswitch lora_a zero-slot dims");
    check(file.find_tensor("blk.0.attn_k.lora_b.weight") != nullptr, "graniteswitch lora_b k present");
    check(file.find_tensor("blk.0.ffn_gate.weight") != nullptr, "graniteswitch shared gate present");
    bool switch_dropped = false;
    for (const std::string & s : report.skipped_tensors) {
        switch_dropped = switch_dropped || s == "model.switch.weight";
    }
    check(switch_dropped, "graniteswitch switch buffer dropped recorded");
}

void test_nemotron_h() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"NemotronHForCausalLM\"],\"hidden_size\":4,\"intermediate_size\":8,"
        "\"num_hidden_layers\":2,\"num_attention_heads\":1,\"num_key_value_heads\":1,\"head_dim\":4,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
        "\"layers_block_type\":[\"mamba\",\"attention\"],"
        "\"mamba_expand\":2,\"mamba_num_heads\":2,\"mamba_d_state\":16,\"mamba_d_conv\":4,\"mamba_n_groups\":1}";
    std::vector<FixtureTensor> tensors = {
        { "backbone.embeddings.weight", { 5, 4 }, seq(100, 20) },
        { "backbone.norm_f.weight", { 4 }, seq(60, 4) },
        { "lm_head.weight", { 5, 4 }, seq(1100, 20) },
        { "backbone.layers.0.mixer.in_proj.weight", { 8, 4 }, seq(0, 32) },
        { "backbone.layers.0.mixer.conv1d.weight", { 8, 1, 4 }, seq(200, 32) },
        { "backbone.layers.0.mixer.A_log", { 8 }, std::vector<float>(8, 0.0f) },
        { "backbone.layers.0.mixer.D", { 8 }, seq(500, 8) },
        { "backbone.layers.0.mixer.norm.weight", { 8 }, seq(600, 8) },
        { "backbone.layers.0.mixer.out_proj.weight", { 4, 8 }, seq(700, 32) },
        { "backbone.layers.0.mlp.gate_proj.weight", { 8, 4 }, seq(1000, 32) },
        { "backbone.layers.0.mlp.up_proj.weight", { 8, 4 }, seq(1100, 32) },
        { "backbone.layers.0.mlp.down_proj.weight", { 4, 8 }, seq(1200, 32) },
        { "backbone.layers.1.mixer.norm.weight", { 4 }, seq(1800, 4) },
        { "backbone.layers.1.mixer.qkv_proj.weight", { 12, 4 }, seq(0, 48) },
        { "backbone.layers.1.mixer.o_proj.weight", { 4, 4 }, seq(400, 16) },
        { "backbone.layers.1.mlp.gate_proj.weight", { 8, 4 }, seq(2000, 32) },
        { "backbone.layers.1.mlp.up_proj.weight", { 8, 4 }, seq(2100, 32) },
        { "backbone.layers.1.mlp.down_proj.weight", { 4, 8 }, seq(2200, 32) },
    };
    const auto dir = make_fixture_dir("fixture_nemotron_h", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_nemotron_h.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "nemotron_h"), "nemotron_h arch");
    check(meta_is_u32(file, "nemotron_h.attention.key_length", 4), "nemotron_h key_length head_dim");
    check(meta_is_u32(file, "nemotron_h.ssm.inner_size", 8), "nemotron_h ssm inner (num_heads*d_model)");
    const auto * ff = file.find_metadata("nemotron_h.feed_forward_length");
    check(ff != nullptr && ff->array_value.size() == 2 && ff->array_value[0].unsigned_value == 8 &&
              ff->array_value[1].unsigned_value == 8,
          "nemotron_h dense ff array");
    const auto * a = file.find_tensor("blk.0.ssm_a");
    check(a != nullptr && a->dimensions == std::vector<uint64_t>({ 1, 8 }) && read_f32(*a)[0] == -1.0f,
          "nemotron_h A_log -exp unsqueezed");
    const auto * norm = file.find_tensor("blk.0.ssm_norm.weight");
    check(norm != nullptr && norm->dimensions == std::vector<uint64_t>({ 8, 1 }), "nemotron_h ssm_norm reshaped");
    check(file.find_tensor("blk.1.attn_qkv.weight") != nullptr, "nemotron_h attn layer qkv");
    check(file.find_tensor("blk.0.ffn_gate.weight") != nullptr, "nemotron_h dense mlp gate present");
}

void test_nemotron_h_moe() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"NemotronHForCausalLM\"],\"hidden_size\":4,\"intermediate_size\":8,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":1,\"num_key_value_heads\":1,\"head_dim\":4,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
        "\"layers_block_type\":[\"attention\"],"
        "\"mamba_expand\":2,\"mamba_num_heads\":1,\"mamba_d_state\":16,\"mamba_d_conv\":4,\"mamba_n_groups\":1,"
        "\"moe_intermediate_size\":8,\"moe_shared_expert_intermediate_size\":8,\"n_routed_experts\":2,"
        "\"n_shared_experts\":1,\"num_experts_per_tok\":1,\"norm_topk_prob\":true,"
        "\"routed_scaling_factor\":1.5,\"n_group\":1,\"moe_latent_size\":4,\"num_nextn_predict_layers\":1}";
    std::vector<FixtureTensor> tensors = {
        { "backbone.embeddings.weight", { 5, 4 }, seq(100, 20) },
        { "backbone.norm_f.weight", { 4 }, seq(60, 4) },
        { "lm_head.weight", { 5, 4 }, seq(1100, 20) },
        { "backbone.layers.0.mixer.norm.weight", { 4 }, seq(800, 4) },
        { "backbone.layers.0.mixer.qkv_proj.weight", { 12, 4 }, seq(0, 48) },
        { "backbone.layers.0.mixer.o_proj.weight", { 4, 4 }, seq(400, 16) },
        { "backbone.layers.0.mixer.gate.weight", { 2, 4 }, seq(450, 8) },
        { "backbone.layers.0.mixer.gate.e_score_correction.bias", { 2 }, seq(460, 2) },
        { "backbone.layers.0.mixer.experts.0.down_proj.weight", { 4, 8 }, seq(2000, 32) },
        { "backbone.layers.0.mixer.experts.0.up_proj.weight", { 8, 4 }, seq(2100, 32) },
        { "backbone.layers.0.mixer.experts.1.down_proj.weight", { 4, 8 }, seq(2200, 32) },
        { "backbone.layers.0.mixer.experts.1.up_proj.weight", { 8, 4 }, seq(2300, 32) },
        { "backbone.layers.0.mlp.shared_experts.gate_proj.weight", { 8, 4 }, seq(2400, 32) },
        { "backbone.layers.0.mlp.shared_experts.up_proj.weight", { 8, 4 }, seq(2500, 32) },
        { "backbone.layers.0.mlp.shared_experts.down_proj.weight", { 4, 8 }, seq(2600, 32) },
        { "mtp.layers.0.enorm.weight", { 4 }, seq(3000, 4) },
        { "mtp.layers.0.hnorm.weight", { 4 }, seq(3010, 4) },
        { "mtp.layers.0.eh_proj.weight", { 4, 4 }, seq(3020, 16) },
        { "mtp.layers.1.norm.weight", { 4 }, seq(3100, 4) },
        { "mtp.layers.1.final_layernorm.weight", { 4 }, seq(3110, 4) },
        { "mtp.layers.1.mixer.experts.0.down_proj.weight", { 4, 8 }, seq(4000, 32) },
        { "mtp.layers.1.mixer.experts.0.up_proj.weight", { 8, 4 }, seq(4100, 32) },
        { "mtp.layers.1.mixer.experts.1.down_proj.weight", { 4, 8 }, seq(4200, 32) },
        { "mtp.layers.1.mixer.experts.1.up_proj.weight", { 8, 4 }, seq(4300, 32) },
    };
    const auto dir = make_fixture_dir("fixture_nemotron_h_moe", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_nemotron_h_moe.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "nemotron_h"), "nemotron_h_moe wire (nemotron_h spec)");
    check(meta_is_u32(file, "nemotron_h_moe.expert_count", 2) == false, "nemotron_h_moe uses nemotron_h key prefix");
    check(meta_is_u32(file, "nemotron_h.expert_count", 2), "nemotron_h moe expert count");
    check(meta_is_u32(file, "nemotron_h.moe_latent_size", 4), "nemotron_h moe latent size");
    check(meta_is_u32(file, "nemotron_h.block_count", 2), "nemotron_h block_count includes mtp");
    check(meta_is_u32(file, "nemotron_h.nextn_predict_layers", 1), "nemotron_h nextn layers");
    const auto * ff = file.find_metadata("nemotron_h.feed_forward_length");
    check(ff != nullptr && ff->array_value.size() == 2 && ff->array_value[0].unsigned_value == 8 &&
              ff->array_value[1].unsigned_value == 8,
          "nemotron_h moe ff array with mtp slot");
    const auto * down = file.find_tensor("blk.0.ffn_down_exps.weight");
    check(down != nullptr && down->dimensions == std::vector<uint64_t>({ 8, 4, 2 }), "nemotron_h moe down stacked");
    check(file.find_tensor("blk.1.nextn.eh_proj.weight") != nullptr, "nemotron_h mtp eh_proj remapped");
    check(file.find_tensor("blk.1.nextn.shared_head_norm.weight") != nullptr, "nemotron_h mtp shared norm remapped");
    check(file.find_tensor("blk.1.post_attention_norm.weight") != nullptr, "nemotron_h mtp norm remapped");
    check(file.find_tensor("blk.0.exp_probs_b.bias") != nullptr, "nemotron_h e_score_correction present");
}

void test_mistral_moe() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"MistralMoeForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
        "\"kv_lora_rank\":16,\"qk_rope_head_dim\":4,\"qk_nope_head_dim\":4,\"v_head_dim\":4,"
        "\"n_routed_experts\":2,\"n_shared_experts\":1,\"moe_intermediate_size\":16,"
        "\"first_k_dense_replace\":0,\"routed_scaling_factor\":2.5,"
        "\"yarn\":{\"factor\":2.0,\"beta\":32.0,\"alpha\":1.0,\"apply_scale\":true,"
        "\"original_max_position_embeddings\":128}}";
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
        { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
        { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
        { "model.layers.0.self_attn.q_a_proj.weight", { 8, 8 }, seq(0, 64) },
        { "model.layers.0.self_attn.q_b_proj.weight", { 8, 8 }, seq(200, 64) },
        { "model.layers.0.self_attn.kv_a_proj_with_mqa.weight", { 20, 8 }, seq(300, 160) },
        { "model.layers.0.self_attn.kv_b_proj.weight", { 8, 16 }, seq(400, 128) },
        { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(500, 64) },
        { "model.layers.0.self_attn.q_a_layernorm.weight", { 8 }, seq(600, 8) },
        { "model.layers.0.self_attn.kv_a_layernorm.weight", { 16 }, seq(700, 16) },
        { "model.layers.0.mlp.gate.weight", { 2, 8 }, seq(450, 16) },
        { "model.layers.0.mlp.gate.e_score_correction", { 2 }, seq(460, 2) },
        { "model.layers.0.mlp.experts.0.gate_proj.weight", { 16, 8 }, seq(2000, 128) },
        { "model.layers.0.mlp.experts.0.up_proj.weight", { 16, 8 }, seq(2100, 128) },
        { "model.layers.0.mlp.experts.0.down_proj.weight", { 8, 16 }, seq(2200, 128) },
        { "model.layers.0.mlp.experts.1.gate_proj.weight", { 16, 8 }, seq(2300, 128) },
        { "model.layers.0.mlp.experts.1.up_proj.weight", { 16, 8 }, seq(2400, 128) },
        { "model.layers.0.mlp.experts.1.down_proj.weight", { 8, 16 }, seq(2500, 128) },
        { "model.layers.0.mlp.shared_experts.gate_proj.weight", { 16, 8 }, seq(2600, 128) },
        { "model.layers.0.mlp.shared_experts.up_proj.weight", { 16, 8 }, seq(2700, 128) },
        { "model.layers.0.mlp.shared_experts.down_proj.weight", { 8, 16 }, seq(2800, 128) },
    };
    const auto dir = make_fixture_dir("fixture_mistral_moe", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_mistral_moe.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "deepseek2"), "mistralmoe wire arch deepseek2");
    check(meta_is_u32(file, "deepseek2.leading_dense_block_count", 0), "mistralmoe leading dense");
    check(meta_is_u32(file, "deepseek2.expert_count", 2), "mistralmoe expert count");
    check(meta_is_f32(file, "deepseek2.rope.scaling.yarn_log_multiplier", 0.1f), "mistralmoe yarn log mul overwrite");
    const auto * kb = file.find_tensor("blk.0.attn_k_b.weight");
    const auto * vb = file.find_tensor("blk.0.attn_v_b.weight");
    check(kb != nullptr && kb->dimensions == std::vector<uint64_t>({ 4, 16, 1 }) && vb != nullptr &&
              vb->dimensions == std::vector<uint64_t>({ 16, 4 }),
          "mistralmoe kv_b split into k_b/v_b");
    const auto * gate_exps = file.find_tensor("blk.0.ffn_gate_exps.weight");
    check(gate_exps != nullptr && gate_exps->dimensions == std::vector<uint64_t>({ 8, 16, 2 }),
          "mistralmoe experts stacked");
}

void test_qwen35() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"Qwen3_5ForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":2,\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":4,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
        "\"layer_types\":[\"linear_attention\",\"full_attention\"],"
        "\"linear_conv_kernel_dim\":4,\"linear_key_head_dim\":2,\"linear_value_head_dim\":2,"
        "\"linear_num_key_heads\":2,\"linear_num_value_heads\":4,"
        "\"mtp_num_hidden_layers\":1}";
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
        { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
        { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
        { "model.layers.0.linear_attn.in_proj_qkv.weight", { 16, 8 }, seq(0, 128) },
        { "model.layers.0.linear_attn.in_proj_z.weight", { 8, 8 }, seq(1000, 64) },
        { "model.layers.0.linear_attn.conv1d.weight", { 16, 1, 4 }, seq(200, 64) },
        { "model.layers.0.linear_attn.dt_proj.weight", { 4, 8 }, seq(300, 32) },
        { "model.layers.0.linear_attn.A_log", { 4 }, { 0.0f, 0.0f, 0.0f, 0.0f } },
        { "model.layers.0.linear_attn.norm.weight", { 8 }, seq(400, 8) },
        { "model.layers.0.linear_attn.out_proj.weight", { 8, 8 }, seq(500, 64) },
        { "model.layers.0.linear_attn.in_proj_a.weight", { 4, 8 }, seq(600, 32) },
        { "model.layers.0.linear_attn.in_proj_b.weight", { 4, 8 }, seq(700, 32) },
        { "model.layers.0.mlp.gate_proj.weight", { 16, 8 }, seq(2000, 128) },
        { "model.layers.0.mlp.up_proj.weight", { 16, 8 }, seq(2100, 128) },
        { "model.layers.0.mlp.down_proj.weight", { 8, 16 }, seq(2200, 128) },
        { "model.layers.1.input_layernorm.weight", { 8 }, seq(1800, 8) },
        { "model.layers.1.post_attention_layernorm.weight", { 8 }, seq(1900, 8) },
        { "model.layers.1.self_attn.q_proj.weight", { 8, 8 }, seq(3000, 64) },
        { "model.layers.1.self_attn.k_proj.weight", { 4, 8 }, seq(3100, 32) },
        { "model.layers.1.self_attn.v_proj.weight", { 4, 8 }, seq(3200, 32) },
        { "model.layers.1.self_attn.o_proj.weight", { 8, 8 }, seq(3300, 64) },
        { "model.layers.1.self_attn.q_norm.weight", { 4 }, seq(3400, 4) },
        { "model.layers.1.self_attn.k_norm.weight", { 4 }, seq(3500, 4) },
        { "model.layers.1.mlp.gate_proj.weight", { 16, 8 }, seq(3600, 128) },
        { "model.layers.1.mlp.up_proj.weight", { 16, 8 }, seq(3700, 128) },
        { "model.layers.1.mlp.down_proj.weight", { 8, 16 }, seq(3800, 128) },
        { "mtp.fc.weight", { 8, 16 }, seq(4000, 128) },
        { "mtp.pre_fc_norm_embedding.weight", { 8 }, seq(4100, 8) },
        { "mtp.pre_fc_norm_hidden.weight", { 8 }, seq(4200, 8) },
        { "mtp.norm.weight", { 8 }, seq(4300, 8) },
        { "mtp.layers.0.input_layernorm.weight", { 8 }, seq(4400, 8) },
        { "mtp.layers.0.post_attention_layernorm.weight", { 8 }, seq(4500, 8) },
        { "mtp.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(5000, 64) },
        { "mtp.layers.0.self_attn.k_proj.weight", { 4, 8 }, seq(5100, 32) },
        { "mtp.layers.0.self_attn.v_proj.weight", { 4, 8 }, seq(5200, 32) },
        { "mtp.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(5300, 64) },
        { "mtp.layers.0.self_attn.q_norm.weight", { 4 }, seq(5400, 4) },
        { "mtp.layers.0.self_attn.k_norm.weight", { 4 }, seq(5500, 4) },
        { "mtp.layers.0.mlp.gate_proj.weight", { 16, 8 }, seq(6000, 128) },
        { "mtp.layers.0.mlp.up_proj.weight", { 16, 8 }, seq(6100, 128) },
        { "mtp.layers.0.mlp.down_proj.weight", { 8, 16 }, seq(6200, 128) },
    };
    const auto dir = make_fixture_dir("fixture_qwen35", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_qwen35.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "qwen35"), "qwen35 arch");
    check(meta_is_u32(file, "qwen35.nextn_predict_layers", 1), "qwen35 nextn layers");
    const auto * sections = file.find_metadata("qwen35.rope.dimension_sections");
    check(sections != nullptr && sections->array_value.size() == 4 && sections->array_value[0].unsigned_value == 11 &&
              sections->array_value[1].unsigned_value == 11 && sections->array_value[2].unsigned_value == 10 &&
              sections->array_value[3].unsigned_value == 0,
          "qwen35 default mrope sections");
    const auto * recurrent = file.find_metadata("qwen35.attention.recurrent_layers");
    check(recurrent != nullptr && recurrent->array_value.size() == 3 && recurrent->array_value[0].bool_value &&
              !recurrent->array_value[1].bool_value && !recurrent->array_value[2].bool_value,
          "qwen35 recurrent layers incl mtp pad");
    const auto * gate = file.find_tensor("blk.0.attn_qkv_gate.weight");
    check(gate != nullptr && gate->dimensions == std::vector<uint64_t>({ 8, 24 }), "qwen35 shared merge qkv_gate dims");
    if (gate != nullptr) {
        const auto vals = read_f32(*gate);
        check(vals.size() == 192 && vals[64] == 64.0f && vals[80] == 96.0f && vals[96] == 80.0f && vals[128] == 1000.0f,
              "qwen35 V-head tiled reorder in merged gate");
    }
    const auto * ba = file.find_tensor("blk.0.ssm_beta_alpha.weight");
    check(ba != nullptr && ba->dimensions == std::vector<uint64_t>({ 8, 8 }), "qwen35 shared merge beta_alpha dims");
    if (ba != nullptr) {
        const auto vals = read_f32(*ba);
        check(vals.size() == 64 && vals[0] == 700.0f && vals[8] == 716.0f && vals[16] == 708.0f && vals[24] == 724.0f,
              "qwen35 beta reorder before merge");
        check(vals[32] == 600.0f && vals[40] == 616.0f, "qwen35 alpha reorder before merge");
    }
    const auto * a_log = file.find_tensor("blk.0.ssm_a");
    check(a_log != nullptr && read_f32(*a_log)[0] == -1.0f, "qwen35 A_log -exp");
    check(file.find_tensor("blk.2.nextn.eh_proj.weight") != nullptr, "qwen35 mtp fc remapped");
    check(file.find_tensor("blk.2.nextn.enorm.weight") != nullptr, "qwen35 mtp enorm remapped");
    check(file.find_tensor("blk.2.attn_q.weight") != nullptr, "qwen35 mtp layer remapped");
    check(file.find_tensor("blk.2.ffn_gate.weight") != nullptr, "qwen35 mtp dense mlp");
    check(file.find_tensor("blk.1.ffn_gate.weight") != nullptr, "qwen35 dense ff gate");
    check(file.find_tensor("blk.0.ffn_norm.weight") != nullptr, "qwen35 ffn_norm name");
}

void test_qwen35_moe() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"Qwen3_5MoeForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":4,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
        "\"layer_types\":[\"linear_attention\"],\"full_attention_interval\":4,"
        "\"linear_conv_kernel_dim\":4,\"linear_key_head_dim\":2,\"linear_value_head_dim\":2,"
        "\"linear_num_key_heads\":2,\"linear_num_value_heads\":4,"
        "\"moe_intermediate_size\":16,\"num_experts\":2,\"num_shared_experts\":1}";
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
        { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
        { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
        { "model.layers.0.linear_attn.in_proj_qkv.weight", { 16, 8 }, seq(0, 128) },
        { "model.layers.0.linear_attn.in_proj_z.weight", { 8, 8 }, seq(1000, 64) },
        { "model.layers.0.linear_attn.conv1d.weight", { 16, 1, 4 }, seq(200, 64) },
        { "model.layers.0.linear_attn.dt_proj.weight", { 4, 8 }, seq(300, 32) },
        { "model.layers.0.linear_attn.A_log", { 4 }, { 0.0f, 0.0f, 0.0f, 0.0f } },
        { "model.layers.0.linear_attn.norm.weight", { 8 }, seq(400, 8) },
        { "model.layers.0.linear_attn.out_proj.weight", { 8, 8 }, seq(500, 64) },
        { "model.layers.0.linear_attn.in_proj_a.weight", { 4, 8 }, seq(600, 32) },
        { "model.layers.0.linear_attn.in_proj_b.weight", { 4, 8 }, seq(700, 32) },
        { "model.layers.0.mlp.gate.weight", { 2, 8 }, seq(450, 16) },
        { "model.layers.0.mlp.experts.0.gate_proj.weight", { 16, 8 }, seq(2000, 128) },
        { "model.layers.0.mlp.experts.0.up_proj.weight", { 16, 8 }, seq(2100, 128) },
        { "model.layers.0.mlp.experts.0.down_proj.weight", { 8, 16 }, seq(2200, 128) },
        { "model.layers.0.mlp.experts.1.gate_proj.weight", { 16, 8 }, seq(2300, 128) },
        { "model.layers.0.mlp.experts.1.up_proj.weight", { 16, 8 }, seq(2400, 128) },
        { "model.layers.0.mlp.experts.1.down_proj.weight", { 8, 16 }, seq(2500, 128) },
        { "model.layers.0.mlp.shared_expert.gate_proj.weight", { 16, 8 }, seq(2600, 128) },
        { "model.layers.0.mlp.shared_expert.up_proj.weight", { 16, 8 }, seq(2700, 128) },
        { "model.layers.0.mlp.shared_expert.down_proj.weight", { 8, 16 }, seq(2800, 128) },
    };
    const auto dir = make_fixture_dir("fixture_qwen35moe", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_qwen35moe.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "qwen35moe"), "qwen35moe arch");
    const auto * qkv = file.find_tensor("blk.0.attn_qkv.weight");
    check(qkv != nullptr && qkv->dimensions == std::vector<uint64_t>({ 8, 16 }), "qwen35moe qkv separate (no merge)");
    check(file.find_tensor("blk.0.attn_gate.weight") != nullptr, "qwen35moe gate separate");
    check(file.find_tensor("blk.0.attn_qkv_gate.weight") == nullptr, "qwen35moe no merged gate");
    check(file.find_tensor("blk.0.ssm_beta.weight") != nullptr, "qwen35moe beta separate");
    check(file.find_tensor("blk.0.ssm_alpha.weight") != nullptr, "qwen35moe alpha separate");
    const auto * gate_exps = file.find_tensor("blk.0.ffn_gate_exps.weight");
    check(gate_exps != nullptr && gate_exps->dimensions == std::vector<uint64_t>({ 8, 16, 2 }),
          "qwen35moe experts stacked");
    check(file.find_tensor("blk.0.ffn_gate_shexp.weight") != nullptr, "qwen35moe shared expert");
    const auto * sections = file.find_metadata("qwen35moe.rope.dimension_sections");
    check(sections != nullptr && sections->array_value.size() == 4 && sections->array_value[0].unsigned_value == 11,
          "qwen35moe default mrope sections");
}

void test_eagle3() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"LlamaForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":4,"
        "\"vocab_size\":4,\"draft_vocab_size\":4,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
        "\"norm_before_fc\":true,\"norm_before_residual\":false}";
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 4, 8 }, seq(100, 32) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
        { "lm_head.weight", { 4, 8 }, seq(1100, 32) },
        { "midlayer.input_layernorm.weight", { 8 }, seq(800, 8) },
        { "midlayer.hidden_norm.weight", { 8 }, seq(900, 8) },
        { "midlayer.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
        { "midlayer.self_attn.k_proj.weight", { 4, 8 }, seq(200, 32) },
        { "midlayer.self_attn.v_proj.weight", { 4, 8 }, seq(300, 32) },
        { "midlayer.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
        { "midlayer.post_attention_layernorm.weight", { 8 }, seq(950, 8) },
        { "midlayer.mlp.gate_proj.weight", { 16, 8 }, seq(2000, 128) },
        { "midlayer.mlp.up_proj.weight", { 16, 8 }, seq(2100, 128) },
        { "midlayer.mlp.down_proj.weight", { 8, 16 }, seq(2200, 128) },
        { "fc.weight", { 24, 8 }, seq(3000, 192) },
        { "input_norm.weight", { 24 }, seq(3100, 24) },
        { "t2d", { 4 }, seq(3200, 4) },
        { "d2t", { 4 }, {}, "I64", { 0, 0, 0, 0 } },
    };
    const auto dir = make_fixture_dir("fixture_eagle3", config, tensors);
    const std::string target_config =
        "{\"architectures\":[\"LlamaForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":8,\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":4,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5}";
    std::vector<FixtureTensor> target_tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
    };
    const auto target_dir = make_fixture_dir("fixture_eagle3_target", target_config, target_tensors);

    // Without a target directory the pinned conversion fails loudly.
    {
        quant::adapters::HfConversionReport bad_report;
        quant::adapters::HfConversionOptions bad_options;
        quant::adapters::convert_hf_dir_to_model_wire(dir.string(), "fixture_eagle3_bad.gguf", bad_options, bad_report);
        check(!bad_report.ok && !bad_report.errors.empty() &&
                  bad_report.errors.front().find("target model directory") != std::string::npos,
              "eagle3 without target dir fails loudly");
    }

    quant::adapters::HfConversionReport report;
    quant::adapters::HfConversionOptions options;
    options.target_model_dir = target_dir.string();
    quant::adapters::convert_hf_dir_to_model_wire(dir.string(), "fixture_eagle3.gguf", options, report);
    check(report.ok, "eagle3 conversion succeeds: " + (report.errors.empty() ? std::string{} : report.errors.front()));
    if (!report.ok)
        return;
    quant::adapters::ModelWireFile file;
    quant::adapters::ModelWireIoResult io;
    quant::adapters::read_model_wire_file("fixture_eagle3.gguf", file, io);
    check(io.ok, "eagle3 output readable: " + io.error);
    if (!io.ok)
        return;
    check(meta_is_str(file, "general.architecture", "eagle3"), "eagle3 arch");
    check(meta_is_u32(file, "eagle3.target_hidden_size", 8), "eagle3 target hidden");
    check(meta_is_u32(file, "eagle3.vocab_size", 5), "eagle3 vocab overridden by target");
    check(meta_is_bool(file, "eagle3.norm_before_fc", true), "eagle3 norm_before_fc");
    check(meta_is_bool(file, "eagle3.norm_before_residual", false), "eagle3 norm_before_residual");
    const auto * tlayers = file.find_metadata("eagle3.target_layers");
    check(tlayers != nullptr && tlayers->array_value.size() == 3 && tlayers->array_value[0].unsigned_value == 2 &&
              tlayers->array_value[1].unsigned_value == 4 && tlayers->array_value[2].unsigned_value == 5,
          "eagle3 default target layers [2, n/2, n-3]");
    const auto * fc = file.find_tensor("fc.weight");
    check(fc != nullptr && fc->dimensions == std::vector<uint64_t>({ 8, 24 }), "eagle3 fc dims");
    check(file.find_tensor("enc.output_norm.weight") != nullptr, "eagle3 enc output norm");
    check(file.find_tensor("blk.0.attn_norm_2.weight") != nullptr, "eagle3 hidden_norm -> attn_norm_2");
    check(file.find_tensor("blk.0.attn_q.weight") != nullptr, "eagle3 midlayer q remap");
    check(file.find_tensor("blk.0.ffn_gate.weight") != nullptr, "eagle3 mlp gate");
    check(file.find_tensor("t2d") == nullptr, "eagle3 t2d dropped");
    const auto * d2t = file.find_tensor("d2t");
    check(d2t != nullptr && d2t->data_type == 27 && d2t->dimensions == std::vector<uint64_t>({ 4 }),
          "eagle3 d2t emitted as I64");
    if (d2t != nullptr) {
        std::vector<int64_t> ids(d2t->bytes.size() / sizeof(int64_t));
        if (!ids.empty())
            std::memcpy(ids.data(), d2t->bytes.data(), d2t->bytes.size());
        check(ids == std::vector<int64_t>({ 0, 1, 2, 3 }), "eagle3 d2t offsets + arange");
    }
}

void test_mistral_consolidated() {
    namespace fs = std::filesystem;
    auto make_consolidated = [](const char * name, const std::string & params,
                                const std::vector<FixtureTensor> & shard0, bool numbered) {
        const auto dir = make_fixture_dir(name, "{}", shard0);
        std::error_code ec;
        fs::remove(dir / "config.json", ec);
        write_text(dir / "params.json", params);
        fs::rename(dir / "model.safetensors",
                   dir / (numbered ? "consolidated.00.safetensors" : "consolidated.safetensors"), ec);
        return dir;
    };

    // --- MistralMoe consolidated (params.json + 2 shards, native names) ---
    {
        const std::string params =
            "{\"dim\":8,\"n_layers\":1,\"n_heads\":2,\"n_kv_heads\":1,\"hidden_dim\":16,"
            "\"norm_eps\":1e-5,\"vocab_size\":5,\"max_position_embeddings\":128,"
            "\"kv_lora_rank\":16,\"qk_rope_head_dim\":4,\"qk_nope_head_dim\":4,\"v_head_dim\":4,"
            "\"yarn\":{\"factor\":2.0,\"beta\":32.0,\"alpha\":1.0,\"apply_scale\":true,"
            "\"original_max_position_embeddings\":128},"
            "\"moe\":{\"num_experts\":2,\"expert_hidden_dim\":16,\"routed_scale\":2.5,"
            "\"num_shared_experts\":1,\"first_k_dense_replace\":0}}";
        std::vector<FixtureTensor> shard0 = {
            { "tok_embeddings.weight", { 5, 8 }, seq(100, 40) },
            { "norm.weight", { 8 }, seq(1000, 8) },
            { "output.weight", { 5, 8 }, seq(1100, 40) },
            { "layers.0.attention_norm.weight", { 8 }, seq(800, 8) },
            { "layers.0.ffn_norm.weight", { 8 }, seq(900, 8) },
            { "layers.0.attention.wq_a.weight", { 8, 8 }, seq(0, 64) },
            { "layers.0.attention.wq_b.weight", { 8, 8 }, seq(200, 64) },
            { "layers.0.attention.wkv_a_with_mqa.weight", { 20, 8 }, seq(300, 160) },
            { "layers.0.attention.wkv_b.weight", { 8, 16 }, seq(400, 128) },
        };
        std::vector<FixtureTensor> shard1 = {
            { "layers.0.attention.wo.weight", { 8, 8 }, seq(500, 64) },
            { "layers.0.attention.q_a_norm.weight", { 8 }, seq(600, 8) },
            { "layers.0.attention.kv_a_norm.weight", { 16 }, seq(700, 16) },
            { "layers.0.block_sparse_moe.gate.weight", { 2, 8 }, seq(450, 16) },
            { "layers.0.block_sparse_moe.experts.0.w1.weight", { 16, 8 }, seq(2000, 128) },
            { "layers.0.block_sparse_moe.experts.0.w3.weight", { 16, 8 }, seq(2100, 128) },
            { "layers.0.block_sparse_moe.experts.0.w2.weight", { 8, 16 }, seq(2200, 128) },
            { "layers.0.block_sparse_moe.experts.1.w1.weight", { 16, 8 }, seq(2300, 128) },
            { "layers.0.block_sparse_moe.experts.1.w3.weight", { 16, 8 }, seq(2400, 128) },
            { "layers.0.block_sparse_moe.experts.1.w2.weight", { 8, 16 }, seq(2500, 128) },
            { "layers.0.shared_experts.w1.weight", { 16, 8 }, seq(2600, 128) },
            { "layers.0.shared_experts.w3.weight", { 16, 8 }, seq(2700, 128) },
            { "layers.0.shared_experts.w2.weight", { 8, 16 }, seq(2800, 128) },
        };
        const auto dir = make_consolidated("fixture_mistral_consolidated_moe", params, shard0, true);
        write_safetensors(dir / "consolidated.01.safetensors", shard1);
        quant::adapters::HfConversionReport report;
        quant::adapters::ModelWireFile file;
        if (convert_and_read(dir, "fixture_mistral_consolidated_moe.gguf", report, file)) {
            check(meta_is_str(file, "general.architecture", "deepseek2"), "mistral consolidated moe wire arch");
            check(meta_is_u32(file, "deepseek2.expert_count", 2),
                  "mistral consolidated moe expert count from moe object");
            check(meta_is_u32(file, "deepseek2.leading_dense_block_count", 0),
                  "mistral consolidated moe leading dense");
            check(meta_is_f32(file, "deepseek2.rope.scaling.yarn_log_multiplier", 0.1f),
                  "mistral consolidated moe yarn log mul overwrite");
            check(file.find_tensor("blk.0.attn_k_b.weight") != nullptr, "mistral consolidated wkv_b split");
            check(file.find_tensor("blk.0.attn_q_a.weight") != nullptr, "mistral consolidated wq_a mapped");
            const auto * ge = file.find_tensor("blk.0.ffn_gate_exps.weight");
            check(ge != nullptr && ge->dimensions == std::vector<uint64_t>({ 8, 16, 2 }),
                  "mistral consolidated experts stacked");
            check(file.find_tensor("blk.0.ffn_gate_shexp.weight") != nullptr, "mistral consolidated shared experts");
            check(file.find_tensor("blk.0.ffn_gate_inp.weight") != nullptr, "mistral consolidated router gate");
        }
    }

    // --- Mistral dense consolidated (single shard, mistral3 wire) ---
    {
        const std::string params =
            "{\"dim\":8,\"n_layers\":1,\"n_heads\":2,\"n_kv_heads\":1,\"hidden_dim\":16,"
            "\"norm_eps\":1e-5,\"vocab_size\":5,\"max_position_embeddings\":128,"
            "\"rope_theta\":1000000.0,"
            "\"yarn\":{\"factor\":2.0,\"beta\":32.0,\"alpha\":1.0,\"apply_scale\":true,"
            "\"original_max_position_embeddings\":128},"
            "\"llama_4_scaling\":{\"beta\":0.125}}";
        std::vector<FixtureTensor> tensors = {
            { "tok_embeddings.weight", { 5, 8 }, seq(100, 40) },
            { "norm.weight", { 8 }, seq(1000, 8) },
            { "output.weight", { 5, 8 }, seq(1100, 40) },
            { "layers.0.attention_norm.weight", { 8 }, seq(800, 8) },
            { "layers.0.ffn_norm.weight", { 8 }, seq(900, 8) },
            { "layers.0.attention.wq.weight", { 8, 8 }, seq(0, 64) },
            { "layers.0.attention.wk.weight", { 4, 8 }, seq(200, 32) },
            { "layers.0.attention.wv.weight", { 4, 8 }, seq(300, 32) },
            { "layers.0.attention.wo.weight", { 8, 8 }, seq(400, 64) },
            { "layers.0.feed_forward.w1.weight", { 16, 8 }, seq(2000, 128) },
            { "layers.0.feed_forward.w3.weight", { 16, 8 }, seq(2100, 128) },
            { "layers.0.feed_forward.w2.weight", { 8, 16 }, seq(2200, 128) },
        };
        const auto dir = make_consolidated("fixture_mistral_consolidated_dense", params, tensors, false);
        quant::adapters::HfConversionReport report;
        quant::adapters::ModelWireFile file;
        if (convert_and_read(dir, "fixture_mistral_consolidated_dense.gguf", report, file)) {
            check(meta_is_str(file, "general.architecture", "mistral3"), "mistral consolidated dense wire arch");
            check(meta_is_f32(file, "mistral3.rope.scaling.yarn_log_multiplier", 0.0f),
                  "mistral consolidated dense yarn log mul from apply_scale");
            check(meta_is_f32(file, "mistral3.attention.temperature_scale", 0.125f),
                  "mistral consolidated dense llama4 temp scale");
            check(file.find_tensor("blk.0.attn_q.weight") != nullptr, "mistral consolidated dense wq mapped");
            check(file.find_tensor("blk.0.ffn_gate.weight") != nullptr,
                  "mistral consolidated dense feed_forward w1 mapped");
            check(file.find_tensor("token_embd.weight") != nullptr, "mistral consolidated dense tok_embeddings mapped");
        }
    }
}

void test_minimax_m3() {
    namespace fs = std::filesystem;
    const std::string config =
        "{\"architectures\":[\"MiniMaxM3SparseForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":4,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,\"rotary_dim\":4,"
        "\"num_local_experts\":2,\"norm_topk_prob\":true,\"routed_scaling_factor\":2.5,"
        "\"n_shared_experts\":1,\"moe_layer_freq\":[0,1],"
        "\"sparse_attention_config\":{\"sparse_num_index_heads\":4,\"sparse_index_dim\":128,"
        "\"sparse_topk_blocks\":8,\"sparse_block_size\":64,\"sparse_local_block\":2,"
        "\"sparse_attention_freq\":[true,false]}}";
    std::vector<FixtureTensor> tensors = {
        { "model.embed_tokens.weight", { 5, 8 }, seq(100, 40) },
        { "model.norm.weight", { 8 }, seq(1000, 8) },
        { "lm_head.weight", { 5, 8 }, seq(1100, 40) },
        { "model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8) },
        { "model.layers.0.self_attn.q_proj.weight", { 8, 8 }, seq(0, 64) },
        { "model.layers.0.self_attn.k_proj.weight", { 4, 8 }, seq(200, 32) },
        { "model.layers.0.self_attn.v_proj.weight", { 4, 8 }, seq(300, 32) },
        { "model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64) },
        { "model.layers.0.self_attn.q_norm.weight", { 4 }, seq(1300, 4) },
        { "model.layers.0.self_attn.k_norm.weight", { 4 }, seq(1400, 4) },
        { "model.layers.0.self_attn.indexer.q_proj.weight", { 8, 8 }, seq(500, 64) },
        { "model.layers.0.self_attn.indexer.k_proj.weight", { 8, 8 }, seq(600, 64) },
        { "model.layers.0.self_attn.indexer.q_norm.weight", { 8 }, seq(700, 8) },
        { "model.layers.0.self_attn.indexer.k_norm.weight", { 8 }, seq(710, 8) },
        { "model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8) },
        { "model.layers.0.block_sparse_moe.gate.weight", { 2, 8 }, seq(450, 16) },
        { "model.layers.0.block_sparse_moe.e_score_correction", { 2 }, seq(460, 2) },
        { "model.layers.0.block_sparse_moe.experts.0.w1.weight", { 16, 8 }, seq(2000, 128) },
        { "model.layers.0.block_sparse_moe.experts.0.w3.weight", { 16, 8 }, seq(2100, 128) },
        { "model.layers.0.block_sparse_moe.experts.0.w2.weight", { 8, 16 }, seq(2200, 128) },
        { "model.layers.0.block_sparse_moe.experts.1.w1.weight", { 16, 8 }, seq(2300, 128) },
        { "model.layers.0.block_sparse_moe.experts.1.w3.weight", { 16, 8 }, seq(2400, 128) },
        { "model.layers.0.block_sparse_moe.experts.1.w2.weight", { 8, 16 }, seq(2500, 128) },
        { "model.layers.0.block_sparse_moe.shared_experts.gate_proj.weight", { 16, 8 }, seq(2600, 128) },
        { "model.layers.0.block_sparse_moe.shared_experts.up_proj.weight", { 16, 8 }, seq(2700, 128) },
        { "model.layers.0.block_sparse_moe.shared_experts.down_proj.weight", { 8, 16 }, seq(2800, 128) },
    };
    const auto dir = make_fixture_dir("fixture_minimax_m3", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_and_read(dir, "fixture_minimax_m3.gguf", report, file))
        return;
    check(meta_is_str(file, "general.architecture", "minimax-m3"), "minimax-m3 arch");
    check(meta_is_u32(file, "minimax-m3.expert_shared_count", 1), "minimax-m3 shared count");
    check(meta_is_u32(file, "minimax-m3.leading_dense_block_count", 1), "minimax-m3 leading dense from moe_layer_freq");
    check(meta_is_u32(file, "minimax-m3.attention.indexer.head_count", 4), "minimax-m3 indexer heads");
    check(meta_is_u32(file, "minimax-m3.attention.indexer.key_length", 128), "minimax-m3 indexer key length");
    check(meta_is_u32(file, "minimax-m3.attention.indexer.top_k", 8), "minimax-m3 indexer topk blocks");
    check(meta_is_u32(file, "minimax-m3.attention.indexer.block_size", 64), "minimax-m3 indexer block size");
    check(meta_is_u32(file, "minimax-m3.attention.indexer.local_blocks", 2), "minimax-m3 indexer local blocks");
    const auto * types = file.find_metadata("minimax-m3.attention.indexer.types");
    check(types != nullptr && types->array_value.size() == 2 && types->array_value[0].bool_value &&
              !types->array_value[1].bool_value,
          "minimax-m3 indexer types");
    const auto * in_norm = file.find_tensor("blk.0.attn_norm.weight");
    check(in_norm != nullptr && read_f32(*in_norm)[0] == 801.0f, "minimax-m3 norm+1 shift");
    check(file.find_tensor("blk.0.indexer.q_proj.weight") != nullptr, "minimax-m3 indexer q present");
    const auto * gate_exps = file.find_tensor("blk.0.ffn_gate_exps.weight");
    check(gate_exps != nullptr && gate_exps->dimensions == std::vector<uint64_t>({ 8, 16, 2 }),
          "minimax-m3 experts stacked");
}

// 4-bit GPTQ parts for one linear: in=8, groups of 4 -> [1 word, out] qweight.
void append_gptq4_parts(std::vector<RawPart> & parts,
                        const std::string & prefix,
                        uint64_t out_f,
                        const std::vector<uint32_t> & logical_q /*[8][out]*/,
                        uint32_t true_zero0,
                        uint32_t true_zero1,
                        float scale0,
                        float scale1) {
    std::vector<int32_t> qweight(static_cast<size_t>(out_f), 0);
    for (uint64_t o = 0; o < out_f; ++o) {
        uint32_t word = 0;
        for (uint64_t i = 0; i < 8; ++i) {
            word |= logical_q[static_cast<size_t>(i * out_f + o)] << (i * 4);
        }
        qweight[static_cast<size_t>(o)] = static_cast<int32_t>(word);
    }
    parts.push_back(raw_part_i32(prefix + ".qweight", { 1, out_f }, qweight));
    const uint64_t zero_words = (out_f * 4 + 31) / 32;
    std::vector<int32_t> qzeros(static_cast<size_t>(2 * zero_words), 0);
    for (uint64_t o = 0; o < out_f; ++o) {
        qzeros[static_cast<size_t>((o * 4) / 32)] |= static_cast<int32_t>((true_zero0 - 1) << ((o * 4) % 32));
        qzeros[static_cast<size_t>(zero_words + (o * 4) / 32)] |=
            static_cast<int32_t>((true_zero1 - 1) << ((o * 4) % 32));
    }
    parts.push_back(raw_part_i32(prefix + ".qzeros", { 2, zero_words }, qzeros));
    std::vector<float> scales(2 * static_cast<size_t>(out_f));
    for (uint64_t o = 0; o < out_f; ++o) {
        scales[static_cast<size_t>(o)] = scale0;
        scales[static_cast<size_t>(out_f + o)] = scale1;
    }
    parts.push_back(raw_part_f32(prefix + ".scales", { 2, out_f }, scales));
}

std::vector<float> expected_gptq4(const std::vector<uint32_t> & logical_q,
                                  uint64_t out_f,
                                  uint32_t true_zero0,
                                  uint32_t true_zero1,
                                  float scale0,
                                  float scale1) {
    std::vector<float> expected(static_cast<size_t>(8 * out_f));
    for (uint64_t i = 0; i < 8; ++i) {
        const float zero = static_cast<float>(i < 4 ? true_zero0 : true_zero1);
        const float scale = i < 4 ? scale0 : scale1;
        for (uint64_t o = 0; o < out_f; ++o) {
            expected[static_cast<size_t>(o * 8 + i)] =
                (static_cast<float>(logical_q[static_cast<size_t>(i * out_f + o)]) - zero) * scale;
        }
    }
    return expected;
}

void test_gptq_adapter_e2e() {
    namespace fs = std::filesystem;
    const fs::path dir = "fixture_gptq_adapter";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    write_text(dir / "config.json",
               "{\"architectures\":[\"LlamaForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
               "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
               "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
               "\"quantization_config\":{\"quant_method\":\"gptq\",\"bits\":4,\"group_size\":4,"
               "\"desc_act\":false,\"sym\":false,\"checkpoint_format\":\"gptq\"}}");
    write_common_tokenizer(dir);

    std::vector<uint32_t> q_logical(64), gate_logical(128);
    for (uint64_t i = 0; i < 8; ++i)
        for (uint64_t o = 0; o < 8; ++o)
            q_logical[static_cast<size_t>(i * 8 + o)] = static_cast<uint32_t>((i + o) % 16);
    for (uint64_t i = 0; i < 8; ++i)
        for (uint64_t o = 0; o < 16; ++o)
            gate_logical[static_cast<size_t>(i * 16 + o)] = static_cast<uint32_t>((i * 3 + o) % 11);

    std::vector<RawPart> parts = {
        raw_part_f32("model.embed_tokens.weight", { 5, 8 }, seq(100, 40)),
        raw_part_f32("model.layers.0.self_attn.k_proj.weight", { 4, 8 }, seq(200, 32)),
        raw_part_f32("model.layers.0.self_attn.v_proj.weight", { 4, 8 }, seq(300, 32)),
        raw_part_f32("model.layers.0.self_attn.o_proj.weight", { 8, 8 }, seq(400, 64)),
        raw_part_f32("model.layers.0.mlp.down_proj.weight", { 8, 16 }, seq(600, 128)),
        raw_part_f32("model.layers.0.mlp.up_proj.weight", { 16, 8 }, seq(700, 128)),
        raw_part_f32("model.layers.0.input_layernorm.weight", { 8 }, seq(800, 8)),
        raw_part_f32("model.layers.0.post_attention_layernorm.weight", { 8 }, seq(900, 8)),
        raw_part_f32("model.norm.weight", { 8 }, seq(1000, 8)),
        raw_part_f32("lm_head.weight", { 5, 8 }, seq(1100, 40)),
    };
    append_gptq4_parts(parts, "model.layers.0.self_attn.q_proj", 8, q_logical, 2, 3, 0.5f, 2.0f);
    append_gptq4_parts(parts, "model.layers.0.mlp.gate_proj", 16, gate_logical, 1, 4, 1.0f, 0.25f);
    write_raw_parts(dir / "model.safetensors", parts);

    quant::adapters::HfConversionOptions options;
    quant::adapters::HfConversionReport report;
    quant::adapters::convert_hf_dir_to_model_wire(dir.string(), "fixture_gptq_adapter.gguf", options, report);
    check(report.ok,
          "gptq adapter conversion succeeds: " + (report.errors.empty() ? std::string{} : report.errors.front()));
    check(report.quant_adapter == "gptq", "gptq adapter recorded in report");
    if (!report.ok)
        return;
    quant::adapters::ModelWireFile file;
    quant::adapters::ModelWireIoResult io;
    quant::adapters::read_model_wire_file("fixture_gptq_adapter.gguf", file, io);
    check(io.ok, "gptq adapter output readable");
    if (!io.ok)
        return;
    const auto * gate = file.find_tensor("blk.0.ffn_gate.weight");
    check(gate != nullptr && read_f32(*gate) == expected_gptq4(gate_logical, 16, 1, 4, 1.0f, 0.25f),
          "gptq gate_proj exact dequant values on wire");
    const auto expected_q = expected_gptq4(q_logical, 8, 2, 3, 0.5f, 2.0f);
    const float perm_rows[] = { 0, 2, 1, 3, 4, 6, 5, 7 };
    std::vector<float> expected_qw(64);
    for (uint64_t r = 0; r < 8; ++r) {
        std::memcpy(&expected_qw[static_cast<size_t>(r * 8)],
                    &expected_q[static_cast<size_t>(static_cast<uint64_t>(perm_rows[r]) * 8)], 8 * sizeof(float));
    }
    const auto * q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && read_f32(*q) == expected_qw, "gptq q_proj exact dequant + llama permutation on wire");
}

void test_quant_blockers_loud() {
    char config[768];
    std::snprintf(config, sizeof(config),
                  "{\"architectures\":[\"LlamaForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                  "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                  "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
                  "\"quantization_config\":{\"quant_method\":\"%s\",\"bits\":4}}",
                  "exl2");
    const auto dir = make_fixture_dir("fixture_exl2_loud", config, llama_like_tensors());
    quant::adapters::HfConversionOptions options;
    quant::adapters::HfConversionReport report;
    quant::adapters::convert_hf_dir_to_model_wire(dir.string(), "fixture_exl2_loud.gguf", options, report);
    check(!report.ok, "exl2 quantization_config fails loudly");
    bool named = false;
    for (const std::string & e : report.errors) {
        if (e.find("exl2") != std::string::npos)
            named = true;
    }
    check(named, "exl2 failure names the format");
}

}  // namespace

int main() {
    test_llama();
    test_cwm();
    test_hyperclovax();
    test_vaultgemma();
    test_ministral3();
    test_biogpt();
    test_muse_spark();
    test_qwen2();
    test_qwen3();
    test_granite();
    test_mistral_via_llama();
    test_internlm3();
    test_gemma();
    test_gemma2();
    test_gemma3_defaults();
    test_phi2();
    test_phi3();
    test_internlm2();
    test_baichuan();
    test_bitnet();
    test_stablelm();
    test_exaone();
    test_olmo2();
    test_gptneox();
    test_falcon();
    test_bloom();
    test_gpt2();
    test_qwen1();
    test_orion();
    test_maincoder();
    test_nanbeige();
    test_arcee();
    test_xverse();
    test_minicpm();
    test_mpt();
    test_refact();
    test_openelm();
    test_qwen2moe();
    test_qwen3moe_gate_up();
    test_mixtral();
    test_olmoe();
    test_phimoe();
    test_apertus();
    test_apertus1p5();
    test_afmoe();
    test_kolibri1();
    test_codeshell();
    test_starcoder();
    test_starcoder2();
    test_dream();
    test_dots1();
    test_maple();
    test_flint();
    test_domynedge();
    test_pangu();
    test_olmo_v1();
    test_seedoss();
    test_rugpt3xl();
    test_graniteswa();
    test_smollm3();
    test_llama_embed();
    test_sharded_safetensors();
    test_spm_tokenizer();
    test_llada();
    test_llada_moe();
    test_smallthinker();
    test_mellum();
    test_grovemoe();
    test_k2horizon();
    test_laguna();
    test_bailingmoe();
    test_bailingmoe2();
    test_sarvam_moe();
    test_spark2_5();
    test_arctic();
    test_ernie();
    test_ernie_moe();
    test_plm();
    test_ricursive();
    test_hrm_text();
    test_talkie();
    test_jais();
    test_jais2();
    test_granitemoe();
    test_granitemoe_shared();
    test_granitemoe_hybrid();
    test_granitemoe_swa();
    test_exaone4();
    test_exaone_moe();
    test_minicpm3();
    test_minicpm5_moe();
    test_cohere();
    test_ministral();
    test_helium();
    test_dbrx();
    test_chameleon();
    test_grok();
    test_grok_shard_chunk_concat();
    test_nemotron();
    test_nemotron_spm();
    test_deci();
    test_jamba();
    test_cohere2();
    test_limite();
    test_gpt_oss_mxfp4();
    test_gpt_oss_dense();
    test_ergo();
    test_ergo_bf16();
    test_cohere2moe();
    test_glm_new();
    test_bamba();
    test_chatglm();
    test_mamba();
    test_mamba2();
    test_falcon_h1();
    test_step35();
    test_deepseek();
    test_deepseek2();
    test_deepseek32();
    test_glm4();
    test_glm4moe();
    test_glm_dsa();
    test_hunyuan();
    test_hunyuan_moe();
    test_minimax();
    test_plamo();
    test_plamo2();
    test_plamo3();
    test_mimo2();
    test_zaya1();
    test_sarashina2();
    test_xing40();
    test_dots3note();
    test_hy_v4();
    test_bailingmoe3();
    test_beam();
    test_llama4();
    test_qwen3next();
    test_clover_moe();
    test_metis16();
    test_raon1();
    test_kimi_linear();
    test_lfm2();
    test_lfm2moe();
    test_lfm3();
    test_granite_hybrid();
    test_granite_switch();
    test_nemotron_h();
    test_nemotron_h_moe();
    test_minimax_m3();
    test_mistral_moe();
    test_qwen35();
    test_qwen35_moe();
    test_eagle3();
    test_mistral_consolidated();
    test_supported_registry();
    test_unmapped_loud();
    test_gptq_adapter_e2e();
    test_quant_blockers_loud();
    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("test_hf_converter: all checks passed\n");
    return 0;
}
