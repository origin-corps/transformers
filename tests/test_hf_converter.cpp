// test_hf_converter.cpp — L8: synthetic tiny HF fixtures (llama + qwen2).
// The fixture writer emits config.json / tokenizer.json / tokenizer_config
// .json / model.safetensors directly (no Python, no downloaded weights),
// runs the C++20 converter, then verifies the wire output through the
// model wire reader: names, reversed dims, llama q/k permutation, qwen2
// bias mapping, vocab export, and loud failure on unmapped tensors.
#include "adapters/hf_model_converter.h"
#include "adapters/model_wire.h"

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

void check(bool condition, const std::string& message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message.c_str());
        ++failures;
    }
}

struct FixtureTensor {
    std::string name;
    std::vector<uint64_t> shape;
    std::vector<float> values; // row-major, must match shape element count
};

void write_text(const std::filesystem::path& path, const std::string& text) {
    std::ofstream out(path, std::ios::binary);
    out << text;
}

void write_safetensors(const std::filesystem::path& path, const std::vector<FixtureTensor>& tensors) {
    std::ostringstream header;
    header << "{";
    uint64_t offset = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        const uint64_t bytes = static_cast<uint64_t>(t.values.size()) * sizeof(float);
        if (i != 0) header << ",";
        header << "\"" << t.name << "\":{\"dtype\":\"F32\",\"shape\":[";
        for (size_t d = 0; d < t.shape.size(); ++d) header << (d == 0 ? "" : ",") << t.shape[d];
        header << "],\"data_offsets\":[" << offset << "," << (offset + bytes) << "]}";
        offset += bytes;
    }
    header << "}";
    const std::string header_text = header.str();
    std::ofstream out(path, std::ios::binary);
    const uint64_t len = header_text.size();
    out.write(reinterpret_cast<const char*>(&len), sizeof(len));
    out << header_text;
    for (const auto& t : tensors) {
        out.write(reinterpret_cast<const char*>(t.values.data()),
                  static_cast<std::streamsize>(t.values.size() * sizeof(float)));
    }
}

std::vector<float> seq(float start, size_t count) {
    std::vector<float> out(count);
    for (size_t i = 0; i < count; ++i) out[i] = start + static_cast<float>(i);
    return out;
}

std::vector<float> read_f32(const quant::adapters::ModelWireTensor& tensor) {
    std::vector<float> out(tensor.bytes.size() / sizeof(float));
    if (!out.empty()) std::memcpy(out.data(), tensor.bytes.data(), tensor.bytes.size());
    return out;
}

void write_common_tokenizer(const std::filesystem::path& dir) {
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
        {"model.embed_tokens.weight", {5, 8}, seq(100, 40)},
        {"model.layers.0.self_attn.q_proj.weight", {8, 8}, seq(0, 64)},
        {"model.layers.0.self_attn.k_proj.weight", {4, 8}, seq(200, 32)},
        {"model.layers.0.self_attn.v_proj.weight", {4, 8}, seq(300, 32)},
        {"model.layers.0.self_attn.o_proj.weight", {8, 8}, seq(400, 64)},
        {"model.layers.0.mlp.gate_proj.weight", {16, 8}, seq(500, 128)},
        {"model.layers.0.mlp.down_proj.weight", {8, 16}, seq(600, 128)},
        {"model.layers.0.mlp.up_proj.weight", {16, 8}, seq(700, 128)},
        {"model.layers.0.input_layernorm.weight", {8}, seq(800, 8)},
        {"model.layers.0.post_attention_layernorm.weight", {8}, seq(900, 8)},
        {"model.norm.weight", {8}, seq(1000, 8)},
        {"lm_head.weight", {5, 8}, seq(1100, 40)},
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
    if (!io.ok) return;

    const auto* embd = file.find_tensor("token_embd.weight");
    check(embd != nullptr, "token_embd.weight present");
    if (embd != nullptr) check(embd->dimensions == std::vector<uint64_t>({8, 5}), "embed dims reversed");
    const auto* down = file.find_tensor("blk.0.ffn_down.weight");
    check(down != nullptr, "blk.0.ffn_down.weight present");
    if (down != nullptr) check(down->dimensions == std::vector<uint64_t>({16, 8}), "ffn_down dims reversed");
    check(file.find_tensor("output.weight") != nullptr, "output.weight present");
    check(file.find_tensor("output_norm.weight") != nullptr, "output_norm.weight present");
    check(file.find_tensor("blk.0.attn_norm.weight") != nullptr, "attn_norm present");

    // Llama q permutation: reshape(2 heads, 2, 2 rows, 8) axes 1/2 swapped.
    // Row order becomes [0,2, 1,3, 4,6, 5,7] within each head pair block.
    const auto* q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr, "attn_q present");
    if (q != nullptr) {
        const std::vector<float> data = read_f32(*q);
        const float expected_rows[] = {0, 2, 1, 3, 4, 6, 5, 7};
        bool rows_ok = data.size() == 64;
        for (size_t r = 0; r < 8 && rows_ok; ++r) {
            for (size_t c = 0; c < 8; ++c) {
                const float expected = expected_rows[r] * 8.0f + static_cast<float>(c);
                if (data[r * 8 + c] != expected) rows_ok = false;
            }
        }
        check(rows_ok, "llama q_proj permuted (n_head=2)");
    }
    // Llama k permutation with kv heads = 1: row order [0,2,1,3].
    const auto* k = file.find_tensor("blk.0.attn_k.weight");
    check(k != nullptr, "attn_k present");
    if (k != nullptr) {
        const std::vector<float> data = read_f32(*k);
        const float expected_rows[] = {0, 2, 1, 3};
        bool rows_ok = data.size() == 32;
        for (size_t r = 0; r < 4 && rows_ok; ++r) {
            for (size_t c = 0; c < 8; ++c) {
                const float expected = 200.0f + expected_rows[r] * 8.0f + static_cast<float>(c);
                if (data[r * 8 + c] != expected) rows_ok = false;
            }
        }
        check(rows_ok, "llama k_proj permuted (n_kv=1)");
    }
    // v is not permuted.
    const auto* v = file.find_tensor("blk.0.attn_v.weight");
    check(v != nullptr && read_f32(*v) == seq(300, 32), "llama v_proj untouched");

    const auto* arch = file.find_metadata("general.architecture");
    check(arch != nullptr && arch->as_string().value_or("") == "llama", "metadata arch=llama");
    const auto* tok_model = file.find_metadata("tokenizer.ggml.model");
    check(tok_model != nullptr && tok_model->as_string().value_or("") == "llama", "tokenizer model=llama");
    const auto* tokens_md = file.find_metadata("tokenizer.ggml.tokens");
    const auto tokens = tokens_md != nullptr ? tokens_md->as_string_array() : std::nullopt;
    check(tokens && *tokens == std::vector<std::string>({"<unk>", "a", "b", "ab", "<eos>"}), "vocab exported in id order");
    const auto* merges_md = file.find_metadata("tokenizer.ggml.merges");
    const auto merges = merges_md != nullptr ? merges_md->as_string_array() : std::nullopt;
    check(merges && *merges == std::vector<std::string>({"a b"}), "merges exported");
    const auto* bos = file.find_metadata("tokenizer.ggml.bos_token_id");
    check(bos != nullptr && bos->as_unsigned().value_or(99) == 0, "bos id from tokenizer_config");
    const auto* ctx = file.find_metadata("llama.context_length");
    check(ctx != nullptr && ctx->as_unsigned().value_or(0) == 128, "context length metadata");
    const auto* heads_kv = file.find_metadata("llama.attention.head_count_kv");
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
        {"model.embed_tokens.weight", {5, 8}, seq(100, 40)},
        {"model.layers.0.self_attn.q_proj.weight", {8, 8}, seq(0, 64)},
        {"model.layers.0.self_attn.q_proj.bias", {8}, seq(1000, 8)},
        {"model.layers.0.self_attn.k_proj.weight", {8, 8}, seq(200, 64)},
        {"model.layers.0.self_attn.k_proj.bias", {8}, seq(1100, 8)},
        {"model.layers.0.self_attn.v_proj.weight", {8, 8}, seq(300, 64)},
        {"model.layers.0.self_attn.v_proj.bias", {8}, seq(1200, 8)},
        {"model.layers.0.self_attn.o_proj.weight", {8, 8}, seq(400, 64)},
        {"model.layers.0.self_attn.o_proj.bias", {8}, seq(1300, 8)},
        {"model.layers.0.mlp.gate_proj.weight", {16, 8}, seq(500, 128)},
        {"model.layers.0.mlp.down_proj.weight", {8, 16}, seq(600, 128)},
        {"model.layers.0.mlp.up_proj.weight", {16, 8}, seq(700, 128)},
        {"model.layers.0.input_layernorm.weight", {8}, seq(800, 8)},
        {"model.layers.0.post_attention_layernorm.weight", {8}, seq(900, 8)},
        {"model.norm.weight", {8}, seq(1000, 8)},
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
    if (!io.ok) return;
    const auto* q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && read_f32(*q) == seq(0, 64), "qwen2 q_proj NOT permuted");
    const auto* qb = file.find_tensor("blk.0.attn_q.bias");
    check(qb != nullptr && read_f32(*qb) == seq(1000, 8), "qwen2 q_proj.bias mapped");
    check(file.find_tensor("blk.0.attn_output.bias") != nullptr, "qwen2 o_proj.bias mapped");
    check(file.find_tensor("output.weight") == nullptr, "qwen2 tied embeddings: no output.weight invented");
    const auto* bias_md = file.find_metadata("qwen2.attention.bias");
    check(bias_md != nullptr && bias_md->bool_value, "qwen2 attention.bias metadata true");
    const auto* tok_model = file.find_metadata("tokenizer.ggml.model");
    check(tok_model != nullptr && tok_model->as_string().value_or("") == "gpt2", "qwen2 tokenizer model=gpt2");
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
        {"model.embed_tokens.weight", {5, 8}, seq(0, 40)},
        {"some.unknown.tensor.weight", {4}, seq(0, 4)},
    };
    write_safetensors(dir / "model.safetensors", tensors);

    quant::adapters::HfConversionOptions options;
    quant::adapters::HfConversionReport report;
    quant::adapters::convert_hf_dir_to_model_wire(dir.string(), "fixture_unmapped.gguf", options, report);
    check(!report.ok, "unmapped tensor fails conversion loudly");
    check(report.unmapped_tensors.size() == 1 &&
              report.unmapped_tensors[0] == "some.unknown.tensor.weight",
          "unmapped tensor recorded by name");

    options.allow_unmapped = true;
    quant::adapters::convert_hf_dir_to_model_wire(dir.string(), "fixture_unmapped.gguf", options, report);
    check(report.ok, "allow_unmapped proceeds explicitly");
}

} // namespace

int main() {
    test_llama();
    test_qwen2();
    test_unmapped_loud();
    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("test_hf_converter: all checks passed\n");
    return 0;
}
