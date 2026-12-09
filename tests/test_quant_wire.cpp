// test_quant_wire.cpp — native .quant (QUA1) wire container proofs.
// ModelWireFile <-> .quant lossless roundtrip (tensors bitwise + all
// metadata), .quant -> GGUF -> .quant bitwise stability, HF safetensors and
// packed GPTQ checkpoints -> converter -> .quant, native QuantReader and
// DenseModel::load agreement (logits vs the GGUF-wire path), and loud
// failures by name on lossy/unsupported metadata. Hand-built fixtures only.
#include "adapters/hf_model_converter.h"
#include "adapters/model_wire.h"
#include "adapters/quant_wire.h"
#include "quant/arch_model.h"
#include "quant/model.h"
#include "quant/moe_model.h"
#include "quant/quant_arch_load.h"
#include "quant/quant_format.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace quant::adapters;

namespace {

int failures = 0;

void check(bool condition, const std::string& message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message.c_str());
        ++failures;
    }
}

bool value_eq(const ModelWireValue& a, const ModelWireValue& b) {
    if (a.type != b.type || a.element_type != b.element_type) return false;
    switch (a.type) {
        case ModelWireValueType::UInt8:
        case ModelWireValueType::UInt16:
        case ModelWireValueType::UInt32:
        case ModelWireValueType::UInt64:
            return a.unsigned_value == b.unsigned_value;
        case ModelWireValueType::Int8:
        case ModelWireValueType::Int16:
        case ModelWireValueType::Int32:
        case ModelWireValueType::Int64:
            return a.signed_value == b.signed_value;
        case ModelWireValueType::Bool:
            return a.bool_value == b.bool_value;
        case ModelWireValueType::Float32: {
            const float fa = static_cast<float>(a.float_value);
            const float fb = static_cast<float>(b.float_value);
            return std::memcmp(&fa, &fb, sizeof(fa)) == 0;
        }
        case ModelWireValueType::Float64: {
            const double da = a.float_value, db = b.float_value;
            return std::memcmp(&da, &db, sizeof(da)) == 0;
        }
        case ModelWireValueType::String:
            return a.string_value == b.string_value;
        case ModelWireValueType::Array: {
            if (a.array_value.size() != b.array_value.size()) return false;
            for (size_t i = 0; i < a.array_value.size(); ++i)
                if (!value_eq(a.array_value[i], b.array_value[i])) return false;
            return true;
        }
    }
    return false;
}

bool wire_eq(const ModelWireFile& a, const ModelWireFile& b) {
    if (a.version != b.version || a.alignment != b.alignment) return false;
    if (a.metadata.size() != b.metadata.size() || a.tensors.size() != b.tensors.size())
        return false;
    for (size_t i = 0; i < a.metadata.size(); ++i) {
        if (a.metadata[i].first != b.metadata[i].first) return false;
        if (!value_eq(a.metadata[i].second, b.metadata[i].second)) return false;
    }
    for (size_t i = 0; i < a.tensors.size(); ++i) {
        const auto& ta = a.tensors[i];
        const auto& tb = b.tensors[i];
        if (ta.name != tb.name || ta.dimensions != tb.dimensions ||
            ta.data_type != tb.data_type || ta.bytes != tb.bytes)
            return false;
    }
    return true;
}

std::vector<float> f32_seq(float start, size_t count) {
    std::vector<float> out(count);
    for (size_t i = 0; i < count; ++i) out[i] = start + static_cast<float>(i) * 0.25f;
    return out;
}

ModelWireTensor make_tensor(const std::string& name, std::vector<uint64_t> dims,
                            uint32_t data_type, std::vector<uint8_t> bytes) {
    ModelWireTensor t;
    t.name = name;
    t.dimensions = std::move(dims);
    t.data_type = data_type;
    t.bytes = std::move(bytes);
    return t;
}

std::vector<uint8_t> f32_bytes(const std::vector<float>& values) {
    std::vector<uint8_t> out(values.size() * sizeof(float));
    if (!values.empty()) std::memcpy(out.data(), values.data(), out.size());
    return out;
}

ModelWireFile sample_wire_file() {
    ModelWireFile f;
    f.version = 3;
    f.alignment = 32;
    auto& m = f.metadata;
    m.emplace_back("general.architecture", ModelWireValue::make_string("llama"));
    m.emplace_back("general.name", ModelWireValue::make_string("tiny-quant-wire"));
    m.emplace_back("llama.embedding_length", ModelWireValue::make_uint32(8));
    m.emplace_back("llama.block_count", ModelWireValue::make_uint64(1));
    m.emplace_back("llama.feed_forward_length", ModelWireValue::make_uint32(16));
    m.emplace_back("llama.attention.head_count", ModelWireValue::make_uint32(2));
    m.emplace_back("llama.attention.head_count_kv", ModelWireValue::make_uint32(1));
    m.emplace_back("llama.attention.key_length", ModelWireValue::make_uint32(4));
    m.emplace_back("llama.context_length", ModelWireValue::make_uint32(128));
    m.emplace_back("llama.attention.layer_norm_rms_epsilon", ModelWireValue::make_float32(1e-5f));
    m.emplace_back("llama.rope.freq_base", ModelWireValue::make_float64(10000.0));
    m.emplace_back("custom.u8", ModelWireValue::make_uint8(7));
    m.emplace_back("custom.i8", ModelWireValue::make_int8(-3));
    m.emplace_back("custom.u16", ModelWireValue::make_uint16(513));
    m.emplace_back("custom.i16", ModelWireValue::make_int16(-513));
    m.emplace_back("custom.i32", ModelWireValue::make_int32(-123456));
    m.emplace_back("custom.i64", ModelWireValue::make_int64(-1234567890123LL));
    m.emplace_back("custom.bool", ModelWireValue::make_bool(true));
    m.emplace_back("custom.strings", ModelWireValue::make_string_array({"a", "bb", ""}));
    m.emplace_back("custom.u32s", ModelWireValue::make_uint32_array({1, 2, 3}));
    m.emplace_back("custom.i32s", ModelWireValue::make_int32_array({-1, 0, 1}));
    m.emplace_back("custom.f32s", ModelWireValue::make_float32_array({0.5f, -1.25f}));
    m.emplace_back("custom.u64s", ModelWireValue::make_uint64_array({9, 10}));
    m.emplace_back("custom.i64s", ModelWireValue::make_int64_array({-9, 10}));
    m.emplace_back("custom.f64s", ModelWireValue::make_float64_array({0.125, -2.5}));
    m.emplace_back("custom.bools", ModelWireValue::make_bool_array({true, false, true}));
    m.emplace_back("custom.u8s", ModelWireValue::make_uint8_array({4, 5}));
    m.emplace_back("custom.i8s", ModelWireValue::make_int8_array({-4, 5}));
    m.emplace_back("custom.u16s", ModelWireValue::make_uint16_array({6, 7}));
    m.emplace_back("custom.i16s", ModelWireValue::make_int16_array({-6, 7}));
    m.emplace_back("custom.empty_strings", ModelWireValue::make_string_array({}));

    f.tensors.push_back(make_tensor("token_embd.weight", {8, 5}, 0,
                                    f32_bytes(f32_seq(1.0f, 40))));
    // Q8_0-code tensor (8): 64 elems = 2 blocks x 34 bytes (GGUF reader
    // validates the exact payload length for known wire types).
    std::vector<uint8_t> q8(68);
    for (size_t i = 0; i < q8.size(); ++i) q8[i] = static_cast<uint8_t>(i * 7 + 1);
    f.tensors.push_back(make_tensor("blk.0.attn_q.weight", {8, 8}, 8, q8));
    // BF16-code tensor (30): 3 elems = 6 bytes.
    f.tensors.push_back(make_tensor("odd.weight", {3}, 30, {0x01, 0x02, 0x03, 0x04, 0x05, 0x06}));
    return f;
}

void test_roundtrip_bitwise() {
    const ModelWireFile src = sample_wire_file();
    const std::string path = "fixture_wire_roundtrip.quant";
    ModelWireIoResult io;
    write_quant_wire_file(path, src, io);
    check(io.ok, "quant wire write succeeds: " + io.error);
    if (!io.ok) return;
    check(model_wire_file_is_quant(path), "QUA1 magic sniff");
    check(quant_file_has_wire_section(path), "wire section flag sniff");

    ModelWireFile back;
    read_quant_wire_file(path, back, io);
    check(io.ok, "quant wire read succeeds: " + io.error);
    check(wire_eq(src, back), "quant wire roundtrip: metadata + tensors bitwise equal");

    // Magic-dispatch reader path.
    ModelWireFile via_dispatch;
    read_model_wire_file(path, via_dispatch, io);
    check(io.ok && wire_eq(src, via_dispatch), "read_model_wire_file dispatches QUA1");

    // Native reader agreement: valid + SHA + F32 mirror tensor exact.
    quant::QuantReader native(path);
    check(native.valid(), "native QuantReader accepts wire .quant");
    check(native.verify_integrity(), "native SHA256 integrity verifies wire section");
    const quant::Tensor emb = native.read_tensor("token_embd.weight");
    const std::vector<float> want = f32_seq(1.0f, 40);
    bool emb_ok = emb.numel() == 40;
    for (size_t i = 0; i < want.size() && emb_ok; ++i)
        emb_ok = emb.data<float>()[i] == want[i];
    check(emb_ok, "native read_tensor F32 mirror exact");
    const quant::Tensor q8 = native.read_tensor("blk.0.attn_q.weight");
    check(q8.data<float>() == nullptr,
          "non-F32 wire tensor has no native blocks (wire section authoritative)");
}

void test_quant_gguf_quant_bitwise() {
    const ModelWireFile src = sample_wire_file();
    ModelWireIoResult io;
    write_quant_wire_file("fixture_wire_step1.quant", src, io);
    check(io.ok, "step1 quant write: " + io.error);
    ModelWireFile step1;
    read_quant_wire_file("fixture_wire_step1.quant", step1, io);
    check(io.ok, "step1 quant read: " + io.error);

    write_model_wire_file("fixture_wire_bridge.gguf", step1, io);
    check(io.ok, "quant -> GGUF bridge write: " + io.error);
    ModelWireFile step2;
    read_model_wire_file("fixture_wire_bridge.gguf", step2, io);
    check(io.ok, "GGUF bridge read: " + io.error);
    check(wire_eq(step1, step2), ".quant -> GGUF tensors+metadata bitwise equal");

    write_quant_wire_file("fixture_wire_step2.quant", step2, io);
    check(io.ok, "step2 quant write: " + io.error);
    ModelWireFile step3;
    read_quant_wire_file("fixture_wire_step2.quant", step3, io);
    check(io.ok && wire_eq(step1, step3), "GGUF -> .quant roundtrip bitwise equal");
}

// ---- HF fixture helpers (mirrors tests/test_hf_quant_adapters.cpp) ----------

struct RawFixture {
    std::string name;
    std::vector<uint64_t> shape;
    std::string dtype;
    std::vector<uint8_t> bytes;
};

RawFixture raw_f32(const std::string& name, std::vector<uint64_t> shape,
                   const std::vector<float>& values) {
    RawFixture t;
    t.name = name;
    t.shape = std::move(shape);
    t.dtype = "F32";
    t.bytes.resize(values.size() * sizeof(float));
    if (!values.empty()) std::memcpy(t.bytes.data(), values.data(), t.bytes.size());
    return t;
}

RawFixture raw_i32(const std::string& name, std::vector<uint64_t> shape,
                   const std::vector<int32_t>& values) {
    RawFixture t;
    t.name = name;
    t.shape = std::move(shape);
    t.dtype = "I32";
    t.bytes.resize(values.size() * sizeof(int32_t));
    if (!values.empty()) std::memcpy(t.bytes.data(), values.data(), t.bytes.size());
    return t;
}

void write_text(const std::filesystem::path& path, const std::string& text) {
    std::ofstream out(path, std::ios::binary);
    out << text;
}

void write_raw_safetensors(const std::filesystem::path& path,
                           const std::vector<RawFixture>& tensors) {
    std::ostringstream header;
    header << "{";
    uint64_t offset = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        if (i != 0) header << ",";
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
    out.write(reinterpret_cast<const char*>(&len), sizeof(len));
    out << header_text;
    for (const auto& t : tensors) {
        if (!t.bytes.empty())
            out.write(reinterpret_cast<const char*>(t.bytes.data()),
                      static_cast<std::streamsize>(t.bytes.size()));
    }
}

std::vector<float> seqf(float start, size_t count) {
    std::vector<float> out(count);
    for (size_t i = 0; i < count; ++i) out[i] = start + static_cast<float>(i);
    return out;
}

std::filesystem::path make_hf_case(const char* name, const std::string& config,
                                   const std::vector<RawFixture>& tensors) {
    namespace fs = std::filesystem;
    const fs::path dir = name;
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    write_text(dir / "config.json", config);
    write_text(dir / "tokenizer.json",
               "{\"model\":{\"vocab\":{\"<unk>\":0,\"a\":1,\"b\":2,\"ab\":3,\"<eos>\":4},"
               "\"merges\":[[\"a\",\"b\"]]}}");
    write_text(dir / "tokenizer_config.json",
               "{\"bos_token\":\"<unk>\",\"eos_token\":\"<eos>\"}");
    write_raw_safetensors(dir / "model.safetensors", tensors);
    return dir;
}

void append_llama_plain(std::vector<RawFixture>& tensors) {
    tensors.push_back(raw_f32("model.embed_tokens.weight", {5, 8}, seqf(100, 40)));
    tensors.push_back(raw_f32("model.layers.0.self_attn.q_proj.weight", {8, 8}, seqf(0, 64)));
    tensors.push_back(raw_f32("model.layers.0.self_attn.k_proj.weight", {4, 8}, seqf(200, 32)));
    tensors.push_back(raw_f32("model.layers.0.self_attn.v_proj.weight", {4, 8}, seqf(300, 32)));
    tensors.push_back(raw_f32("model.layers.0.self_attn.o_proj.weight", {8, 8}, seqf(400, 64)));
    tensors.push_back(raw_f32("model.layers.0.mlp.gate_proj.weight", {16, 8}, seqf(500, 128)));
    tensors.push_back(raw_f32("model.layers.0.mlp.down_proj.weight", {8, 16}, seqf(600, 128)));
    tensors.push_back(raw_f32("model.layers.0.mlp.up_proj.weight", {16, 8}, seqf(700, 128)));
    tensors.push_back(raw_f32("model.layers.0.input_layernorm.weight", {8}, seqf(800, 8)));
    tensors.push_back(raw_f32("model.layers.0.post_attention_layernorm.weight", {8}, seqf(900, 8)));
    tensors.push_back(raw_f32("model.norm.weight", {8}, seqf(1000, 8)));
    tensors.push_back(raw_f32("lm_head.weight", {5, 8}, seqf(1100, 40)));
}

const char* kLlamaConfig =
    "{\"architectures\":[\"LlamaForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
    "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
    "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5}";

std::vector<float> read_wire_f32(const ModelWireTensor& tensor) {
    std::vector<float> out(tensor.bytes.size() / sizeof(float));
    if (!out.empty()) std::memcpy(out.data(), tensor.bytes.data(), tensor.bytes.size());
    return out;
}

void test_hf_e2e_quant_and_logits() {
    std::vector<RawFixture> tensors;
    append_llama_plain(tensors);
    const auto dir = make_hf_case("fixture_quant_wire_hf", kLlamaConfig, tensors);

    HfConversionOptions options;
    HfConversionReport rep_gguf;
    convert_hf_dir_to_model_wire(dir.string(), "fixture_hf_bridge.gguf", options, rep_gguf);
    check(rep_gguf.ok, "HF -> GGUF bridge conversion: " +
                           (rep_gguf.errors.empty() ? std::string{} : rep_gguf.errors.front()));

    HfConversionReport rep_quant;
    convert_hf_dir_to_model_wire(dir.string(), "fixture_hf_native.quant", options, rep_quant);
    check(rep_quant.ok, "HF -> .quant direct conversion: " +
                            (rep_quant.errors.empty() ? std::string{} : rep_quant.errors.front()));
    if (!rep_gguf.ok || !rep_quant.ok) return;

    ModelWireFile from_gguf, from_quant;
    ModelWireIoResult io;
    read_model_wire_file("fixture_hf_bridge.gguf", from_gguf, io);
    check(io.ok, "bridge GGUF readable: " + io.error);
    read_model_wire_file("fixture_hf_native.quant", from_quant, io);
    check(io.ok, ".quant readable via dispatch: " + io.error);
    check(wire_eq(from_gguf, from_quant),
          "HF -> .quant wire tensors+metadata equal HF -> GGUF path");

    quant::QuantReader native("fixture_hf_native.quant");
    check(native.valid() && native.verify_integrity(), "native QuantReader validates HF .quant");

    // Native load (.quant) vs GGUF-wire load: identical logits.
    quant::DenseModel dense_quant;
    bool quant_loaded = false;
    try {
        dense_quant.load("fixture_hf_native.quant");
        quant_loaded = true;
    } catch (const std::exception& e) {
        check(false, std::string("DenseModel::load(.quant) succeeds: ") + e.what());
    }
    if (!quant_loaded) return;

    // GGUF-wire path: dequantized F32 tensors mapped by the runtime names.
    std::unordered_map<std::string, quant::Tensor> weights;
    auto put = [&](const char* wire_name, const char* dense_name,
                   const std::vector<int64_t>& shape) {
        const ModelWireTensor* t = from_gguf.find_tensor(wire_name);
        if (t == nullptr) return;
        quant::Shape shp;
        if (shape.size() == 1) shp = quant::Shape{shape[0]};
        else if (shape.size() == 2) shp = quant::Shape{shape[0], shape[1]};
        else shp = quant::Shape{shape[0], shape[1], shape[2]};
        quant::Tensor wt(shp);
        const auto vals = read_wire_f32(*t);
        std::memcpy(wt.data<float>(), vals.data(), vals.size() * sizeof(float));
        weights[dense_name] = std::move(wt);
    };
    put("token_embd.weight", "tok_embeddings.weight", {5, 8});
    put("output_norm.weight", "norm.weight", {8});
    put("output.weight", "lm_head.weight", {5, 8});
    put("blk.0.attn_norm.weight", "layers.0.attention_norm.weight", {8});
    put("blk.0.ffn_norm.weight", "layers.0.ffn_norm.weight", {8});
    put("blk.0.attn_q.weight", "layers.0.attention.q_proj.weight", {8, 8});
    put("blk.0.attn_k.weight", "layers.0.attention.k_proj.weight", {4, 8});
    put("blk.0.attn_v.weight", "layers.0.attention.v_proj.weight", {4, 8});
    put("blk.0.attn_output.weight", "layers.0.attention.o_proj.weight", {8, 8});
    put("blk.0.ffn_gate.weight", "layers.0.ffn.gate_proj.weight", {16, 8});
    put("blk.0.ffn_up.weight", "layers.0.ffn.up_proj.weight", {16, 8});
    put("blk.0.ffn_down.weight", "layers.0.ffn.down_proj.weight", {8, 16});
    quant::TransformerConfig cfg;
    cfg.vocab_size = 5;
    cfg.hidden_size = 8;
    cfg.num_layers = 1;
    cfg.num_heads = 2;
    cfg.num_kv_heads = 1;
    cfg.head_dim = 4;
    cfg.ffn_hidden_size = 16;
    cfg.max_seq_len = 128;
    quant::DenseModel dense_gguf(cfg);
    bool gguf_loaded = false;
    try {
        dense_gguf.load_weights_from_map(weights);
        gguf_loaded = true;
    } catch (const std::exception& e) {
        check(false, std::string("GGUF-wire load_weights_from_map succeeds: ") + e.what());
    }
    if (!gguf_loaded) return;

    quant::Tensor ids(quant::Shape{1, 2});
    quant::Tensor pos(quant::Shape{1, 2});
    ids.data<float>()[0] = 3.0f;
    ids.data<float>()[1] = 4.0f;
    pos.data<float>()[0] = 0.0f;
    pos.data<float>()[1] = 1.0f;
    const quant::Tensor logits_q = dense_quant.forward(ids, pos, nullptr);
    const quant::Tensor logits_g = dense_gguf.forward(ids, pos, nullptr);
    bool same = logits_q.numel() == logits_g.numel() && logits_q.numel() > 0;
    for (int64_t i = 0; i < logits_q.numel() && same; ++i)
        same = std::memcmp(&logits_q.data<float>()[i], &logits_g.data<float>()[i],
                           sizeof(float)) == 0;
    check(same, "native .quant load logits bitwise equal GGUF-wire path logits");
}

void test_hf_gptq_to_quant() {
    // Minimal GPTQ 4-bit llama fixture (in=8, gs=4, contiguous groups):
    // gate_proj packed parts; every other tensor plain F32.
    std::vector<RawFixture> tensors;
    append_llama_plain(tensors);
    tensors.erase(std::remove_if(tensors.begin(), tensors.end(),
                                 [](const RawFixture& t) {
                                     return t.name == "model.layers.0.mlp.gate_proj.weight";
                                 }),
                  tensors.end());
    const uint64_t O = 16, I = 8;
    std::vector<uint32_t> codes(O * I);
    for (uint64_t i = 0; i < I; ++i)
        for (uint64_t o = 0; o < O; ++o)
            codes[static_cast<size_t>(i * O + o)] = static_cast<uint32_t>((i * 3 + o) % 11);
    std::vector<int32_t> qweight(O, 0), qzeros(2 * 2, 0);
    for (uint64_t o = 0; o < O; ++o) {
        uint32_t word = 0;
        for (uint64_t i = 0; i < I; ++i)
            word |= codes[static_cast<size_t>(i * O + o)] << (i * 4);
        qweight[static_cast<size_t>(o)] = static_cast<int32_t>(word);
    }
    for (uint64_t o = 0; o < O; ++o) {
        qzeros[static_cast<size_t>((o * 4) / 32)] |=
            static_cast<int32_t>(0u << ((o * 4) % 32)); // true zero 1 -> stored 0
        qzeros[static_cast<size_t>(2 + (o * 4) / 32)] |=
            static_cast<int32_t>(3u << ((o * 4) % 32)); // true zero 4 -> stored 3
    }
    std::vector<float> scales(2 * O);
    for (uint64_t o = 0; o < O; ++o) {
        scales[static_cast<size_t>(o)] = 1.0f;
        scales[static_cast<size_t>(O + o)] = 0.25f;
    }
    tensors.push_back(raw_i32("model.layers.0.mlp.gate_proj.qweight", {1, O}, qweight));
    tensors.push_back(raw_i32("model.layers.0.mlp.gate_proj.qzeros", {2, 2}, qzeros));
    tensors.push_back(raw_f32("model.layers.0.mlp.gate_proj.scales", {2, O}, scales));
    const auto dir = make_hf_case(
        "fixture_quant_wire_gptq",
        "{\"architectures\":[\"LlamaForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
        "\"quantization_config\":{\"quant_method\":\"gptq\",\"bits\":4,\"group_size\":4,"
        "\"desc_act\":false,\"sym\":false,\"checkpoint_format\":\"gptq\"}}",
        tensors);
    HfConversionOptions options;
    HfConversionReport report;
    convert_hf_dir_to_model_wire(dir.string(), "fixture_gptq_native.quant", options, report);
    check(report.ok, "GPTQ HF -> .quant conversion: " +
                         (report.errors.empty() ? std::string{} : report.errors.front()));
    check(report.quant_adapter == "gptq", "gptq adapter recorded on .quant path");
    if (!report.ok) return;
    ModelWireFile wire;
    ModelWireIoResult io;
    read_quant_wire_file("fixture_gptq_native.quant", wire, io);
    check(io.ok, "GPTQ .quant readable: " + io.error);
    std::vector<float> expected(O * I);
    for (uint64_t i = 0; i < I; ++i) {
        const uint64_t g = i / 4;
        for (uint64_t o = 0; o < O; ++o) {
            expected[static_cast<size_t>(o * I + i)] =
                (static_cast<float>(codes[static_cast<size_t>(i * O + o)]) -
                 (g == 0 ? 1.0f : 4.0f)) *
                (g == 0 ? 1.0f : 0.25f);
        }
    }
    const ModelWireTensor* gate = wire.find_tensor("blk.0.ffn_gate.weight");
    check(gate != nullptr && read_wire_f32(*gate) == expected,
          "packed GPTQ -> .quant gate_proj exact dequant values");
}

void test_unmirrored_message() {
    ModelWireIoResult io;
    write_quant_wire_file("fixture_wire_unmirrored.quant", sample_wire_file(), io);
    check(io.ok, "unmirrored fixture write: " + io.error);
    const std::string msg = quant_wire_unmirrored_message("fixture_wire_unmirrored.quant");
    check(msg.find("blk.0.attn_q.weight") != std::string::npos &&
              msg.find("Q8_0") != std::string::npos &&
              msg.find("wire type 8") != std::string::npos,
          "unmirrored message names tensor+type: " + msg);

    ModelWireFile f;
    f.metadata.emplace_back("general.architecture", ModelWireValue::make_string("llama"));
    f.tensors.push_back(make_tensor("token_embd.weight", {4}, 0, f32_bytes({1, 2, 3, 4})));
    write_quant_wire_file("fixture_wire_allmirrored.quant", f, io);
    check(io.ok, "all-mirrored fixture write: " + io.error);
    check(quant_wire_unmirrored_message("fixture_wire_allmirrored.quant").empty(),
          "fully mirrored file reports no unmirrored tensor");
}

void test_moe_e2e_qwen2moe() {
    std::vector<RawFixture> tensors;
    tensors.push_back(raw_f32("model.embed_tokens.weight", {5, 8}, seqf(100, 40)));
    tensors.push_back(raw_f32("model.layers.0.self_attn.q_proj.weight", {8, 8}, seqf(0, 64)));
    tensors.push_back(raw_f32("model.layers.0.self_attn.k_proj.weight", {4, 8}, seqf(200, 32)));
    tensors.push_back(raw_f32("model.layers.0.self_attn.v_proj.weight", {4, 8}, seqf(300, 32)));
    tensors.push_back(raw_f32("model.layers.0.self_attn.o_proj.weight", {8, 8}, seqf(400, 64)));
    tensors.push_back(raw_f32("model.layers.0.mlp.gate.weight", {2, 8}, seqf(450, 16)));
    tensors.push_back(raw_f32("model.layers.0.mlp.experts.0.gate_proj.weight", {8, 8}, seqf(500, 64)));
    tensors.push_back(raw_f32("model.layers.0.mlp.experts.1.gate_proj.weight", {8, 8}, seqf(600, 64)));
    tensors.push_back(raw_f32("model.layers.0.mlp.experts.0.down_proj.weight", {8, 8}, seqf(700, 64)));
    tensors.push_back(raw_f32("model.layers.0.mlp.experts.1.down_proj.weight", {8, 8}, seqf(800, 64)));
    tensors.push_back(raw_f32("model.layers.0.mlp.experts.0.up_proj.weight", {8, 8}, seqf(900, 64)));
    tensors.push_back(raw_f32("model.layers.0.mlp.experts.1.up_proj.weight", {8, 8}, seqf(1000, 64)));
    tensors.push_back(raw_f32("model.layers.0.mlp.shared_expert.gate_proj.weight", {8, 8}, seqf(1100, 64)));
    tensors.push_back(raw_f32("model.layers.0.mlp.shared_expert.down_proj.weight", {8, 8}, seqf(1200, 64)));
    tensors.push_back(raw_f32("model.layers.0.mlp.shared_expert.up_proj.weight", {8, 8}, seqf(1300, 64)));
    tensors.push_back(raw_f32("model.layers.0.input_layernorm.weight", {8}, seqf(1400, 8)));
    tensors.push_back(raw_f32("model.layers.0.post_attention_layernorm.weight", {8}, seqf(1500, 8)));
    tensors.push_back(raw_f32("model.norm.weight", {8}, seqf(1600, 8)));
    tensors.push_back(raw_f32("lm_head.weight", {5, 8}, seqf(1700, 40)));
    const auto dir = make_hf_case(
        "fixture_quant_wire_moe",
        "{\"architectures\":[\"Qwen2MoeForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
        "\"vocab_size\":5,\"max_position_embeddings\":256,\"rms_norm_eps\":1e-5,"
        "\"num_experts\":2,\"num_experts_per_tok\":1,\"moe_intermediate_size\":8,"
        "\"shared_expert_intermediate_size\":8}",
        tensors);
    HfConversionOptions options;
    HfConversionReport rep_gguf, rep_quant;
    convert_hf_dir_to_model_wire(dir.string(), "fixture_moe_bridge.gguf", options, rep_gguf);
    check(rep_gguf.ok, "MoE HF -> GGUF: " +
                           (rep_gguf.errors.empty() ? std::string{} : rep_gguf.errors.front()));
    convert_hf_dir_to_model_wire(dir.string(), "fixture_moe_native.quant", options, rep_quant);
    check(rep_quant.ok, "MoE HF -> .quant: " +
                            (rep_quant.errors.empty() ? std::string{} : rep_quant.errors.front()));
    if (!rep_gguf.ok || !rep_quant.ok) return;

    ModelWireFile from_gguf, from_quant;
    ModelWireIoResult io;
    read_model_wire_file("fixture_moe_bridge.gguf", from_gguf, io);
    check(io.ok, "MoE bridge GGUF readable: " + io.error);
    read_model_wire_file("fixture_moe_native.quant", from_quant, io);
    check(io.ok, "MoE .quant readable: " + io.error);
    check(wire_eq(from_gguf, from_quant), "MoE HF -> .quant equal HF -> GGUF wire");
    check(quant_wire_unmirrored_message("fixture_moe_native.quant").empty(),
          "MoE .quant fully native-mirrored (incl. expert slices)");

    // Per-expert native slice exactness.
    quant::QuantReader native("fixture_moe_native.quant");
    check(native.valid() && native.verify_integrity(), "MoE .quant native-valid + SHA");
    const quant::Tensor e1 = native.read_tensor("layers.0.moe.expert.1.gate_proj.weight");
    bool e1_ok = e1.numel() == 64;
    for (int i = 0; i < 64 && e1_ok; ++i) e1_ok = e1.data<float>()[i] == 600.0f + static_cast<float>(i);
    check(e1_ok, "MoE expert.1 gate native slice exact vs HF source");

    quant::TransformerConfig cfg;
    cfg.vocab_size = 5;
    cfg.hidden_size = 8;
    cfg.num_layers = 1;
    cfg.num_heads = 2;
    cfg.num_kv_heads = 1;
    cfg.head_dim = 4;
    cfg.ffn_hidden_size = 16;
    cfg.max_seq_len = 256;
    quant::moe::MoEAllConfig moe_cfg;
    moe_cfg.num_experts = 2;
    moe_cfg.top_k = 1;
    moe_cfg.expert_hidden_size = 8;
    moe_cfg.use_shared_expert = true;
    moe_cfg.num_shared_experts = 1;

    quant::MoEModel moe_quant(cfg, moe_cfg);
    bool loaded = false;
    try {
        moe_quant.load("fixture_moe_native.quant");
        loaded = true;
    } catch (const std::exception& e) {
        check(false, std::string("MoEModel::load(.quant) succeeds: ") + e.what());
    }
    if (!loaded) return;

    // Wire-path reference: same MoEModel filled manually from wire tensors.
    quant::MoEModel moe_wire(cfg, moe_cfg);
    auto copy_into = [&](quant::Tensor& dst, const ModelWireTensor* src, size_t float_off) {
        const auto vals = read_wire_f32(*src);
        std::memcpy(dst.data<float>(), vals.data() + float_off,
                    static_cast<size_t>(dst.numel()) * sizeof(float));
    };
    copy_into(moe_wire.tok_embeddings->weight, from_gguf.find_tensor("token_embd.weight"), 0);
    copy_into(moe_wire.norm->weight, from_gguf.find_tensor("output_norm.weight"), 0);
    copy_into(moe_wire.lm_head->weight, from_gguf.find_tensor("output.weight"), 0);
    auto& blk = moe_wire.layers[0];
    copy_into(blk.attention_norm.weight, from_gguf.find_tensor("blk.0.attn_norm.weight"), 0);
    copy_into(blk.ffn_norm.weight, from_gguf.find_tensor("blk.0.ffn_norm.weight"), 0);
    copy_into(blk.attention.q_proj.weight, from_gguf.find_tensor("blk.0.attn_q.weight"), 0);
    copy_into(blk.attention.k_proj.weight, from_gguf.find_tensor("blk.0.attn_k.weight"), 0);
    copy_into(blk.attention.v_proj.weight, from_gguf.find_tensor("blk.0.attn_v.weight"), 0);
    copy_into(blk.attention.o_proj.weight, from_gguf.find_tensor("blk.0.attn_output.weight"), 0);
    copy_into(blk.moe->router_weight.weight, from_gguf.find_tensor("blk.0.ffn_gate_inp.weight"), 0);
    const ModelWireTensor* gate_exps = from_gguf.find_tensor("blk.0.ffn_gate_exps.weight");
    const ModelWireTensor* up_exps = from_gguf.find_tensor("blk.0.ffn_up_exps.weight");
    const ModelWireTensor* down_exps = from_gguf.find_tensor("blk.0.ffn_down_exps.weight");
    for (uint64_t e = 0; e < 2; ++e) {
        copy_into(blk.moe->experts[e].gate_proj.weight, gate_exps, static_cast<size_t>(e * 64));
        copy_into(blk.moe->experts[e].up_proj.weight, up_exps, static_cast<size_t>(e * 64));
        copy_into(blk.moe->experts[e].down_proj.weight, down_exps, static_cast<size_t>(e * 64));
    }
    if (blk.shared_expert) {
        copy_into(blk.shared_expert->gate_proj.weight,
                  from_gguf.find_tensor("blk.0.ffn_gate_shexp.weight"), 0);
        copy_into(blk.shared_expert->up_proj.weight,
                  from_gguf.find_tensor("blk.0.ffn_up_shexp.weight"), 0);
        copy_into(blk.shared_expert->down_proj.weight,
                  from_gguf.find_tensor("blk.0.ffn_down_shexp.weight"), 0);
    }

    quant::Tensor ids(quant::Shape{1, 2});
    quant::Tensor pos(quant::Shape{1, 2});
    ids.data<float>()[0] = 3.0f;
    ids.data<float>()[1] = 4.0f;
    pos.data<float>()[0] = 0.0f;
    pos.data<float>()[1] = 1.0f;
    const quant::Tensor logits_q = moe_quant.forward(ids, pos, nullptr);
    const quant::Tensor logits_w = moe_wire.forward(ids, pos, nullptr);
    bool same = logits_q.numel() == logits_w.numel() && logits_q.numel() > 0;
    for (int64_t i = 0; i < logits_q.numel() && same; ++i)
        same = std::memcmp(&logits_q.data<float>()[i], &logits_w.data<float>()[i],
                           sizeof(float)) == 0;
    check(same, "MoEModel .quant logits bitwise equal wire-path logits");
}

void test_mixtral_e2e() {
    std::vector<RawFixture> tensors;
    tensors.push_back(raw_f32("model.embed_tokens.weight", {5, 8}, seqf(100, 40)));
    tensors.push_back(raw_f32("model.layers.0.self_attn.q_proj.weight", {8, 8}, seqf(0, 64)));
    tensors.push_back(raw_f32("model.layers.0.self_attn.k_proj.weight", {4, 8}, seqf(200, 32)));
    tensors.push_back(raw_f32("model.layers.0.self_attn.v_proj.weight", {4, 8}, seqf(300, 32)));
    tensors.push_back(raw_f32("model.layers.0.self_attn.o_proj.weight", {8, 8}, seqf(400, 64)));
    tensors.push_back(raw_f32("model.layers.0.block_sparse_moe.gate.weight", {2, 8}, seqf(450, 16)));
    tensors.push_back(raw_f32("model.layers.0.block_sparse_moe.experts.0.w1.weight", {8, 8}, seqf(500, 64)));
    tensors.push_back(raw_f32("model.layers.0.block_sparse_moe.experts.1.w1.weight", {8, 8}, seqf(600, 64)));
    tensors.push_back(raw_f32("model.layers.0.block_sparse_moe.experts.0.w2.weight", {8, 8}, seqf(700, 64)));
    tensors.push_back(raw_f32("model.layers.0.block_sparse_moe.experts.1.w2.weight", {8, 8}, seqf(800, 64)));
    tensors.push_back(raw_f32("model.layers.0.block_sparse_moe.experts.0.w3.weight", {8, 8}, seqf(900, 64)));
    tensors.push_back(raw_f32("model.layers.0.block_sparse_moe.experts.1.w3.weight", {8, 8}, seqf(1000, 64)));
    tensors.push_back(raw_f32("model.layers.0.input_layernorm.weight", {8}, seqf(1200, 8)));
    tensors.push_back(raw_f32("model.layers.0.post_attention_layernorm.weight", {8}, seqf(1300, 8)));
    tensors.push_back(raw_f32("model.norm.weight", {8}, seqf(1400, 8)));
    tensors.push_back(raw_f32("lm_head.weight", {5, 8}, seqf(1500, 40)));
    const auto dir = make_hf_case(
        "fixture_quant_wire_mixtral",
        "{\"architectures\":[\"MixtralForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
        "\"num_local_experts\":2,\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5}",
        tensors);
    HfConversionOptions options;
    HfConversionReport rep_gguf, rep_quant;
    convert_hf_dir_to_model_wire(dir.string(), "fixture_mixtral_bridge.gguf", options, rep_gguf);
    check(rep_gguf.ok, "Mixtral HF -> GGUF: " +
                           (rep_gguf.errors.empty() ? std::string{} : rep_gguf.errors.front()));
    convert_hf_dir_to_model_wire(dir.string(), "fixture_mixtral_native.quant", options, rep_quant);
    check(rep_quant.ok, "Mixtral HF -> .quant: " +
                            (rep_quant.errors.empty() ? std::string{} : rep_quant.errors.front()));
    if (!rep_gguf.ok || !rep_quant.ok) return;

    ModelWireFile from_gguf;
    ModelWireIoResult io;
    read_model_wire_file("fixture_mixtral_bridge.gguf", from_gguf, io);
    check(io.ok, "Mixtral bridge readable: " + io.error);
    check(quant_wire_unmirrored_message("fixture_mixtral_native.quant").empty(),
          "Mixtral .quant fully native-mirrored");

    quant::TransformerConfig cfg;
    cfg.vocab_size = 5;
    cfg.hidden_size = 8;
    cfg.num_layers = 1;
    cfg.num_heads = 2;
    cfg.num_kv_heads = 1;
    cfg.head_dim = 4;
    cfg.ffn_hidden_size = 16;
    cfg.max_seq_len = 128;
    quant::moe::MoEAllConfig moe_cfg;
    moe_cfg.num_experts = 2;
    moe_cfg.top_k = 2;
    moe_cfg.expert_hidden_size = 8;
    moe_cfg.use_shared_expert = false;
    moe_cfg.num_shared_experts = 0;

    quant::MoEModel moe_quant(cfg, moe_cfg);
    bool loaded = false;
    try {
        moe_quant.load("fixture_mixtral_native.quant");
        loaded = true;
    } catch (const std::exception& e) {
        check(false, std::string("Mixtral MoEModel::load(.quant) succeeds: ") + e.what());
    }
    if (!loaded) return;

    quant::MoEModel moe_wire(cfg, moe_cfg);
    auto copy_into = [&](quant::Tensor& dst, const ModelWireTensor* src, size_t float_off) {
        const auto vals = read_wire_f32(*src);
        std::memcpy(dst.data<float>(), vals.data() + float_off,
                    static_cast<size_t>(dst.numel()) * sizeof(float));
    };
    copy_into(moe_wire.tok_embeddings->weight, from_gguf.find_tensor("token_embd.weight"), 0);
    copy_into(moe_wire.norm->weight, from_gguf.find_tensor("output_norm.weight"), 0);
    copy_into(moe_wire.lm_head->weight, from_gguf.find_tensor("output.weight"), 0);
    auto& blk = moe_wire.layers[0];
    copy_into(blk.attention_norm.weight, from_gguf.find_tensor("blk.0.attn_norm.weight"), 0);
    copy_into(blk.ffn_norm.weight, from_gguf.find_tensor("blk.0.ffn_norm.weight"), 0);
    copy_into(blk.attention.q_proj.weight, from_gguf.find_tensor("blk.0.attn_q.weight"), 0);
    copy_into(blk.attention.k_proj.weight, from_gguf.find_tensor("blk.0.attn_k.weight"), 0);
    copy_into(blk.attention.v_proj.weight, from_gguf.find_tensor("blk.0.attn_v.weight"), 0);
    copy_into(blk.attention.o_proj.weight, from_gguf.find_tensor("blk.0.attn_output.weight"), 0);
    copy_into(blk.moe->router_weight.weight, from_gguf.find_tensor("blk.0.ffn_gate_inp.weight"), 0);
    const ModelWireTensor* gate_exps = from_gguf.find_tensor("blk.0.ffn_gate_exps.weight");
    const ModelWireTensor* up_exps = from_gguf.find_tensor("blk.0.ffn_up_exps.weight");
    const ModelWireTensor* down_exps = from_gguf.find_tensor("blk.0.ffn_down_exps.weight");
    for (uint64_t e = 0; e < 2; ++e) {
        copy_into(blk.moe->experts[e].gate_proj.weight, gate_exps, static_cast<size_t>(e * 64));
        copy_into(blk.moe->experts[e].up_proj.weight, up_exps, static_cast<size_t>(e * 64));
        copy_into(blk.moe->experts[e].down_proj.weight, down_exps, static_cast<size_t>(e * 64));
    }

    quant::Tensor ids(quant::Shape{1, 2});
    quant::Tensor pos(quant::Shape{1, 2});
    ids.data<float>()[0] = 3.0f;
    ids.data<float>()[1] = 4.0f;
    pos.data<float>()[0] = 0.0f;
    pos.data<float>()[1] = 1.0f;
    const quant::Tensor logits_q = moe_quant.forward(ids, pos, nullptr);
    const quant::Tensor logits_w = moe_wire.forward(ids, pos, nullptr);
    bool same = logits_q.numel() == logits_w.numel() && logits_q.numel() > 0;
    for (int64_t i = 0; i < logits_q.numel() && same; ++i)
        same = std::memcmp(&logits_q.data<float>()[i], &logits_w.data<float>()[i],
                           sizeof(float)) == 0;
    check(same, "Mixtral MoEModel .quant logits bitwise equal wire-path logits");
}

void test_gemma_loudfail_and_generic() {
    std::vector<RawFixture> tensors;
    tensors.push_back(raw_f32("model.embed_tokens.weight", {5, 8}, seqf(100, 40)));
    tensors.push_back(raw_f32("model.layers.0.self_attn.q_proj.weight", {8, 8}, seqf(0, 64)));
    tensors.push_back(raw_f32("model.layers.0.self_attn.k_proj.weight", {8, 8}, seqf(200, 64)));
    tensors.push_back(raw_f32("model.layers.0.self_attn.v_proj.weight", {8, 8}, seqf(300, 64)));
    tensors.push_back(raw_f32("model.layers.0.self_attn.o_proj.weight", {8, 8}, seqf(400, 64)));
    tensors.push_back(raw_f32("model.layers.0.mlp.gate_proj.weight", {16, 8}, seqf(500, 128)));
    tensors.push_back(raw_f32("model.layers.0.mlp.down_proj.weight", {8, 16}, seqf(600, 128)));
    tensors.push_back(raw_f32("model.layers.0.mlp.up_proj.weight", {16, 8}, seqf(700, 128)));
    tensors.push_back(raw_f32("model.layers.0.input_layernorm.weight", {8}, seqf(800, 8)));
    tensors.push_back(raw_f32("model.layers.0.post_attention_layernorm.weight", {8}, seqf(810, 8)));
    tensors.push_back(raw_f32("model.layers.0.pre_feedforward_layernorm.weight", {8}, seqf(820, 8)));
    tensors.push_back(raw_f32("model.layers.0.post_feedforward_layernorm.weight", {8}, seqf(830, 8)));
    tensors.push_back(raw_f32("model.norm.weight", {8}, seqf(1000, 8)));
    const auto dir = make_hf_case(
        "fixture_quant_wire_gemma2",
        "{\"architectures\":[\"Gemma2ForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":2,"
        "\"vocab_size\":5,\"max_position_embeddings\":8192,\"rms_norm_eps\":1e-6,\"head_dim\":4,"
        "\"sliding_window\":4096,\"attn_logit_softcapping\":50.0,\"final_logit_softcapping\":30.0}",
        tensors);
    HfConversionOptions options;
    HfConversionReport rep;
    convert_hf_dir_to_model_wire(dir.string(), "fixture_gemma2_native.quant", options, rep);
    check(rep.ok, "Gemma2 HF -> .quant conversion succeeds (wire path): " +
                      (rep.errors.empty() ? std::string{} : rep.errors.front()));
    if (!rep.ok) return;

    // No DenseModel aliases for gemma (softcap/sliding-window semantics the
    // native class cannot reproduce): native load must fail loudly by name.
    quant::QuantReader native("fixture_gemma2_native.quant");
    check(native.valid(), "Gemma2 .quant native-valid");
    bool has_alias = false;
    for (const std::string& n : native.tensor_names())
        has_alias = has_alias || n == "tok_embeddings.weight";
    check(!has_alias, "Gemma2 .quant carries no DenseModel aliases");
    bool threw = false;
    std::string what;
    try {
        quant::DenseModel dense;
        dense.load("fixture_gemma2_native.quant");
    } catch (const std::exception& e) {
        threw = true;
        what = e.what();
    }
    check(threw && what.find("tok_embeddings.weight") != std::string::npos,
          "Gemma2 DenseModel::load fails loud naming missing tensor: " + what);

    const std::string msg = quant_wire_unmirrored_message("fixture_gemma2_native.quant");
    check(msg.find("gemma2") != std::string::npos && msg.find("native") != std::string::npos,
          "Gemma2 unmirrored message names arch+reason: " + msg);

    // Generic arch loader (executor path) consumes the wire section.
    quant::FusionFileManifest manifest;
    std::string err;
    check(quant::load_quant_arch_manifest("fixture_gemma2_native.quant", manifest, &err),
          "Gemma2 .quant generic arch manifest loads: " + err);
    const quant::FusionKvValue* arch_kv = manifest.find_kv("general.architecture");
    check(arch_kv != nullptr && arch_kv->kind == quant::FusionKvValue::Kind::kStr &&
              arch_kv->str == "gemma2",
          "Gemma2 manifest architecture == gemma2");

    // Boot peek helper (runtime coordination point).
    std::string peek_arch;
    uint32_t peek_ctx = 0;
    bool peek_tmpl = true;
    check(quant_wire_peek_info("fixture_gemma2_native.quant", peek_arch, peek_ctx, peek_tmpl),
          "Gemma2 .quant peek succeeds");
    check(peek_arch == "gemma2" && peek_ctx == 8192,
          "Gemma2 peek arch/context: " + peek_arch + "/" + std::to_string(peek_ctx));
}

void test_qwen2_dense_e2e() {
    std::vector<RawFixture> tensors;
    tensors.push_back(raw_f32("model.embed_tokens.weight", {5, 8}, seqf(100, 40)));
    tensors.push_back(raw_f32("model.layers.0.self_attn.q_proj.weight", {8, 8}, seqf(0, 64)));
    tensors.push_back(raw_f32("model.layers.0.self_attn.q_proj.bias", {8}, seqf(1000, 8)));
    tensors.push_back(raw_f32("model.layers.0.self_attn.k_proj.weight", {8, 8}, seqf(200, 64)));
    tensors.push_back(raw_f32("model.layers.0.self_attn.k_proj.bias", {8}, seqf(1100, 8)));
    tensors.push_back(raw_f32("model.layers.0.self_attn.v_proj.weight", {8, 8}, seqf(300, 64)));
    tensors.push_back(raw_f32("model.layers.0.self_attn.v_proj.bias", {8}, seqf(1200, 8)));
    tensors.push_back(raw_f32("model.layers.0.self_attn.o_proj.weight", {8, 8}, seqf(400, 64)));
    tensors.push_back(raw_f32("model.layers.0.self_attn.o_proj.bias", {8}, seqf(1300, 8)));
    tensors.push_back(raw_f32("model.layers.0.mlp.gate_proj.weight", {16, 8}, seqf(500, 128)));
    tensors.push_back(raw_f32("model.layers.0.mlp.down_proj.weight", {8, 16}, seqf(600, 128)));
    tensors.push_back(raw_f32("model.layers.0.mlp.up_proj.weight", {16, 8}, seqf(700, 128)));
    tensors.push_back(raw_f32("model.layers.0.input_layernorm.weight", {8}, seqf(800, 8)));
    tensors.push_back(raw_f32("model.layers.0.post_attention_layernorm.weight", {8}, seqf(900, 8)));
    tensors.push_back(raw_f32("model.norm.weight", {8}, seqf(1000, 8)));
    const auto dir = make_hf_case(
        "fixture_quant_wire_qwen2",
        "{\"architectures\":[\"Qwen2ForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":2,"
        "\"vocab_size\":5,\"max_position_embeddings\":256,\"rope_theta\":1000000.0,"
        "\"tie_word_embeddings\":true}",
        tensors);
    HfConversionOptions options;
    HfConversionReport rep_gguf, rep_quant;
    convert_hf_dir_to_model_wire(dir.string(), "fixture_qwen2_bridge.gguf", options, rep_gguf);
    check(rep_gguf.ok, "Qwen2 HF -> GGUF: " +
                           (rep_gguf.errors.empty() ? std::string{} : rep_gguf.errors.front()));
    convert_hf_dir_to_model_wire(dir.string(), "fixture_qwen2_native.quant", options, rep_quant);
    check(rep_quant.ok, "Qwen2 HF -> .quant: " +
                            (rep_quant.errors.empty() ? std::string{} : rep_quant.errors.front()));
    if (!rep_gguf.ok || !rep_quant.ok) return;
    check(quant_wire_unmirrored_message("fixture_qwen2_native.quant").empty(),
          "Qwen2 .quant fully native-mirrored (incl. biases)");

    ModelWireFile from_gguf;
    ModelWireIoResult io;
    read_model_wire_file("fixture_qwen2_bridge.gguf", from_gguf, io);
    check(io.ok, "Qwen2 bridge readable: " + io.error);

    quant::DenseModel dense_quant;
    bool loaded = false;
    try {
        dense_quant.load("fixture_qwen2_native.quant");
        loaded = true;
    } catch (const std::exception& e) {
        check(false, std::string("Qwen2 DenseModel::load(.quant) succeeds: ") + e.what());
    }
    if (!loaded) return;

    quant::TransformerConfig cfg;
    cfg.vocab_size = 5;
    cfg.hidden_size = 8;
    cfg.num_layers = 1;
    cfg.num_heads = 2;
    cfg.num_kv_heads = 2;
    cfg.head_dim = 4;
    cfg.ffn_hidden_size = 16;
    cfg.max_seq_len = 256;
    cfg.rope_theta = 1000000.0f;
    quant::DenseModel dense_wire(cfg);
    auto copy_into = [&](quant::Tensor& dst, const char* wire_name) {
        const ModelWireTensor* src = from_gguf.find_tensor(wire_name);
        if (src == nullptr) return;
        const auto vals = read_wire_f32(*src);
        std::memcpy(dst.data<float>(), vals.data(),
                    static_cast<size_t>(dst.numel()) * sizeof(float));
    };
    copy_into(dense_wire.tok_embeddings->weight, "token_embd.weight");
    copy_into(dense_wire.norm->weight, "output_norm.weight");
    // Tied embeddings: lm_head shares token_embd (no output.weight on wire).
    copy_into(dense_wire.lm_head->weight, "token_embd.weight");
    auto& blk = *dense_wire.layers[0];
    copy_into(blk.attention_norm.weight, "blk.0.attn_norm.weight");
    copy_into(blk.ffn_norm.weight, "blk.0.ffn_norm.weight");
    copy_into(blk.attention.q_proj.weight, "blk.0.attn_q.weight");
    copy_into(blk.attention.k_proj.weight, "blk.0.attn_k.weight");
    copy_into(blk.attention.v_proj.weight, "blk.0.attn_v.weight");
    copy_into(blk.attention.o_proj.weight, "blk.0.attn_output.weight");
    copy_into(blk.attention.q_proj.bias, "blk.0.attn_q.bias");
    copy_into(blk.attention.k_proj.bias, "blk.0.attn_k.bias");
    copy_into(blk.attention.v_proj.bias, "blk.0.attn_v.bias");
    copy_into(blk.attention.o_proj.bias, "blk.0.attn_output.bias");
    copy_into(blk.ffn.gate_proj.weight, "blk.0.ffn_gate.weight");
    copy_into(blk.ffn.up_proj.weight, "blk.0.ffn_up.weight");
    copy_into(blk.ffn.down_proj.weight, "blk.0.ffn_down.weight");

    quant::Tensor ids(quant::Shape{1, 2});
    quant::Tensor pos(quant::Shape{1, 2});
    ids.data<float>()[0] = 3.0f;
    ids.data<float>()[1] = 4.0f;
    pos.data<float>()[0] = 0.0f;
    pos.data<float>()[1] = 1.0f;
    const quant::Tensor logits_q = dense_quant.forward(ids, pos, nullptr);
    const quant::Tensor logits_w = dense_wire.forward(ids, pos, nullptr);
    bool same = logits_q.numel() == logits_w.numel() && logits_q.numel() > 0;
    for (int64_t i = 0; i < logits_q.numel() && same; ++i)
        same = std::memcmp(&logits_q.data<float>()[i], &logits_w.data<float>()[i],
                           sizeof(float)) == 0;
    check(same, "Qwen2 DenseModel .quant logits bitwise equal wire-path logits (biases assigned)");
}

void test_qwen3_dense_e2e() {
    std::vector<RawFixture> tensors;
    tensors.push_back(raw_f32("model.embed_tokens.weight", {5, 8}, seqf(100, 40)));
    tensors.push_back(raw_f32("model.layers.0.self_attn.q_proj.weight", {8, 8}, seqf(0, 64)));
    tensors.push_back(raw_f32("model.layers.0.self_attn.q_proj.bias", {8}, seqf(1000, 8)));
    tensors.push_back(raw_f32("model.layers.0.self_attn.k_proj.weight", {8, 8}, seqf(200, 64)));
    tensors.push_back(raw_f32("model.layers.0.self_attn.v_proj.weight", {8, 8}, seqf(300, 64)));
    tensors.push_back(raw_f32("model.layers.0.self_attn.o_proj.weight", {8, 8}, seqf(400, 64)));
    tensors.push_back(raw_f32("model.layers.0.self_attn.q_norm.weight", {4}, seqf(1300, 4)));
    tensors.push_back(raw_f32("model.layers.0.self_attn.k_norm.weight", {4}, seqf(1400, 4)));
    tensors.push_back(raw_f32("model.layers.0.mlp.gate_proj.weight", {16, 8}, seqf(500, 128)));
    tensors.push_back(raw_f32("model.layers.0.mlp.down_proj.weight", {8, 16}, seqf(600, 128)));
    tensors.push_back(raw_f32("model.layers.0.mlp.up_proj.weight", {16, 8}, seqf(700, 128)));
    tensors.push_back(raw_f32("model.layers.0.input_layernorm.weight", {8}, seqf(800, 8)));
    tensors.push_back(raw_f32("model.layers.0.post_attention_layernorm.weight", {8}, seqf(900, 8)));
    tensors.push_back(raw_f32("model.norm.weight", {8}, seqf(1000, 8)));
    tensors.push_back(raw_f32("lm_head.weight", {5, 8}, seqf(1100, 40)));
    const auto dir = make_hf_case(
        "fixture_quant_wire_qwen3",
        "{\"architectures\":[\"Qwen3ForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":2,"
        "\"vocab_size\":5,\"max_position_embeddings\":256,\"rope_theta\":1000000.0}",
        tensors);
    HfConversionOptions options;
    HfConversionReport rep_gguf, rep_quant;
    convert_hf_dir_to_model_wire(dir.string(), "fixture_qwen3_bridge.gguf", options, rep_gguf);
    check(rep_gguf.ok, "Qwen3 HF -> GGUF: " +
                           (rep_gguf.errors.empty() ? std::string{} : rep_gguf.errors.front()));
    convert_hf_dir_to_model_wire(dir.string(), "fixture_qwen3_native.quant", options, rep_quant);
    check(rep_quant.ok, "Qwen3 HF -> .quant: " +
                            (rep_quant.errors.empty() ? std::string{} : rep_quant.errors.front()));
    if (!rep_gguf.ok || !rep_quant.ok) return;
    check(quant_wire_unmirrored_message("fixture_qwen3_native.quant").empty(),
          "Qwen3 .quant fully native-mirrored (incl. QK norms)");

    ModelWireFile from_gguf;
    ModelWireIoResult io;
    read_model_wire_file("fixture_qwen3_bridge.gguf", from_gguf, io);
    check(io.ok, "Qwen3 bridge readable: " + io.error);

    quant::DenseModel dense_quant;
    bool loaded = false;
    try {
        dense_quant.load("fixture_qwen3_native.quant");
        loaded = true;
    } catch (const std::exception& e) {
        check(false, std::string("Qwen3 DenseModel::load(.quant) succeeds: ") + e.what());
    }
    if (!loaded) return;
    check(dense_quant.layers[0]->attention.q_norm.has_value() &&
              dense_quant.layers[0]->attention.k_norm.has_value(),
          "Qwen3 native load created QK norms from map");

    quant::TransformerConfig cfg;
    cfg.vocab_size = 5;
    cfg.hidden_size = 8;
    cfg.num_layers = 1;
    cfg.num_heads = 2;
    cfg.num_kv_heads = 2;
    cfg.head_dim = 4;
    cfg.ffn_hidden_size = 16;
    cfg.max_seq_len = 256;
    cfg.rope_theta = 1000000.0f;
    quant::DenseModel dense_wire(cfg);
    auto copy_into = [&](quant::Tensor& dst, const char* wire_name) {
        const ModelWireTensor* src = from_gguf.find_tensor(wire_name);
        if (src == nullptr) return;
        const auto vals = read_wire_f32(*src);
        std::memcpy(dst.data<float>(), vals.data(),
                    static_cast<size_t>(dst.numel()) * sizeof(float));
    };
    copy_into(dense_wire.tok_embeddings->weight, "token_embd.weight");
    copy_into(dense_wire.norm->weight, "output_norm.weight");
    copy_into(dense_wire.lm_head->weight, "output.weight");
    auto& blk = *dense_wire.layers[0];
    copy_into(blk.attention_norm.weight, "blk.0.attn_norm.weight");
    copy_into(blk.ffn_norm.weight, "blk.0.ffn_norm.weight");
    copy_into(blk.attention.q_proj.weight, "blk.0.attn_q.weight");
    copy_into(blk.attention.k_proj.weight, "blk.0.attn_k.weight");
    copy_into(blk.attention.v_proj.weight, "blk.0.attn_v.weight");
    copy_into(blk.attention.o_proj.weight, "blk.0.attn_output.weight");
    copy_into(blk.attention.q_proj.bias, "blk.0.attn_q.bias");
    blk.attention.q_norm.emplace(cfg.head_dim, cfg.norm_eps);
    copy_into(blk.attention.q_norm->weight, "blk.0.attn_q_norm.weight");
    blk.attention.k_norm.emplace(cfg.head_dim, cfg.norm_eps);
    copy_into(blk.attention.k_norm->weight, "blk.0.attn_k_norm.weight");
    copy_into(blk.ffn.gate_proj.weight, "blk.0.ffn_gate.weight");
    copy_into(blk.ffn.up_proj.weight, "blk.0.ffn_up.weight");
    copy_into(blk.ffn.down_proj.weight, "blk.0.ffn_down.weight");

    quant::Tensor ids(quant::Shape{1, 2});
    quant::Tensor pos(quant::Shape{1, 2});
    ids.data<float>()[0] = 3.0f;
    ids.data<float>()[1] = 4.0f;
    pos.data<float>()[0] = 0.0f;
    pos.data<float>()[1] = 1.0f;
    const quant::Tensor logits_q = dense_quant.forward(ids, pos, nullptr);
    const quant::Tensor logits_w = dense_wire.forward(ids, pos, nullptr);
    bool same = logits_q.numel() == logits_w.numel() && logits_q.numel() > 0;
    for (int64_t i = 0; i < logits_q.numel() && same; ++i)
        same = std::memcmp(&logits_q.data<float>()[i], &logits_w.data<float>()[i],
                           sizeof(float)) == 0;
    check(same, "Qwen3 DenseModel .quant logits bitwise equal wire-path logits (QK-norm)");
}

void test_qwen3moe_e2e() {
    std::vector<RawFixture> tensors;
    tensors.push_back(raw_f32("model.embed_tokens.weight", {5, 8}, seqf(100, 40)));
    tensors.push_back(raw_f32("model.layers.0.self_attn.q_proj.weight", {8, 8}, seqf(0, 64)));
    tensors.push_back(raw_f32("model.layers.0.self_attn.k_proj.weight", {4, 8}, seqf(200, 32)));
    tensors.push_back(raw_f32("model.layers.0.self_attn.v_proj.weight", {4, 8}, seqf(300, 32)));
    tensors.push_back(raw_f32("model.layers.0.self_attn.o_proj.weight", {8, 8}, seqf(400, 64)));
    tensors.push_back(raw_f32("model.layers.0.self_attn.q_norm.weight", {4}, seqf(450, 4)));
    tensors.push_back(raw_f32("model.layers.0.self_attn.k_norm.weight", {4}, seqf(460, 4)));
    tensors.push_back(raw_f32("model.layers.0.mlp.gate.weight", {2, 8}, seqf(470, 16)));
    tensors.push_back(raw_f32("model.layers.0.mlp.experts.gate_up_proj.weight", {2, 16, 8}, seqf(0, 256)));
    tensors.push_back(raw_f32("model.layers.0.mlp.experts.down_proj.weight", {2, 8, 8}, seqf(1000, 128)));
    tensors.push_back(raw_f32("model.layers.0.input_layernorm.weight", {8}, seqf(1400, 8)));
    tensors.push_back(raw_f32("model.layers.0.post_attention_layernorm.weight", {8}, seqf(1500, 8)));
    tensors.push_back(raw_f32("model.norm.weight", {8}, seqf(1600, 8)));
    tensors.push_back(raw_f32("lm_head.weight", {5, 8}, seqf(1700, 40)));
    const auto dir = make_hf_case(
        "fixture_quant_wire_qwen3moe",
        "{\"architectures\":[\"Qwen3MoeForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
        "\"vocab_size\":5,\"max_position_embeddings\":256,\"rms_norm_eps\":1e-5,"
        "\"num_experts\":2,\"num_experts_per_tok\":1,\"moe_intermediate_size\":8}",
        tensors);
    HfConversionOptions options;
    HfConversionReport rep_gguf, rep_quant;
    convert_hf_dir_to_model_wire(dir.string(), "fixture_qwen3moe_bridge.gguf", options, rep_gguf);
    check(rep_gguf.ok, "Qwen3MoE HF -> GGUF: " +
                           (rep_gguf.errors.empty() ? std::string{} : rep_gguf.errors.front()));
    convert_hf_dir_to_model_wire(dir.string(), "fixture_qwen3moe_native.quant", options, rep_quant);
    check(rep_quant.ok, "Qwen3MoE HF -> .quant: " +
                            (rep_quant.errors.empty() ? std::string{} : rep_quant.errors.front()));
    if (!rep_gguf.ok || !rep_quant.ok) return;
    check(quant_wire_unmirrored_message("fixture_qwen3moe_native.quant").empty(),
          "Qwen3MoE .quant fully native-mirrored (incl. QK norms + experts)");

    ModelWireFile from_gguf;
    ModelWireIoResult io;
    read_model_wire_file("fixture_qwen3moe_bridge.gguf", from_gguf, io);
    check(io.ok, "Qwen3MoE bridge readable: " + io.error);

    quant::TransformerConfig cfg;
    cfg.vocab_size = 5;
    cfg.hidden_size = 8;
    cfg.num_layers = 1;
    cfg.num_heads = 2;
    cfg.num_kv_heads = 1;
    cfg.head_dim = 4;
    cfg.ffn_hidden_size = 16;
    cfg.max_seq_len = 256;
    quant::moe::MoEAllConfig moe_cfg;
    moe_cfg.num_experts = 2;
    moe_cfg.top_k = 1;
    moe_cfg.expert_hidden_size = 8;
    moe_cfg.use_shared_expert = false;
    moe_cfg.num_shared_experts = 0;

    quant::MoEModel moe_quant(cfg, moe_cfg);
    bool loaded = false;
    try {
        moe_quant.load("fixture_qwen3moe_native.quant");
        loaded = true;
    } catch (const std::exception& e) {
        check(false, std::string("Qwen3MoE MoEModel::load(.quant) succeeds: ") + e.what());
    }
    if (!loaded) return;
    check(moe_quant.layers[0].attention.q_norm.has_value() &&
              moe_quant.layers[0].attention.k_norm.has_value(),
          "Qwen3MoE native load created QK norms from map");

    quant::MoEModel moe_wire(cfg, moe_cfg);
    auto copy_into = [&](quant::Tensor& dst, const ModelWireTensor* src, size_t float_off) {
        const auto vals = read_wire_f32(*src);
        std::memcpy(dst.data<float>(), vals.data() + float_off,
                    static_cast<size_t>(dst.numel()) * sizeof(float));
    };
    copy_into(moe_wire.tok_embeddings->weight, from_gguf.find_tensor("token_embd.weight"), 0);
    copy_into(moe_wire.norm->weight, from_gguf.find_tensor("output_norm.weight"), 0);
    copy_into(moe_wire.lm_head->weight, from_gguf.find_tensor("output.weight"), 0);
    auto& blk = moe_wire.layers[0];
    copy_into(blk.attention_norm.weight, from_gguf.find_tensor("blk.0.attn_norm.weight"), 0);
    copy_into(blk.ffn_norm.weight, from_gguf.find_tensor("blk.0.ffn_norm.weight"), 0);
    copy_into(blk.attention.q_proj.weight, from_gguf.find_tensor("blk.0.attn_q.weight"), 0);
    copy_into(blk.attention.k_proj.weight, from_gguf.find_tensor("blk.0.attn_k.weight"), 0);
    copy_into(blk.attention.v_proj.weight, from_gguf.find_tensor("blk.0.attn_v.weight"), 0);
    copy_into(blk.attention.o_proj.weight, from_gguf.find_tensor("blk.0.attn_output.weight"), 0);
    blk.attention.q_norm.emplace(cfg.head_dim, cfg.norm_eps);
    copy_into(blk.attention.q_norm->weight, from_gguf.find_tensor("blk.0.attn_q_norm.weight"), 0);
    blk.attention.k_norm.emplace(cfg.head_dim, cfg.norm_eps);
    copy_into(blk.attention.k_norm->weight, from_gguf.find_tensor("blk.0.attn_k_norm.weight"), 0);
    copy_into(blk.moe->router_weight.weight, from_gguf.find_tensor("blk.0.ffn_gate_inp.weight"), 0);
    const ModelWireTensor* gate_exps = from_gguf.find_tensor("blk.0.ffn_gate_exps.weight");
    const ModelWireTensor* up_exps = from_gguf.find_tensor("blk.0.ffn_up_exps.weight");
    const ModelWireTensor* down_exps = from_gguf.find_tensor("blk.0.ffn_down_exps.weight");
    const uint64_t per_expert = gate_exps != nullptr && gate_exps->element_count().has_value()
                                    ? *gate_exps->element_count() / 2
                                    : 64;
    for (uint64_t e = 0; e < 2; ++e) {
        copy_into(blk.moe->experts[e].gate_proj.weight, gate_exps,
                  static_cast<size_t>(e * per_expert));
        copy_into(blk.moe->experts[e].up_proj.weight, up_exps,
                  static_cast<size_t>(e * per_expert));
        copy_into(blk.moe->experts[e].down_proj.weight, down_exps,
                  static_cast<size_t>(e * per_expert));
    }

    quant::Tensor ids(quant::Shape{1, 2});
    quant::Tensor pos(quant::Shape{1, 2});
    ids.data<float>()[0] = 3.0f;
    ids.data<float>()[1] = 4.0f;
    pos.data<float>()[0] = 0.0f;
    pos.data<float>()[1] = 1.0f;
    const quant::Tensor logits_q = moe_quant.forward(ids, pos, nullptr);
    const quant::Tensor logits_w = moe_wire.forward(ids, pos, nullptr);
    bool same = logits_q.numel() == logits_w.numel() && logits_q.numel() > 0;
    for (int64_t i = 0; i < logits_q.numel() && same; ++i)
        same = std::memcmp(&logits_q.data<float>()[i], &logits_w.data<float>()[i],
                           sizeof(float)) == 0;
    check(same, "Qwen3MoE MoEModel .quant logits bitwise equal wire-path logits (QK-norm)");
}

void test_uneven_stack_loudfail() {
    ModelWireFile f;
    f.metadata.emplace_back("general.architecture", ModelWireValue::make_string("qwen2moe"));
    f.metadata.emplace_back("qwen2moe.expert_count", ModelWireValue::make_uint32(2));
    f.tensors.push_back(make_tensor("blk.0.ffn_gate_exps.weight", {8, 8, 3}, 0,
                                    f32_bytes(f32_seq(0.0f, 192))));
    ModelWireIoResult io;
    write_quant_wire_file("fixture_wire_uneven.quant", f, io);
    check(!io.ok, "uneven stacked experts write fails");
    check(io.error.find("blk.0.ffn_gate_exps.weight") != std::string::npos &&
              io.error.find("expert_count") != std::string::npos,
          "uneven stack error names tensor+expert_count: " + io.error);
}

void test_peek_llama() {
    std::string arch;
    uint32_t ctx = 0;
    bool tmpl = true;
    check(quant_wire_peek_info("fixture_hf_native.quant", arch, ctx, tmpl),
          "llama .quant peek succeeds");
    check(arch == "llama" && ctx == 128,
          "llama peek arch/context: " + arch + "/" + std::to_string(ctx));
}

void fill_seq_f32(quant::Tensor& t, float start) {
    float* d = t.data<float>();
    for (int64_t i = 0; i < t.numel(); ++i) d[i] = start + static_cast<float>(i) * 0.01f;
}

bool tensors_bitwise_eq(const quant::Tensor& a, const quant::Tensor& b) {
    if (a.numel() != b.numel()) return false;
    if (a.numel() == 0) return true;
    return std::memcmp(a.data<float>(), b.data<float>(),
                       static_cast<size_t>(a.numel()) * sizeof(float)) == 0;
}

void test_native_save_load_roundtrip() {
    // DenseModel with QK-norms + biases -> save -> load bitwise.
    {
        quant::TransformerConfig cfg;
        cfg.vocab_size = 5;
        cfg.hidden_size = 8;
        cfg.num_layers = 1;
        cfg.num_heads = 2;
        cfg.num_kv_heads = 1;
        cfg.head_dim = 4;
        cfg.ffn_hidden_size = 16;
        cfg.max_seq_len = 64;
        cfg.rope_theta = 1000000.0f;
        quant::DenseModel model(cfg);
        fill_seq_f32(model.tok_embeddings->weight, 1.0f);
        auto& blk = *model.layers[0];
        fill_seq_f32(blk.attention_norm.weight, 2.0f);
        blk.attention.q_norm.emplace(cfg.head_dim, cfg.norm_eps);
        fill_seq_f32(blk.attention.q_norm->weight, 3.0f);
        blk.attention.k_norm.emplace(cfg.head_dim, cfg.norm_eps);
        fill_seq_f32(blk.attention.k_norm->weight, 4.0f);
        fill_seq_f32(blk.attention.q_proj.weight, 5.0f);
        fill_seq_f32(blk.attention.q_proj.bias, 6.0f);
        fill_seq_f32(blk.attention.k_proj.weight, 7.0f);
        fill_seq_f32(blk.attention.k_proj.bias, 8.0f);
        fill_seq_f32(blk.attention.v_proj.weight, 9.0f);
        fill_seq_f32(blk.attention.o_proj.weight, 10.0f);
        fill_seq_f32(blk.ffn_norm.weight, 11.0f);
        fill_seq_f32(blk.ffn.gate_proj.weight, 12.0f);
        fill_seq_f32(blk.ffn.up_proj.weight, 13.0f);
        fill_seq_f32(blk.ffn.down_proj.weight, 14.0f);
        fill_seq_f32(model.norm->weight, 15.0f);
        fill_seq_f32(model.lm_head->weight, 16.0f);

        const int64_t params_with_norms = model.param_count();
        model.save("fixture_native_dense_rt.quant");

        quant::DenseModel loaded;
        bool ok = true;
        try {
            loaded.load("fixture_native_dense_rt.quant");
        } catch (const std::exception& e) {
            ok = false;
            check(false, std::string("DenseModel save->load succeeds: ") + e.what());
        }
        if (ok) {
            check(loaded.layers[0]->attention.q_norm.has_value() &&
                      loaded.layers[0]->attention.k_norm.has_value(),
                  "DenseModel roundtrip: QK norms restored");
            check(tensors_bitwise_eq(loaded.layers[0]->attention.q_norm->weight,
                                     blk.attention.q_norm->weight),
                  "DenseModel roundtrip: q_norm weight bitwise");
            check(tensors_bitwise_eq(loaded.layers[0]->attention.k_norm->weight,
                                     blk.attention.k_norm->weight),
                  "DenseModel roundtrip: k_norm weight bitwise");
            check(tensors_bitwise_eq(loaded.layers[0]->attention.q_proj.bias,
                                     blk.attention.q_proj.bias),
                  "DenseModel roundtrip: q bias bitwise");
            check(tensors_bitwise_eq(loaded.layers[0]->attention.k_proj.bias,
                                     blk.attention.k_proj.bias),
                  "DenseModel roundtrip: k bias bitwise");
            check(loaded.param_count() == params_with_norms,
                  "DenseModel param_count includes QK-norm params");
            // param_count delta vs same model without norms = 2*head_dim.
            quant::DenseModel plain(cfg);
            check(params_with_norms - plain.param_count() == 2 * cfg.head_dim,
                  "DenseModel param_count QK-norm delta == 2*head_dim");

            quant::Tensor ids(quant::Shape{1, 2});
            quant::Tensor pos(quant::Shape{1, 2});
            ids.data<float>()[0] = 3.0f;
            ids.data<float>()[1] = 4.0f;
            pos.data<float>()[0] = 0.0f;
            pos.data<float>()[1] = 1.0f;
            const quant::Tensor a = model.forward(ids, pos, nullptr);
            const quant::Tensor b = loaded.forward(ids, pos, nullptr);
            bool same = a.numel() == b.numel();
            for (int64_t i = 0; i < a.numel() && same; ++i)
                same = std::memcmp(&a.data<float>()[i], &b.data<float>()[i], sizeof(float)) == 0;
            check(same, "DenseModel save->load logits bitwise equal");
        }
    }
    // MoEModel with QK-norms + biases -> save -> load bitwise.
    {
        quant::TransformerConfig cfg;
        cfg.vocab_size = 5;
        cfg.hidden_size = 8;
        cfg.num_layers = 1;
        cfg.num_heads = 2;
        cfg.num_kv_heads = 1;
        cfg.head_dim = 4;
        cfg.ffn_hidden_size = 16;
        cfg.max_seq_len = 64;
        quant::moe::MoEAllConfig moe_cfg;
        moe_cfg.num_experts = 2;
        moe_cfg.top_k = 1;
        moe_cfg.expert_hidden_size = 8;
        moe_cfg.use_shared_expert = false;
        moe_cfg.num_shared_experts = 0;
        quant::MoEModel model(cfg, moe_cfg);
        fill_seq_f32(model.tok_embeddings->weight, 1.0f);
        auto& blk = model.layers[0];
        fill_seq_f32(blk.attention_norm.weight, 2.0f);
        blk.attention.q_norm.emplace(cfg.head_dim, cfg.norm_eps);
        fill_seq_f32(blk.attention.q_norm->weight, 3.0f);
        blk.attention.k_norm.emplace(cfg.head_dim, cfg.norm_eps);
        fill_seq_f32(blk.attention.k_norm->weight, 4.0f);
        fill_seq_f32(blk.attention.q_proj.weight, 5.0f);
        fill_seq_f32(blk.attention.q_proj.bias, 6.0f);
        fill_seq_f32(blk.attention.k_proj.weight, 7.0f);
        fill_seq_f32(blk.attention.v_proj.weight, 9.0f);
        fill_seq_f32(blk.attention.o_proj.weight, 10.0f);
        fill_seq_f32(blk.ffn_norm.weight, 11.0f);
        fill_seq_f32(blk.moe->router_weight.weight, 12.0f);
        for (auto& e : blk.moe->experts) {
            fill_seq_f32(e.gate_proj.weight, 13.0f);
            fill_seq_f32(e.up_proj.weight, 14.0f);
            fill_seq_f32(e.down_proj.weight, 15.0f);
        }
        fill_seq_f32(model.norm->weight, 16.0f);
        fill_seq_f32(model.lm_head->weight, 17.0f);

        const int64_t params_with_norms = model.param_count();
        model.save("fixture_native_moe_rt.quant");

        quant::MoEModel loaded(cfg, moe_cfg);
        bool ok = true;
        try {
            loaded.load("fixture_native_moe_rt.quant");
        } catch (const std::exception& e) {
            ok = false;
            check(false, std::string("MoEModel save->load succeeds: ") + e.what());
        }
        if (ok) {
            check(loaded.layers[0].attention.q_norm.has_value() &&
                      loaded.layers[0].attention.k_norm.has_value(),
                  "MoEModel roundtrip: QK norms restored");
            check(tensors_bitwise_eq(loaded.layers[0].attention.q_norm->weight,
                                     blk.attention.q_norm->weight),
                  "MoEModel roundtrip: q_norm weight bitwise");
            check(tensors_bitwise_eq(loaded.layers[0].attention.q_proj.bias,
                                     blk.attention.q_proj.bias),
                  "MoEModel roundtrip: q bias bitwise");
            check(loaded.param_count() == params_with_norms,
                  "MoEModel param_count includes QK-norm params");
            quant::MoEModel plain(cfg, moe_cfg);
            check(params_with_norms - plain.param_count() == 2 * cfg.head_dim,
                  "MoEModel param_count QK-norm delta == 2*head_dim");

            quant::Tensor ids(quant::Shape{1, 2});
            quant::Tensor pos(quant::Shape{1, 2});
            ids.data<float>()[0] = 3.0f;
            ids.data<float>()[1] = 4.0f;
            pos.data<float>()[0] = 0.0f;
            pos.data<float>()[1] = 1.0f;
            const quant::Tensor a = model.forward(ids, pos, nullptr);
            const quant::Tensor b = loaded.forward(ids, pos, nullptr);
            bool same = a.numel() == b.numel();
            for (int64_t i = 0; i < a.numel() && same; ++i)
                same = std::memcmp(&a.data<float>()[i], &b.data<float>()[i], sizeof(float)) == 0;
            check(same, "MoEModel save->load logits bitwise equal");
        }
    }
}

void test_loud_failures() {
    ModelWireIoResult io;
    auto expect_write_fail = [&](ModelWireFile f, const char* needle, const char* what) {
        write_quant_wire_file("fixture_wire_should_fail.quant", f, io);
        check(!io.ok, std::string(what) + " write fails");
        check(io.error.find(needle) != std::string::npos,
              std::string(what) + " error names '" + needle + "': " + io.error);
    };
    {
        ModelWireFile f = sample_wire_file();
        ModelWireValue nested;
        nested.type = ModelWireValueType::Array;
        nested.element_type = ModelWireValueType::Array;
        f.metadata.emplace_back("custom.nested", nested);
        expect_write_fail(f, "nested", "nested array metadata");
    }
    {
        ModelWireFile f = sample_wire_file();
        f.metadata.emplace_back("general.name", ModelWireValue::make_string("dup"));
        expect_write_fail(f, "duplicate metadata key", "duplicate metadata key");
    }
    {
        ModelWireFile f = sample_wire_file();
        f.tensors.push_back(f.tensors.front());
        expect_write_fail(f, "duplicate tensor name", "duplicate tensor name");
    }
    {
        ModelWireFile f = sample_wire_file();
        f.tensors[0].dimensions = {0, 5};
        expect_write_fail(f, "zero dimension", "zero dimension");
    }
    {
        ModelWireFile f = sample_wire_file();
        f.alignment = 3;
        expect_write_fail(f, "alignment", "non-power-of-two alignment");
    }
    {
        ModelWireFile f = sample_wire_file();
        f.version = 4;
        expect_write_fail(f, "version", "unsupported wire version");
    }
    {
        ModelWireFile f = sample_wire_file();
        f.tensors[0].name = std::string(65536, 'a');
        expect_write_fail(f, "u16", "oversized tensor name");
    }
    {
        // Legacy native .quant (no wire section) must be rejected by name.
        quant::QuantWriter writer("fixture_wire_legacy.quant");
        quant::QuantHeader hdr{};
        std::memcpy(hdr.magic, "QUA1", 4);
        hdr.version = 1;
        hdr.flags = 0;
        hdr.config_size = 0;
        writer.write_header(hdr, nullptr);
        writer.write_format_table({});
        writer.write_tensor_table({}, {});
        writer.close();
        ModelWireFile back;
        read_quant_wire_file("fixture_wire_legacy.quant", back, io);
        check(!io.ok && io.error.find("wire section") != std::string::npos,
              "legacy .quant without wire section rejected by name: " + io.error);
    }
    {
        // Corrupted footer magic must be rejected by name.
        const ModelWireFile src = sample_wire_file();
        write_quant_wire_file("fixture_wire_corrupt.quant", src, io);
        check(io.ok, "corrupt-fixture source write: " + io.error);
        std::vector<uint8_t> bytes;
        {
            std::ifstream in("fixture_wire_corrupt.quant", std::ios::binary | std::ios::ate);
            bytes.resize(static_cast<size_t>(in.tellg()));
            in.seekg(0);
            in.read(reinterpret_cast<char*>(bytes.data()),
                    static_cast<std::streamsize>(bytes.size()));
        }
        // Footer sits 32 (SHA trailer) + 20 (footer) before EOF.
        bytes[bytes.size() - 32 - 20] = static_cast<uint8_t>('X');
        {
            std::ofstream out("fixture_wire_corrupt.quant", std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(bytes.data()),
                      static_cast<std::streamsize>(bytes.size()));
        }
        ModelWireFile back;
        read_quant_wire_file("fixture_wire_corrupt.quant", back, io);
        check(!io.ok && io.error.find("footer") != std::string::npos,
              "corrupt wire footer rejected by name: " + io.error);
    }
    {
        // GGUF file fed to the quant reader is rejected by name.
        ModelWireFile back;
        read_quant_wire_file("fixture_hf_bridge.gguf", back, io);
        check(!io.ok && io.error.find("QUA1") != std::string::npos,
              "GGUF input to quant reader rejected by name: " + io.error);
    }
}

} // namespace

int main() {
    const size_t wires = hf_supported_wire_architectures().size();
    std::printf("registered wires: %zu (all emit .quant via converter extension dispatch)\n",
                wires);
    test_roundtrip_bitwise();
    test_quant_gguf_quant_bitwise();
    test_hf_e2e_quant_and_logits();
    test_hf_gptq_to_quant();
    test_unmirrored_message();
    test_moe_e2e_qwen2moe();
    test_mixtral_e2e();
    test_gemma_loudfail_and_generic();
    test_qwen2_dense_e2e();
    test_qwen3_dense_e2e();
    test_qwen3moe_e2e();
    test_uneven_stack_loudfail();
    test_peek_llama();
    test_native_save_load_roundtrip();
    test_loud_failures();
    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("test_quant_wire: all checks passed\n");
    return 0;
}
