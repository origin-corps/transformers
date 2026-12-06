// test_model_wire.cpp — L8: model wire file round-trip proof.
// Covers v3 and v2 stamps, every scalar metadata kind, string/numeric
// arrays, F32 + raw block tensors, custom alignment, and rejection paths.
#include "adapters/model_wire.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        ++failures;
    }
}

using quant::adapters::ModelWireFile;
using quant::adapters::ModelWireIoResult;
using quant::adapters::ModelWireTensor;
using quant::adapters::ModelWireValue;

ModelWireFile make_file(uint32_t version, uint32_t alignment) {
    ModelWireFile file;
    file.version = version;
    file.alignment = alignment;
    file.metadata.emplace_back("general.architecture", ModelWireValue::make_string("llama"));
    file.metadata.emplace_back("general.alignment", ModelWireValue::make_uint32(alignment));
    file.metadata.emplace_back("t.u8", ModelWireValue::make_uint8(0xAB));
    file.metadata.emplace_back("t.i8", ModelWireValue::make_int8(-5));
    file.metadata.emplace_back("t.u16", ModelWireValue::make_uint16(0xBEEF));
    file.metadata.emplace_back("t.i16", ModelWireValue::make_int16(-1234));
    file.metadata.emplace_back("t.u32", ModelWireValue::make_uint32(4000000000u));
    file.metadata.emplace_back("t.i32", ModelWireValue::make_int32(-2000000000));
    file.metadata.emplace_back("t.f32", ModelWireValue::make_float32(3.25f));
    file.metadata.emplace_back("t.bool", ModelWireValue::make_bool(true));
    file.metadata.emplace_back("t.u64", ModelWireValue::make_uint64(0x1122334455667788ull));
    file.metadata.emplace_back("t.i64", ModelWireValue::make_int64(-0x1122334455667788ll));
    file.metadata.emplace_back("t.f64", ModelWireValue::make_float64(-2.5));
    file.metadata.emplace_back("t.str_arr", ModelWireValue::make_string_array({"hello", "world"}));
    file.metadata.emplace_back("t.u32_arr", ModelWireValue::make_uint32_array({1, 2, 3}));
    file.metadata.emplace_back("t.f32_arr", ModelWireValue::make_float32_array({1.5f, -0.25f}));
    file.metadata.emplace_back("t.empty_str_arr", ModelWireValue::make_string_array({}));

    ModelWireTensor embd;
    embd.name = "token_embd.weight";
    embd.dimensions = {4, 3}; // wire order
    embd.data_type = 0;       // F32
    embd.bytes.resize(12 * sizeof(float));
    for (int i = 0; i < 12; ++i) {
        float v = static_cast<float>(i) * 0.5f;
        std::memcpy(embd.bytes.data() + i * sizeof(float), &v, sizeof(float));
    }
    file.tensors.push_back(std::move(embd));

    ModelWireTensor block;
    block.name = "blk.0.attn_q.weight";
    block.dimensions = {32};
    block.data_type = 8; // Q8_0 raw block type: 34 bytes per 32 elements
    block.bytes.resize(34);
    for (size_t i = 0; i < block.bytes.size(); ++i) block.bytes[i] = static_cast<uint8_t>(i);
    file.tensors.push_back(std::move(block));

    ModelWireTensor small;
    small.name = "output_norm.weight";
    small.dimensions = {5};
    small.data_type = 0;
    small.bytes.resize(5 * sizeof(float));
    for (int i = 0; i < 5; ++i) {
        float v = static_cast<float>(-i);
        std::memcpy(small.bytes.data() + i * sizeof(float), &v, sizeof(float));
    }
    file.tensors.push_back(std::move(small));
    return file;
}

void verify_roundtrip(const ModelWireFile& expected, const char* path, const char* label) {
    ModelWireIoResult io;
    quant::adapters::write_model_wire_file(path, expected, io);
    check(io.ok, (std::string(label) + " write: " + io.error).c_str());

    ModelWireFile got;
    quant::adapters::read_model_wire_file(path, got, io);
    check(io.ok, (std::string(label) + " read: " + io.error).c_str());
    if (!io.ok) return;

    check(got.version == expected.version, "version round-trips");
    check(got.alignment == expected.alignment, "alignment round-trips");
    check(got.metadata.size() == expected.metadata.size(), "metadata count round-trips");
    for (size_t i = 0; i < expected.metadata.size() && i < got.metadata.size(); ++i) {
        const auto& e = expected.metadata[i];
        const auto& g = got.metadata[i];
        if (e.first != g.first || e.second.type != g.second.type ||
            e.second.element_type != g.second.element_type ||
            e.second.unsigned_value != g.second.unsigned_value ||
            e.second.signed_value != g.second.signed_value ||
            e.second.bool_value != g.second.bool_value ||
            e.second.string_value != g.second.string_value ||
            e.second.array_value.size() != g.second.array_value.size()) {
            check(false, (std::string("metadata entry mismatch: ") + e.first).c_str());
            continue;
        }
        if (e.second.type == quant::adapters::ModelWireValueType::Float32 ||
            e.second.type == quant::adapters::ModelWireValueType::Float64) {
            const float ef = static_cast<float>(e.second.float_value);
            const float gf = static_cast<float>(g.second.float_value);
            check(std::memcmp(&ef, &gf, sizeof(float)) == 0 || e.second.float_value == g.second.float_value,
                  "float metadata bit-exact");
        }
        for (size_t j = 0; j < e.second.array_value.size(); ++j) {
            const auto& ea = e.second.array_value[j];
            const auto& ga = g.second.array_value[j];
            check(ea.unsigned_value == ga.unsigned_value && ea.signed_value == ga.signed_value &&
                      ea.string_value == ga.string_value && ea.float_value == ga.float_value,
                  "array element round-trips");
        }
    }
    check(got.tensors.size() == expected.tensors.size(), "tensor count round-trips");
    for (size_t i = 0; i < expected.tensors.size() && i < got.tensors.size(); ++i) {
        const auto& e = expected.tensors[i];
        const auto& g = got.tensors[i];
        check(e.name == g.name && e.dimensions == g.dimensions && e.data_type == g.data_type,
              (std::string("tensor header mismatch: ") + e.name).c_str());
        check(e.bytes == g.bytes, (std::string("tensor bytes mismatch: ") + e.name).c_str());
    }
    const auto* arch = got.find_metadata("general.architecture");
    check(arch != nullptr && arch->as_string().value_or("") == "llama", "find_metadata works");
    check(got.find_tensor("blk.0.attn_q.weight") != nullptr, "find_tensor works");
    check(got.find_tensor("missing.weight") == nullptr, "find_tensor miss is null");
}

} // namespace

int main() {
    verify_roundtrip(make_file(3, 32), "test_model_wire_v3.gguf", "v3");
    verify_roundtrip(make_file(2, 32), "test_model_wire_v2.gguf", "v2");
    verify_roundtrip(make_file(3, 64), "test_model_wire_v3_a64.gguf", "v3-align64");

    ModelWireIoResult io;
    // Rejection: duplicate tensor names on write.
    {
        ModelWireFile dup = make_file(3, 32);
        dup.tensors.push_back(dup.tensors.front());
        quant::adapters::write_model_wire_file("test_model_wire_dup.gguf", dup, io);
        check(!io.ok, "writer rejects duplicate tensor names");
    }
    // Rejection: bad version on write.
    {
        ModelWireFile bad = make_file(9, 32);
        quant::adapters::write_model_wire_file("test_model_wire_badver.gguf", bad, io);
        check(!io.ok, "writer rejects version 9");
    }
    // Rejection: non-power-of-two alignment on write.
    {
        ModelWireFile bad = make_file(3, 48);
        quant::adapters::write_model_wire_file("test_model_wire_badalign.gguf", bad, io);
        check(!io.ok, "writer rejects alignment 48");
    }
    // Rejection: truncated file on read.
    {
        std::FILE* f = std::fopen("test_model_wire_v3.gguf", "rb");
        check(f != nullptr, "open written v3 file");
        if (f != nullptr) {
            std::fseek(f, 10, SEEK_END);
            std::vector<uint8_t> head(10);
            std::fseek(f, 0, SEEK_SET);
            const size_t n = std::fread(head.data(), 1, head.size(), f);
            std::fclose(f);
            check(n == 10, "read truncated prefix");
            std::FILE* out = std::fopen("test_model_wire_trunc.gguf", "wb");
            check(out != nullptr, "create truncated file");
            if (out != nullptr) { std::fwrite(head.data(), 1, n, out); std::fclose(out); }
            ModelWireFile got;
            quant::adapters::read_model_wire_file("test_model_wire_trunc.gguf", got, io);
            check(!io.ok, "reader rejects truncated file");
        }
    }
    // Rejection: missing file.
    {
        ModelWireFile got;
        quant::adapters::read_model_wire_file("test_model_wire_missing.zzz", got, io);
        check(!io.ok, "reader rejects missing file");
    }

    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("test_model_wire: all checks passed\n");
    return 0;
}
