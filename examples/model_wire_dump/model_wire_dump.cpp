// ============================================================================
// model_wire_dump.cpp — write a demo wire file, read it back, dump it
// ----------------------------------------------------------------------------
// Translation notice: rewritten in C++20 for Transformers-Fusion from the
// pinned upstream gguf example program (examples/gguf/gguf.cpp, pinned
// commit 4f96610ea3b7f35e27e16664dd5f3ece21cde843): same demo shape —
// populate every scalar/array metadata kind, add F32 tensors, write the
// file, then read it back and print version/alignment/metadata/tensors.
// Identifiers are Fusion-native; only wire-format strings are kept.
// ============================================================================

#include "adapters/model_wire.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using quant::adapters::ModelWireFile;
using quant::adapters::ModelWireTensor;
using quant::adapters::ModelWireValue;

bool build_demo_file(ModelWireFile& file, std::string& error) {
    file.version = 3;
    file.alignment = 32;
    file.metadata.emplace_back("some.parameter.uint8", ModelWireValue::make_uint8(0x12));
    file.metadata.emplace_back("some.parameter.int8", ModelWireValue::make_int8(-0x13));
    file.metadata.emplace_back("some.parameter.uint16", ModelWireValue::make_uint16(0x1234));
    file.metadata.emplace_back("some.parameter.int16", ModelWireValue::make_int16(-0x1235));
    file.metadata.emplace_back("some.parameter.uint32", ModelWireValue::make_uint32(0x12345678));
    file.metadata.emplace_back("some.parameter.int32", ModelWireValue::make_int32(-0x12345679));
    file.metadata.emplace_back("some.parameter.float32", ModelWireValue::make_float32(0.123456789f));
    file.metadata.emplace_back("some.parameter.uint64", ModelWireValue::make_uint64(0x123456789abcdef0ull));
    file.metadata.emplace_back("some.parameter.int64", ModelWireValue::make_int64(-0x123456789abcdef1ll));
    file.metadata.emplace_back("some.parameter.float64", ModelWireValue::make_float64(0.1234567890123456789));
    file.metadata.emplace_back("some.parameter.bool", ModelWireValue::make_bool(true));
    file.metadata.emplace_back("some.parameter.string", ModelWireValue::make_string("hello world"));
    file.metadata.emplace_back("some.parameter.arr.i16", ModelWireValue::make_int16_array({1, 2, 3, 4}));
    file.metadata.emplace_back("some.parameter.arr.f32", ModelWireValue::make_float32_array({3.145f, 2.718f, 1.414f}));
    file.metadata.emplace_back("some.parameter.arr.str", ModelWireValue::make_string_array({"hello", "world", "!"}));

    for (int i = 0; i < 4; ++i) {
        ModelWireTensor tensor;
        tensor.name = "tensor_" + std::to_string(i);
        tensor.dimensions = {static_cast<uint64_t>(i + 2), 3};
        tensor.data_type = 0; // F32
        const size_t count = static_cast<size_t>((i + 2) * 3);
        tensor.bytes.resize(count * sizeof(float));
        std::vector<float> values(count, static_cast<float>(100 + i));
        std::memcpy(tensor.bytes.data(), values.data(), tensor.bytes.size());
        file.tensors.push_back(std::move(tensor));
    }
    (void)error;
    return true;
}

void print_value(const ModelWireValue& value) {
    using T = quant::adapters::ModelWireValueType;
    switch (value.type) {
        case T::UInt8: std::printf("u8=%llu\n", static_cast<unsigned long long>(value.unsigned_value)); break;
        case T::Int8: std::printf("i8=%lld\n", static_cast<long long>(value.signed_value)); break;
        case T::UInt16: std::printf("u16=%llu\n", static_cast<unsigned long long>(value.unsigned_value)); break;
        case T::Int16: std::printf("i16=%lld\n", static_cast<long long>(value.signed_value)); break;
        case T::UInt32: std::printf("u32=%llu\n", static_cast<unsigned long long>(value.unsigned_value)); break;
        case T::Int32: std::printf("i32=%lld\n", static_cast<long long>(value.signed_value)); break;
        case T::Float32: std::printf("f32=%f\n", static_cast<double>(value.float_value)); break;
        case T::Bool: std::printf("bool=%s\n", value.bool_value ? "true" : "false"); break;
        case T::String: std::printf("str=%s\n", value.string_value.c_str()); break;
        case T::UInt64: std::printf("u64=%llu\n", static_cast<unsigned long long>(value.unsigned_value)); break;
        case T::Int64: std::printf("i64=%lld\n", static_cast<long long>(value.signed_value)); break;
        case T::Float64: std::printf("f64=%f\n", value.float_value); break;
        case T::Array: {
            std::printf("array[%zu] =", value.array_value.size());
            for (const ModelWireValue& elem : value.array_value) {
                std::printf(" ");
                if (elem.type == T::String) std::printf("%s", elem.string_value.c_str());
                else if (elem.type == T::Float32 || elem.type == T::Float64) std::printf("%f", elem.float_value);
                else if (elem.type == T::UInt8 || elem.type == T::UInt16 || elem.type == T::UInt32 || elem.type == T::UInt64)
                    std::printf("%llu", static_cast<unsigned long long>(elem.unsigned_value));
                else
                    std::printf("%lld", static_cast<long long>(elem.signed_value));
            }
            std::printf("\n");
            break;
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    const std::string path = argc > 1 ? argv[1] : "model_wire_dump.gguf";
    quant::adapters::ModelWireIoResult io;

    ModelWireFile file;
    std::string error;
    if (!build_demo_file(file, error)) {
        std::fprintf(stderr, "failed to build demo file: %s\n", error.c_str());
        return 1;
    }
    quant::adapters::write_model_wire_file(path, file, io);
    if (!io.ok) {
        std::fprintf(stderr, "write failed: %s\n", io.error.c_str());
        return 1;
    }
    std::printf("wrote file '%s'\n", path.c_str());

    ModelWireFile read_back;
    quant::adapters::read_model_wire_file(path, read_back, io);
    if (!io.ok) {
        std::fprintf(stderr, "read failed: %s\n", io.error.c_str());
        return 1;
    }
    std::printf("version: %u\n", read_back.version);
    std::printf("alignment: %u\n", read_back.alignment);
    std::printf("n_kv: %zu\n", read_back.metadata.size());
    for (const auto& entry : read_back.metadata) {
        std::printf("kv '%s': ", entry.first.c_str());
        print_value(entry.second);
    }
    std::printf("n_tensors: %zu\n", read_back.tensors.size());
    for (const ModelWireTensor& tensor : read_back.tensors) {
        std::printf("tensor '%s' type=%u dims=[", tensor.name.c_str(), tensor.data_type);
        for (size_t i = 0; i < tensor.dimensions.size(); ++i) {
            std::printf("%s%llu", i == 0 ? "" : ",", static_cast<unsigned long long>(tensor.dimensions[i]));
        }
        std::printf("] bytes=%zu\n", tensor.bytes.size());
    }
    return 0;
}
