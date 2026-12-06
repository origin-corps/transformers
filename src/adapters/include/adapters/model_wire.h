// ============================================================================
// model_wire.h — model wire file reader/writer (metadata + tensors, v2/v3)
// ----------------------------------------------------------------------------
// Translation notice: rewritten in C++20 for Transformers-Fusion from the
// pinned upstream Python reader/writer logic (gguf-py reader/writer and the
// binary layout documented in the pinned gguf.h header, pinned commit
// 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Identifiers and file slice were
// renamed to Fusion naming; only wire-format strings (magic, metadata keys,
// architecture names) are kept byte-identical because the on-disk format
// requires them. No upstream library code is vendored here.
//
// Placement: src/adapters, beside the existing bridge loaders, because this
// is a file-format (adapter) concern — src/tokenizer holds tokenization only.
// ============================================================================
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace quant {
namespace adapters {

// Metadata value kinds. The numeric codes are the on-disk wire codes.
enum class ModelWireValueType : uint32_t {
    UInt8 = 0,
    Int8 = 1,
    UInt16 = 2,
    Int16 = 3,
    UInt32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    UInt64 = 10,
    Int64 = 11,
    Float64 = 12,
};

// One metadata value. Arrays carry their element kind explicitly so empty
// arrays round-trip with the right wire sub-type.
struct ModelWireValue {
    ModelWireValueType type = ModelWireValueType::UInt32;
    ModelWireValueType element_type = ModelWireValueType::UInt32; // Array only
    uint64_t unsigned_value = 0;
    int64_t signed_value = 0;
    double float_value = 0.0;
    bool bool_value = false;
    std::string string_value;
    std::vector<ModelWireValue> array_value;

    static ModelWireValue make_uint8(uint8_t v);
    static ModelWireValue make_int8(int8_t v);
    static ModelWireValue make_uint16(uint16_t v);
    static ModelWireValue make_int16(int16_t v);
    static ModelWireValue make_uint32(uint32_t v);
    static ModelWireValue make_int32(int32_t v);
    static ModelWireValue make_float32(float v);
    static ModelWireValue make_bool(bool v);
    static ModelWireValue make_string(std::string v);
    static ModelWireValue make_uint64(uint64_t v);
    static ModelWireValue make_int64(int64_t v);
    static ModelWireValue make_float64(double v);
    static ModelWireValue make_string_array(std::vector<std::string> values);
    static ModelWireValue make_uint32_array(std::vector<uint32_t> values);
    static ModelWireValue make_int32_array(std::vector<int32_t> values);
    static ModelWireValue make_float32_array(std::vector<float> values);
    static ModelWireValue make_uint64_array(std::vector<uint64_t> values);
    static ModelWireValue make_int64_array(std::vector<int64_t> values);
    static ModelWireValue make_float64_array(std::vector<double> values);
    static ModelWireValue make_bool_array(std::vector<bool> values);
    static ModelWireValue make_uint8_array(std::vector<uint8_t> values);
    static ModelWireValue make_int8_array(std::vector<int8_t> values);
    static ModelWireValue make_uint16_array(std::vector<uint16_t> values);
    static ModelWireValue make_int16_array(std::vector<int16_t> values);

    [[nodiscard]] std::optional<uint64_t> as_unsigned() const;
    [[nodiscard]] std::optional<int64_t> as_signed() const;
    [[nodiscard]] std::optional<double> as_float() const;
    [[nodiscard]] std::optional<std::string> as_string() const;
    [[nodiscard]] std::optional<std::vector<std::string>> as_string_array() const;
};

// One tensor: wire-order dimensions, wire data-type code, raw little-endian
// payload bytes exactly as stored in the file.
struct ModelWireTensor {
    std::string name;
    std::vector<uint64_t> dimensions; // wire order (innermost first)
    uint32_t data_type = 0;           // wire tensor type code (0 = F32)
    std::vector<uint8_t> bytes;

    [[nodiscard]] std::optional<uint64_t> element_count() const;
};

// Whole file: version stamp (2 or 3), ordered metadata, tensors.
struct ModelWireFile {
    uint32_t version = 3;
    uint32_t alignment = 32;
    std::vector<std::pair<std::string, ModelWireValue>> metadata;
    std::vector<ModelWireTensor> tensors;

    [[nodiscard]] const ModelWireValue* find_metadata(const std::string& key) const;
    [[nodiscard]] const ModelWireTensor* find_tensor(const std::string& name) const;
};

struct ModelWireIoResult {
    bool ok = false;
    std::string error;
};

// Write `file` to `path` (little-endian). Fails without partial success
// claims: on error `error` names the rejected invariant.
void write_model_wire_file(const std::string& path, const ModelWireFile& file, ModelWireIoResult& result);

// Read `path`. Accepts version stamps 2 and 3 (the pinned reader treats the
// v2 and v3 layouts identically: u64 counts, u64 string lengths, u64 dims).
void read_model_wire_file(const std::string& path, ModelWireFile& out, ModelWireIoResult& result);

} // namespace adapters
} // namespace quant
