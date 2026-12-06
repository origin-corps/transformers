// ============================================================================
// model_wire.cpp — model wire file reader/writer implementation
// ----------------------------------------------------------------------------
// Translation notice: rewritten in C++20 for Transformers-Fusion from the
// pinned upstream Python reader/writer logic (pinned commit 4f96610). See
// model_wire.h for the full notice. Wire strings are kept identical; all
// identifiers are Fusion-native. Little-endian only (pinned writer's
// big-endian mode is a recorded follow-up, not silently approximated).
// ============================================================================

#include "adapters/model_wire.h"

#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>

namespace quant {
namespace adapters {
namespace {

constexpr uint64_t kMaxStringLength = 8ull * 1024ull * 1024ull * 1024ull;
constexpr size_t kMaxDimensions = 4;

bool checked_mul(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

uint64_t align_up(uint64_t value, uint64_t alignment) {
    const uint64_t remainder = value % alignment;
    return remainder == 0 ? value : value + (alignment - remainder);
}

size_t scalar_size(ModelWireValueType type) {
    switch (type) {
        case ModelWireValueType::UInt8:
        case ModelWireValueType::Int8:
        case ModelWireValueType::Bool: return 1;
        case ModelWireValueType::UInt16:
        case ModelWireValueType::Int16: return 2;
        case ModelWireValueType::UInt32:
        case ModelWireValueType::Int32:
        case ModelWireValueType::Float32: return 4;
        case ModelWireValueType::UInt64:
        case ModelWireValueType::Int64:
        case ModelWireValueType::Float64: return 8;
        case ModelWireValueType::String:
        case ModelWireValueType::Array: return 0;
    }
    return 0;
}

bool is_power_of_two(uint32_t v) { return v != 0 && (v & (v - 1)) == 0; }

// ---- little-endian writers -------------------------------------------------

void put_u16(std::vector<uint8_t>& out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFF));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
}
void put_u32(std::vector<uint8_t>& out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFF));
}
void put_u64(std::vector<uint8_t>& out, uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFF));
}
void put_f32(std::vector<uint8_t>& out, float v) {
    uint32_t bits = 0;
    static_assert(sizeof(bits) == sizeof(v));
    std::memcpy(&bits, &v, sizeof(bits));
    put_u32(out, bits);
}
void put_f64(std::vector<uint8_t>& out, double v) {
    uint64_t bits = 0;
    static_assert(sizeof(bits) == sizeof(v));
    std::memcpy(&bits, &v, sizeof(bits));
    put_u64(out, bits);
}
void put_string(std::vector<uint8_t>& out, const std::string& s) {
    put_u64(out, static_cast<uint64_t>(s.size()));
    out.insert(out.end(), s.begin(), s.end());
}

bool value_to_wire(const ModelWireValue& value, std::vector<uint8_t>& out, std::string& error) {
    using T = ModelWireValueType;
    switch (value.type) {
        case T::UInt8: out.push_back(static_cast<uint8_t>(value.unsigned_value)); return true;
        case T::Int8: out.push_back(static_cast<uint8_t>(value.signed_value)); return true;
        case T::UInt16: put_u16(out, static_cast<uint16_t>(value.unsigned_value)); return true;
        case T::Int16: put_u16(out, static_cast<uint16_t>(value.signed_value)); return true;
        case T::UInt32: put_u32(out, static_cast<uint32_t>(value.unsigned_value)); return true;
        case T::Int32: put_u32(out, static_cast<uint32_t>(value.signed_value)); return true;
        case T::Float32: put_f32(out, static_cast<float>(value.float_value)); return true;
        case T::Bool: out.push_back(value.bool_value ? 1 : 0); return true;
        case T::String: put_string(out, value.string_value); return true;
        case T::UInt64: put_u64(out, value.unsigned_value); return true;
        case T::Int64: put_u64(out, static_cast<uint64_t>(value.signed_value)); return true;
        case T::Float64: put_f64(out, value.float_value); return true;
        case T::Array: {
            if (value.element_type == T::Array) {
                error = "nested arrays are not part of the wire format";
                return false;
            }
            put_u32(out, static_cast<uint32_t>(value.element_type));
            put_u64(out, static_cast<uint64_t>(value.array_value.size()));
            for (const ModelWireValue& elem : value.array_value) {
                if (elem.type != value.element_type) {
                    error = "array element type does not match declared element type";
                    return false;
                }
                ModelWireValue copy = elem;
                copy.type = value.element_type;
                if (!value_to_wire(copy, out, error)) return false;
            }
            return true;
        }
    }
    error = "unknown metadata value type";
    return false;
}

// ---- little-endian cursor reader over a stream -----------------------------
// Streaming (pass 2): only the header is consumed sequentially; tensor
// payloads are seek-read afterwards, so a multi-GB file is never held whole.

struct Cursor {
    std::ifstream* in = nullptr;
    uint64_t remaining_bytes = 0;
    uint64_t pos = 0; // absolute file offset of the next byte

    [[nodiscard]] uint64_t remaining() const { return remaining_bytes; }
    bool take_byte(uint8_t& v) {
        if (remaining_bytes < 1) return false;
        in->read(reinterpret_cast<char*>(&v), 1);
        if (!*in) return false;
        --remaining_bytes;
        ++pos;
        return true;
    }
    bool take(uint16_t& v) {
        uint8_t b[2] = {};
        if (remaining_bytes < 2) return false;
        in->read(reinterpret_cast<char*>(b), 2);
        if (!*in) return false;
        remaining_bytes -= 2;
        pos += 2;
        v = static_cast<uint16_t>(b[0] | (b[1] << 8));
        return true;
    }
    bool take(uint32_t& v) {
        uint8_t b[4] = {};
        if (remaining_bytes < 4) return false;
        in->read(reinterpret_cast<char*>(b), 4);
        if (!*in) return false;
        remaining_bytes -= 4;
        pos += 4;
        v = 0;
        for (int i = 0; i < 4; ++i) v |= static_cast<uint32_t>(b[i]) << (8 * i);
        return true;
    }
    bool take(uint64_t& v) {
        uint8_t b[8] = {};
        if (remaining_bytes < 8) return false;
        in->read(reinterpret_cast<char*>(b), 8);
        if (!*in) return false;
        remaining_bytes -= 8;
        pos += 8;
        v = 0;
        for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(b[i]) << (8 * i);
        return true;
    }
    bool take_string(std::string& s) {
        uint64_t len = 0;
        if (!take(len)) return false;
        if (len > kMaxStringLength || len > remaining_bytes) return false;
        s.resize(static_cast<size_t>(len));
        if (len > 0) {
            in->read(s.data(), static_cast<std::streamsize>(len));
            if (!*in) return false;
        }
        remaining_bytes -= len;
        pos += len;
        return true;
    }
};

// Exact payload byte length for the tensor types whose block layout this
// library verifies (scalar types plus the block types the existing bridge
// dequantizers already handle). Unknown types return nullopt and the reader
// falls back to slicing to the next tensor offset.
std::optional<uint64_t> known_tensor_nbytes(const std::vector<uint64_t>& dims, uint32_t data_type) {
    uint64_t elems = 1;
    for (uint64_t dim : dims) {
        if (!checked_mul(elems, dim, elems)) return std::nullopt;
    }
    struct Layout { uint64_t elems_per_block; uint64_t bytes_per_block; };
    std::optional<Layout> layout;
    switch (data_type) {
        case 0: layout = Layout{1, 4}; break;    // F32
        case 1: layout = Layout{1, 2}; break;    // F16
        case 2: layout = Layout{32, 18}; break;  // Q4_0
        case 3: layout = Layout{32, 20}; break;  // Q4_1
        case 6: layout = Layout{32, 22}; break;  // Q5_0
        case 7: layout = Layout{32, 24}; break;  // Q5_1
        case 8: layout = Layout{32, 34}; break;  // Q8_0
        case 9: layout = Layout{32, 36}; break;  // Q8_1
        case 10: layout = Layout{256, 84}; break;  // Q2_K
        case 14: layout = Layout{256, 210}; break; // Q6_K
        case 24: layout = Layout{1, 1}; break;   // I8
        case 25: layout = Layout{1, 2}; break;   // I16
        case 26: layout = Layout{1, 4}; break;   // I32
        case 27: layout = Layout{1, 8}; break;   // I64
        case 28: layout = Layout{1, 8}; break;   // F64
        case 30: layout = Layout{1, 2}; break;   // BF16
        default: break;
    }
    if (!layout) return std::nullopt;
    if (elems % layout->elems_per_block != 0) return std::nullopt;
    uint64_t bytes = 0;
    if (!checked_mul(elems / layout->elems_per_block, layout->bytes_per_block, bytes)) return std::nullopt;
    return bytes;
}

bool value_from_wire(Cursor& cursor, ModelWireValueType type, ModelWireValue& out, std::string& error,
                     unsigned depth = 0) {
    using T = ModelWireValueType;
    out = ModelWireValue{};
    out.type = type;
    uint32_t u32 = 0;
    uint64_t u64 = 0;
    uint16_t u16 = 0;
    switch (type) {
        case T::UInt8: {
            uint8_t byte = 0;
            if (!cursor.take_byte(byte)) { error = "truncated uint8 value"; return false; }
            out.unsigned_value = byte;
            return true;
        }
        case T::Int8: {
            uint8_t byte = 0;
            if (!cursor.take_byte(byte)) { error = "truncated int8 value"; return false; }
            out.signed_value = static_cast<int8_t>(byte);
            return true;
        }
        case T::Bool: {
            uint8_t byte = 0;
            if (!cursor.take_byte(byte)) { error = "truncated bool value"; return false; }
            out.bool_value = byte != 0;
            return true;
        }
        case T::UInt16:
            if (!cursor.take(u16)) { error = "truncated uint16 value"; return false; }
            out.unsigned_value = u16;
            return true;
        case T::Int16:
            if (!cursor.take(u16)) { error = "truncated int16 value"; return false; }
            out.signed_value = static_cast<int16_t>(u16);
            return true;
        case T::UInt32:
            if (!cursor.take(u32)) { error = "truncated uint32 value"; return false; }
            out.unsigned_value = u32;
            return true;
        case T::Int32:
            if (!cursor.take(u32)) { error = "truncated int32 value"; return false; }
            out.signed_value = static_cast<int32_t>(u32);
            return true;
        case T::Float32: {
            if (!cursor.take(u32)) { error = "truncated float32 value"; return false; }
            float f = 0;
            std::memcpy(&f, &u32, sizeof(f));
            out.float_value = f;
            return true;
        }
        case T::UInt64:
            if (!cursor.take(u64)) { error = "truncated uint64 value"; return false; }
            out.unsigned_value = u64;
            return true;
        case T::Int64:
            if (!cursor.take(u64)) { error = "truncated int64 value"; return false; }
            out.signed_value = static_cast<int64_t>(u64);
            return true;
        case T::Float64: {
            if (!cursor.take(u64)) { error = "truncated float64 value"; return false; }
            double d = 0;
            std::memcpy(&d, &u64, sizeof(d));
            out.float_value = d;
            return true;
        }
        case T::String:
            if (!cursor.take_string(out.string_value)) { error = "truncated or oversized string value"; return false; }
            return true;
        case T::Array: {
            if (depth > 0) { error = "nested arrays are not part of the wire format"; return false; }
            uint32_t elem_code = 0;
            uint64_t count = 0;
            if (!cursor.take(elem_code) || !cursor.take(count)) { error = "truncated array header"; return false; }
            if (elem_code > static_cast<uint32_t>(T::Float64) || elem_code == static_cast<uint32_t>(T::Array)) {
                error = "invalid array element type code";
                return false;
            }
            const auto elem_type = static_cast<ModelWireValueType>(elem_code);
            out.element_type = elem_type;
            if (elem_type == T::String) {
                if (count > cursor.remaining() / 8 + 1) { error = "string array length exceeds remaining bytes"; return false; }
            } else {
                const size_t elem_size = scalar_size(elem_type);
                if (elem_size != 0 && count > cursor.remaining() / elem_size) {
                    error = "array length exceeds remaining bytes";
                    return false;
                }
            }
            out.array_value.reserve(static_cast<size_t>(count));
            for (uint64_t i = 0; i < count; ++i) {
                ModelWireValue elem;
                if (!value_from_wire(cursor, elem_type, elem, error, depth + 1)) return false;
                out.array_value.push_back(std::move(elem));
            }
            return true;
        }
    }
    error = "unknown metadata value type code";
    return false;
}

} // namespace

// ---- ModelWireValue factories ----------------------------------------------

ModelWireValue ModelWireValue::make_uint8(uint8_t v) { ModelWireValue r; r.type = ModelWireValueType::UInt8; r.unsigned_value = v; return r; }
ModelWireValue ModelWireValue::make_int8(int8_t v) { ModelWireValue r; r.type = ModelWireValueType::Int8; r.signed_value = v; return r; }
ModelWireValue ModelWireValue::make_uint16(uint16_t v) { ModelWireValue r; r.type = ModelWireValueType::UInt16; r.unsigned_value = v; return r; }
ModelWireValue ModelWireValue::make_int16(int16_t v) { ModelWireValue r; r.type = ModelWireValueType::Int16; r.signed_value = v; return r; }
ModelWireValue ModelWireValue::make_uint32(uint32_t v) { ModelWireValue r; r.type = ModelWireValueType::UInt32; r.unsigned_value = v; return r; }
ModelWireValue ModelWireValue::make_int32(int32_t v) { ModelWireValue r; r.type = ModelWireValueType::Int32; r.signed_value = v; return r; }
ModelWireValue ModelWireValue::make_float32(float v) { ModelWireValue r; r.type = ModelWireValueType::Float32; r.float_value = v; return r; }
ModelWireValue ModelWireValue::make_bool(bool v) { ModelWireValue r; r.type = ModelWireValueType::Bool; r.bool_value = v; return r; }
ModelWireValue ModelWireValue::make_string(std::string v) { ModelWireValue r; r.type = ModelWireValueType::String; r.string_value = std::move(v); return r; }
ModelWireValue ModelWireValue::make_uint64(uint64_t v) { ModelWireValue r; r.type = ModelWireValueType::UInt64; r.unsigned_value = v; return r; }
ModelWireValue ModelWireValue::make_int64(int64_t v) { ModelWireValue r; r.type = ModelWireValueType::Int64; r.signed_value = v; return r; }
ModelWireValue ModelWireValue::make_float64(double v) { ModelWireValue r; r.type = ModelWireValueType::Float64; r.float_value = v; return r; }

namespace {
ModelWireValue make_array(ModelWireValueType elem_type) {
    ModelWireValue r;
    r.type = ModelWireValueType::Array;
    r.element_type = elem_type;
    return r;
}
} // namespace

ModelWireValue ModelWireValue::make_string_array(std::vector<std::string> values) {
    ModelWireValue r = make_array(ModelWireValueType::String);
    for (auto& v : values) r.array_value.push_back(make_string(std::move(v)));
    return r;
}
ModelWireValue ModelWireValue::make_uint32_array(std::vector<uint32_t> values) {
    ModelWireValue r = make_array(ModelWireValueType::UInt32);
    for (uint32_t v : values) r.array_value.push_back(make_uint32(v));
    return r;
}
ModelWireValue ModelWireValue::make_int32_array(std::vector<int32_t> values) {
    ModelWireValue r = make_array(ModelWireValueType::Int32);
    for (int32_t v : values) r.array_value.push_back(make_int32(v));
    return r;
}
ModelWireValue ModelWireValue::make_float32_array(std::vector<float> values) {
    ModelWireValue r = make_array(ModelWireValueType::Float32);
    for (float v : values) r.array_value.push_back(make_float32(v));
    return r;
}
ModelWireValue ModelWireValue::make_uint64_array(std::vector<uint64_t> values) {
    ModelWireValue r = make_array(ModelWireValueType::UInt64);
    for (uint64_t v : values) r.array_value.push_back(make_uint64(v));
    return r;
}
ModelWireValue ModelWireValue::make_int64_array(std::vector<int64_t> values) {
    ModelWireValue r = make_array(ModelWireValueType::Int64);
    for (int64_t v : values) r.array_value.push_back(make_int64(v));
    return r;
}
ModelWireValue ModelWireValue::make_float64_array(std::vector<double> values) {
    ModelWireValue r = make_array(ModelWireValueType::Float64);
    for (double v : values) r.array_value.push_back(make_float64(v));
    return r;
}
ModelWireValue ModelWireValue::make_bool_array(std::vector<bool> values) {
    ModelWireValue r = make_array(ModelWireValueType::Bool);
    for (bool v : values) r.array_value.push_back(make_bool(v));
    return r;
}
ModelWireValue ModelWireValue::make_uint8_array(std::vector<uint8_t> values) {
    ModelWireValue r = make_array(ModelWireValueType::UInt8);
    for (uint8_t v : values) r.array_value.push_back(make_uint8(v));
    return r;
}
ModelWireValue ModelWireValue::make_int8_array(std::vector<int8_t> values) {
    ModelWireValue r = make_array(ModelWireValueType::Int8);
    for (int8_t v : values) r.array_value.push_back(make_int8(v));
    return r;
}
ModelWireValue ModelWireValue::make_uint16_array(std::vector<uint16_t> values) {
    ModelWireValue r = make_array(ModelWireValueType::UInt16);
    for (uint16_t v : values) r.array_value.push_back(make_uint16(v));
    return r;
}
ModelWireValue ModelWireValue::make_int16_array(std::vector<int16_t> values) {
    ModelWireValue r = make_array(ModelWireValueType::Int16);
    for (int16_t v : values) r.array_value.push_back(make_int16(v));
    return r;
}

std::optional<uint64_t> ModelWireValue::as_unsigned() const {
    switch (type) {
        case ModelWireValueType::UInt8:
        case ModelWireValueType::UInt16:
        case ModelWireValueType::UInt32:
        case ModelWireValueType::UInt64: return unsigned_value;
        case ModelWireValueType::Int8:
        case ModelWireValueType::Int16:
        case ModelWireValueType::Int32:
        case ModelWireValueType::Int64:
            if (signed_value < 0) return std::nullopt;
            return static_cast<uint64_t>(signed_value);
        default: return std::nullopt;
    }
}
std::optional<int64_t> ModelWireValue::as_signed() const {
    switch (type) {
        case ModelWireValueType::Int8:
        case ModelWireValueType::Int16:
        case ModelWireValueType::Int32:
        case ModelWireValueType::Int64: return signed_value;
        case ModelWireValueType::UInt8:
        case ModelWireValueType::UInt16:
        case ModelWireValueType::UInt32:
        case ModelWireValueType::UInt64:
            if (unsigned_value > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) return std::nullopt;
            return static_cast<int64_t>(unsigned_value);
        default: return std::nullopt;
    }
}
std::optional<double> ModelWireValue::as_float() const {
    switch (type) {
        case ModelWireValueType::Float32:
        case ModelWireValueType::Float64: return float_value;
        default: return std::nullopt;
    }
}
std::optional<std::string> ModelWireValue::as_string() const {
    if (type != ModelWireValueType::String) return std::nullopt;
    return string_value;
}
std::optional<std::vector<std::string>> ModelWireValue::as_string_array() const {
    if (type != ModelWireValueType::Array || element_type != ModelWireValueType::String) return std::nullopt;
    std::vector<std::string> out;
    out.reserve(array_value.size());
    for (const ModelWireValue& elem : array_value) {
        auto s = elem.as_string();
        if (!s) return std::nullopt;
        out.push_back(std::move(*s));
    }
    return out;
}

std::optional<uint64_t> ModelWireTensor::element_count() const {
    uint64_t total = 1;
    for (uint64_t dim : dimensions) {
        if (!checked_mul(total, dim, total)) return std::nullopt;
    }
    return total;
}

const ModelWireValue* ModelWireFile::find_metadata(const std::string& key) const {
    for (const auto& entry : metadata) {
        if (entry.first == key) return &entry.second;
    }
    return nullptr;
}
const ModelWireTensor* ModelWireFile::find_tensor(const std::string& name) const {
    for (const ModelWireTensor& tensor : tensors) {
        if (tensor.name == name) return &tensor;
    }
    return nullptr;
}

// ---- writer -----------------------------------------------------------------

void write_model_wire_file(const std::string& path, const ModelWireFile& file, ModelWireIoResult& result) {
    result = ModelWireIoResult{};
    auto fail = [&result](std::string message) { result.error = std::move(message); };

    if (file.version != 2 && file.version != 3) { fail("unsupported wire file version (expected 2 or 3)"); return; }
    if (!is_power_of_two(file.alignment)) { fail("alignment must be a non-zero power of two"); return; }

    std::set<std::string> keys;
    for (const auto& entry : file.metadata) {
        if (entry.first.empty() || entry.first.find('\0') != std::string::npos) { fail("metadata key is empty or contains NUL"); return; }
        if (!keys.insert(entry.first).second) { fail("duplicate metadata key: " + entry.first); return; }
    }
    std::set<std::string> tensor_names;
    for (const ModelWireTensor& tensor : file.tensors) {
        if (tensor.name.empty() || tensor.name.find('\0') != std::string::npos) { fail("tensor name is empty or contains NUL"); return; }
        if (!tensor_names.insert(tensor.name).second) { fail("duplicate tensor name: " + tensor.name); return; }
        if (tensor.dimensions.size() > kMaxDimensions) { fail("tensor " + tensor.name + " exceeds maximum dimensions"); return; }
        for (uint64_t dim : tensor.dimensions) {
            if (dim == 0) { fail("tensor " + tensor.name + " has a zero dimension"); return; }
        }
    }

    // Each tensor starts at an alignment boundary relative to the data
    // section; offsets are cumulative aligned positions. The file is
    // streamed (no whole-file image copy) so multi-GB models do not need
    // a second in-memory copy of every tensor.
    std::vector<uint64_t> offsets;
    offsets.reserve(file.tensors.size());
    {
        uint64_t offset = 0;
        for (const ModelWireTensor& tensor : file.tensors) {
            offsets.push_back(offset);
            offset += static_cast<uint64_t>(tensor.bytes.size());
            offset = align_up(offset, file.alignment);
        }
    }

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) { fail("cannot open output file: " + path); return; }
    uint64_t written = 0;
    auto emit = [&out, &written](const uint8_t* data, size_t size) {
        out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size));
        written += size;
        return static_cast<bool>(out);
    };
    auto emit_vec = [&emit](const std::vector<uint8_t>& buffer) { return emit(buffer.data(), buffer.size()); };
    const uint8_t zeros[64] = {};
    auto emit_padding = [&emit, &emit_vec, &zeros](uint64_t count) {
        while (count > 0) {
            const size_t chunk = static_cast<size_t>(std::min<uint64_t>(count, sizeof(zeros)));
            if (!emit(zeros, chunk)) return false;
            count -= chunk;
        }
        (void)emit_vec;
        return true;
    };

    std::vector<uint8_t> header;
    header.push_back('G'); header.push_back('G'); header.push_back('U'); header.push_back('F');
    put_u32(header, file.version);
    put_u64(header, static_cast<uint64_t>(file.tensors.size()));
    put_u64(header, static_cast<uint64_t>(file.metadata.size()));
    for (const auto& entry : file.metadata) {
        put_string(header, entry.first);
        put_u32(header, static_cast<uint32_t>(entry.second.type));
        if (!value_to_wire(entry.second, header, result.error)) return;
    }
    for (size_t i = 0; i < file.tensors.size(); ++i) {
        const ModelWireTensor& tensor = file.tensors[i];
        put_string(header, tensor.name);
        put_u32(header, static_cast<uint32_t>(tensor.dimensions.size()));
        for (uint64_t dim : tensor.dimensions) put_u64(header, dim);
        put_u32(header, tensor.data_type);
        put_u64(header, offsets[i]);
    }
    if (!emit_vec(header)) { fail("failed while writing output file: " + path); return; }

    const uint64_t header_pad = align_up(written, file.alignment) - written;
    if (!emit_padding(header_pad)) { fail("failed while writing output file: " + path); return; }
    const uint64_t data_start = written;

    for (size_t i = 0; i < file.tensors.size(); ++i) {
        const ModelWireTensor& tensor = file.tensors[i];
        const uint64_t target = data_start + offsets[i];
        if (written < target && !emit_padding(target - written)) { fail("failed while writing output file: " + path); return; }
        if (!emit(tensor.bytes.data(), tensor.bytes.size())) { fail("failed while writing output file: " + path); return; }
    }
    result.ok = true;
}

// ---- reader -----------------------------------------------------------------

void read_model_wire_file(const std::string& path, ModelWireFile& out, ModelWireIoResult& result) {
    result = ModelWireIoResult{};
    out = ModelWireFile{};
    auto fail = [&result](std::string message) { result.error = std::move(message); };

    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) { fail("cannot open input file: " + path); return; }
    const std::streamoff file_size = in.tellg();
    if (file_size < 24) { fail("file too small for a wire header"); return; }
    in.seekg(0, std::ios::beg);
    const uint64_t total_size = static_cast<uint64_t>(file_size);

    Cursor cursor{&in, total_size, 0};
    {
        char magic[4] = {};
        if (cursor.remaining() < 4) { fail("bad magic"); return; }
        in.read(magic, 4);
        if (!in || std::memcmp(magic, "GGUF", 4) != 0) { fail("bad magic"); return; }
        cursor.remaining_bytes -= 4;
        cursor.pos += 4;
    }
    uint32_t version = 0;
    uint64_t tensor_count = 0;
    uint64_t kv_count = 0;
    if (!cursor.take(version) || !cursor.take(tensor_count) || !cursor.take(kv_count)) { fail("truncated header"); return; }
    if (version != 2 && version != 3) { fail("unsupported wire file version"); return; }
    if (tensor_count > cursor.remaining() / 8 + 1 || kv_count > cursor.remaining() / 8 + 1) {
        fail("header counts exceed remaining file size");
        return;
    }
    out.version = version;

    for (uint64_t i = 0; i < kv_count; ++i) {
        std::string key;
        uint32_t type_code = 0;
        if (!cursor.take_string(key)) { fail("truncated metadata key"); return; }
        if (key.find('\0') != std::string::npos) { fail("metadata key contains NUL"); return; }
        if (!cursor.take(type_code)) { fail("truncated metadata type"); return; }
        if (type_code > static_cast<uint32_t>(ModelWireValueType::Float64)) { fail("invalid metadata value type code"); return; }
        ModelWireValue value;
        if (!value_from_wire(cursor, static_cast<ModelWireValueType>(type_code), value, result.error)) return;
        out.metadata.emplace_back(std::move(key), std::move(value));
    }

    uint32_t alignment = 32;
    if (const ModelWireValue* align_value = out.find_metadata("general.alignment")) {
        auto v = align_value->as_unsigned();
        if (!v || align_value->type != ModelWireValueType::UInt32) { fail("general.alignment must be uint32"); return; }
        if (*v > std::numeric_limits<uint32_t>::max() || !is_power_of_two(static_cast<uint32_t>(*v))) {
            fail("general.alignment must be a non-zero power of two");
            return;
        }
        alignment = static_cast<uint32_t>(*v);
    }
    out.alignment = alignment;

    struct TensorHeader { std::string name; std::vector<uint64_t> dims; uint32_t data_type; uint64_t offset; };
    std::vector<TensorHeader> headers;
    headers.reserve(static_cast<size_t>(tensor_count));
    for (uint64_t i = 0; i < tensor_count; ++i) {
        TensorHeader header;
        if (!cursor.take_string(header.name)) { fail("truncated tensor name"); return; }
        if (header.name.empty() || header.name.find('\0') != std::string::npos) { fail("invalid tensor name"); return; }
        uint32_t n_dims = 0;
        if (!cursor.take(n_dims)) { fail("truncated tensor dimension count"); return; }
        if (n_dims > kMaxDimensions) { fail("tensor exceeds maximum dimensions"); return; }
        header.dims.reserve(n_dims);
        for (uint32_t d = 0; d < n_dims; ++d) {
            uint64_t dim = 0;
            if (!cursor.take(dim)) { fail("truncated tensor dimension"); return; }
            header.dims.push_back(dim);
        }
        if (!cursor.take(header.data_type) || !cursor.take(header.offset)) { fail("truncated tensor header"); return; }
        headers.push_back(std::move(header));
    }

    const uint64_t data_start = align_up(cursor.pos, alignment);
    if (data_start > total_size) { fail("tensor data section starts past end of file"); return; }

    // Payload byte length: exact for verified tensor types, otherwise the
    // slice up to the next tensor offset (or EOF for the last tensor).
    for (size_t i = 0; i < headers.size(); ++i) {
        const TensorHeader& header = headers[i];
        uint64_t begin = 0;
        if (!checked_mul(data_start, 1, begin)) { fail("tensor offset overflow"); return; }
        begin += header.offset;
        if (begin > total_size) { fail("tensor offset past end of file: " + header.name); return; }
        uint64_t next_begin = total_size;
        for (const TensorHeader& other : headers) {
            if (other.offset > header.offset) next_begin = std::min(next_begin, data_start + other.offset);
        }
        uint64_t end = next_begin;
        if (const auto exact = known_tensor_nbytes(header.dims, header.data_type)) {
            if (*exact > total_size - begin) { fail("tensor payload extends past end of file: " + header.name); return; }
            end = begin + *exact;
        }
        ModelWireTensor tensor;
        tensor.name = header.name;
        tensor.dimensions = header.dims;
        tensor.data_type = header.data_type;
        tensor.bytes.resize(static_cast<size_t>(end - begin));
        in.clear();
        in.seekg(static_cast<std::streamoff>(begin), std::ios::beg);
        if (!in || (end > begin && !in.read(reinterpret_cast<char*>(tensor.bytes.data()),
                                            static_cast<std::streamsize>(end - begin)))) {
            fail("failed reading tensor payload: " + header.name);
            return;
        }
        out.tensors.push_back(std::move(tensor));
    }
    result.ok = true;
}

} // namespace adapters
} // namespace quant
