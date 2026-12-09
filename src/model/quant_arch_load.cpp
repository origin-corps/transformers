// quant_arch_load.cpp - native .quant (QUA1) manifest reader/writer
// for the arch factory load path (see quant_arch_load.h).
//
// Change notice: new Fusion-authored slice. Container layout follows
// quant/quant_format.h (QuantHeader/QuantWriter/QuantReader); the
// QMN1 config-section manifest encoding below is new. No GGUF types
// or bridge code are used. C++20.

#include <quant/quant_arch_load.h>

#include <quant/quant_format.h>
#include <quant/wire_dequant.h>

#include "fusion/common/fusion_json.h"

#include <algorithm>
#include <cstring>
#include <fstream>

namespace quant {
namespace {

constexpr char kQmnMagic[4] = {'Q', 'M', 'N', '1'};
constexpr uint32_t kQmnVersion = 1;
constexpr uint32_t kQuantVersion = 1;

bool fail(std::string* error, const std::string& msg) {
    if (error) *error = msg;
    return false;
}

// Structural native-format byte for a manifest tensor type. The .quant
// format ladder has no exact ids for F16/BF16/I32 or the GGUF K types,
// so those map to the nearest live structural ids (Q_32 / K_M rungs);
// the manifest type code governs execution typing, and the reader
// cross-checks with this same table so a mismatch is always loud.
Format native_format_for(ArchElemType t) {
    switch (t) {
        case ArchElemType::F32: return Format::Q_32;
        case ArchElemType::F16: return Format::Q_32;
        case ArchElemType::BF16: return Format::Q_32;
        case ArchElemType::I32: return Format::Q_32;
        case ArchElemType::Q8_0: return Format::Q_8;
        case ArchElemType::Q4_0: return Format::Q_4;
        case ArchElemType::Q4_K: return Format::Q_4_K_M;
        case ArchElemType::Q5_K: return Format::Q_5;
        case ArchElemType::Q6_K: return Format::Q_6_K_M;
        case ArchElemType::Q8_K: return Format::Q_8_K_M;
    }
    return Format::Q_32;
}

struct Writer {
    std::vector<uint8_t> buf;
    void u8(uint8_t v) { buf.push_back(v); }
    void u16(uint16_t v) { buf.push_back(uint8_t(v)); buf.push_back(uint8_t(v >> 8)); }
    void u32(uint32_t v) { for (int i = 0; i < 4; ++i) buf.push_back(uint8_t(v >> (8 * i))); }
    void u64(uint64_t v) { for (int i = 0; i < 8; ++i) buf.push_back(uint8_t(v >> (8 * i))); }
    void i64(int64_t v) { u64(static_cast<uint64_t>(v)); }
    void f32(float v) { uint32_t b; std::memcpy(&b, &v, 4); u32(b); }
    void f64(double v) { uint64_t b; std::memcpy(&b, &v, 8); u64(b); }
    void bytes(const void* p, size_t n) {
        const auto* c = static_cast<const uint8_t*>(p);
        buf.insert(buf.end(), c, c + n);
    }
    void str16(const std::string& s) { u16(static_cast<uint16_t>(s.size())); bytes(s.data(), s.size()); }
    void str32(const std::string& s) { u32(static_cast<uint32_t>(s.size())); bytes(s.data(), s.size()); }
};

struct Reader {
    const uint8_t* p = nullptr;
    size_t n = 0;
    size_t pos = 0;
    bool ok = true;
    const char* what = "";
    bool need(size_t k) {
        if (pos + k > n || pos + k < pos) { ok = false; return false; }
        return true;
    }
    uint8_t u8() { if (!need(1)) return 0; return p[pos++]; }
    uint16_t u16() { if (!need(2)) return 0; uint16_t v = uint16_t(p[pos]) | uint16_t(p[pos + 1]) << 8; pos += 2; return v; }
    uint32_t u32() { if (!need(4)) return 0; uint32_t v = 0; for (int i = 0; i < 4; ++i) v |= uint32_t(p[pos + i]) << (8 * i); pos += 4; return v; }
    uint64_t u64() { if (!need(8)) return 0; uint64_t v = 0; for (int i = 0; i < 8; ++i) v |= uint64_t(p[pos + i]) << (8 * i); pos += 8; return v; }
    int64_t i64() { return static_cast<int64_t>(u64()); }
    float f32() { uint32_t b = u32(); float v; std::memcpy(&v, &b, 4); return v; }
    double f64() { uint64_t b = u64(); double v; std::memcpy(&v, &b, 8); return v; }
    std::string str16() { uint16_t len = u16(); if (!ok || !need(len)) return {}; std::string s(reinterpret_cast<const char*>(p + pos), len); pos += len; return s; }
    std::string str32() { uint32_t len = u32(); if (!ok || !need(len)) return {}; std::string s(reinterpret_cast<const char*>(p + pos), len); pos += len; return s; }
};

bool key_ok(const std::string& s) { return s.size() <= 0xFFFF; }

} // namespace

// ---- QW01 wire section (converter .quant, see adapters/quant_wire.h) ----
// Layout: [QW01][u32 section_version=1][u32 wire_version][u32 alignment]
// [u64 meta_count][u64 tensor_count] then metadata entries
// (u64-len string key, u32 ModelWireValueType code, encoded value) and
// tensor entries (string name, u32 ndims, ndims*u64 wire-order dims,
// u32 data_type, u64 byte_len, payload bytes). Footer (20B) at payload
// end: "QWFE" + u64 section_offset + u64 section_len.

struct DecodedValue {
    uint32_t code = 0; // ModelWireValueType wire code
    uint64_t u = 0;
    int64_t i = 0;
    double d = 0.0;
    bool b = false;
    std::string s;
};

bool decode_wire_scalar(Reader& r, uint32_t code, DecodedValue& out, std::string* error,
                        const std::string& ctx) {
    out.code = code;
    switch (code) {
        case 0: out.u = r.u8(); break;                                  // UInt8
        case 1: out.i = static_cast<int8_t>(r.u8()); break;             // Int8
        case 2: out.u = r.u16(); break;                                 // UInt16
        case 3: out.i = static_cast<int16_t>(r.u16()); break;           // Int16
        case 4: out.u = r.u32(); break;                                 // UInt32
        case 5: out.i = static_cast<int32_t>(r.u32()); break;           // Int32
        case 6: out.d = r.f32(); break;                                 // Float32
        case 7: out.b = r.u8() != 0; break;                             // Bool
        case 8: {                                                       // String (u64 len)
            const uint64_t len = r.u64();
            if (r.ok && (len > (r.n - r.pos))) r.ok = false;
            if (!r.ok) break;
            out.s.assign(reinterpret_cast<const char*>(r.p + r.pos), static_cast<size_t>(len));
            r.pos += static_cast<size_t>(len);
            break;
        }
        case 10: out.u = r.u64(); break;                                // UInt64
        case 11: out.i = r.i64(); break;                                // Int64
        case 12: out.d = r.f64(); break;                                // Float64
        default:
            return fail(error, "quant arch load: unsupported .quant wire value type code " +
                               std::to_string(code) + " for " + ctx);
    }
    if (!r.ok) {
        return fail(error, "quant arch load: truncated .quant wire value for " + ctx);
    }
    return true;
}

bool load_wire_section_manifest_from_bytes(const std::vector<uint8_t>& bytes,
                                           const std::string& path,
                                           FusionFileManifest& out,
                                           QuantArchPayloads* payloads,
                                           std::string* error) {
    if (bytes.size() < sizeof(QuantHeader) + 20) {
        return fail(error, "quant arch load: truncated .quant wire footer in '" + path + "'");
    }
    const uint32_t flags = static_cast<uint32_t>(bytes[8]) |
                           (static_cast<uint32_t>(bytes[9]) << 8) |
                           (static_cast<uint32_t>(bytes[10]) << 16) |
                           (static_cast<uint32_t>(bytes[11]) << 24);
    uint64_t payload_end = bytes.size();
    if ((flags & QUANT_FLAG_SHA256_TAG) != 0) {
        if (payload_end < QUANT_SHA256_TAG_BYTES) {
            return fail(error, "quant arch load: truncated .quant SHA256 trailer in '" + path + "'");
        }
        payload_end -= QUANT_SHA256_TAG_BYTES;
    }
    if (payload_end < 20 + sizeof(QuantHeader)) {
        return fail(error, "quant arch load: truncated .quant wire footer in '" + path + "'");
    }
    const uint8_t* footer = bytes.data() + (payload_end - 20);
    if (std::memcmp(footer, "QWFE", 4) != 0) {
        return fail(error, "quant arch load: missing .quant wire-section footer (QWFE) in '" + path + "'");
    }
    auto rd64 = [](const uint8_t* p) {
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) v |= uint64_t(p[i]) << (8 * i);
        return v;
    };
    const uint64_t section_offset = rd64(footer + 4);
    const uint64_t section_len = rd64(footer + 12);
    if (section_offset > payload_end - 20 || section_len > payload_end - 20 - section_offset ||
        section_offset < sizeof(QuantHeader)) {
        return fail(error, "quant arch load: .quant wire section out of bounds in '" + path + "'");
    }
    const uint8_t* section = bytes.data() + section_offset;
    if (section_len < 32 || std::memcmp(section, "QW01", 4) != 0) {
        return fail(error, "quant arch load: bad .quant wire section magic (QW01) in '" + path + "'");
    }

    Reader r{section, static_cast<size_t>(section_len), 0, true, ""};
    r.pos = 4;
    const uint32_t section_version = r.u32();
    const uint32_t wire_version = r.u32();
    (void)r.u32(); // alignment (unused by manifest loader)
    const uint64_t meta_count = r.u64();
    const uint64_t tensor_count = r.u64();
    if (!r.ok) return fail(error, "quant arch load: truncated .quant wire section header in '" + path + "'");
    if (section_version != 1) {
        return fail(error, "quant arch load: unsupported .quant wire section version " +
                           std::to_string(section_version) + " in '" + path + "'");
    }
    if (wire_version != 2 && wire_version != 3) {
        return fail(error, "quant arch load: unsupported .quant wire version " +
                           std::to_string(wire_version) + " in '" + path + "' (expected 2 or 3)");
    }
    if (meta_count > (r.n - r.pos) / 12 || tensor_count > (r.n - r.pos) / 12) {
        return fail(error, "quant arch load: .quant wire section counts exceed section size in '" + path + "'");
    }

    FusionFileManifest manifest;
    auto take_str = [&](std::string& dst, const std::string& ctx) -> bool {
        const uint64_t len = r.u64();
        if (!r.ok || len > (r.n - r.pos)) {
            fail(error, "quant arch load: truncated .quant wire string for " + ctx + " in '" + path + "'");
            return false;
        }
        dst.assign(reinterpret_cast<const char*>(r.p + r.pos), static_cast<size_t>(len));
        r.pos += static_cast<size_t>(len);
        return true;
    };

    for (uint64_t i = 0; i < meta_count; ++i) {
        std::string key;
        if (!take_str(key, "metadata key")) return false;
        const uint32_t code = r.u32();
        if (!r.ok) return fail(error, "quant arch load: truncated .quant wire metadata entry for '" + key + "'");
        if (manifest.kv.count(key) != 0) {
            return fail(error, "quant arch load: duplicate metadata key '" + key + "' in '" + path + "'");
        }
        FusionKvValue v;
        if (code == 9) { // Array
            const uint32_t elem_code = r.u32();
            const uint64_t count = r.u64();
            if (!r.ok) return fail(error, "quant arch load: truncated array header for '" + key + "'");
            if (elem_code == 9 || elem_code > 12) {
                return fail(error, "quant arch load: unsupported array element type code " +
                                   std::to_string(elem_code) + " for '" + key + "'");
            }
            if (elem_code == 7 || elem_code == 12) {
                return fail(error, "quant arch load: metadata array element type " +
                                   std::to_string(elem_code) + " for '" + key +
                                   "' has no FusionFileManifest kind");
            }
            std::vector<DecodedValue> elems;
            elems.reserve(static_cast<size_t>(std::min<uint64_t>(count, 1u << 20)));
            for (uint64_t k = 0; k < count; ++k) {
                DecodedValue dv;
                if (!decode_wire_scalar(r, elem_code, dv, error, "'" + key + "'")) return false;
                elems.push_back(std::move(dv));
            }
            if (elem_code == 6) {
                v = FusionKvValue{};
                v.kind = FusionKvValue::Kind::kArrF32;
                for (auto& e : elems) v.arr_f32.push_back(static_cast<float>(e.d));
            } else if (elem_code == 5) {
                v = FusionKvValue{};
                v.kind = FusionKvValue::Kind::kArrI32;
                for (auto& e : elems) v.arr_i32.push_back(static_cast<int32_t>(e.i));
            } else if (elem_code == 8) {
                v = FusionKvValue{};
                v.kind = FusionKvValue::Kind::kArrStr;
                for (auto& e : elems) v.arr_str.push_back(e.s);
            } else {
                v = FusionKvValue{};
                v.kind = FusionKvValue::Kind::kArrU32;
                for (auto& e : elems) {
                    const int64_t sv = (elem_code == 1 || elem_code == 3 || elem_code == 5 || elem_code == 11)
                                           ? e.i : static_cast<int64_t>(e.u);
                    if (sv < 0 || static_cast<uint64_t>(sv) > 0xFFFFFFFFull) {
                        return fail(error, "quant arch load: metadata array element out of u32 range for '" + key + "'");
                    }
                    v.arr_u32.push_back(static_cast<uint32_t>(sv));
                }
            }
        } else {
            DecodedValue dv;
            if (!decode_wire_scalar(r, code, dv, error, "'" + key + "'")) return false;
            switch (code) {
                case 0: case 2: case 4: v = FusionKvValue::make_u32(static_cast<uint32_t>(dv.u)); break;
                case 10: v = FusionKvValue::make_u64(dv.u); break;
                case 1: case 3: case 5: v = FusionKvValue::make_i32(static_cast<int32_t>(dv.i)); break;
                case 11: v = FusionKvValue::make_i64(dv.i); break;
                case 6: v = FusionKvValue::make_f32(static_cast<float>(dv.d)); break;
                case 12: v = FusionKvValue::make_f64(dv.d); break;
                case 7: v = FusionKvValue::make_bool(dv.b); break;
                case 8: v = FusionKvValue::make_str(dv.s); break;
                default: return fail(error, "quant arch load: unsupported metadata type code for '" + key + "'");
            }
        }
        manifest.kv[std::move(key)] = std::move(v);
    }

    for (uint64_t i = 0; i < tensor_count; ++i) {
        std::string name;
        if (!take_str(name, "tensor name")) return false;
        const uint32_t ndims = r.u32();
        if (!r.ok) return fail(error, "quant arch load: truncated .quant wire tensor entry for '" + name + "'");
        if (ndims > 4) {
            return fail(error, "quant arch load: tensor '" + name + "' exceeds maximum dimensions (4)");
        }
        std::vector<uint64_t> dims;
        for (uint32_t d = 0; d < ndims; ++d) dims.push_back(r.u64());
        const uint32_t data_type = r.u32();
        const uint64_t byte_len = r.u64();
        if (!r.ok) return fail(error, "quant arch load: truncated .quant wire tensor header for '" + name + "'");
        for (uint64_t dim : dims) {
            if (dim == 0) return fail(error, "quant arch load: tensor '" + name + "' has a zero dimension");
        }
        if (byte_len > (r.n - r.pos)) {
            return fail(error, "quant arch load: truncated .quant wire tensor bytes for '" + name + "'");
        }
        const uint8_t* payload_ptr = r.p + r.pos;
        r.pos += static_cast<size_t>(byte_len);
        if (manifest.tensors.count(name) != 0) {
            return fail(error, "quant arch load: duplicate tensor name '" + name + "' in '" + path + "'");
        }
        // Wire dims are stored reversed (outermost first); manifest
        // order is ne0-fastest (see mock_gguf "wire stores dims reversed").
        std::array<int64_t, 4> ne{1, 1, 1, 1};
        for (uint32_t d = 0; d < ndims; ++d) {
            ne[d] = static_cast<int64_t>(dims[ndims - 1 - d]);
        }
        manifest.tensors[name] = ne;
        if (payloads != nullptr) {
            // Dequantize-on-load: every live wire code in the pinned
            // layout table (wire_dequant) is consumed here; each is
            // numerically proven in test_quant_arch_load. Removed
            // codes (4,5,31,32,33,36,37,38) and unknown codes have no
            // layout and fail loudly by name.
            uint64_t epb = 0, bpb = 0;
            const bool supported = wire_tensor_layout(data_type, epb, bpb);
            if (!supported) {
                return fail(error, "quant arch load: tensor '" + name + "' wire data_type " +
                                   std::to_string(data_type) +
                                   " unsupported in .quant payload dequantize path "
                                   "(removed or unknown wire type)");
            }
            uint64_t elems = 1;
            for (uint64_t dim : dims) {
                if (dim != 0 && elems > UINT64_MAX / dim) {
                    return fail(error, "quant arch load: tensor '" + name + "' element count overflow");
                }
                elems *= dim;
            }
            uint64_t expected_bytes = 0;
            if (!wire_tensor_expected_bytes(data_type, elems, expected_bytes) ||
                expected_bytes != byte_len) {
                return fail(error, "quant arch load: tensor '" + name + "' payload size " +
                                   std::to_string(byte_len) + " does not match wire type " +
                                   std::to_string(data_type) + " for " + std::to_string(elems) + " elements");
            }
            std::vector<float> f32v;
            std::vector<int32_t> i32v;
            bool is_i32 = false;
            std::string derr;
            if (!dequantize_wire_tensor(data_type, elems, payload_ptr, byte_len, f32v, i32v, is_i32, derr)) {
                return fail(error, "quant arch load: dequantize failed for tensor '" + name + "': " + derr);
            }
            manifest.tensor_types[name] = is_i32 ? ArchElemType::I32 : ArchElemType::F32;
            if (is_i32) {
                payloads->i32_tensors[name] = std::move(i32v);
            } else {
                payloads->f32_tensors[name] = std::move(f32v);
            }
            continue;
        }
        // ggml wire type codes (GGUF data_type) -> ArchElemType.
        switch (data_type) {
            case 0: manifest.tensor_types[name] = ArchElemType::F32; break;
            case 1: manifest.tensor_types[name] = ArchElemType::F16; break;
            case 2: manifest.tensor_types[name] = ArchElemType::Q4_0; break;
            case 8: manifest.tensor_types[name] = ArchElemType::Q8_0; break;
            case 12: manifest.tensor_types[name] = ArchElemType::Q4_K; break;
            case 13: manifest.tensor_types[name] = ArchElemType::Q5_K; break;
            case 14: manifest.tensor_types[name] = ArchElemType::Q6_K; break;
            case 15: manifest.tensor_types[name] = ArchElemType::Q8_K; break;
            case 26: manifest.tensor_types[name] = ArchElemType::I32; break;
            case 30: manifest.tensor_types[name] = ArchElemType::BF16; break;
            default:
                return fail(error, "quant arch load: tensor '" + name + "' wire data_type " +
                                   std::to_string(data_type) +
                                   " has no ArchElemType mapping (unsupported .quant wire tensor type)");
        }
    }
    if (r.pos != r.n) {
        return fail(error, "quant arch load: trailing bytes in .quant wire section in '" + path + "'");
    }
    if (payloads != nullptr) payloads->manifest = manifest;
    out = std::move(manifest);
    return true;
}

// ---- FQM1 envelope -> FusionFileManifest (server convention) ----
// config = "FQM1" || u32le json_len || JSON {"format":
// "fusion-server-quant-v1", "metadata": {GGUF-KV map}, "tensors":
// {"<name>": {"dims":[wire-order dims...]}}}. Tensor payloads ride
// native Q_32 blocks (QuantReader::read_tensor), like QMN1 payloads.

bool load_fqm1_manifest(const QuantReader& reader, const std::string& path,
                        FusionFileManifest& out, std::string* error) {
    const std::vector<uint8_t> config = reader.read_config();
    if (config.size() < 8 || std::memcmp(config.data(), "FQM1", 4) != 0) {
        return fail(error, "quant arch load: missing FQM1 metadata envelope in '" + path + "' config blob");
    }
    uint32_t json_len = 0;
    std::memcpy(&json_len, config.data() + 4, sizeof(json_len));
    if (json_len == 0 || size_t(json_len) > config.size() - 8) {
        return fail(error, "quant arch load: FQM1 envelope JSON length out of range in '" + path + "'");
    }
    fusion_json envelope;
    try {
        envelope = fusion_json::parse(
            std::string(reinterpret_cast<const char*>(config.data() + 8), size_t(json_len)));
    } catch (const std::exception& e) {
        return fail(error, "quant arch load: FQM1 envelope JSON parse failed in '" + path + "': " + e.what());
    }
    if (!envelope.is_object() || !envelope.contains("format") ||
        !envelope.at("format").is_string() ||
        envelope.at("format").get<std::string>() != "fusion-server-quant-v1") {
        return fail(error, "quant arch load: unsupported FQM1 envelope format tag in '" + path +
                           "' (expected fusion-server-quant-v1)");
    }
    if (!envelope.contains("metadata") || !envelope.at("metadata").is_object()) {
        return fail(error, "quant arch load: missing metadata object in FQM1 envelope in '" + path + "'");
    }
    if (!envelope.contains("tensors") || !envelope.at("tensors").is_object()) {
        return fail(error, "quant arch load: missing tensors object in FQM1 envelope in '" + path + "'");
    }

    FusionFileManifest manifest;
    const fusion_json& meta = envelope.at("metadata");
    for (const auto& [key, value] : meta.items()) {
        FusionKvValue v;
        if (value.is_string()) {
            v = FusionKvValue::make_str(value.get<std::string>());
        } else if (value.is_boolean()) {
            v = FusionKvValue::make_bool(value.get<bool>());
        } else if (value.is_number_float()) {
            v = FusionKvValue::make_f32(static_cast<float>(value.get<double>()));
        } else if (value.is_number_integer()) {
            const int64_t iv = value.get<int64_t>();
            if (iv >= 0 && static_cast<uint64_t>(iv) <= 0xFFFFFFFFull) {
                v = FusionKvValue::make_u32(static_cast<uint32_t>(iv));
            } else {
                v = FusionKvValue::make_i64(iv);
            }
        } else if (value.is_array()) {
            bool all_str = true, all_int = true, all_float = true;
            for (size_t i = 0; i < value.size(); ++i) {
                const auto& e = value.at(i);
                all_str = all_str && e.is_string();
                all_int = all_int && e.is_number_integer();
                all_float = all_float && e.is_number();
            }
            if (all_str) {
                v.kind = FusionKvValue::Kind::kArrStr;
                for (size_t i = 0; i < value.size(); ++i) v.arr_str.push_back(value.at(i).get<std::string>());
            } else if (all_int) {
                v.kind = FusionKvValue::Kind::kArrU32;
                for (size_t i = 0; i < value.size(); ++i) {
                    const int64_t iv = value.at(i).get<int64_t>();
                    if (iv < 0 || static_cast<uint64_t>(iv) > 0xFFFFFFFFull) {
                        return fail(error, "quant arch load: FQM1 metadata array element out of u32 range for '" +
                                           key + "' in '" + path + "'");
                    }
                    v.arr_u32.push_back(static_cast<uint32_t>(iv));
                }
            } else if (all_float) {
                v.kind = FusionKvValue::Kind::kArrF32;
                for (size_t i = 0; i < value.size(); ++i) v.arr_f32.push_back(static_cast<float>(value.at(i).get<double>()));
            } else {
                return fail(error, "quant arch load: FQM1 metadata array '" + key +
                                   "' is not homogeneous (string/int/float) in '" + path + "'");
            }
        } else {
            return fail(error, "quant arch load: unsupported FQM1 metadata value kind for '" + key +
                               "' in '" + path + "'");
        }
        manifest.kv[key] = std::move(v);
    }

    const fusion_json& tensors = envelope.at("tensors");
    for (const auto& [name, entry] : tensors.items()) {
        if (!entry.is_object() || !entry.contains("dims") || !entry.at("dims").is_array()) {
            return fail(error, "quant arch load: FQM1 tensor '" + name + "' missing dims array in '" + path + "'");
        }
        const fusion_json& dims = entry.at("dims");
        if (dims.size() > 4) {
            return fail(error, "quant arch load: FQM1 tensor '" + name + "' exceeds maximum dimensions (4)");
        }
        std::array<int64_t, 4> ne{1, 1, 1, 1};
        const size_t nd = dims.size();
        for (size_t i = 0; i < nd; ++i) {
            const int64_t dim = dims.at(nd - 1 - i).get<int64_t>(); // wire order -> Fusion order
            if (dim <= 0) {
                return fail(error, "quant arch load: FQM1 tensor '" + name + "' has a non-positive dimension");
            }
            ne[i] = dim;
        }
        manifest.tensors[name] = ne;
        manifest.tensor_types[name] = ArchElemType::F32; // native Q_32 blocks
    }
    out = std::move(manifest);
    return true;
}

bool quant_manifest_serialize(const FusionFileManifest& manifest,
                              std::vector<uint8_t>& out,
                              std::string* error) {
    Writer w;
    w.bytes(kQmnMagic, 4);
    w.u32(kQmnVersion);
    w.u32(static_cast<uint32_t>(manifest.kv.size()));
    for (const auto& [key, v] : manifest.kv) {
        if (!key_ok(key)) return fail(error, "quant manifest config: kv key too long: " + key);
        w.str16(key);
        // kArrI32 has no QMN1 kind byte; stored bitcast as kArrU32
        // (get_i32_arr converts back). Keeps manifest format version 1.
        w.u8(static_cast<uint8_t>(v.kind == FusionKvValue::Kind::kArrI32
                                      ? FusionKvValue::Kind::kArrU32
                                      : v.kind));
        switch (v.kind) {
            case FusionKvValue::Kind::kU32: w.u32(static_cast<uint32_t>(v.u64)); break;
            case FusionKvValue::Kind::kI32: w.i64(v.i64); break;
            case FusionKvValue::Kind::kU64: w.u64(v.u64); break;
            case FusionKvValue::Kind::kI64: w.i64(v.i64); break;
            case FusionKvValue::Kind::kF32: w.f32(static_cast<float>(v.f64)); break;
            case FusionKvValue::Kind::kF64: w.f64(v.f64); break;
            case FusionKvValue::Kind::kBool: w.u8(v.boolean ? 1 : 0); break;
            case FusionKvValue::Kind::kStr: w.str32(v.str); break;
            case FusionKvValue::Kind::kArrU32:
                w.u32(static_cast<uint32_t>(v.arr_u32.size()));
                for (uint32_t e : v.arr_u32) w.u32(e);
                break;
            case FusionKvValue::Kind::kArrI32:
                w.u32(static_cast<uint32_t>(v.arr_i32.size()));
                for (int32_t e : v.arr_i32) w.u32(static_cast<uint32_t>(e));
                break;
            case FusionKvValue::Kind::kArrF32:
                w.u32(static_cast<uint32_t>(v.arr_f32.size()));
                for (float e : v.arr_f32) w.f32(e);
                break;
            case FusionKvValue::Kind::kArrStr:
                w.u32(static_cast<uint32_t>(v.arr_str.size()));
                for (const auto& e : v.arr_str) w.str32(e);
                break;
        }
    }
    w.u32(static_cast<uint32_t>(manifest.tensors.size()));
    for (const auto& [name, dims] : manifest.tensors) {
        if (!key_ok(name)) return fail(error, "quant manifest config: tensor name too long: " + name);
        w.str16(name);
        for (int d = 0; d < 4; ++d) w.i64(dims[static_cast<size_t>(d)]);
        auto it = manifest.tensor_types.find(name);
        if (it != manifest.tensor_types.end()) {
            w.u8(1);
            w.u32(static_cast<uint32_t>(it->second));
        } else {
            w.u8(0);
            w.u32(0);
        }
    }
    out = std::move(w.buf);
    return true;
}

bool quant_manifest_deserialize(const uint8_t* data, size_t size,
                                FusionFileManifest& out,
                                std::string* error) {
    if (!data || size < 8) {
        return fail(error, "quant manifest config: blob too small (missing or truncated QMN1 section)");
    }
    if (std::memcmp(data, kQmnMagic, 4) != 0) {
        return fail(error, "quant manifest config: unsupported config section (expected QMN1 manifest, got other magic)");
    }
    Reader r{data, size, 0, true, ""};
    r.pos = 4;
    const uint32_t version = r.u32();
    if (!r.ok || version != kQmnVersion) {
        return fail(error, "quant manifest config: unsupported QMN1 version " + std::to_string(version) +
                           " (expected 1)");
    }
    FusionFileManifest m;
    const uint32_t n_kv = r.u32();
    for (uint32_t i = 0; i < n_kv && r.ok; ++i) {
        std::string key = r.str16();
        const uint8_t kind_byte = r.u8();
        if (!r.ok) break;
        if (kind_byte > static_cast<uint8_t>(FusionKvValue::Kind::kArrStr)) {
            return fail(error, "quant manifest config: kv '" + key + "' has unknown kind " +
                               std::to_string(kind_byte));
        }
        FusionKvValue v;
        v.kind = static_cast<FusionKvValue::Kind>(kind_byte);
        switch (v.kind) {
            case FusionKvValue::Kind::kU32: v.u64 = r.u32(); break;
            case FusionKvValue::Kind::kI32: v.i64 = r.i64(); break;
            case FusionKvValue::Kind::kU64: v.u64 = r.u64(); break;
            case FusionKvValue::Kind::kI64: v.i64 = r.i64(); break;
            case FusionKvValue::Kind::kF32: v.f64 = r.f32(); break;
            case FusionKvValue::Kind::kF64: v.f64 = r.f64(); break;
            case FusionKvValue::Kind::kBool: v.boolean = r.u8() != 0; break;
            case FusionKvValue::Kind::kStr: v.str = r.str32(); break;
            case FusionKvValue::Kind::kArrU32: {
                const uint32_t cnt = r.u32();
                for (uint32_t k = 0; k < cnt && r.ok; ++k) v.arr_u32.push_back(r.u32());
                break;
            }
            case FusionKvValue::Kind::kArrF32: {
                const uint32_t cnt = r.u32();
                for (uint32_t k = 0; k < cnt && r.ok; ++k) v.arr_f32.push_back(r.f32());
                break;
            }
            case FusionKvValue::Kind::kArrStr: {
                const uint32_t cnt = r.u32();
                for (uint32_t k = 0; k < cnt && r.ok; ++k) v.arr_str.push_back(r.str32());
                break;
            }
            case FusionKvValue::Kind::kArrI32:
                // Never serialized (serialize bitcasts to kArrU32); the
                // kind_byte guard above rejects byte 11 on disk.
                break;
        }
        if (!r.ok) break;
        m.kv[std::move(key)] = std::move(v);
    }
    if (!r.ok) return fail(error, "quant manifest config: truncated kv section");
    const uint32_t n_tensors = r.u32();
    for (uint32_t i = 0; i < n_tensors && r.ok; ++i) {
        std::string name = r.str16();
        std::array<int64_t, 4> dims{};
        for (int d = 0; d < 4; ++d) dims[static_cast<size_t>(d)] = r.i64();
        const uint8_t has_type = r.u8();
        const uint32_t type_code = r.u32();
        if (!r.ok) break;
        if (has_type) {
            if (type_code > static_cast<uint32_t>(ArchElemType::Q8_K)) {
                return fail(error, "quant manifest config: tensor '" + name + "' has unknown type code " +
                                   std::to_string(type_code));
            }
            m.tensor_types[name] = static_cast<ArchElemType>(type_code);
        }
        m.tensors[std::move(name)] = dims;
    }
    if (!r.ok) return fail(error, "quant manifest config: truncated tensor section");
    out = std::move(m);
    return true;
}

bool write_quant_arch_file(const FusionFileManifest& manifest,
                           const std::unordered_map<std::string, std::vector<float>>& f32_payloads,
                           const std::string& path,
                           std::string* error) {
    // Validate payload keys/sizes/types before touching the file.
    for (const auto& [name, buf] : f32_payloads) {
        auto tit = manifest.tensors.find(name);
        if (tit == manifest.tensors.end()) {
            return fail(error, "quant arch write: payload for unknown tensor '" + name + "'");
        }
        auto tyit = manifest.tensor_types.find(name);
        if (tyit != manifest.tensor_types.end() && tyit->second != ArchElemType::F32) {
            return fail(error, "quant arch write: payload for tensor '" + name +
                               "' requires F32 manifest type (QMN1 payloads are F32 Q_32 blocks)");
        }
        int64_t elems = 1;
        for (int d = 0; d < 4; ++d) elems *= tit->second[static_cast<size_t>(d)];
        if (static_cast<int64_t>(buf.size()) != elems) {
            return fail(error, "quant arch write: payload for tensor '" + name + "' has " +
                               std::to_string(buf.size()) + " elements, expected " +
                               std::to_string(elems));
        }
    }
    std::vector<uint8_t> config;
    if (!quant_manifest_serialize(manifest, config, error)) return false;
    try {
        QuantWriter writer(path);
        QuantHeader hdr{};
        std::memcpy(hdr.magic, "QUA1", 4);
        hdr.version = kQuantVersion;
        hdr.flags = 0;
        hdr.config_size = static_cast<uint32_t>(config.size());
        writer.write_header(hdr, config.data());

        std::vector<FormatBlockEntry> ft;
        std::vector<TensorEntry> tt;
        std::vector<std::string> names;
        ft.reserve(manifest.tensors.size());
        for (const auto& [name, dims] : manifest.tensors) {
            (void) dims;
            const bool has_payload = f32_payloads.count(name) != 0;
            ArchElemType type = ArchElemType::F32;
            auto it = manifest.tensor_types.find(name);
            if (it != manifest.tensor_types.end()) type = it->second;
            const uint32_t id = static_cast<uint32_t>(ft.size());
            ft.push_back(FormatBlockEntry{id, static_cast<uint8_t>(native_format_for(type)), 0});
            tt.push_back(TensorEntry{static_cast<uint16_t>(name.size()), id, 1});
            names.push_back(name);
            (void) has_payload;
        }
        writer.write_format_table(ft);
        writer.write_tensor_table(tt, names);
        size_t i = 0;
        for (const auto& [name, dims] : manifest.tensors) {
            (void) dims;
            BlockData block;
            block.format = static_cast<Format>(ft[i].format);
            block.num_weights = 0;
            auto pit = f32_payloads.find(name);
            if (pit != f32_payloads.end()) {
                block.num_weights = static_cast<uint32_t>(pit->second.size());
                block.indices.resize(pit->second.size() * sizeof(float));
                if (!pit->second.empty()) {
                    std::memcpy(block.indices.data(), pit->second.data(), block.indices.size());
                }
            }
            writer.write_block(block);
            ++i;
        }
        writer.close();
    } catch (const std::exception& e) {
        return fail(error, "quant arch write failed for '" + path + "': " + e.what());
    }
    return true;
}

bool write_quant_arch_file(const FusionFileManifest& manifest,
                           const std::string& path,
                           std::string* error) {
    return write_quant_arch_file(manifest, {}, path, error);
}

namespace {

bool load_quant_manifest_impl(const std::string& path, FusionFileManifest& out,
                              QuantArchPayloads* payloads, std::string* error) {
    // Pre-read the fixed header so magic/version failures are named
    // precisely (QuantReader surfaces only valid()/invalid).
    {
        std::ifstream in(path, std::ios::binary);
        if (!in) return fail(error, "quant arch load: cannot open '" + path + "'");
        char magic[4] = {};
        in.read(magic, 4);
        if (!in || std::memcmp(magic, "QUA1", 4) != 0) {
            return fail(error, "quant arch load: bad magic in '" + path + "' (expected QUA1 .quant container)");
        }
        uint32_t version = 0;
        in.read(reinterpret_cast<char*>(&version), 4);
        if (!in) return fail(error, "quant arch load: truncated header in '" + path + "'");
        if (version != kQuantVersion) {
            return fail(error, "quant arch load: unsupported .quant version " + std::to_string(version) +
                               " in '" + path + "' (expected 1)");
        }
    }

    QuantReader reader(path);
    if (!reader.valid()) {
        return fail(error, "quant arch load: invalid .quant header/tables in '" + path +
                           "' (truncated or unsupported section layout)");
    }
    if (reader.has_sha256_tag() && !reader.verify_integrity()) {
        return fail(error, "quant arch load: SHA256 tag mismatch in '" + path + "' (payload corrupt)");
    }

    // Converter .quant files carry the authoritative manifest in the
    // QW01 wire section (config blob is a TransformerConfig there).
    if ((reader.header().flags & QUANT_FLAG_WIRE_SECTION) != 0) {
        std::ifstream in(path, std::ios::binary);
        std::vector<uint8_t> file_bytes((std::istreambuf_iterator<char>(in)),
                                        std::istreambuf_iterator<char>());
        return load_wire_section_manifest_from_bytes(file_bytes, path, out, payloads, error);
    }

    // FQM1 envelope files (server convention): metadata+tensors JSON
    // in the config blob; payloads ride native Q_32 blocks.
    {
        const std::vector<uint8_t> cfg_peek = reader.read_config();
        if (cfg_peek.size() >= 4 && std::memcmp(cfg_peek.data(), "FQM1", 4) == 0) {
            FusionFileManifest fqm;
            if (!load_fqm1_manifest(reader, path, fqm, error)) return false;
            if (payloads != nullptr) {
                for (const auto& [name, dims] : fqm.tensors) {
                    const Tensor t = reader.read_tensor(name);
                    int64_t elems = 1;
                    for (int d = 0; d < 4; ++d) elems *= dims[static_cast<size_t>(d)];
                    uint32_t bstart = 0, bcount = 0;
                    uint64_t nw_sum = 0;
                    if (reader.tensor_blocks(name, bstart, bcount)) {
                        for (uint32_t b = bstart; b < bstart + bcount; ++b) {
                            nw_sum += reader.read_block(b).num_weights;
                        }
                    }
                    if (nw_sum == 0 || t.data() == nullptr) {
                        return fail(error, "quant arch load: FQM1 tensor '" + name +
                                           "' carries no payload (structural block) in '" + path + "'");
                    }
                    if (t.numel() != elems) {
                        return fail(error, "quant arch load: FQM1 tensor '" + name + "' payload has " +
                                           std::to_string(t.numel()) + " elements, envelope dims imply " +
                                           std::to_string(elems) + " in '" + path + "'");
                    }
                    std::vector<float> buf(static_cast<size_t>(elems));
                    if (elems > 0) std::memcpy(buf.data(), t.data(), static_cast<size_t>(elems) * sizeof(float));
                    payloads->f32_tensors[name] = std::move(buf);
                }
                payloads->manifest = fqm;
            }
            out = std::move(fqm);
            return true;
        }
    }

    const std::vector<uint8_t> config = reader.read_config();
    if (config.empty()) {
        return fail(error, "quant arch load: missing '.quant' config section in '" + path +
                           "' (no QMN1 manifest; GGUF-bridge .quant files store no arch metadata - "
                           "re-export with manifest config)");
    }
    FusionFileManifest manifest;
    if (!quant_manifest_deserialize(config.data(), config.size(), manifest, error)) return false;

    // Cross-check tensor table against the manifest: same names, sane
    // block ranges/sizes, native format bytes consistent with types.
    std::vector<std::string> table_names = reader.tensor_names();
    std::vector<std::string> manifest_names;
    manifest_names.reserve(manifest.tensors.size());
    for (const auto& [name, dims] : manifest.tensors) manifest_names.push_back(name);
    std::sort(table_names.begin(), table_names.end());
    if (table_names != manifest_names) {
        return fail(error, "quant arch load: tensor table mismatch in '" + path +
                           "' (config manifest and tensor table disagree on tensor names)");
    }
    for (const auto& [name, dims] : manifest.tensors) {
        uint32_t start = 0, count = 0;
        if (!reader.tensor_blocks(name, start, count)) {
            return fail(error, "quant arch load: tensor '" + name + "' block range invalid in '" + path + "'");
        }
        ArchElemType type = ArchElemType::F32;
        auto tit = manifest.tensor_types.find(name);
        if (tit != manifest.tensor_types.end()) type = tit->second;
        const uint8_t expected = static_cast<uint8_t>(native_format_for(type));
        for (uint32_t b = start; b < start + count; ++b) {
            uint32_t cb = 0, idx = 0;
            if (!reader.block_sizes(b, &cb, &idx)) {
                return fail(error, "quant arch load: tensor '" + name + "' block " + std::to_string(b) +
                                   " out of range in '" + path + "'");
            }
            const FormatBlockEntry& entry = reader.format_entry(b);
            if (entry.format != expected) {
                return fail(error, "quant arch load: tensor '" + name + "' format byte " +
                                   std::to_string(static_cast<unsigned>(entry.format)) +
                                   " inconsistent with manifest type in '" + path + "'");
            }
        }
        (void) dims;
    }

    if (payloads != nullptr) {
        // QMN1 payload path: Q_32 blocks written by the payload
        // overload decode via QuantReader::read_tensor. Structural
        // (empty) blocks, I32-typed tensors, and element-count
        // mismatches fail loudly by tensor name.
        for (const auto& [name, dims] : manifest.tensors) {
            auto tit = manifest.tensor_types.find(name);
            if (tit != manifest.tensor_types.end() && tit->second == ArchElemType::I32) {
                return fail(error, "quant arch load: QMN1 tensor '" + name +
                                   "' is I32-typed; QMN1 payloads are F32 only in '" + path + "'");
            }
            const Tensor t = reader.read_tensor(name);
            int64_t elems = 1;
            for (int d = 0; d < 4; ++d) elems *= dims[static_cast<size_t>(d)];
            uint32_t bstart = 0, bcount = 0;
            uint64_t nw_sum = 0;
            if (reader.tensor_blocks(name, bstart, bcount)) {
                for (uint32_t b = bstart; b < bstart + bcount; ++b) {
                    nw_sum += reader.read_block(b).num_weights;
                }
            }
            if (nw_sum == 0 || t.data() == nullptr) {
                return fail(error, "quant arch load: QMN1 tensor '" + name +
                                   "' carries no payload (structural block) in '" + path + "'");
            }
            if (t.numel() != elems) {
                return fail(error, "quant arch load: QMN1 tensor '" + name + "' payload has " +
                                   std::to_string(t.numel()) + " elements, manifest dims imply " +
                                   std::to_string(elems) + " in '" + path + "'");
            }
            std::vector<float> buf(static_cast<size_t>(elems));
            if (elems > 0) std::memcpy(buf.data(), t.data(), static_cast<size_t>(elems) * sizeof(float));
            payloads->f32_tensors[name] = std::move(buf);
            manifest.tensor_types[name] = ArchElemType::F32; // decoded type
        }
        payloads->manifest = manifest;
    }

    out = std::move(manifest);
    return true;
}

} // namespace

bool load_quant_arch_manifest(const std::string& path, FusionFileManifest& out,
                              std::string* error) {
    return load_quant_manifest_impl(path, out, nullptr, error);
}

bool load_quant_arch_file(const std::string& path, QuantArchPayloads& out,
                          std::string* error) {
    QuantArchPayloads payloads;
    FusionFileManifest manifest;
    if (!load_quant_manifest_impl(path, manifest, &payloads, error)) return false;
    payloads.manifest = std::move(manifest);
    out = std::move(payloads);
    return true;
}

std::unordered_map<std::string, FusionExecutorInput> quant_arch_payload_inputs(
    const QuantArchPayloads& payloads) {
    std::unordered_map<std::string, FusionExecutorInput> inputs;
    for (const auto& [name, buf] : payloads.f32_tensors) {
        FusionExecutorInput in;
        in.data = buf.empty() ? nullptr : buf.data();
        in.n_elements = static_cast<int64_t>(buf.size());
        inputs[name] = in;
    }
    for (const auto& [name, buf] : payloads.i32_tensors) {
        FusionExecutorInput in;
        in.idata = buf.empty() ? nullptr : buf.data();
        in.n_elements = static_cast<int64_t>(buf.size());
        inputs[name] = in;
    }
    return inputs;
}

bool load_quant_arch_manifest_from_bytes(const std::vector<uint8_t>& bytes,
                                         FusionFileManifest& out,
                                         std::string* error) {
    const std::string label = "<bytes>";
    if (bytes.size() < sizeof(QuantHeader)) {
        return fail(error, "quant arch load: truncated .quant header in '" + label + "'");
    }
    QuantHeader hdr{};
    std::memcpy(&hdr, bytes.data(), sizeof(QuantHeader));
    if (std::memcmp(hdr.magic, "QUA1", 4) != 0) {
        return fail(error, "quant arch load: bad magic in '" + label + "' (expected QUA1 .quant container)");
    }
    if (hdr.version != kQuantVersion) {
        return fail(error, "quant arch load: unsupported .quant version " +
                           std::to_string(hdr.version) + " in '" + label + "' (expected 1)");
    }
    if ((hdr.flags & QUANT_FLAG_WIRE_SECTION) != 0) {
        return load_wire_section_manifest_from_bytes(bytes, label, out, nullptr, error);
    }
    // QMN1 carrier: the config blob directly follows the fixed header.
    // The tensor-table cross-check needs a mapped file and is skipped on
    // this path (same trust level as the GGUF mock-bytes path).
    if (hdr.config_size == 0 ||
        sizeof(QuantHeader) + static_cast<size_t>(hdr.config_size) > bytes.size()) {
        return fail(error, "quant arch load: missing/truncated '.quant' config section in '" + label +
                           "' (no QMN1 manifest)");
    }
    FusionFileManifest manifest;
    if (!quant_manifest_deserialize(bytes.data() + sizeof(QuantHeader), hdr.config_size, manifest, error)) {
        return false;
    }
    out = std::move(manifest);
    return true;
}

ArchFactoryResult make_arch_model_from_quant_bytes(const std::vector<uint8_t>& bytes) {
    ArchFactoryResult result;
    FusionFileManifest manifest;
    std::string error;
    if (!load_quant_arch_manifest_from_bytes(bytes, manifest, &error)) {
        result.error = error;
        return result;
    }
    const FusionKvValue* arch_kv = manifest.find_kv("general.architecture");
    if (arch_kv == nullptr || arch_kv->kind != FusionKvValue::Kind::kStr || arch_kv->str.empty()) {
        result.error = "quant arch load: missing general.architecture in '<bytes>' manifest config";
        return result;
    }
    const std::optional<QuantArch> arch = arch_from_wire_name(arch_kv->str);
    if (!arch.has_value()) {
        result.error = "quant arch load: unsupported architecture '" + arch_kv->str + "' in '<bytes>'";
        return result;
    }
    return make_arch_model(*arch, manifest);
}

ArchFactoryResult make_arch_model_from_quant(const std::string& path) {
    ArchFactoryResult result;
    FusionFileManifest manifest;
    std::string error;
    // Wire-section files: use the payload (decoded-type) manifest so
    // tensors whose wire types have no ArchElemType mapping (Q4_1,
    // IQ*, ...) still load consistently with dequantized buffers.
    // Manifest-only load remains the loud negative path for them.
    bool loaded = false;
    {
        QuantReader probe(path);
        if (probe.valid() && (probe.header().flags & QUANT_FLAG_WIRE_SECTION) != 0) {
            QuantArchPayloads payloads;
            if (load_quant_arch_file(path, payloads, &error)) {
                manifest = std::move(payloads.manifest);
                loaded = true;
            }
        }
    }
    if (!loaded && !load_quant_arch_manifest(path, manifest, &error)) {
        result.error = error;
        return result;
    }
    const FusionKvValue* arch_kv = manifest.find_kv("general.architecture");
    if (arch_kv == nullptr || arch_kv->kind != FusionKvValue::Kind::kStr || arch_kv->str.empty()) {
        result.error = "quant arch load: missing general.architecture in '" + path +
                       "' manifest config";
        return result;
    }
    const std::optional<QuantArch> arch = arch_from_wire_name(arch_kv->str);
    if (!arch.has_value()) {
        result.error = "quant arch load: unsupported architecture '" + arch_kv->str + "' in '" + path + "'";
        return result;
    }
    return make_arch_model(*arch, manifest);
}

// ---- Universal .quant adapter ----

const char* quant_file_class_name(QuantFileClass cls) {
    switch (cls) {
        case QuantFileClass::kUnknown: return "unknown";
        case QuantFileClass::kInvalid: return "invalid";
        case QuantFileClass::kBareFlat: return "bare-flat";
        case QuantFileClass::kQmn1Manifest: return "qmn1-manifest";
        case QuantFileClass::kQw01Wire: return "qw01-wire";
        case QuantFileClass::kFqm1Envelope: return "fqm1-envelope";
        case QuantFileClass::kMtmdq1: return "mtmdq1-mmproj";
        case QuantFileClass::kHqnt1: return "hqnt1-audio";
    }
    return "unknown";
}

QuantFileClass classify_quant_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return QuantFileClass::kUnknown;
    char magic[4] = {};
    in.read(magic, 4);
    if (!in || std::memcmp(magic, "QUA1", 4) != 0) return QuantFileClass::kUnknown;
    QuantReader reader(path);
    if (!reader.valid()) return QuantFileClass::kInvalid;
    if ((reader.header().flags & QUANT_FLAG_WIRE_SECTION) != 0) return QuantFileClass::kQw01Wire;
    const std::vector<uint8_t> cfg = reader.read_config();
    if (cfg.size() >= 8 && std::memcmp(cfg.data(), "MTMDQ1\0\0", 8) == 0) return QuantFileClass::kMtmdq1;
    if (cfg.size() >= 4 && std::memcmp(cfg.data(), "HQNT", 4) == 0) return QuantFileClass::kHqnt1;
    if (cfg.size() >= 4 && std::memcmp(cfg.data(), "FQM1", 4) == 0) return QuantFileClass::kFqm1Envelope;
    if (cfg.size() >= 4 && std::memcmp(cfg.data(), "QMN1", 4) == 0) return QuantFileClass::kQmn1Manifest;
    if (cfg.empty()) return QuantFileClass::kBareFlat;
    return QuantFileClass::kInvalid;
}

bool load_quant_universal(const std::string& path, QuantUniversalLoad& out,
                          std::string* error) {
    const QuantFileClass cls = classify_quant_file(path);
    out = QuantUniversalLoad{};
    out.cls = cls;
    switch (cls) {
        case QuantFileClass::kQmn1Manifest:
        case QuantFileClass::kQw01Wire:
        case QuantFileClass::kFqm1Envelope: {
            QuantArchPayloads payloads;
            if (!load_quant_arch_file(path, payloads, error)) return false;
            out.payloads = std::move(payloads);
            return true;
        }
        case QuantFileClass::kMtmdq1:
            return fail(error, "quant universal load: '" + path +
                               "' is an MTMDQ1 mmproj .quant (class mtmdq1-mmproj); "
                               "route to the mtmd loader (fusion_mtmd), not the text arch factory");
        case QuantFileClass::kHqnt1:
            return fail(error, "quant universal load: '" + path +
                               "' is an HQNT1 audio .quant (class hqnt1-audio); "
                               "route to the mtmd audio loader (fusion_mtmd), not the text arch factory");
        case QuantFileClass::kBareFlat:
            return fail(error, "quant universal load: '.quant' file '" + path +
                               "' is bare-flat (config_size=0, no QMN1 manifest and no QW01 wire section); "
                               "it stores no arch metadata or tensor dims and cannot boot any consumer");
        case QuantFileClass::kInvalid:
            return fail(error, "quant universal load: invalid .quant header/tables in '" + path +
                               "' (truncated or unsupported section layout)");
        case QuantFileClass::kUnknown:
        default:
            return fail(error, "quant universal load: not a QUA1 .quant file (bad magic or unreadable): '" + path + "'");
    }
}

ArchFactoryResult make_arch_model_from_quant_universal(const std::string& path,
                                                       QuantUniversalLoad* load_out) {
    ArchFactoryResult result;
    QuantUniversalLoad load;
    std::string error;
    if (!load_quant_universal(path, load, &error)) {
        result.error = error;
        if (load_out) *load_out = std::move(load);
        return result;
    }
    FusionFileManifest manifest = load.payloads.manifest;
    const FusionKvValue* arch_kv = manifest.find_kv("general.architecture");
    if (arch_kv == nullptr || arch_kv->kind != FusionKvValue::Kind::kStr || arch_kv->str.empty()) {
        result.error = "quant universal load: missing general.architecture in '" + path + "' manifest";
        if (load_out) *load_out = std::move(load);
        return result;
    }
    const std::optional<QuantArch> arch = arch_from_wire_name(arch_kv->str);
    if (!arch.has_value()) {
        result.error = "quant universal load: unsupported architecture '" + arch_kv->str + "' in '" + path + "'";
        if (load_out) *load_out = std::move(load);
        return result;
    }
    result = make_arch_model(*arch, manifest);
    if (load_out) *load_out = std::move(load);
    return result;
}

} // namespace quant
