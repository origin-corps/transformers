// ============================================================================
// convert_matrix.cpp - maximal any->any converter matrix centered on `.quant`
// ============================================================================
#include "adapters/convert_matrix.h"
#include "adapters/safetensors_bridge.h"
#include "adapters/gguf_bridge.h"
#include "adapters/model_wire.h"
#include "adapters/ptq_bridge.h"
#include "adapters/quant_wire.h"
#include "quant/quant_format.h"
#include "quant/transformer.h"
#include "quant/wire_dequant.h"

#include <cstdio>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <fstream>

namespace quant {
namespace adapters {

const char* convert_format_name(ConvertFormat f) {
    switch (f) {
        case ConvertFormat::QUANT: return "quant";
        case ConvertFormat::SAFETENSORS: return "safetensors";
        case ConvertFormat::GGUF: return "gguf";
        case ConvertFormat::RAW_FP32: return "raw_fp32";
        case ConvertFormat::RAW_FP16: return "raw_fp16";
        case ConvertFormat::RAW_FP8_E4M3: return "raw_fp8_e4m3";
        case ConvertFormat::RAW_FP8_E5M2: return "raw_fp8_e5m2";
        default: return "unknown";
    }
}

static bool ends_with(const std::string& s, const std::string& suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

ConvertFormat detect_input_format(const std::string& path) {
    // delegate magic + extension to adapter_core::detect_format
    switch (detect_format(path)) {
        case ExternalFormat::Quant: return ConvertFormat::QUANT;
        case ExternalFormat::SAFETENSORS: return ConvertFormat::SAFETENSORS;
        case ExternalFormat::GGUF: return ConvertFormat::GGUF;
        case ExternalFormat::RAW_FP32: return ConvertFormat::RAW_FP32;
        case ExternalFormat::RAW_FP16: return ConvertFormat::RAW_FP16;
        case ExternalFormat::RAW_FP8_E4M3: return ConvertFormat::RAW_FP8_E4M3;
        case ExternalFormat::RAW_FP8_E5M2: return ConvertFormat::RAW_FP8_E5M2;
        default: break;
    }
    // honest extension fallback
    if (ends_with(path, ".quant")) return ConvertFormat::QUANT;
    if (ends_with(path, ".safetensors")) return ConvertFormat::SAFETENSORS;
    if (ends_with(path, ".gguf")) return ConvertFormat::GGUF;
    return ConvertFormat::UNKNOWN;
}

ConvertFormat detect_output_format(const std::string& path) {
    if (ends_with(path, ".quant")) return ConvertFormat::QUANT;
    if (ends_with(path, ".safetensors")) return ConvertFormat::SAFETENSORS;
    if (ends_with(path, ".gguf")) return ConvertFormat::GGUF;
    return ConvertFormat::UNKNOWN;
}

// ---- `.quant` -> safetensors (F32, flat) ----
bool quant_to_safetensors(const std::string& in, const std::string& out, bool verbose) {
    (void)verbose;
    // Wire-carrying .quant: dequantize wire tensors explicitly. Unsupported
    // wire types FAIL LOUD (named tensor+type), never zero-filled.
    if (quant_file_has_wire_section(in)) {
        ModelWireFile wire;
        ModelWireIoResult io;
        read_model_wire_file(in, wire, io);
        if (!io.ok) return false;
        std::string json = "{";
        std::vector<std::vector<float>> blobs;
        size_t off = 0;
        for (size_t i = 0; i < wire.tensors.size(); ++i) {
            const ModelWireTensor& t = wire.tensors[i];
            const auto elems = t.element_count();
            std::vector<float> f32;
            std::vector<int32_t> i32;
            bool is_i32 = false;
            std::string err;
            const bool ok = elems.has_value() &&
                            dequantize_wire_tensor(t.data_type, *elems, t.bytes.data(),
                                                   t.bytes.size(), f32, i32, is_i32, err);
            if (!ok || is_i32) {
                std::fprintf(stderr,
                             "quant_to_safetensors: tensor '%s' (wire type %u '%s') cannot "
                             "be exported as F32 safetensors: %s\n",
                             t.name.c_str(), t.data_type,
                             quant::wire_tensor_type_name(t.data_type),
                             ok ? "I32 wire tensors are not F32-exportable" : err.c_str());
                return false;
            }
            size_t bytes = f32.size() * 4, a = off;
            off += bytes;
            std::string esc;
            for (char c : t.name) { if (c == '"' || c == '\\') esc.push_back('\\'); esc.push_back(c); }
            if (i) json += ",";
            json += "\"" + esc + "\":{\"dtype\":\"F32\",\"shape\":[" +
                    std::to_string(f32.size()) + "],\"data_offsets\":[" +
                    std::to_string(a) + "," + std::to_string(off) + "]}";
            blobs.push_back(std::move(f32));
        }
        json += "}";
        std::ofstream o(out, std::ios::binary);
        if (!o) return false;
        uint64_t hlen = json.size();
        o.write((const char*)&hlen, 8);
        o.write(json.data(), (std::streamsize)json.size());
        for (auto& b : blobs) if (!b.empty()) o.write((const char*)b.data(), (std::streamsize)(b.size() * 4));
        return (bool)o;
    }
    quant::QuantReader r(in);
    // NB: match the verified standalone `.quant`->safetensors tool - it does NOT
    // require QuantReader::valid(); a fail-closed-but-readable QUA1 still reads.
    std::vector<std::string> names = r.tensor_names();
    std::string json = "{";
    std::vector<std::vector<float>> blobs;
    size_t off = 0;
    for (size_t i = 0; i < names.size(); ++i) {
        quant::Tensor t = r.read_tensor(names[i]);
        size_t n = (size_t)(t.numel() > 0 ? t.numel() : 0);
        std::vector<float> f(n, 0.0f);
        if (t.data() && n) std::memcpy(f.data(), t.data(), n * sizeof(float));
        size_t bytes = n * 4, a = off; off += bytes;
        std::string esc;
        for (char c : names[i]) { if (c == '"' || c == '\\') esc.push_back('\\'); esc.push_back(c); }
        // JSON-escape control chars minimally (names in practice are printable)
        if (i) json += ",";
        json += "\"" + esc + "\":{\"dtype\":\"F32\",\"shape\":[" + std::to_string(n) +
                "],\"data_offsets\":[" + std::to_string(a) + "," + std::to_string(off) + "]}";
        blobs.push_back(std::move(f));
    }
    json += "}";
    std::ofstream o(out, std::ios::binary);
    if (!o) return false;
    uint64_t hlen = json.size();
    o.write((const char*)&hlen, 8);
    o.write(json.data(), (std::streamsize)json.size());
    for (auto& b : blobs) if (!b.empty()) o.write((const char*)b.data(), (std::streamsize)(b.size() * 4));
    return (bool)o;
}

// ---- `.quant` -> minimal GGUF v3 (F32, flat 1-D, no KV) ----
static void put_u32(std::ofstream& o, uint32_t v) { o.write((const char*)&v, 4); }
static void put_u64(std::ofstream& o, uint64_t v) { o.write((const char*)&v, 8); }

bool quant_to_gguf(const std::string& in, const std::string& out, bool verbose) {
    (void)verbose;
    // Wire-carrying .quant: lossless path through ModelWireFile (all
    // metadata + tensor bytes/types preserved into the GGUF bridge file).
    if (quant_file_has_wire_section(in)) {
        ModelWireFile wire;
        ModelWireIoResult io;
        read_model_wire_file(in, wire, io);
        if (!io.ok) return false;
        write_model_wire_file(out, wire, io);
        return io.ok;
    }
    // Legacy native .quant (no wire section): minimal F32 GGUF below.
    quant::QuantReader r(in);
    std::vector<std::string> names = r.tensor_names();
    struct Rec { std::string name; std::vector<float> data; };
    std::vector<Rec> recs;
    for (auto& nm : names) {
        quant::Tensor t = r.read_tensor(nm);
        size_t n = (size_t)(t.numel() > 0 ? t.numel() : 0);
        Rec rec; rec.name = nm; rec.data.assign(n, 0.0f);
        if (t.data() && n) std::memcpy(rec.data.data(), t.data(), n * 4);
        recs.push_back(std::move(rec));
    }
    std::ofstream o(out, std::ios::binary);
    if (!o) return false;
    o.write("GGUF", 4);
    put_u32(o, 3);                       // GGUF v3
    put_u64(o, recs.size());             // tensor_count
    put_u64(o, 0);                       // kv_count (no metadata synthesized)
    size_t align = 32, info_size = 0;
    for (auto& r2 : recs) info_size += 8 + r2.name.size() + 4 + 8 + 4 + 8;   // name + n_dims + dim + type + offset
    size_t data_start = 4 + 4 + 8 + 8 + info_size;
    size_t pad = (align - (data_start % align)) % align; data_start += pad;
    size_t off = 0;
    for (auto& r2 : recs) {
        put_u64(o, r2.name.size()); o.write(r2.name.data(), (std::streamsize)r2.name.size());
        put_u32(o, 1); put_u64(o, r2.data.size()); put_u32(o, 0); put_u64(o, off);   // 1-D, F32=0
        size_t bytes = r2.data.size() * 4; off += bytes + (align - (bytes % align)) % align;
    }
    for (size_t k = 0; k < pad; ++k) o.put(0);
    for (size_t i = 0; i < recs.size(); ++i) {
        if (!recs[i].data.empty()) o.write((const char*)recs[i].data.data(), (std::streamsize)(recs[i].data.size() * 4));
        size_t bytes = recs[i].data.size() * 4;
        for (size_t k = 0; k < (align - (bytes % align)) % align; ++k) o.put(0);
    }
    return (bool)o;
}

// ---- GGUF -> wire `.quant` (streaming, bounded RAM) ----
// Lossless container conversion with peak RAM ~ metadata + tensor
// headers + one 1MiB copy chunk: tensor payloads are seek-copied from
// the source file into (a) the native F32 mirror blocks and (b) the
// wire section, never retained whole. Mirrors the format produced by
// write_quant_wire_file (QUA1 + config + tables + blocks + QW01
// section + QWFE footer) minus dense aliases (qwen35 wire names are
// consumed directly by Qwen35Engine); F32 tensors mirror as Q_32
// chunks exactly like the in-memory writer.
namespace {
struct StreamTensorHdr {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t data_type = 0;
    uint64_t offset = 0;
    uint64_t nbytes = 0;
    uint64_t numel = 1;
};
bool rd_exact(std::ifstream& f, void* dst, size_t n) { return n == 0 || (bool)f.read((char*)dst, (std::streamsize)n); }
template <typename T> bool rd_val(std::ifstream& f, T& v) { return rd_exact(f, &v, sizeof(T)); }
bool rd_str(std::ifstream& f, std::string& out) {
    uint64_t n = 0;
    if (!rd_val(f, n) || n > (8ull << 30)) return false;
    out.assign((size_t)n, '\0');
    return n == 0 || rd_exact(f, out.data(), (size_t)n);
}
bool wire_value_skip(std::ifstream& f, uint32_t type, ModelWireValue& val, int depth = 0) {
    using T = ModelWireValueType;
    if (depth > 4) return false;
    val = ModelWireValue{};
    val.type = (T)type;
    switch ((T)type) {
        case T::UInt8: { uint8_t v; if (!rd_val(f, v)) return false; val.unsigned_value = v; return true; }
        case T::Int8: { int8_t v; if (!rd_val(f, v)) return false; val.signed_value = v; return true; }
        case T::UInt16: { uint16_t v; if (!rd_val(f, v)) return false; val.unsigned_value = v; return true; }
        case T::Int16: { uint16_t v; if (!rd_val(f, v)) return false; val.signed_value = (int16_t)v; return true; }
        case T::UInt32: { uint32_t v; if (!rd_val(f, v)) return false; val.unsigned_value = v; return true; }
        case T::Int32: { int32_t v; if (!rd_val(f, v)) return false; val.signed_value = v; return true; }
        case T::Float32: { float v; if (!rd_val(f, v)) return false; val.float_value = v; return true; }
        case T::Bool: { uint8_t v; if (!rd_val(f, v)) return false; val.bool_value = v != 0; return true; }
        case T::String: return rd_str(f, val.string_value);
        case T::UInt64: { uint64_t v; if (!rd_val(f, v)) return false; val.unsigned_value = v; return true; }
        case T::Int64: { int64_t v; if (!rd_val(f, v)) return false; val.signed_value = v; return true; }
        case T::Float64: { double v; if (!rd_val(f, v)) return false; val.float_value = v; return true; }
        case T::Array: {
            uint32_t et = 0; uint64_t n = 0;
            if (!rd_val(f, et) || !rd_val(f, n)) return false;
            val.element_type = (T)et;
            val.array_value.reserve((size_t)std::min<uint64_t>(n, 1u << 20));
            for (uint64_t i = 0; i < n; ++i) {
                ModelWireValue e;
                if (!wire_value_skip(f, et, e, depth + 1)) return false;
                if (e.type != val.element_type) e.type = val.element_type;
                val.array_value.push_back(std::move(e));
            }
            return true;
        }
    }
    return false;
}
bool copy_range(std::ifstream& in, uint64_t src_off, uint64_t nbytes, std::ofstream& out) {
    in.clear();
    in.seekg((std::streamoff)src_off, std::ios::beg);
    if (!in) return false;
    std::vector<char> buf(1u << 20);
    uint64_t left = nbytes;
    while (left > 0) {
        const size_t chunk = (size_t)std::min<uint64_t>(left, buf.size());
        if (!in.read(buf.data(), (std::streamsize)chunk)) return false;
        if (!out.write(buf.data(), (std::streamsize)chunk)) return false;
        left -= chunk;
    }
    return true;
}
bool sw_put_u32(std::ofstream& o, uint32_t v) { return (bool)o.write((const char*)&v, 4); }
bool sw_put_u64(std::ofstream& o, uint64_t v) { return (bool)o.write((const char*)&v, 8); }
bool sw_put_u16(std::ofstream& o, uint16_t v) { return (bool)o.write((const char*)&v, 2); }
bool sw_put_str(std::ofstream& o, const std::string& s) {
    return sw_put_u64(o, (uint64_t)s.size()) && (s.empty() || (bool)o.write(s.data(), (std::streamsize)s.size()));
}
bool value_to_stream(ModelWireValue& v, std::ofstream& o) {
    using T = ModelWireValueType;
    switch (v.type) {
        case T::UInt8: { uint8_t x = (uint8_t)v.unsigned_value; return (bool)o.write((const char*)&x, 1); }
        case T::Int8: { int8_t x = (int8_t)v.signed_value; return (bool)o.write((const char*)&x, 1); }
        case T::UInt16: return sw_put_u16(o, (uint16_t)v.unsigned_value);
        case T::Int16: return sw_put_u16(o, (uint16_t)(int16_t)v.signed_value);
        case T::UInt32: return sw_put_u32(o, (uint32_t)v.unsigned_value);
        case T::Int32: return sw_put_u32(o, (uint32_t)(int32_t)v.signed_value);
        case T::Float32: { float x = (float)v.float_value; return (bool)o.write((const char*)&x, 4); }
        case T::Bool: { uint8_t x = v.bool_value ? 1 : 0; return (bool)o.write((const char*)&x, 1); }
        case T::String: return sw_put_str(o, v.string_value);
        case T::UInt64: return sw_put_u64(o, v.unsigned_value);
        case T::Int64: return sw_put_u64(o, (uint64_t)v.signed_value);
        case T::Float64: { double x = v.float_value; return (bool)o.write((const char*)&x, 8); }
        case T::Array: {
            if (!sw_put_u32(o, (uint32_t)v.element_type) || !sw_put_u64(o, (uint64_t)v.array_value.size())) return false;
            for (auto& e : v.array_value) if (!value_to_stream(e, o)) return false;
            return true;
        }
    }
    return false;
}
} // namespace

static bool gguf_to_quant_wire_streaming(const std::string& in_path, const std::string& out_path) {
    std::ifstream in(in_path, std::ios::binary | std::ios::ate);
    if (!in) return false;
    const std::streamoff file_size = in.tellg();
    if (file_size < 24) return false;
    const uint64_t total = (uint64_t)file_size;
    in.seekg(0, std::ios::beg);
    char magic[4] = {};
    if (!rd_exact(in, magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) return false;
    uint32_t version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!rd_val(in, version) || !rd_val(in, n_tensors) || !rd_val(in, n_kv)) return false;
    if (version != 2 && version != 3) return false;
    std::vector<std::pair<std::string, ModelWireValue>> meta;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vt = 0;
        if (!rd_str(in, key) || !rd_val(in, vt)) return false;
        ModelWireValue v;
        if (!wire_value_skip(in, vt, v)) return false;
        meta.emplace_back(std::move(key), std::move(v));
    }
    uint32_t alignment = 32;
    for (auto& kv : meta) {
        if (kv.first == "general.alignment" && kv.second.type == ModelWireValueType::UInt32) {
            alignment = (uint32_t)kv.second.unsigned_value;
            if (alignment == 0) alignment = 32;
        }
    }
    std::vector<StreamTensorHdr> hdrs;
    hdrs.reserve((size_t)n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        StreamTensorHdr h;
        uint32_t nd = 0;
        if (!rd_str(in, h.name) || !rd_val(in, nd) || nd > 4) return false;
        h.dims.resize(nd);
        h.numel = 1;
        for (uint32_t d = 0; d < nd; ++d) { if (!rd_val(in, h.dims[d])) return false; h.numel *= h.dims[d]; }
        if (!rd_val(in, h.data_type) || !rd_val(in, h.offset)) return false;
        hdrs.push_back(std::move(h));
    }
    const uint64_t after = (uint64_t)in.tellg();
    const uint64_t data_start = (after + alignment - 1) / alignment * alignment;
    if (data_start > total) return false;
    for (size_t i = 0; i < hdrs.size(); ++i) {
        auto& h = hdrs[i];
        uint64_t begin = data_start + h.offset;
        if (begin > total) return false;
        uint64_t end = total;
        for (auto& o : hdrs) if (o.offset > h.offset) end = std::min(end, data_start + o.offset);
        uint64_t exact = 0;
        if (quant::wire_tensor_expected_bytes(h.data_type, h.numel, exact)) {
            if (exact > total - begin) return false;
            end = begin + exact;
        }
        h.nbytes = end - begin;
    }

    // Native mirror plan: F32 tensors only, Q_32 chunks of 32768 weights.
    struct MirrorPlan { uint32_t start = 0, count = 0; };
    std::vector<MirrorPlan> plans(hdrs.size());
    uint32_t next_block = 0;
    uint64_t mirror_bytes = 0;
    for (size_t i = 0; i < hdrs.size(); ++i) {
        auto& h = hdrs[i];
        if (h.data_type == 0 && h.nbytes % 4 == 0 && h.nbytes > 0) {
            uint64_t nw = h.nbytes / 4;
            uint32_t cnt = (uint32_t)((nw + 32767) / 32768);
            plans[i] = {next_block, cnt};
            next_block += cnt;
            mirror_bytes += h.nbytes + (uint64_t)cnt * 12;
        }
    }
    const uint32_t n_fmt = next_block;
    const uint64_t fmt_bytes = 4 + (uint64_t)n_fmt * 9;
    uint64_t tensor_table_bytes = 4;
    for (auto& h : hdrs) tensor_table_bytes += 2 + h.name.size() + 8;
    const uint64_t section_offset = sizeof(QuantHeader) + sizeof(TransformerConfig) + fmt_bytes + tensor_table_bytes + mirror_bytes;

    std::ofstream out(out_path, std::ios::binary);
    if (!out) return false;
    auto fail = [&]() { out.close(); std::remove(out_path.c_str()); return false; };
    QuantHeader hdr{};
    std::memcpy(hdr.magic, "QUA1", 4);
    hdr.version = 1;
    hdr.flags = QUANT_FLAG_WIRE_SECTION;
    hdr.config_size = (uint32_t)sizeof(TransformerConfig);
    TransformerConfig cfg{};
    // Minimal config: wire readers key off the wire section; keep zeros
    // except sizes derivable from metadata (general.architecture path in
    // wire_config_blob is not reused here to stay streaming).
    if (!out.write((const char*)&hdr, sizeof(hdr))) return fail();
    if (!out.write((const char*)&cfg, sizeof(cfg))) return fail();
    if (!sw_put_u32(out, n_fmt)) return fail();
    for (uint32_t b = 0; b < n_fmt; ++b) {
        FormatBlockEntry fe{};
        fe.block_id = b;
        fe.format = (uint8_t)Format::Q_32;
        fe.cb_bytes = 0;
        if (!out.write((const char*)&fe, sizeof(fe))) return fail();
    }
    if (!sw_put_u32(out, (uint32_t)hdrs.size())) return fail();
    for (size_t i = 0; i < hdrs.size(); ++i) {
        auto& h = hdrs[i];
        if (!sw_put_u16(out, (uint16_t)h.name.size())) return fail();
        if (!h.name.empty() && !out.write(h.name.data(), (std::streamsize)h.name.size())) return fail();
        if (!sw_put_u32(out, plans[i].start) || !sw_put_u32(out, plans[i].count)) return fail();
    }
    // Mirror blocks: F32 tensors in order, 32768-weight Q_32 chunks.
    for (size_t i = 0; i < hdrs.size(); ++i) {
        auto& h = hdrs[i];
        if (plans[i].count == 0) continue;
        const uint64_t begin = data_start + h.offset;
        const uint64_t nw = h.nbytes / 4;
        for (uint64_t off = 0; off < nw; off += 32768) {
            const uint64_t chunk = std::min<uint64_t>(32768, nw - off);
            if (!sw_put_u32(out, (uint32_t)chunk) || !sw_put_u32(out, 0) ||
                !sw_put_u32(out, (uint32_t)(chunk * 4))) return fail();
            if (!copy_range(in, begin + off * 4, chunk * 4, out)) return fail();
        }
    }
    // Wire section (QW01): header + metadata + tensor headers/payloads,
    // streamed. Section size computed for the footer.
    const uint64_t section_begin = section_offset;
    uint64_t section_len = 4 + 4 + 4 + 4 + 8 + 8;
    for (auto& kv : meta) {
        section_len += 8 + kv.first.size() + 4;
        // value size re-derived by serialize length: count via a scratch
        // stream is wasteful; compute scalar sizes directly.
        const auto& v = kv.second;
        switch (v.type) {
            case ModelWireValueType::UInt8: case ModelWireValueType::Int8: case ModelWireValueType::Bool: section_len += 1; break;
            case ModelWireValueType::UInt16: case ModelWireValueType::Int16: section_len += 2; break;
            case ModelWireValueType::UInt32: case ModelWireValueType::Int32: case ModelWireValueType::Float32: section_len += 4; break;
            case ModelWireValueType::UInt64: case ModelWireValueType::Int64: case ModelWireValueType::Float64: section_len += 8; break;
            case ModelWireValueType::String: section_len += 8 + v.string_value.size(); break;
            case ModelWireValueType::Array: {
                section_len += 12;
                for (auto& e : v.array_value) {
                    switch (e.type) {
                        case ModelWireValueType::UInt8: case ModelWireValueType::Int8: case ModelWireValueType::Bool: section_len += 1; break;
                        case ModelWireValueType::UInt16: case ModelWireValueType::Int16: section_len += 2; break;
                        case ModelWireValueType::UInt32: case ModelWireValueType::Int32: case ModelWireValueType::Float32: section_len += 4; break;
                        case ModelWireValueType::UInt64: case ModelWireValueType::Int64: case ModelWireValueType::Float64: section_len += 8; break;
                        case ModelWireValueType::String: section_len += 8 + e.string_value.size(); break;
                        default: return fail();
                    }
                }
                break;
            }
        }
    }
    for (auto& h : hdrs) section_len += 8 + h.name.size() + 4 + (uint64_t)h.dims.size() * 8 + 4 + 8 + h.nbytes;
    const char sec_magic[4] = {'Q', 'W', '0', '1'};
    if (!out.write(sec_magic, 4)) return fail();
    if (!sw_put_u32(out, 1) || !sw_put_u32(out, version) || !sw_put_u32(out, alignment)) return fail();
    if (!sw_put_u64(out, (uint64_t)meta.size()) || !sw_put_u64(out, (uint64_t)hdrs.size())) return fail();
    for (auto& kv : meta) {
        if (!sw_put_str(out, kv.first) || !sw_put_u32(out, (uint32_t)kv.second.type)) return fail();
        if (!value_to_stream(kv.second, out)) return fail();
    }
    for (auto& h : hdrs) {
        if (!sw_put_str(out, h.name) || !sw_put_u32(out, (uint32_t)h.dims.size())) return fail();
        for (uint64_t d : h.dims) if (!sw_put_u64(out, d)) return fail();
        if (!sw_put_u32(out, h.data_type) || !sw_put_u64(out, h.nbytes)) return fail();
        if (!copy_range(in, data_start + h.offset, h.nbytes, out)) return fail();
    }
    if (!out.write("QWFE", 4)) return fail();
    if (!sw_put_u64(out, section_begin) || !sw_put_u64(out, section_len)) return fail();
    out.flush();
    return (bool)out;
}

// ---- any -> `.quant` ----
bool any_to_quant(const std::string& in, const std::string& out_quant, const ConvertOptions& opt) {
    BridgeConfig cfg = opt.bridge;
    cfg.output_path = out_quant;
    cfg.verbose = opt.verbose || cfg.verbose;
    ConvertFormat fmt = detect_input_format(in);
    switch (fmt) {
        case ConvertFormat::SAFETENSORS: return safetensors_to_quant(in, cfg);
        case ConvertFormat::GGUF: {
            // Lossless container conversion (bitwise tensors + all metadata
            // into the wire section), streamed with bounded RAM (peak ~
            // metadata + one copy chunk) so multi-GB GGUFs convert on
            // small hosts. The streaming requantizer
            // (gguf_to_quant_streaming) remains the explicit PTQ path used
            // by quant_import/quant_ptq tools; it is NOT a container
            // conversion (dequantize+requantize, flat, lossy by design).
            return gguf_to_quant_wire_streaming(in, out_quant);
        }
        case ConvertFormat::QUANT: return ptq_requant_quant(in, cfg);
        case ConvertFormat::RAW_FP32: return ptq_raw(in, ExternalFormat::RAW_FP32, cfg);
        case ConvertFormat::RAW_FP16: return ptq_raw(in, ExternalFormat::RAW_FP16, cfg);
        case ConvertFormat::RAW_FP8_E4M3: return ptq_raw(in, ExternalFormat::RAW_FP8_E4M3, cfg);
        case ConvertFormat::RAW_FP8_E5M2: return ptq_raw(in, ExternalFormat::RAW_FP8_E5M2, cfg);
        default: return false;   // honest: unknown input format
    }
}

// ---- any -> any (via `.quant` hub) ----
bool convert_any_to_any(const std::string& in, const std::string& out, const ConvertOptions& opt) {
    ConvertFormat ofmt = detect_output_format(out);
    if (ofmt == ConvertFormat::UNKNOWN) return false;          // honest: unknown output
    ConvertFormat ifmt = detect_input_format(in);
    if (ifmt == ConvertFormat::UNKNOWN) return false;          // honest: unknown input

    if (ofmt == ConvertFormat::QUANT) return any_to_quant(in, out, opt);

    // `.quant` -> any: read `.quant` DIRECTLY (no extra re-quant layer).
    if (ifmt == ConvertFormat::QUANT) {
        if (ofmt == ConvertFormat::SAFETENSORS) return quant_to_safetensors(in, out, opt.verbose);
        if (ofmt == ConvertFormat::GGUF) return quant_to_gguf(in, out, opt.verbose);
    }

    // any(non-`.quant`) -> any(non-`.quant`): produce `.quant` hub, then write target.
    std::string hub = opt.hub_tmp_path;
    if (hub.empty()) hub = out + ".hub.quant";
    bool ok = any_to_quant(in, hub, opt);
    if (!ok) { std::remove(hub.c_str()); return false; }
    bool done = false;
    if (ofmt == ConvertFormat::SAFETENSORS) done = quant_to_safetensors(hub, out, opt.verbose);
    else if (ofmt == ConvertFormat::GGUF) done = quant_to_gguf(hub, out, opt.verbose);
    if (opt.hub_tmp_path.empty()) std::remove(hub.c_str());
    return done;
}

bool safetensors_to_gguf(const std::string& in, const std::string& out, const ConvertOptions& opt) {
    ConvertFormat f = detect_input_format(in);
    if (f != ConvertFormat::SAFETENSORS) return false;
    ConvertOptions o = opt; o.hub_tmp_path.clear();
    return convert_any_to_any(in, out, o);
}
bool gguf_to_safetensors(const std::string& in, const std::string& out, const ConvertOptions& opt) {
    ConvertFormat f = detect_input_format(in);
    if (f != ConvertFormat::GGUF) return false;
    ConvertOptions o = opt; o.hub_tmp_path.clear();
    return convert_any_to_any(in, out, o);
}

} // namespace adapters
} // namespace quant
