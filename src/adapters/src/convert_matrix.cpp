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
            // into the wire section). The streaming requantizer
            // (gguf_to_quant_streaming) remains the explicit PTQ path used
            // by quant_import/quant_ptq tools; it is NOT a container
            // conversion (dequantize+requantize, flat, lossy by design).
            ModelWireFile wire;
            ModelWireIoResult io;
            read_model_wire_file(in, wire, io);
            if (!io.ok) return false;
            write_quant_wire_file(out_quant, wire, io);
            return io.ok;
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
