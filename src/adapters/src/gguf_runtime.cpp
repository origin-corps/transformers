// gguf_runtime.cpp - direct runtime GGUF loading for DenseModel.
//
// Design (DEFECTS I-4): .quant stays the native trained/served format;
// GGUF becomes a first-class runtime input (plug-and-play, no conversion
// step, no extra disk). This loader parses GGUF v2/v3 metadata + tensor
// infos itself (for config + supported-type gating), reuses the existing
// gguf_bridge dequantizer for tensor data, maps llama-arch names onto
// DenseModel's strict layout, and strict-assigns via
// DenseModel::load_weights_from_map. Unsupported GGML types fail loud
// here instead of loading the bridge's zeroed placeholder tensors.
// I-5 (2026-12-11) extended the dequantizer set with Q4_K/Q5_K/Q8_K and
// the IQ family (IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ4_NL/
// IQ4_XS), ported from llama.cpp ggml-quants.c.

#include "adapters/gguf_runtime.h"
#include "adapters/gguf_bridge.h"

#include <cstdio>
#include <cstring>
#include <map>
#include <unordered_map>
#include <utility>
#include <vector>

namespace quant {
namespace adapters {
namespace {

struct GgufMeta {
    std::map<std::string, std::string> strings;
    std::map<std::string, int64_t> ints;
    std::map<std::string, uint64_t> uints;
    std::map<std::string, double> floats;
};

struct GgufTensorInfo {
    uint32_t type = 0;
    std::vector<uint64_t> dims;
    uint64_t numel = 1;
};

bool read_exact(FILE* f, void* dst, size_t n) {
    return n == 0 || std::fread(dst, 1, n, f) == n;
}

template <typename T>
bool read_scalar(FILE* f, T& v) {
    return read_exact(f, &v, sizeof(T));
}

bool read_gguf_string(FILE* f, uint32_t version, std::string& out) {
    uint64_t len = 0;
    if (version >= 3) {
        if (!read_scalar(f, len)) return false;
    } else {
        uint32_t len32 = 0;
        if (!read_scalar(f, len32)) return false;
        len = len32;
    }
    if (len > (64ull << 20)) return false;  // sanity cap
    out.assign((size_t)len, '\0');
    return len == 0 || read_exact(f, out.data(), (size_t)len);
}

// GGUF value type ids.
enum : uint32_t {
    kU8 = 0, kI8 = 1, kU16 = 2, kI16 = 3, kU32 = 4, kI32 = 5,
    kF32 = 6, kBool = 7, kString = 8, kArray = 9, kU64 = 10, kI64 = 11, kF64 = 12,
};

bool skip_value(FILE* f, uint32_t version, uint32_t type, int depth = 0) {
    if (depth > 4) return false;
    switch (type) {
        case kU8: case kI8: case kBool: { uint8_t v; return read_scalar(f, v); }
        case kU16: case kI16: { uint16_t v; return read_scalar(f, v); }
        case kU32: case kI32: case kF32: { uint32_t v; return read_scalar(f, v); }
        case kU64: case kI64: case kF64: { uint64_t v; return read_scalar(f, v); }
        case kString: { std::string s; return read_gguf_string(f, version, s); }
        case kArray: {
            uint32_t elem = 0;
            uint64_t len = 0;
            if (!read_scalar(f, elem) || !read_scalar(f, len)) return false;
            for (uint64_t i = 0; i < len; ++i)
                if (!skip_value(f, version, elem, depth + 1)) return false;
            return true;
        }
        default: return false;
    }
}

bool parse_gguf_header(const std::string& path, GgufMeta& meta,
                       std::map<std::string, GgufTensorInfo>& infos,
                       std::string& err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open: " + path; return false; }
    auto fail = [&](const std::string& m) { err = m; std::fclose(f); return false; };

    char magic[4] = {0, 0, 0, 0};
    uint32_t version = 0;
    uint64_t tensor_count = 0, kv_count = 0;
    if (!read_exact(f, magic, 4) || !read_scalar(f, version) ||
        !read_scalar(f, tensor_count) || !read_scalar(f, kv_count))
        return fail("truncated GGUF header: " + path);
    if (std::memcmp(magic, "GGUF", 4) != 0)
        return fail("not a GGUF file (bad magic): " + path);
    if (version < 2 || version > 3)
        return fail("unsupported GGUF version " + std::to_string(version) +
                    " (v2/v3 supported)");

    for (uint64_t i = 0; i < kv_count; ++i) {
        std::string key;
        uint32_t type = 0;
        if (!read_gguf_string(f, version, key) || !read_scalar(f, type))
            return fail("truncated GGUF metadata");
        switch (type) {
            case kU8: { uint8_t v; if (!read_scalar(f, v)) return fail("truncated metadata"); meta.ints[key] = v; break; }
            case kI8: { int8_t v; if (!read_scalar(f, v)) return fail("truncated metadata"); meta.ints[key] = v; break; }
            case kU16: { uint16_t v; if (!read_scalar(f, v)) return fail("truncated metadata"); meta.ints[key] = v; break; }
            case kI16: { int16_t v; if (!read_scalar(f, v)) return fail("truncated metadata"); meta.ints[key] = v; break; }
            case kU32: { uint32_t v; if (!read_scalar(f, v)) return fail("truncated metadata"); meta.uints[key] = v; meta.ints[key] = (int64_t)v; break; }
            case kI32: { int32_t v; if (!read_scalar(f, v)) return fail("truncated metadata"); meta.ints[key] = v; break; }
            case kF32: { float v; if (!read_scalar(f, v)) return fail("truncated metadata"); meta.floats[key] = v; break; }
            case kBool: { uint8_t v; if (!read_scalar(f, v)) return fail("truncated metadata"); meta.ints[key] = v; break; }
            case kString: { std::string v; if (!read_gguf_string(f, version, v)) return fail("truncated metadata"); meta.strings[key] = v; break; }
            case kU64: { uint64_t v; if (!read_scalar(f, v)) return fail("truncated metadata"); meta.uints[key] = v; meta.ints[key] = (int64_t)v; break; }
            case kI64: { int64_t v; if (!read_scalar(f, v)) return fail("truncated metadata"); meta.ints[key] = v; break; }
            case kF64: { double v; if (!read_scalar(f, v)) return fail("truncated metadata"); meta.floats[key] = v; break; }
            case kArray: {
                uint32_t elem = 0;
                uint64_t len = 0;
                if (!read_scalar(f, elem) || !read_scalar(f, len))
                    return fail("truncated metadata array");
                meta.uints[key + "#len"] = len;
                for (uint64_t a = 0; a < len; ++a)
                    if (!skip_value(f, version, elem, 1)) return fail("truncated metadata array");
                break;
            }
            default:
                return fail("unknown GGUF metadata type " + std::to_string(type));
        }
    }

    for (uint64_t i = 0; i < tensor_count; ++i) {
        std::string name;
        uint32_t n_dims = 0, type = 0;
        uint64_t offset = 0;
        if (!read_gguf_string(f, version, name) || !read_scalar(f, n_dims))
            return fail("truncated GGUF tensor info");
        GgufTensorInfo info;
        info.numel = 1;
        for (uint32_t d = 0; d < n_dims; ++d) {
            uint64_t dim = 0;
            if (!read_scalar(f, dim)) return fail("truncated GGUF tensor info");
            info.dims.push_back(dim);
            info.numel *= dim;
        }
        if (!read_scalar(f, type) || !read_scalar(f, offset))
            return fail("truncated GGUF tensor info");
        info.type = type;
        infos[name] = info;
    }
    std::fclose(f);
    return true;
}

bool ggml_type_supported(uint32_t t) {
    // Exactly the gguf_bridge dequantizer set (I-5 extended 2026-12-11 with
    // Q4_K/Q5_K/Q8_K and the IQ family; layouts ported from llama.cpp).
    switch (t) {
        case 0: case 1: case 2: case 3: case 6: case 7:
        case 8: case 9: case 10: case 12: case 13: case 14: case 15:
        case 16: case 17: case 18: case 19: case 20: case 21: case 22:
        case 23: case 29: case 42:
            return true;
        default:
            return false;
    }
}

const char* ggml_type_name(uint32_t t) {
    switch (t) {
        case 0: return "F32"; case 1: return "F16"; case 2: return "Q4_0";
        case 3: return "Q4_1"; case 6: return "Q5_0"; case 7: return "Q5_1";
        case 8: return "Q8_0"; case 9: return "Q8_1"; case 10: return "Q2_K";
        case 12: return "Q4_K"; case 13: return "Q5_K"; case 14: return "Q6_K";
        case 15: return "Q8_K"; case 16: return "IQ2_XXS"; case 17: return "IQ2_XS";
        case 18: return "IQ3_XXS"; case 19: return "IQ1_S"; case 20: return "IQ4_NL";
        case 21: return "IQ3_S"; case 22: return "IQ2_S"; case 23: return "IQ4_XS";
        case 29: return "IQ1_M"; case 42: return "Q2_0";
        default: return "unknown";
    }
}

}  // namespace

bool model_file_is_gguf(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    char magic[4] = {0, 0, 0, 0};
    const bool ok = std::fread(magic, 1, 4, f) == 4 &&
                    std::memcmp(magic, "GGUF", 4) == 0;
    std::fclose(f);
    return ok;
}

bool load_dense_from_gguf(const std::string& path, quant::DenseModel& out,
                          std::string& err) {
    err.clear();
    GgufMeta meta;
    std::map<std::string, GgufTensorInfo> infos;
    if (!parse_gguf_header(path, meta, infos, err)) return false;

    auto get_str = [&](const char* k) -> std::string {
        auto it = meta.strings.find(k);
        return it == meta.strings.end() ? std::string() : it->second;
    };
    auto get_i64 = [&](const char* k, int64_t def) -> int64_t {
        auto it = meta.ints.find(k);
        return it == meta.ints.end() ? def : it->second;
    };
    auto get_f64 = [&](const char* k, double def) -> double {
        auto it = meta.floats.find(k);
        return it == meta.floats.end() ? def : it->second;
    };

    const std::string arch = get_str("general.architecture");
    if (arch != "llama") {
        err = "unsupported GGUF architecture '" + arch +
              "': runtime loader currently supports llama-arch GGUF only";
        return false;
    }

    const int64_t hidden = get_i64("llama.embedding_length", 0);
    const int64_t layers = get_i64("llama.block_count", 0);
    const int64_t ffn = get_i64("llama.feed_forward_length", 0);
    const int64_t heads = get_i64("llama.attention.head_count", 0);
    if (hidden <= 0 || layers <= 0 || ffn <= 0 || heads <= 0) {
        err = "GGUF metadata missing llama.embedding_length/block_count/"
              "feed_forward_length/attention.head_count";
        return false;
    }
    const int64_t kv_heads = get_i64("llama.attention.head_count_kv", heads);
    const int64_t key_len = get_i64("llama.attention.key_length",
                                    hidden % heads == 0 ? hidden / heads : 0);
    const int64_t value_len = get_i64("llama.attention.value_length", key_len);
    if (key_len <= 0 || value_len != key_len) {
        err = "unsupported GGUF geometry: key_length/value_length must be "
              "equal and positive for DenseModel (head_dim is single-valued)";
        return false;
    }
    if (heads % kv_heads != 0 || kv_heads <= 0 || kv_heads > heads) {
        err = "GGUF attention head counts do not divide (GQA constraint)";
        return false;
    }
    const int64_t hd = key_len;

    // Vocab size from token_embd numel (robust across writers).
    auto emb_it = infos.find("token_embd.weight");
    if (emb_it == infos.end()) {
        err = "GGUF missing token_embd.weight";
        return false;
    }
    if (emb_it->second.numel % (uint64_t)hidden != 0) {
        err = "GGUF token_embd.weight numel is not a multiple of embedding_length";
        return false;
    }
    const int64_t vocab = (int64_t)(emb_it->second.numel / (uint64_t)hidden);
    const int64_t ctx = get_i64("llama.context_length", 2048);

    quant::TransformerConfig cfg;
    cfg.vocab_size = vocab;
    cfg.hidden_size = hidden;
    cfg.num_layers = layers;
    cfg.num_heads = heads;
    cfg.num_kv_heads = kv_heads;
    cfg.head_dim = hd;
    cfg.ffn_hidden_size = ffn;
    cfg.max_seq_len = ctx > 0 ? ctx : 2048;
    cfg.norm_eps = (float)get_f64("llama.attention.layer_norm_rms_epsilon", 1e-5);
    cfg.rope_theta = (float)get_f64("llama.rope.freq_base", 10000.0);

    // Required GGUF tensors: (gguf name, expected numel, dense name, shape).
    struct Req {
        std::string gguf;
        int64_t numel;
        std::string dense;
        std::vector<int64_t> shape;
    };
    std::vector<Req> reqs;
    reqs.push_back({"token_embd.weight", vocab * hidden,
                    "tok_embeddings.weight", {vocab, hidden}});
    reqs.push_back({"output_norm.weight", hidden, "norm.weight", {hidden}});
    const bool has_output = infos.count("output.weight") > 0;
    if (has_output)
        reqs.push_back({"output.weight", vocab * hidden, "lm_head.weight", {vocab, hidden}});
    for (int64_t i = 0; i < layers; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        const std::string d = "layers." + std::to_string(i) + ".";
        reqs.push_back({p + "attn_norm.weight", hidden, d + "attention_norm.weight", {hidden}});
        reqs.push_back({p + "ffn_norm.weight", hidden, d + "ffn_norm.weight", {hidden}});
        reqs.push_back({p + "attn_q.weight", hidden * heads * hd,
                        d + "attention.q_proj.weight", {heads * hd, hidden}});
        reqs.push_back({p + "attn_k.weight", hidden * kv_heads * hd,
                        d + "attention.k_proj.weight", {kv_heads * hd, hidden}});
        reqs.push_back({p + "attn_v.weight", hidden * kv_heads * hd,
                        d + "attention.v_proj.weight", {kv_heads * hd, hidden}});
        reqs.push_back({p + "attn_output.weight", heads * hd * hidden,
                        d + "attention.o_proj.weight", {hidden, heads * hd}});
        reqs.push_back({p + "ffn_gate.weight", ffn * hidden,
                        d + "ffn.gate_proj.weight", {ffn, hidden}});
        reqs.push_back({p + "ffn_up.weight", ffn * hidden,
                        d + "ffn.up_proj.weight", {ffn, hidden}});
        reqs.push_back({p + "ffn_down.weight", hidden * ffn,
                        d + "ffn.down_proj.weight", {hidden, ffn}});
    }

    for (const auto& r : reqs) {
        auto it = infos.find(r.gguf);
        if (it == infos.end()) {
            err = "GGUF missing required tensor: " + r.gguf;
            return false;
        }
        if (!ggml_type_supported(it->second.type)) {
            err = "GGUF tensor " + r.gguf + " has unsupported GGML type " +
                  ggml_type_name(it->second.type) + " (" +
                  std::to_string(it->second.type) +
                  "); runtime loader supports F32/F16/Q4_0/Q4_1/Q5_0/Q5_1/"
                  "Q8_0/Q8_1/Q2_K/Q4_K/Q5_K/Q6_K/Q8_K/IQ1_S/IQ1_M/IQ2_XXS/"
                  "IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ4_NL/IQ4_XS/Q2_0 - convert "
                  "the model, or extend gguf_bridge dequantizers (I-5)";
            return false;
        }
        if ((int64_t)it->second.numel != r.numel) {
            err = "GGUF tensor " + r.gguf + " numel " +
                  std::to_string(it->second.numel) +
                  " does not match llama metadata geometry";
            return false;
        }
    }

    // Dequantize via the existing bridge (same semantics as conversion).
    const std::vector<AdapterTensor> tensors = load_gguf(path, false, true);
    std::unordered_map<std::string, const AdapterTensor*> by_name;
    for (const auto& t : tensors) by_name[t.name] = &t;

    std::unordered_map<std::string, quant::Tensor> weights;
    for (const auto& r : reqs) {
        auto it = by_name.find(r.gguf);
        if (it == by_name.end() || (int64_t)it->second->data.size() != r.numel) {
            err = "GGUF dequantized tensor missing/short: " + r.gguf;
            return false;
        }
        quant::Shape shape;
        // Build Tensor with dense-model shape (flat layout is identical:
        // GGUF dim0 is the contiguous axis, matching {out,in} row-major).
        std::vector<int64_t> shp = r.shape;
        if (shp.size() == 1)
            shape = quant::Shape{shp[0]};
        else if (shp.size() == 2)
            shape = quant::Shape{shp[0], shp[1]};
        else
            shape = quant::Shape{shp[0], shp[1], shp[2]};
        quant::Tensor t(shape);
        std::memcpy(t.data<float>(), it->second->data.data(),
                    (size_t)r.numel * sizeof(float));
        weights[r.dense] = std::move(t);
    }
    if (!has_output) {
        // Tied embeddings (llama convention): lm_head shares token_embd.
        weights["lm_head.weight"] = weights["tok_embeddings.weight"];
    }

    quant::DenseModel model(cfg);
    try {
        model.load_weights_from_map(weights);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    out = std::move(model);
    return true;
}

bool load_model_any(const std::string& path, quant::DenseModel& out,
                    std::string* err) {
    std::string local_err;
    if (model_file_is_gguf(path)) {
        const bool ok = load_dense_from_gguf(path, out, local_err);
        if (!ok && err) *err = local_err;
        return ok;
    }
    try {
        out.load(path);
        return true;
    } catch (const std::exception& e) {
        if (err) *err = e.what();
        return false;
    }
}

}  // namespace adapters
}  // namespace quant
