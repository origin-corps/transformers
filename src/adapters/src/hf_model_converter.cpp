// ============================================================================
// hf_model_converter.cpp — HF directory -> model wire file (multi-arch)
// ----------------------------------------------------------------------------
// Translation notice: rewritten in C++20 for Transformers-Fusion from the
// pinned upstream Python conversion logic (pinned commit 4f96610). See
// hf_model_converter.h for the full notice. Unmapped tensors fail the
// conversion loudly (recorded in the report) unless explicitly allowed by
// the caller — nothing is silently dropped. Tensors the pinned class
// filters out (multimodal parts, gemma lm_head, gpt2 buffers) are recorded
// in report.skipped_tensors, never silently dropped either.
// ============================================================================

#include "adapters/hf_model_converter.h"
#include "adapters/hf_config.h"
#include "adapters/hf_tokenizer_spec.h"
#include "adapters/model_wire.h"
#include "adapters/quant_wire.h"
#include "quant_format_adapters/hf_quant_adapters.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <tuple>

namespace quant {
namespace adapters {
namespace {

// ---- shared JSON (hf_json.h, included via hf_config.h) --------------------
// The order-preserving Json DOM, parser, text-file reader and scalar
// accessors formerly private to this file now live in adapters/hf_json.h
// and are shared with the standalone HF config/tokenizer readers.

std::string leaf_name(const std::string& path) {
    std::string trimmed = path;
    while (!trimmed.empty() && (trimmed.back() == '/' || trimmed.back() == '\\')) trimmed.pop_back();
    const size_t pos = trimmed.find_last_of("/\\");
    return pos == std::string::npos ? trimmed : trimmed.substr(pos + 1);
}

bool ends_with(const std::string& text, const std::string& suffix) {
    return text.size() >= suffix.size() && text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool starts_with(const std::string& text, const std::string& prefix) {
    return text.size() >= prefix.size() && text.compare(0, prefix.size(), prefix) == 0;
}

std::string lower_ascii(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}

// First purely-decimal dotted segment of a tensor name (the block index).
std::optional<uint64_t> extract_block_id(const std::string& name) {
    size_t begin = 0;
    while (begin < name.size()) {
        const size_t dot = name.find('.', begin);
        const size_t seg_end = dot == std::string::npos ? name.size() : dot;
        if (seg_end > begin) {
            bool digits = true;
            uint64_t value = 0;
            for (size_t i = begin; i < seg_end; ++i) {
                const char c = name[i];
                if (c < '0' || c > '9') { digits = false; break; }
                value = value * 10 + static_cast<uint64_t>(c - '0');
            }
            if (digits) return value;
        }
        if (dot == std::string::npos) break;
        begin = dot + 1;
    }
    return std::nullopt;
}

// ---- config view: HfConfigView (hf_config.h) -------------------------------
// Top-level object overlaid by text_config, as pinned TextModel. The
// view type (formerly the converter-private Cfg) is shared with the
// standalone HF PretrainedConfig reader so parsing is not forked.
// obj_u64/obj_f64 live in hf_config.h (shared); do not redefine here.


// ---- safetensors input ------------------------------------------------------

struct SourceTensor {
    std::string name;
    std::vector<uint64_t> shape;     // HF order
    std::vector<uint8_t> f32_bytes;  // row-major F32 payload (no float-vector copy)
    // Checkpoint-adapter staging: for packed/quant-part dtypes (I32, I64,
    // U8, I8, F8_*) the payload rides here verbatim with `dtype` set and
    // f32_bytes empty; for plain FP dtypes f32_bytes is filled and
    // raw_bytes stays empty (no duplicate copy of large FP tensors).
    std::string dtype;
    std::vector<uint8_t> raw_bytes;
};

float bf16_to_float(uint16_t bits) {
    uint32_t wide = static_cast<uint32_t>(bits) << 16;
    float value = 0;
    std::memcpy(&value, &wide, sizeof(value));
    return value;
}

float fp16_to_float(uint16_t h) {
    const int sign = (h >> 15) & 1;
    const int exp = (h >> 10) & 0x1F;
    const int mant = h & 0x3FF;
    float value = 0;
    if (exp == 0) value = static_cast<float>(mant) * 5.9604644775390625e-08f;
    else if (exp == 31) value = mant != 0 ? std::nanf("") : INFINITY;
    else value = std::ldexp(static_cast<float>(mant | 0x400) / 1024.0f, exp - 15);
    return sign != 0 ? -value : value;
}

bool read_safetensors_file(const std::string& path, std::vector<SourceTensor>& tensors, std::string& error) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) { error = "cannot open safetensors file: " + path; return false; }
    const std::streamoff size = in.tellg();
    if (size < 8) { error = "safetensors file too small: " + path; return false; }
    in.seekg(0, std::ios::beg);
    std::vector<uint8_t> bytes(static_cast<size_t>(size));
    if (!in.read(reinterpret_cast<char*>(bytes.data()), size)) { error = "failed reading safetensors file: " + path; return false; }

    uint64_t header_len = 0;
    for (int i = 0; i < 8; ++i) header_len |= static_cast<uint64_t>(bytes[static_cast<size_t>(i)]) << (8 * i);
    if (header_len > bytes.size() - 8) { error = "safetensors header length exceeds file size"; return false; }
    const std::string header_text(reinterpret_cast<const char*>(bytes.data() + 8), static_cast<size_t>(header_len));
    auto header = parse_json_text(header_text);
    if (!header || header->type != Json::Type::Object) { error = "safetensors header is not valid JSON object"; return false; }
    const uint64_t data_base = 8 + header_len;

    for (const auto& entry : header->object_entries()) {
        if (entry.first == "__metadata__") continue;
        const Json* dtype = entry.second.find("dtype");
        const Json* shape = entry.second.find("shape");
        const Json* offsets = entry.second.find("data_offsets");
        if (dtype == nullptr || dtype->type != Json::Type::String || shape == nullptr ||
            shape->type != Json::Type::Array || offsets == nullptr || offsets->type != Json::Type::Array ||
            offsets->array.size() != 2) {
            error = "safetensors entry missing dtype/shape/data_offsets: " + entry.first;
            return false;
        }
        SourceTensor tensor;
        tensor.name = entry.first;
        for (const Json& dim : shape->array) {
            auto d = json_u64(&dim);
            if (!d) { error = "safetensors shape entry is not a non-negative integer: " + entry.first; return false; }
            tensor.shape.push_back(*d);
        }
        auto begin = json_u64(&offsets->array[0]);
        auto end = json_u64(&offsets->array[1]);
        if (!begin || !end || *begin > *end || data_base + *end > bytes.size()) {
            error = "safetensors data_offsets out of range: " + entry.first;
            return false;
        }
        uint64_t elems = 1;
        for (uint64_t d : tensor.shape) elems *= d;
        const uint64_t byte_len = *end - *begin;
        const uint8_t* base = bytes.data() + data_base + *begin;
        tensor.dtype = dtype->str;
        if (dtype->str == "F32") {
            if (byte_len != elems * 4) { error = "F32 tensor byte length mismatch: " + entry.first; return false; }
            tensor.f32_bytes.resize(static_cast<size_t>(elems * sizeof(float)));
            if (byte_len != 0) std::memcpy(tensor.f32_bytes.data(), base, static_cast<size_t>(byte_len));
        } else if (dtype->str == "F16") {
            if (byte_len != elems * 2) { error = "F16 tensor byte length mismatch: " + entry.first; return false; }
            tensor.f32_bytes.resize(static_cast<size_t>(elems * sizeof(float)));
            float* out = reinterpret_cast<float*>(tensor.f32_bytes.data());
            for (uint64_t i = 0; i < elems; ++i) {
                uint16_t bits = 0;
                std::memcpy(&bits, base + i * 2, 2);
                out[i] = fp16_to_float(bits);
            }
        } else if (dtype->str == "BF16") {
            if (byte_len != elems * 2) { error = "BF16 tensor byte length mismatch: " + entry.first; return false; }
            tensor.f32_bytes.resize(static_cast<size_t>(elems * sizeof(float)));
            float* out = reinterpret_cast<float*>(tensor.f32_bytes.data());
            for (uint64_t i = 0; i < elems; ++i) {
                uint16_t bits = 0;
                std::memcpy(&bits, base + i * 2, 2);
                out[i] = bf16_to_float(bits);
            }
        } else if (dtype->str == "I32" || dtype->str == "I64" || dtype->str == "I16" ||
                   dtype->str == "I8" || dtype->str == "U8" || dtype->str == "F8_E4M3" ||
                   dtype->str == "F8_E5M2") {
            // Packed checkpoint-adapter part (GPTQ/AWQ/bitsandbytes/FP8):
            // keep the payload verbatim; apply_quant_adapters (below)
            // decodes it or fails loudly. Byte length must match exactly.
            const uint64_t bpe = (dtype->str == "I32") ? 4
                                 : (dtype->str == "I64") ? 8
                                 : (dtype->str == "I16" || dtype->str == "F16" ||
                                    dtype->str == "BF16") ? 2
                                                          : 1;
            if (byte_len != elems * bpe) {
                error = "safetensors tensor byte length mismatch: " + entry.first;
                return false;
            }
            if (byte_len != 0) tensor.raw_bytes.assign(base, base + byte_len);
        } else {
            error = "unsupported safetensors dtype '" + dtype->str + "' for tensor " + entry.first +
                    " (supported: F32, F16, BF16, F8_E4M3, F8_E5M2, plus packed I32/I64/U8/I8 "
                    "checkpoint-adapter parts)";
            return false;
        }
        tensors.push_back(std::move(tensor));
    }
    return true;
}

// Single-file model.safetensors, or sharded via model.safetensors.index.json
// (weight_map tensor -> shard file). Shards are read in sorted name order.
std::vector<float> to_floats(const SourceTensor& tensor);   // defined below
void store_floats(SourceTensor& tensor, const std::vector<float>& values); // defined below

// Concatenate `parts` along `dim` (row-major; all dims except `dim` equal).
bool concat_tensors_along(const std::vector<const SourceTensor*>& parts, uint64_t dim, SourceTensor& out, std::string& error) {
    if (parts.empty()) { error = "concat with no parts"; return false; }
    const std::vector<uint64_t>& base_shape = parts[0]->shape;
    if (dim >= base_shape.size()) { error = "concat dim out of range"; return false; }
    for (const SourceTensor* p : parts) {
        if (p->shape.size() != base_shape.size()) { error = "concat rank mismatch"; return false; }
        for (size_t i = 0; i < base_shape.size(); ++i) {
            if (i != dim && p->shape[i] != base_shape[i]) { error = "concat shape mismatch"; return false; }
        }
    }
    uint64_t inner = 1;
    for (size_t i = static_cast<size_t>(dim) + 1; i < base_shape.size(); ++i) inner *= base_shape[i];
    uint64_t outer = 1;
    for (size_t i = 0; i < static_cast<size_t>(dim); ++i) outer *= base_shape[i];
    uint64_t total_dim = 0;
    for (const SourceTensor* p : parts) total_dim += p->shape[static_cast<size_t>(dim)];

    std::vector<uint64_t> out_shape = base_shape;
    out_shape[static_cast<size_t>(dim)] = total_dim;
    std::vector<float> out_floats;
    uint64_t total_elems = inner * outer * total_dim;
    out_floats.reserve(static_cast<size_t>(total_elems));
    for (uint64_t o = 0; o < outer; ++o) {
        for (const SourceTensor* p : parts) {
            const uint64_t slices = p->shape[static_cast<size_t>(dim)];
            const uint64_t count = slices * inner;
            const std::vector<float> pf = to_floats(*p);
            const uint64_t src_base = o * slices * inner;
            for (uint64_t k = 0; k < count; ++k) out_floats.push_back(pf[static_cast<size_t>(src_base + k)]);
        }
    }
    out = *parts[0];
    out.shape = out_shape;
    store_floats(out, out_floats);
    return true;
}

// Which Grok per-expert projection chunk a tensor name carries, and the
// torch.cat dimension pinned GrokModel uses (0 or 1); -1 = not a chunk.
int grok_chunk_dim(const std::string& name) {
    // Grok-1: transformer.decoder_layer.{bid}.moe.{xid}.{linear,linear_1,linear_v}.weight
    if (name.find(".moe.") != std::string::npos) {
        if (ends_with(name, ".linear.weight")) return 0;
        if (ends_with(name, ".linear_1.weight")) return 1;
        if (ends_with(name, ".linear_v.weight")) return 0;
    }
    // Grok-2: model.layers.{bid}.block_sparse_moe.experts.{xid}.{w1,w2,w3}.weight
    if (name.find(".block_sparse_moe.experts.") != std::string::npos) {
        if (ends_with(name, ".w1.weight")) return 0;
        if (ends_with(name, ".w2.weight")) return 1;
        if (ends_with(name, ".w3.weight")) return 0;
    }
    return -1;
}

bool read_safetensors_dir(const std::string& input_dir, std::vector<SourceTensor>& tensors, std::string& error) {
    const std::string single = input_dir + "/model.safetensors";
    if (file_exists(single)) return read_safetensors_file(single, tensors, error);
    const std::string index_path = input_dir + "/model.safetensors.index.json";
    auto index_text = read_text_file(index_path);
    if (!index_text) {
        // Mistral consolidated format (pinned index_local_tensors with
        // prefix "consolidated"): every consolidated*.safetensors part in
        // sorted order; duplicates across parts are an error here.
        std::vector<std::string> part_names;
        std::error_code ec;
        for (const auto& entry : std::filesystem::directory_iterator(input_dir, ec)) {
            if (!entry.is_regular_file()) continue;
            const std::string fname = entry.path().filename().string();
            if (fname.rfind("consolidated", 0) == 0 &&
                ends_with(fname, ".safetensors")) {
                part_names.push_back(fname);
            }
        }
        std::sort(part_names.begin(), part_names.end());
        if (!part_names.empty()) {
            std::set<std::string> seen;
            for (const std::string& shard : part_names) {
                std::vector<SourceTensor> part;
                if (!read_safetensors_file(input_dir + "/" + shard, part, error)) return false;
                for (SourceTensor& tensor : part) {
                    if (!seen.insert(tensor.name).second) {
                        error = "duplicate tensor across consolidated shards: " + tensor.name;
                        return false;
                    }
                    tensors.push_back(std::move(tensor));
                }
            }
            return true;
        }
        error = "missing model.safetensors (and no model.safetensors.index.json) in input directory: " + input_dir;
        return false;
    }
    auto index = parse_json_text(*index_text);
    if (!index || index->type != Json::Type::Object) { error = "model.safetensors.index.json is not a valid JSON object"; return false; }
    const Json* weight_map = index->find("weight_map");
    if (weight_map == nullptr || weight_map->type != Json::Type::Object || weight_map->object_entries().empty()) {
        error = "model.safetensors.index.json weight_map is missing or empty";
        return false;
    }
    std::set<std::string> shards;
    for (const auto& entry : weight_map->object_entries()) {
        if (entry.second.type != Json::Type::String || entry.second.str.empty()) {
            error = "model.safetensors.index.json weight_map entry is not a shard filename: " + entry.first;
            return false;
        }
        shards.insert(entry.second.str);
    }
    std::set<std::string> seen;
    for (const std::string& shard : shards) {
        std::vector<SourceTensor> part;
        if (!read_safetensors_file(input_dir + "/" + shard, part, error)) return false;
        for (SourceTensor& tensor : part) {
            if (!seen.insert(tensor.name).second) {
                error = "duplicate tensor across safetensors shards: " + tensor.name;
                return false;
            }
            tensors.push_back(std::move(tensor));
        }
    }
    if (tensors.size() != weight_map->object_entries().size()) {
        error = "sharded safetensors tensor count disagrees with weight_map";
        return false;
    }
    return true;
}

// Grok sharded checkpoints split per-expert tensors into chunks that repeat
// across shards; pinned GrokModel concatenates chunks per projection before
// stacking. Read shards, then merge repeated Grok per-expert tensor chunks
// (dim per pinned `_cur_expert` wid table). Non-Grok duplicates are an error.
bool read_safetensors_dir_grok(const std::string& input_dir, std::vector<SourceTensor>& tensors, std::string& error) {
    const std::string single = input_dir + "/model.safetensors";
    if (file_exists(single)) return read_safetensors_file(single, tensors, error);
    // Read every shard in the directory (repeated per-expert chunks are
    // cross-shard duplicates a name->one-shard weight_map cannot express).
    std::vector<std::string> shard_names;
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator(input_dir, ec)) {
        if (!entry.is_regular_file()) continue;
        const std::filesystem::path p = entry.path();
        if (p.extension() != ".safetensors") continue;
        shard_names.push_back(p.filename().string());
    }
    std::sort(shard_names.begin(), shard_names.end());
    if (shard_names.empty()) {
        error = "missing model.safetensors shards in input directory: " + input_dir;
        return false;
    }
    std::vector<SourceTensor> raw;
    for (const std::string& shard : shard_names) {
        std::vector<SourceTensor> part;
        if (!read_safetensors_file(input_dir + "/" + shard, part, error)) return false;
        for (SourceTensor& tensor : part) raw.push_back(std::move(tensor));
    }
    // Group per name preserving first-seen order.
    std::vector<std::string> order;
    std::map<std::string, std::vector<size_t>> chunks;
    for (size_t i = 0; i < raw.size(); ++i) {
        if (chunks[raw[i].name].empty()) order.push_back(raw[i].name);
        chunks[raw[i].name].push_back(i);
    }
    for (const std::string& name : order) {
        const std::vector<size_t>& idxs = chunks[name];
        if (idxs.size() == 1) { tensors.push_back(std::move(raw[idxs[0]])); continue; }
        const int dim = grok_chunk_dim(name);
        if (dim < 0) { error = "duplicate tensor across safetensors shards: " + name; return false; }
        std::vector<const SourceTensor*> parts;
        for (size_t idx : idxs) parts.push_back(&raw[idx]);
        SourceTensor merged;
        if (!concat_tensors_along(parts, static_cast<uint64_t>(dim), merged, error)) {
            error = "grok chunk concat failed for tensor " + name + ": " + error;
            return false;
        }
        tensors.push_back(std::move(merged));
    }
    return true;
}

// ---- checkpoint format adapters (input-side; third_party lib) -------------
// quantization_config detection + packed-part dequantization to F32
// SourceTensors named "<prefix>.weight" in HF [out, in] layout, so every
// downstream per-architecture transform (permutation, fused splits, norm
// shifts) and the existing wire/native emitters apply unchanged. Adapter
// math lives in quant_format_adapters; this stage owns tensor grouping,
// config-field extraction and loud failure by name. Proven blockers
// (EXL2/EXL3/QTIP/AWQ-gemv/BNB-8bit) are recorded in
// docs/hf-quant-adapters.md — never guessed values.

struct QuantConfigInfo {
    enum class Kind { None, Gptq, Awq, AwqGemv, AwqGemvFast, Bnb4, Bnb8, Fp8, Exl3, Nvfp4 };
    Kind kind = Kind::None;
    int bits = 0;
    int64_t group_size = 128;
    bool sym = false;
    bool zeros_plus_one = true; // GPTQ checkpoint_format "gptq" (v1)
    bool zero_point = true;     // AWQ
    bool nf4 = true;            // bitsandbytes quant type
    bool double_quant = false;  // bitsandbytes
    int64_t bnb_blocksize = 64;
    bool nvfp4_compressed = false; // compressed-tensors naming (reciprocal globals)
    bool nvfp4_w4a16 = false;      // quant_algo W4A16_NVFP4 (prec_a4 tags)
    std::optional<std::pair<uint64_t, uint64_t>> weight_block; // FP8 block hint
};

std::string quant_str_field(const Json* qc, const char* key) {
    const Json* v = qc != nullptr ? qc->find(key) : nullptr;
    return (v != nullptr && v->type == Json::Type::String) ? v->str : std::string{};
}

std::optional<int64_t> quant_int_field(const Json* qc, const char* key) {
    const Json* v = qc != nullptr ? qc->find(key) : nullptr;
    auto d = json_f64(v);
    if (!d || std::floor(*d) != *d) return std::nullopt;
    return static_cast<int64_t>(*d);
}

bool quant_bool_field(const Json* qc, const char* key, bool fallback) {
    const Json* v = qc != nullptr ? qc->find(key) : nullptr;
    return (v != nullptr && v->type == Json::Type::Bool) ? v->boolean : fallback;
}

bool parse_quantization_config(const HfConfigView& cfg, QuantConfigInfo& out, std::string& error) {
    const Json* qc = cfg.find("quantization_config");
    if (qc == nullptr) return true; // plain FP checkpoint
    if (qc->type != Json::Type::Object) {
        error = "config.json quantization_config is not an object";
        return false;
    }
    const std::string method = lower_ascii(quant_str_field(qc, "quant_method"));
    // EXL2/QTIP remain proven blockers (no scalar codec spec in pinned refs;
    // see third_party README). Classic EXL3 trellis has an independent
    // scalar reference (exllamav3 tests/testlib/trellis.py) and is handled
    // by the EXL3 adapter branch below.
    const std::string format_field =
        lower_ascii(quant_str_field(qc, "quant_format")) + " " +
        lower_ascii(quant_str_field(qc, "format"));
    const bool mentions_exl2 = method.find("exl2") != std::string::npos ||
                               format_field.find("exl2") != std::string::npos;
    const bool mentions_qtip = method.find("qtip") != std::string::npos ||
                               format_field.find("qtip") != std::string::npos;
    const bool mentions_exl3 = method == "exl3" || method == "exllamav3" ||
                               method == "exllama_v3" ||
                               method.find("exl3") != std::string::npos ||
                               format_field.find("exl3") != std::string::npos;
    if (mentions_exl2 || mentions_qtip) {
        error = "unsupported quantization_config quant_method '" + method +
                "': EXL2/QTIP checkpoint readers are proven blockers "
                "(docs/hf-quant-adapters.md)";
        return false;
    }
    if (mentions_exl3) {
        out.kind = QuantConfigInfo::Kind::Exl3;
        return true;
    }
    if (method == "gptq") {
        const auto bits = quant_int_field(qc, "bits");
        if (!bits || (*bits != 2 && *bits != 3 && *bits != 4 && *bits != 8)) {
            error = "gptq quantization_config: bits must be 2, 3, 4 or 8";
            return false;
        }
        out.kind = QuantConfigInfo::Kind::Gptq;
        out.bits = static_cast<int>(*bits);
        out.group_size = quant_int_field(qc, "group_size").value_or(128);
        if (out.group_size == 0 || out.group_size < -1) {
            error = "gptq quantization_config: group_size must be positive or -1";
            return false;
        }
        out.sym = quant_bool_field(qc, "sym", false);
        std::string format = lower_ascii(quant_str_field(qc, "checkpoint_format"));
        if (format.empty()) format = lower_ascii(quant_str_field(qc, "format"));
        if (format.empty() || format == "gptq") {
            out.zeros_plus_one = true;
        } else if (format == "gptq_v2") {
            out.zeros_plus_one = false;
        } else {
            error = "gptq quantization_config: unsupported checkpoint_format '" + format + "'";
            return false;
        }
        return true;
    }
    if (method == "awq") {
        const auto bits = quant_int_field(qc, "bits");
        if (!bits || (*bits != 2 && *bits != 3 && *bits != 4)) {
            error = "awq quantization_config: bits must be 2, 3 or 4";
            return false;
        }
        std::string version = lower_ascii(quant_str_field(qc, "version"));
        if (version.empty()) version = lower_ascii(quant_str_field(qc, "format"));
        if (!version.empty() && version != "gemm" && version != "gemv" &&
            version != "gemv_fast") {
            error = "awq quantization_config: version '" + version +
                    "' unsupported (only 'gemm', 'gemv' and 'gemv_fast' packing "
                    "implemented; docs/hf-quant-adapters.md)";
            return false;
        }
        if ((version == "gemv" || version == "gemv_fast") && *bits != 4) {
            error = "awq quantization_config: '" + version +
                    "' packing spec is 4-bit only (AutoAWQ WQLinear_GEMV/GEMVFast)";
            return false;
        }
        out.kind = version == "gemv_fast" ? QuantConfigInfo::Kind::AwqGemvFast
                     : version == "gemv"
                         ? QuantConfigInfo::Kind::AwqGemv
                         : QuantConfigInfo::Kind::Awq;
        out.bits = static_cast<int>(*bits);
        out.group_size = quant_int_field(qc, "group_size").value_or(128);
        if (out.group_size == 0 || out.group_size < -1) {
            error = "awq quantization_config: group_size must be positive or -1";
            return false;
        }
        out.zero_point = quant_bool_field(qc, "zero_point", true);
        return true;
    }
    if (method == "bitsandbytes") {
        if (quant_bool_field(qc, "load_in_8bit", false)) {
            out.kind = QuantConfigInfo::Kind::Bnb8;
            return true;
        }
        if (!quant_bool_field(qc, "load_in_4bit", false)) {
            error = "bitsandbytes quantization_config: load_in_4bit is not true";
            return false;
        }
        std::string qtype = lower_ascii(quant_str_field(qc, "bnb_4bit_quant_type"));
        if (qtype.empty()) qtype = "fp4"; // HF BitsAndBytesConfig default
        if (qtype != "nf4" && qtype != "fp4") {
            error = "bitsandbytes quantization_config: unsupported "
                    "bnb_4bit_quant_type '" +
                    qtype + "'";
            return false;
        }
        out.kind = QuantConfigInfo::Kind::Bnb4;
        out.nf4 = qtype == "nf4";
        out.double_quant = quant_bool_field(qc, "bnb_4bit_use_double_quant", false);
        if (const auto bs = quant_int_field(qc, "bnb_4bit_block_size")) {
            out.bnb_blocksize = *bs;
        }
        return true;
    }
    if (method == "fp8" || method == "fbgemm_fp8" || method == "finegrained_fp8" ||
        method == "finegrained-fp8") {
        out.kind = QuantConfigInfo::Kind::Fp8;
        if (const Json* wb = qc->find("weight_block_size")) {
            if (wb->type == Json::Type::Array && wb->array.size() == 2) {
                const auto r = json_u64(&wb->array[0]);
                const auto c = json_u64(&wb->array[1]);
                if (r && c && *r > 0 && *c > 0) out.weight_block = std::make_pair(*r, *c);
            }
        }
        return true;
    }
    // NVFP4 (pinned prepare_tensors detection): quant_algo NVFP4 /
    // W4A16_NVFP4, compressed-tensors nvfp4-pack-quantized (global,
    // mixed-precision groups, or moe_quant_format), or any per-layer
    // quantized_layers quant_algo ending in NVFP4.
    {
        const std::string algo = quant_str_field(qc, "quant_algo");
        const std::string format = quant_str_field(qc, "format");
        bool compressed = false;
        if (method == "compressed-tensors") {
            if (format == "nvfp4-pack-quantized") compressed = true;
            if (quant_str_field(qc, "moe_quant_format") == "nvfp4-pack-quantized") {
                compressed = true;
            }
            if (format == "mixed-precision") {
                if (const Json* groups = qc->find("config_groups");
                    groups != nullptr && groups->type == Json::Type::Object) {
                    for (const auto& entry : groups->object_entries()) {
                        if (entry.second.type == Json::Type::Object &&
                            quant_str_field(&entry.second, "format") == "nvfp4-pack-quantized") {
                            compressed = true;
                        }
                    }
                }
            }
        }
        bool layer_nvfp4 = false;
        if (const Json* layers = qc->find("quantized_layers");
            layers != nullptr && layers->type == Json::Type::Object) {
            for (const auto& entry : layers->object_entries()) {
                if (entry.second.type == Json::Type::Object) {
                    const std::string la = quant_str_field(&entry.second, "quant_algo");
                    if (la.size() >= 5 && la.compare(la.size() - 5, 5, "NVFP4") == 0) {
                        layer_nvfp4 = true;
                    }
                }
            }
        }
        if (algo == "NVFP4" || algo == "W4A16_NVFP4" || compressed || layer_nvfp4) {
            out.kind = QuantConfigInfo::Kind::Nvfp4;
            out.nvfp4_compressed = compressed;
            out.nvfp4_w4a16 = algo == "W4A16_NVFP4";
            return true;
        }
    }
    if (method.empty()) {
        error = "config.json quantization_config present but quant_method is missing";
        return false;
    }
    error = "unsupported quantization_config quant_method '" + method +
            "' (checkpoint adapters: gptq, awq, bitsandbytes 4-bit, fp8, nvfp4; "
            "see docs/hf-quant-adapters.md)";
    return false;
}

bool quant_tensor_floats(const SourceTensor& tensor, std::vector<float>& out, std::string& error) {
    if (tensor.dtype != "F32" && tensor.dtype != "F16" && tensor.dtype != "BF16") {
        error = "expected F32/F16/BF16 tensor, got '" + tensor.dtype + "' (" + tensor.name + ")";
        return false;
    }
    out.resize(tensor.f32_bytes.size() / sizeof(float));
    if (!out.empty()) std::memcpy(out.data(), tensor.f32_bytes.data(), tensor.f32_bytes.size());
    return true;
}

bool quant_tensor_words(const SourceTensor& tensor, quant_format_adapters::Int32Words& out,
                        std::string& error) {
    if (tensor.dtype != "I32") {
        error = "expected I32 packed tensor, got '" + tensor.dtype + "' (" + tensor.name + ")";
        return false;
    }
    out.shape = tensor.shape;
    out.words.resize(tensor.raw_bytes.size() / sizeof(uint32_t));
    if (!out.words.empty()) {
        std::memcpy(out.words.data(), tensor.raw_bytes.data(), tensor.raw_bytes.size());
    }
    return true;
}

bool quant_tensor_u16s(const SourceTensor& tensor, std::vector<uint16_t>& out, std::string& error) {
    if (tensor.dtype != "I16") {
        error = "expected I16 packed tensor, got '" + tensor.dtype + "' (" + tensor.name + ")";
        return false;
    }
    out.resize(tensor.raw_bytes.size() / sizeof(uint16_t));
    if (!out.empty()) {
        std::memcpy(out.data(), tensor.raw_bytes.data(), tensor.raw_bytes.size());
    }
    return true;
}

bool quant_tensor_ints(const SourceTensor& tensor, std::vector<int64_t>& out, std::string& error) {
    if (tensor.dtype == "I32") {
        out.resize(tensor.raw_bytes.size() / sizeof(int32_t));
        if (!out.empty()) {
            std::vector<int32_t> tmp(out.size());
            std::memcpy(tmp.data(), tensor.raw_bytes.data(), tensor.raw_bytes.size());
            for (size_t i = 0; i < out.size(); ++i) out[i] = tmp[i];
        }
        return true;
    }
    if (tensor.dtype == "I64") {
        out.resize(tensor.raw_bytes.size() / sizeof(int64_t));
        if (!out.empty()) std::memcpy(out.data(), tensor.raw_bytes.data(), tensor.raw_bytes.size());
        return true;
    }
    error = "expected I32/I64 tensor, got '" + tensor.dtype + "' (" + tensor.name + ")";
    return false;
}

bool quant_tensor_u8(const SourceTensor& tensor, std::vector<uint8_t>& out, std::string& error) {
    if (tensor.dtype != "U8" && tensor.dtype != "I8") {
        error = "expected U8/I8 tensor, got '" + tensor.dtype + "' (" + tensor.name + ")";
        return false;
    }
    out = tensor.raw_bytes;
    return true;
}

SourceTensor make_f32_source(const std::string& name, const std::vector<uint64_t>& shape,
                             std::vector<float>&& values) {
    SourceTensor tensor;
    tensor.name = name;
    tensor.shape = shape;
    tensor.dtype = "F32";
    tensor.f32_bytes.resize(values.size() * sizeof(float));
    if (!values.empty()) {
        std::memcpy(tensor.f32_bytes.data(), values.data(), tensor.f32_bytes.size());
    }
    return tensor;
}

bool select_fp8_scale_mode(uint64_t rows, uint64_t cols, const std::vector<uint64_t>& scale_shape,
                           uint64_t scale_count, const QuantConfigInfo& info,
                           quant_format_adapters::Fp8ScaleMode& mode, uint64_t& block_rows,
                           uint64_t& block_cols, std::string& error) {
    block_rows = 0;
    block_cols = 0;
    if (scale_count == 1) {
        mode = quant_format_adapters::Fp8ScaleMode::Scalar;
        return true;
    }
    if (scale_count == rows) {
        mode = quant_format_adapters::Fp8ScaleMode::PerRow;
        return true;
    }
    if (scale_shape.size() == 2 && scale_shape[0] > 0 && scale_shape[1] > 0) {
        if (info.weight_block) {
            const uint64_t want_r = (rows + info.weight_block->first - 1) / info.weight_block->first;
            const uint64_t want_c = (cols + info.weight_block->second - 1) / info.weight_block->second;
            if (want_r == scale_shape[0] && want_c == scale_shape[1]) {
                mode = quant_format_adapters::Fp8ScaleMode::Block2D;
                block_rows = info.weight_block->first;
                block_cols = info.weight_block->second;
                return true;
            }
        }
        if (rows % scale_shape[0] == 0 && cols % scale_shape[1] == 0) {
            mode = quant_format_adapters::Fp8ScaleMode::Block2D;
            block_rows = rows / scale_shape[0];
            block_cols = cols / scale_shape[1];
            return true;
        }
    }
    error = "fp8 scale shape does not match scalar/per-row/block-grid for the weight shape";
    return false;
}

bool apply_quant_adapters(std::vector<SourceTensor> input, const HfConfigView& cfg,
                          std::vector<SourceTensor>& output, std::vector<std::string>& dropped,
                          std::string& adapter_name, std::string& error,
                          bool allow_mxfp4_parts = false, bool allow_eagle3_d2t = false,
                          bool nvfp4_permute_qk = false, bool nvfp4_qwen35_hook = false) {
    namespace qa = quant_format_adapters;
    output.clear();
    dropped.clear();
    adapter_name.clear();

    QuantConfigInfo info;
    if (!parse_quantization_config(cfg, info, error)) return false;

    bool has_trellis = false;
    for (const SourceTensor& tensor : input) {
        if (qa::is_exl3_trellis_tensor_name(tensor.name)) {
            has_trellis = true;
            break;
        }
    }
    const bool use_exl3 = info.kind == QuantConfigInfo::Kind::Exl3 || has_trellis;
    if (use_exl3 && info.kind != QuantConfigInfo::Kind::None &&
        info.kind != QuantConfigInfo::Kind::Exl3) {
        error = "exl3 checkpoint adapter: quantization_config declares a different "
                "format but the checkpoint carries .trellis tensors";
        return false;
    }

    std::map<std::string, size_t> by_name;
    for (size_t i = 0; i < input.size(); ++i) by_name[input[i].name] = i;
    auto find_tensor = [&by_name, &input](const std::string& name) -> const SourceTensor* {
        const auto it = by_name.find(name);
        return it == by_name.end() ? nullptr : &input[it->second];
    };
    std::set<std::string> consumed;
    bool saw_packed = false;

    if (use_exl3) {
        adapter_name = "exl3";
        for (size_t ti = 0; ti < input.size(); ++ti) {
            const std::string& name = input[ti].name;
            if (!ends_with(name, ".trellis")) continue;
            saw_packed = true;
            const std::string prefix = name.substr(0, name.size() - 8); // strip ".trellis"
            const SourceTensor& trellis_t = input[ti];
            if (trellis_t.shape.size() == 2) {
                // Token-embedding trellis (ngram_codec rings): [vocab,
                // groups*(1+16K)] words + .signs [groups, 256].
                const SourceTensor* signs_t = find_tensor(prefix + ".signs");
                if (signs_t == nullptr) {
                    error = "exl3 adapter: embedding trellis '" + name +
                            "' requires a .signs tensor";
                    return false;
                }
                if (signs_t->shape.size() != 2 || signs_t->shape[1] != 256 ||
                    signs_t->shape[0] == 0) {
                    error = "exl3 adapter: signs tensor for '" + prefix +
                            "' must be [groups, 256]";
                    return false;
                }
                qa::Exl3EmbeddingInput emb;
                emb.vocab = trellis_t.shape[0];
                emb.groups = signs_t->shape[0];
                if (trellis_t.shape[1] % emb.groups != 0) {
                    error = "exl3 adapter: embedding trellis row words must split "
                            "evenly over sign groups for '" +
                            prefix + "'";
                    return false;
                }
                emb.words_per_group = trellis_t.shape[1] / emb.groups;
                if (!quant_tensor_u16s(trellis_t, emb.trellis, error)) return false;
                if (!quant_tensor_floats(*signs_t, emb.signs, error)) return false;
                emb.hidden = emb.groups * 256;
                if (const Json* hs = cfg.find("hidden_size")) {
                    if (const auto hv = json_u64(hs)) emb.hidden = *hv;
                }
                std::vector<float> decoded;
                if (!qa::dequant_exl3_embedding(emb, decoded, error)) {
                    error = "exl3 adapter ('" + prefix + "'): " + error;
                    return false;
                }
                output.push_back(make_f32_source(prefix + ".weight",
                                                 {emb.vocab, emb.hidden},
                                                 std::move(decoded)));
                consumed.insert(name);
                consumed.insert(signs_t->name);
                continue;
            }
            if (trellis_t.shape.size() != 3) {
                error = "exl3 adapter: trellis tensor '" + name + "' must be 3-D "
                        "[tiles_k, tiles_n, 16K] (linear) or 2-D [vocab, words] (embedding)";
                return false;
            }
            qa::Exl3Input ein;
            ein.tiles_k = trellis_t.shape[0];
            ein.tiles_n = trellis_t.shape[1];
            ein.tile_words = trellis_t.shape[2];
            if (!quant_tensor_u16s(trellis_t, ein.trellis, error)) return false;
            auto read_scales = [&](const char* unpacked_suffix, const char* packed_suffix,
                                   std::vector<float>& scales, const char* which) -> bool {
                if (const SourceTensor* st = find_tensor(prefix + unpacked_suffix)) {
                    if (!quant_tensor_floats(*st, scales, error)) return false;
                    consumed.insert(st->name);
                    return true;
                }
                if (const SourceTensor* st = find_tensor(prefix + packed_suffix)) {
                    std::vector<uint16_t> words;
                    if (!quant_tensor_u16s(*st, words, error)) return false;
                    qa::unpack_exl3_bf(words, scales);
                    consumed.insert(st->name);
                    return true;
                }
                error = std::string("exl3 adapter: missing ") + which + " tensor for '" +
                        prefix + "' (expected " + prefix + unpacked_suffix + " or " +
                        prefix + packed_suffix + ")";
                return false;
            };
            if (!read_scales(".suh", ".su", ein.suh, "suh/su")) return false;
            if (!read_scales(".svh", ".sv", ein.svh, "svh/sv")) return false;
            const SourceTensor* mcg_t = find_tensor(prefix + ".mcg");
            const SourceTensor* mul1_t = find_tensor(prefix + ".mul1");
            const SourceTensor* q4nx_t = find_tensor(prefix + ".q4nx");
            const SourceTensor* r4nx_t = find_tensor(prefix + ".r4nx");
            const int marker_count = (mcg_t != nullptr) + (mul1_t != nullptr) +
                                     (q4nx_t != nullptr) + (r4nx_t != nullptr);
            if (marker_count > 1) {
                error = "exl3 adapter: ambiguous codebook markers (at most one of "
                        ".mcg/.mul1/.q4nx/.r4nx) for '" +
                        prefix + "'";
                return false;
            }
            ein.codebook = mul1_t != nullptr   ? qa::Exl3Codebook::Mul1
                           : mcg_t != nullptr  ? qa::Exl3Codebook::Mcg
                           : q4nx_t != nullptr ? qa::Exl3Codebook::Q4nx
                           : r4nx_t != nullptr ? qa::Exl3Codebook::R4nx
                                               : qa::Exl3Codebook::ThreeInst;
            if (mcg_t != nullptr) consumed.insert(mcg_t->name);
            if (mul1_t != nullptr) consumed.insert(mul1_t->name);
            if (q4nx_t != nullptr) consumed.insert(q4nx_t->name);
            if (r4nx_t != nullptr) consumed.insert(r4nx_t->name);
            std::vector<float> decoded;
            if (!qa::dequant_exl3(ein, decoded, error)) {
                error = "exl3 adapter ('" + prefix + "'): " + error;
                return false;
            }
            output.push_back(make_f32_source(prefix + ".weight",
                                             {ein.svh.size(), ein.suh.size()},
                                             std::move(decoded)));
            consumed.insert(name);
        }
        if (!saw_packed) {
            error = "exl3 adapter: quantization_config declares exl3 but no .trellis "
                    "tensors were found in the checkpoint";
            return false;
        }
    } else if (info.kind == QuantConfigInfo::Kind::Nvfp4) {
        // Pinned _generate_nvfp4_tensors: repack NVFP4 packed weights into
        // ggml super-blocks [4x UE4M3 scales, 32 qs bytes] (36 B / 64 elems;
        // the nibble unpack/repack is the identity on qs bytes), merge
        // experts per (layer, proj), and stage .scale/.input_scale sidecars
        // (trivial input_scale omitted, pinned _write_scale_tensor rule).
        adapter_name = "nvfp4";
        std::vector<std::string> eff_names(input.size());
        std::vector<char> eff_reciprocal(input.size(), 0);
        for (size_t i = 0; i < input.size(); ++i) {
            std::string n = input[i].name;
            if (info.nvfp4_compressed) {
                if (ends_with(n, ".weight_packed")) {
                    n = n.substr(0, n.size() - 7); // strip "_packed"
                } else if (ends_with(n, ".weight_global_scale")) {
                    n = n.substr(0, n.size() - 20) + ".weight_scale_2";
                    eff_reciprocal[i] = 1;
                } else if (ends_with(n, ".input_global_scale")) {
                    n = n.substr(0, n.size() - 19) + ".input_scale";
                    eff_reciprocal[i] = 1;
                }
            }
            eff_names[i] = n;
        }
        std::map<std::string, size_t> eff_by_name;
        for (size_t i = 0; i < input.size(); ++i) {
            if (eff_by_name.count(eff_names[i]) == 0) eff_by_name[eff_names[i]] = i;
        }
        auto eff_find = [&](const std::string& n) -> const SourceTensor* {
            const auto it = eff_by_name.find(n);
            return it == eff_by_name.end() ? nullptr : &input[it->second];
        };
        auto read_global_floats = [&](size_t idx, std::vector<float>& out) -> bool {
            if (!quant_tensor_floats(input[idx], out, error)) return false;
            if (eff_reciprocal[idx]) {
                for (float& v : out) v = 1.0f / v;
            }
            return true;
        };
        auto permute_byte_rows = [](std::vector<uint8_t>& data, uint64_t rows,
                                     uint64_t row_bytes, uint64_t eff) -> bool {
            if (eff == 0 || rows % (2 * eff) != 0) return false;
            const uint64_t mid = rows / (2 * eff);
            std::vector<uint8_t> out(data.size());
            for (uint64_t e = 0; e < eff; ++e) {
                for (uint64_t p = 0; p < 2; ++p) {
                    for (uint64_t s = 0; s < mid; ++s) {
                        const uint64_t src = e * 2 * mid + p * mid + s;
                        const uint64_t dst = e * 2 * mid + s * 2 + p;
                        std::copy(data.begin() + static_cast<std::ptrdiff_t>(src * row_bytes),
                                  data.begin() + static_cast<std::ptrdiff_t>((src + 1) * row_bytes),
                                  out.begin() + static_cast<std::ptrdiff_t>(dst * row_bytes));
                    }
                }
            }
            data = std::move(out);
            return true;
        };
        const uint64_t nvfp4_heads = cfg.u64({"n_heads", "num_attention_heads"}).value_or(0);
        const uint64_t nvfp4_kv = cfg.u64({"n_kv_heads", "num_key_value_heads"}).value_or(0);
        struct Nvfp4ExpertAccum {
            std::vector<std::pair<uint64_t, std::vector<uint8_t>>> blocks;
            std::vector<std::pair<uint64_t, float>> scales;
            std::vector<std::pair<uint64_t, float>> input_scales;
            uint64_t out_f = 0;
            uint64_t in_f = 0;
        };
        std::map<std::pair<uint64_t, std::string>, Nvfp4ExpertAccum> expert_accum;
        auto stage_sidecar = [&](const std::string& weight_eff_name, const char* marker,
                                 const std::vector<float>& values) {
            const std::string base = weight_eff_name.substr(0, weight_eff_name.size() - 7);
            output.push_back(make_f32_source(base + marker, {values.size()},
                                             std::vector<float>(values)));
        };
        auto is_trivial_scale = [](const std::vector<float>& values) {
            if (values.size() > 1) return false;
            double sum = 0;
            for (float v : values) sum += v;
            return std::fabs(sum - 1.0) < 1e-6;
        };
        for (size_t ti = 0; ti < input.size(); ++ti) {
            const std::string& name = eff_names[ti];
            if (!ends_with(name, ".weight")) continue;
            const SourceTensor& weight_t = input[ti];
            const std::string stem = name.substr(0, name.size() - 7);
            const SourceTensor* scale_t = eff_find(stem + ".weight_scale");
            if (scale_t == nullptr) {
                if (weight_t.dtype == "U8") {
                    error = "nvfp4 adapter: Cannot convert NVFP4 weight '" + name +
                            "': source block scale '" + stem + ".weight_scale' is missing";
                    return false;
                }
                continue;
            }
            if (weight_t.dtype == "F8_E4M3" || weight_t.dtype == "F8_E5M2") {
                error = "nvfp4 adapter ('" + name + "'): mixed FP8 weights in an NVFP4 "
                        "checkpoint are a named deferred sub-path";
                return false;
            }
            if (scale_t->shape.size() < 2) continue;
            if (weight_t.dtype != "U8") continue;
            if (weight_t.shape.size() != 2 || scale_t->shape.size() != 2 ||
                scale_t->shape[0] != weight_t.shape[0] ||
                scale_t->shape[1] * 8 != weight_t.shape[1]) {
                error = "nvfp4 adapter: NVFP4 weight '" + name + "' has incompatible shapes";
                return false;
            }
            const uint64_t out_f = weight_t.shape[0];
            const uint64_t n_blocks = scale_t->shape[1];
            const uint64_t in_f = n_blocks * 16; // logical in-features (2 FP4/byte)
            if (n_blocks % 4 != 0) {
                error = "nvfp4 adapter: NVFP4 weight '" + name +
                        "' block count is not a multiple of 4 (super-block grouping)";
                return false;
            }
            const size_t scale2_idx = eff_by_name.count(stem + ".weight_scale_2")
                                          ? eff_by_name[stem + ".weight_scale_2"]
                                          : input.size();
            if (scale2_idx == input.size()) {
                error = "nvfp4 adapter: Cannot convert NVFP4 weight '" + name +
                        "': source weight scale is missing ('" + stem + ".weight_scale_2')";
                return false;
            }
            std::vector<float> scale2_values;
            if (!read_global_floats(scale2_idx, scale2_values)) return false;
            std::vector<float> input_values = {1.0f};
            size_t input_idx = input.size();
            if (eff_by_name.count(stem + ".input_scale")) {
                input_idx = eff_by_name[stem + ".input_scale"];
                if (!read_global_floats(input_idx, input_values)) return false;
            }
            if (nvfp4_qwen35_hook &&
                (name.find(".linear_attn.in_proj_qkv.") != std::string::npos ||
                 name.find(".linear_attn.in_proj_z.") != std::string::npos ||
                 name.find(".linear_attn.in_proj_a.") != std::string::npos ||
                 name.find(".linear_attn.in_proj_b.") != std::string::npos ||
                 name.find(".linear_attn.out_proj.") != std::string::npos ||
                 name.find(".linear_attn.in_proj_qkvz.") != std::string::npos)) {
                error = "nvfp4 adapter ('" + name + "'): Qwen3.5 linear-attention NVFP4 "
                        "reorder hook (_transform_nvfp4_weight) is a named deferred sub-path";
                return false;
            }
            std::vector<uint8_t> packed = weight_t.raw_bytes;
            std::vector<uint8_t> scale_bytes = scale_t->raw_bytes;
            if (nvfp4_permute_qk && nvfp4_heads != 0 &&
                (ends_with(name, "q_proj.weight") || ends_with(name, "k_proj.weight"))) {
                const bool is_q = ends_with(name, "q_proj.weight");
                const uint64_t eff = is_q ? nvfp4_heads
                                           : (nvfp4_kv != 0 ? nvfp4_kv : nvfp4_heads);
                if (!permute_byte_rows(packed, out_f, in_f / 2, eff) ||
                    !permute_byte_rows(scale_bytes, out_f, n_blocks, eff)) {
                    error = "nvfp4 adapter: Q/K RoPE permutation failed for '" + name + "'";
                    return false;
                }
            }
            const uint64_t n_super = n_blocks / 4;
            std::vector<uint8_t> raw;
            raw.reserve(static_cast<size_t>(out_f * n_super * 36));
            for (uint64_t o = 0; o < out_f; ++o) {
                for (uint64_t s = 0; s < n_super; ++s) {
                    for (uint64_t k = 0; k < 4; ++k) {
                        raw.push_back(scale_bytes[static_cast<size_t>(o * n_blocks + s * 4 + k)] &
                                      0x7F);
                    }
                    for (uint64_t k = 0; k < 4; ++k) {
                        const uint8_t* src = packed.data() +
                                             static_cast<size_t>((o * n_blocks + s * 4 + k) * 8);
                        raw.insert(raw.end(), src, src + 8);
                    }
                }
            }
            consumed.insert(weight_t.name);
            consumed.insert(scale_t->name);
            consumed.insert(input[scale2_idx].name);
            if (input_idx != input.size()) consumed.insert(input[input_idx].name);
            saw_packed = true;
            // Per-expert tensors merge per (layer, proj) before mapping.
            uint64_t expert_id = 0;
            uint64_t expert_bid = 0;
            std::string expert_proj;
            bool is_expert = false;
            if (const size_t ep = name.rfind(".experts."); ep != std::string::npos) {
                const std::string rest = name.substr(ep + 9);
                const size_t dot = rest.find('.');
                if (dot != std::string::npos && dot > 0) {
                    const std::string eid = rest.substr(0, dot);
                    const bool digits = std::all_of(eid.begin(), eid.end(),
                                                    [](char c) { return c >= '0' && c <= '9'; });
                    std::string proj = rest.substr(dot + 1);
                    if (ends_with(proj, ".weight")) proj = proj.substr(0, proj.size() - 7);
                    if (proj == "w1" || proj == "gate_proj") proj = "gate_proj";
                    else if (proj == "w2" || proj == "down_proj") proj = "down_proj";
                    else if (proj == "w3" || proj == "up_proj") proj = "up_proj";
                    else proj.clear();
                    if (digits && !proj.empty()) {
                        is_expert = true;
                        expert_id = std::stoull(eid);
                        expert_proj = proj;
                        if (const size_t lp = name.rfind(".layers.");
                            lp != std::string::npos && lp < ep) {
                            uint64_t parsed_bid = 0;
                            for (size_t ci = lp + 8; ci < name.size() &&
                                 name[ci] >= '0' && name[ci] <= '9'; ++ci) {
                                parsed_bid = parsed_bid * 10 +
                                             static_cast<uint64_t>(name[ci] - '0');
                            }
                            expert_bid = parsed_bid;
                        }
                    }
                }
            }
            float scale2_sum = 0;
            for (float v : scale2_values) scale2_sum += v;
            float input_sum = 0;
            for (float v : input_values) input_sum += v;
            if (is_expert) {
                Nvfp4ExpertAccum& acc = expert_accum[{expert_bid, expert_proj}];
                acc.blocks.push_back({expert_id, std::move(raw)});
                acc.scales.push_back({expert_id, scale2_sum});
                acc.input_scales.push_back({expert_id, input_sum});
                acc.out_f = out_f;
                acc.in_f = in_f;
            } else {
                SourceTensor staged;
                staged.name = name;
                staged.dtype = "NVFP4";
                staged.shape = {out_f, in_f};
                staged.raw_bytes = std::move(raw);
                output.push_back(std::move(staged));
                stage_sidecar(name, ".nvfp4_scale", scale2_values);
                if (!is_trivial_scale(input_values)) {
                    stage_sidecar(name, ".nvfp4_input_scale", input_values);
                }
            }
        }
        for (auto& entry : expert_accum) {
            Nvfp4ExpertAccum& acc = entry.second;
            auto by_id = [](const auto& a, const auto& b) { return a.first < b.first; };
            std::sort(acc.blocks.begin(), acc.blocks.end(), by_id);
            std::sort(acc.scales.begin(), acc.scales.end(), by_id);
            std::sort(acc.input_scales.begin(), acc.input_scales.end(), by_id);
            const std::string merged_name = "model.layers." + std::to_string(entry.first.first) +
                                            ".mlp.experts." + entry.first.second + ".weight";
            SourceTensor staged;
            staged.name = merged_name;
            staged.dtype = "NVFP4";
            staged.shape = {acc.blocks.size(), acc.out_f, acc.in_f};
            for (auto& block : acc.blocks) {
                staged.raw_bytes.insert(staged.raw_bytes.end(),
                                        block.second.begin(), block.second.end());
            }
            output.push_back(staged);
            std::vector<float> scale_values;
            for (const auto& kv : acc.scales) scale_values.push_back(kv.second);
            stage_sidecar(merged_name, ".nvfp4_scale", scale_values);
            std::vector<float> input_values;
            for (const auto& kv : acc.input_scales) input_values.push_back(kv.second);
            // Pinned _write_scales_tensor: skip when every per-expert
            // input scale is 1.0 (allclose), unlike the single-tensor rule.
            bool all_trivial = true;
            for (float v : input_values) {
                if (std::fabs(static_cast<double>(v) - 1.0) >= 1e-6) all_trivial = false;
            }
            if (!all_trivial) {
                stage_sidecar(merged_name, ".nvfp4_input_scale", input_values);
            }
        }
        if (!saw_packed) {
            error = "nvfp4 adapter: quantization_config declares NVFP4 but no packed "
                    "weight/scale tensors were found in the checkpoint";
            return false;
        }
    } else if (info.kind == QuantConfigInfo::Kind::Gptq) {
        adapter_name = "gptq";
        for (size_t ti = 0; ti < input.size(); ++ti) {
            const std::string& name = input[ti].name;
            if (!ends_with(name, ".qweight")) continue;
            saw_packed = true;
            const std::string prefix = name.substr(0, name.size() - 8);
            const SourceTensor* scales_t = find_tensor(prefix + ".scales");
            if (scales_t == nullptr) {
                error = "gptq adapter: missing scales tensor for '" + prefix + "'";
                return false;
            }
            qa::GptqInput gin;
            gin.bits = info.bits;
            gin.group_size = info.group_size;
            gin.sym = info.sym;
            gin.zeros_plus_one = info.zeros_plus_one;
            if (!quant_tensor_words(input[ti], gin.qweight, error)) return false;
            std::vector<float> scales;
            if (!quant_tensor_floats(*scales_t, scales, error)) return false;
            if (scales_t->shape.size() != 2) {
                error = "gptq adapter: scales for '" + prefix + "' must be 2-D [groups, out]";
                return false;
            }
            gin.scale_groups = scales_t->shape[0];
            gin.out_features = scales_t->shape[1];
            gin.scales = std::move(scales);
            if (const SourceTensor* zeros_t = find_tensor(prefix + ".qzeros")) {
                if (!quant_tensor_words(*zeros_t, gin.qzeros, error)) return false;
                gin.has_qzeros = true;
                consumed.insert(zeros_t->name);
            }
            if (const SourceTensor* gidx_t = find_tensor(prefix + ".g_idx")) {
                if (!quant_tensor_ints(*gidx_t, gin.g_idx, error)) return false;
                gin.has_g_idx = true;
                consumed.insert(gidx_t->name);
            }
            // in_features: g_idx length wins; else groups*group_size when it
            // agrees with the packed word count; else the word-derived
            // count (bits dividing 32 only — 3-bit per-channel without
            // g_idx is ambiguous and fails loudly in the adapter check).
            if (gin.has_g_idx) {
                gin.in_features = gin.g_idx.size();
            } else if (info.group_size > 0) {
                gin.in_features = gin.scale_groups * static_cast<uint64_t>(info.group_size);
            } else if (info.bits != 3) {
                gin.in_features = gin.qweight.shape.empty()
                                      ? 0
                                      : gin.qweight.shape[0] * (32u / static_cast<uint32_t>(info.bits));
            }
            std::vector<float> decoded;
            if (!qa::dequant_gptq(gin, decoded, error)) {
                error = "gptq adapter ('" + prefix + "'): " + error;
                return false;
            }
            output.push_back(make_f32_source(prefix + ".weight",
                                             {gin.out_features, gin.in_features},
                                             std::move(decoded)));
            consumed.insert(name);
            consumed.insert(scales_t->name);
        }
        if (!saw_packed) {
            error = "gptq adapter: quantization_config declares gptq but no .qweight "
                    "tensors were found in the checkpoint";
            return false;
        }
    } else if (info.kind == QuantConfigInfo::Kind::Awq) {
        adapter_name = "awq";
        for (size_t ti = 0; ti < input.size(); ++ti) {
            const std::string& name = input[ti].name;
            if (!ends_with(name, ".qweight")) continue;
            saw_packed = true;
            const std::string prefix = name.substr(0, name.size() - 8);
            const SourceTensor* scales_t = find_tensor(prefix + ".scales");
            if (scales_t == nullptr) {
                error = "awq adapter: missing scales tensor for '" + prefix + "'";
                return false;
            }
            qa::AwqInput ain;
            ain.bits = info.bits;
            ain.group_size = info.group_size;
            if (!quant_tensor_words(input[ti], ain.qweight, error)) return false;
            std::vector<float> scales;
            if (!quant_tensor_floats(*scales_t, scales, error)) return false;
            if (scales_t->shape.size() != 2) {
                error = "awq adapter: scales for '" + prefix + "' must be 2-D [groups, out]";
                return false;
            }
            ain.scale_groups = scales_t->shape[0];
            ain.out_features = scales_t->shape[1];
            ain.in_features = ain.qweight.shape.empty() ? 0 : ain.qweight.shape[0];
            ain.scales = std::move(scales);
            if (const SourceTensor* zeros_t = find_tensor(prefix + ".qzeros")) {
                if (!quant_tensor_words(*zeros_t, ain.qzeros, error)) return false;
                ain.has_qzeros = true;
                consumed.insert(zeros_t->name);
            } else if (info.zero_point) {
                error = "awq adapter: zero_point=true for '" + prefix +
                        "' but no qzeros tensor exists (symmetric fallback requires "
                        "zero_point=false in quantization_config)";
                return false;
            }
            std::vector<float> decoded;
            if (!qa::dequant_awq(ain, decoded, error)) {
                error = "awq adapter ('" + prefix + "'): " + error;
                return false;
            }
            output.push_back(make_f32_source(prefix + ".weight",
                                             {ain.out_features, ain.in_features},
                                             std::move(decoded)));
            consumed.insert(name);
            consumed.insert(scales_t->name);
        }
        if (!saw_packed) {
            error = "awq adapter: quantization_config declares awq but no .qweight "
                    "tensors were found in the checkpoint";
            return false;
        }
    } else if (info.kind == QuantConfigInfo::Kind::AwqGemv) {
        adapter_name = "awq-gemv";
        const uint32_t pack = 32u / static_cast<uint32_t>(info.bits);
        for (size_t ti = 0; ti < input.size(); ++ti) {
            const std::string& name = input[ti].name;
            if (!ends_with(name, ".qweight")) continue;
            saw_packed = true;
            const std::string prefix = name.substr(0, name.size() - 8);
            const SourceTensor* scales_t = find_tensor(prefix + ".scales");
            if (scales_t == nullptr) {
                error = "awq gemv adapter: missing scales tensor for '" + prefix + "'";
                return false;
            }
            if (scales_t->shape.size() != 2) {
                error = "awq gemv adapter: scales for '" + prefix +
                        "' must be 2-D [out, padded_groups]";
                return false;
            }
            if (input[ti].shape.size() != 2) {
                error = "awq gemv adapter: qweight for '" + prefix +
                        "' must be 2-D [out, in/pack]";
                return false;
            }
            qa::AwqGemvInput gin;
            gin.bits = info.bits;
            gin.group_size = info.group_size;
            gin.out_features = input[ti].shape[0];
            gin.in_features = input[ti].shape[1] * pack;
            gin.scales_width = scales_t->shape[1];
            if (!quant_tensor_words(input[ti], gin.qweight, error)) return false;
            if (!quant_tensor_floats(*scales_t, gin.scales, error)) return false;
            if (const SourceTensor* zeros_t = find_tensor(prefix + ".qzeros")) {
                if (!quant_tensor_words(*zeros_t, gin.qzeros, error)) return false;
                gin.has_qzeros = true;
                consumed.insert(zeros_t->name);
            } else if (info.zero_point) {
                error = "awq gemv adapter: zero_point=true for '" + prefix +
                        "' but no qzeros tensor exists";
                return false;
            }
            std::vector<float> decoded;
            if (!qa::dequant_awq_gemv(gin, decoded, error)) {
                error = "awq gemv adapter ('" + prefix + "'): " + error;
                return false;
            }
            output.push_back(make_f32_source(prefix + ".weight",
                                             {gin.out_features, gin.in_features},
                                             std::move(decoded)));
            consumed.insert(name);
            consumed.insert(scales_t->name);
        }
        if (!saw_packed) {
            error = "awq gemv adapter: quantization_config declares awq/gemv but no "
                    ".qweight tensors were found in the checkpoint";
            return false;
        }
    } else if (info.kind == QuantConfigInfo::Kind::AwqGemvFast) {
        adapter_name = "awq-gemv-fast";
        for (size_t ti = 0; ti < input.size(); ++ti) {
            const std::string& name = input[ti].name;
            if (!ends_with(name, ".qweight")) continue;
            saw_packed = true;
            const std::string prefix = name.substr(0, name.size() - 8);
            const SourceTensor* scales_t = find_tensor(prefix + ".scales");
            if (scales_t == nullptr) {
                error = "awq gemv_fast adapter: missing scales tensor for '" + prefix + "'";
                return false;
            }
            if (scales_t->shape.size() != 2 || input[ti].shape.size() != 2) {
                error = "awq gemv_fast adapter: scales/qweight for '" + prefix +
                        "' must be 2-D ([padded_groups, out] / [out/4, in])";
                return false;
            }
            qa::AwqGemvFastInput gin;
            gin.bits = info.bits;
            gin.group_size = info.group_size;
            gin.out_features = scales_t->shape[1];
            gin.in_features = input[ti].shape[1];
            gin.scales_rows = scales_t->shape[0];
            if (!quant_tensor_u16s(input[ti], gin.qweight, error)) return false;
            if (!quant_tensor_floats(*scales_t, gin.scales, error)) return false;
            if (const SourceTensor* zeros_t = find_tensor(prefix + ".qzeros")) {
                if (!quant_tensor_floats(*zeros_t, gin.qzeros, error)) return false;
                gin.has_qzeros = true;
                consumed.insert(zeros_t->name);
            } else if (info.zero_point) {
                error = "awq gemv_fast adapter: zero_point=true for '" + prefix +
                        "' but no qzeros tensor exists";
                return false;
            }
            std::vector<float> decoded;
            if (!qa::dequant_awq_gemv_fast(gin, decoded, error)) {
                error = "awq gemv_fast adapter ('" + prefix + "'): " + error;
                return false;
            }
            output.push_back(make_f32_source(prefix + ".weight",
                                             {gin.out_features, gin.in_features},
                                             std::move(decoded)));
            consumed.insert(name);
            consumed.insert(scales_t->name);
        }
        if (!saw_packed) {
            error = "awq gemv_fast adapter: quantization_config declares "
                    "awq/gemv_fast but no .qweight tensors were found in the checkpoint";
            return false;
        }
    } else if (info.kind == QuantConfigInfo::Kind::Bnb8) {
        adapter_name = "bitsandbytes-8bit";
        for (size_t ti = 0; ti < input.size(); ++ti) {
            const std::string& name = input[ti].name;
            if (!ends_with(name, ".SCB")) continue;
            saw_packed = true;
            // SCB key is prefix + "SCB" where prefix ends with '.', the
            // int8 weight lives at prefix + "weight".
            const std::string module_prefix = name.substr(0, name.size() - 3);
            const std::string weight_name = module_prefix + "weight";
            const SourceTensor* weight_t = find_tensor(weight_name);
            if (weight_t == nullptr) {
                error = "bnb 8bit adapter: SCB tensor '" + name + "' has no int8 weight '" +
                        weight_name + "'";
                return false;
            }
            if (weight_t->shape.size() != 2) {
                error = "bnb 8bit adapter: weight '" + weight_name + "' must be 2-D";
                return false;
            }
            if (weight_t->dtype != "I8") {
                error = "bnb 8bit adapter: weight '" + weight_name +
                        "' must be I8, got '" + weight_t->dtype + "'";
                return false;
            }
            qa::Bnb8Input bin;
            bin.rows = weight_t->shape[0];
            bin.cols = weight_t->shape[1];
            bin.codes.resize(weight_t->raw_bytes.size());
            for (size_t i = 0; i < weight_t->raw_bytes.size(); ++i) {
                bin.codes[i] = static_cast<int32_t>(static_cast<int8_t>(weight_t->raw_bytes[i]));
            }
            if (!quant_tensor_floats(input[ti], bin.row_scales, error)) return false;
            std::vector<float> decoded;
            if (!qa::dequant_bnb_8bit(bin, decoded, error)) {
                error = "bnb 8bit adapter ('" + weight_name + "'): " + error;
                return false;
            }
            output.push_back(
                make_f32_source(weight_name, {bin.rows, bin.cols}, std::move(decoded)));
            consumed.insert(weight_name);
            consumed.insert(name);
            if (const SourceTensor* fmt_t = find_tensor(module_prefix + "weight_format")) {
                consumed.insert(fmt_t->name);
            }
        }
        if (!saw_packed) {
            error = "bnb 8bit adapter: quantization_config declares load_in_8bit but "
                    "no .SCB tensors were found in the checkpoint";
            return false;
        }
    } else if (info.kind == QuantConfigInfo::Kind::Bnb4) {
        adapter_name = info.nf4 ? "bitsandbytes-nf4" : "bitsandbytes-fp4";
        for (size_t ti = 0; ti < input.size(); ++ti) {
            const std::string& name = input[ti].name;
            if (!ends_with(name, ".weight.absmax")) continue;
            saw_packed = true;
            const std::string weight_name = name.substr(0, name.size() - 7); // strip ".absmax"
            const SourceTensor* packed_t = find_tensor(weight_name);
            if (packed_t == nullptr) {
                error = "bnb adapter: absmax tensor '" + name + "' has no packed weight '" +
                        weight_name + "'";
                return false;
            }
            if (packed_t->shape.size() != 2) {
                error = "bnb adapter: packed weight '" + weight_name + "' must be 2-D";
                return false;
            }
            qa::BnbInput bin;
            bin.nf4 = info.nf4;
            bin.blocksize = static_cast<int>(info.bnb_blocksize);
            bin.rows = packed_t->shape[0];
            const uint64_t packed_cols = packed_t->shape[1];
            if (!quant_tensor_u8(*packed_t, bin.packed, error)) return false;
            const SourceTensor& absmax_t = input[ti];
            const bool absmax_is_codes = absmax_t.dtype == "U8" || absmax_t.dtype == "I8";
            const SourceTensor* nested_t = find_tensor(weight_name + ".nested_absmax");
            const SourceTensor* nested_map_t = find_tensor(weight_name + ".nested_quant_map");
            const SourceTensor* nested_off_t =
                find_tensor(weight_name + ".nested_absmax_offset");
            if (nested_off_t == nullptr) {
                nested_off_t = find_tensor(weight_name + ".quant_state.offset");
            }
            bin.double_quant = info.double_quant || nested_t != nullptr;
            uint64_t absmax_count = 0;
            if (bin.double_quant) {
                if (!absmax_is_codes) {
                    error = "bnb adapter: double-quant checkpoint '" + weight_name +
                            "' must store absmax codes as U8/I8";
                    return false;
                }
                if (!quant_tensor_u8(absmax_t, bin.absmax_codes, error)) return false;
                absmax_count = bin.absmax_codes.size();
                if (nested_t == nullptr || nested_map_t == nullptr) {
                    error = "bnb adapter: double-quant checkpoint '" + weight_name +
                            "' is missing nested_absmax/nested_quant_map tensors";
                    return false;
                }
                if (!quant_tensor_floats(*nested_t, bin.nested_absmax, error)) return false;
                if (!quant_tensor_floats(*nested_map_t, bin.nested_quant_map, error)) {
                    return false;
                }
                if (nested_off_t != nullptr) {
                    if (!quant_tensor_floats(*nested_off_t, bin.nested_absmax_offset, error)) {
                        return false;
                    }
                    consumed.insert(nested_off_t->name);
                } else {
                    const uint64_t nblocks =
                        (absmax_count + static_cast<uint64_t>(bin.nested_blocksize) - 1) /
                        static_cast<uint64_t>(bin.nested_blocksize);
                    bin.nested_absmax_offset.assign(static_cast<size_t>(nblocks), 0.0f);
                }
                consumed.insert(nested_t->name);
                consumed.insert(nested_map_t->name);
            } else {
                if (!quant_tensor_floats(absmax_t, bin.absmax, error)) return false;
                absmax_count = bin.absmax.size();
            }
            if (const SourceTensor* qmap_t = find_tensor(weight_name + ".quant_map")) {
                if (!quant_tensor_floats(*qmap_t, bin.quant_map, error)) return false;
                consumed.insert(qmap_t->name);
            }
            // cols: even packed width preferred; the odd trailing-column
            // case is accepted only when the absmax count proves it.
            const uint64_t bs = static_cast<uint64_t>(bin.blocksize);
            auto blocks_for = [bs](uint64_t rows, uint64_t cols) {
                return (rows * cols + bs - 1) / bs;
            };
            if (blocks_for(bin.rows, packed_cols * 2) == absmax_count) {
                bin.cols = packed_cols * 2;
            } else if (blocks_for(bin.rows, packed_cols * 2 - 1) == absmax_count &&
                       packed_cols > 0) {
                bin.cols = packed_cols * 2 - 1;
            } else {
                error = "bnb adapter: absmax count disagrees with packed shape for '" +
                        weight_name + "'";
                return false;
            }
            std::vector<float> decoded;
            if (!qa::dequant_bnb_4bit(bin, decoded, error)) {
                error = "bnb adapter ('" + weight_name + "'): " + error;
                return false;
            }
            output.push_back(
                make_f32_source(weight_name, {bin.rows, bin.cols}, std::move(decoded)));
            consumed.insert(weight_name);
            consumed.insert(name);
            if (const SourceTensor* qstate_t = find_tensor(weight_name + ".quant_state")) {
                (void)qstate_t; // legacy marker tensor: consumed below if present
                consumed.insert(qstate_t->name);
            }
        }
        if (!saw_packed) {
            error = "bnb adapter: quantization_config declares bitsandbytes 4-bit but no "
                    ".weight.absmax tensors were found in the checkpoint";
            return false;
        }
    }

    // FP8 pass: F8 tensors always (direct or scaled); FP tensors only when
    // the config declares fp8 pseudoquant sidecars.
    {
        auto scale_sibling = [&find_tensor](const std::string& wname) -> const SourceTensor* {
            if (const SourceTensor* s = find_tensor(wname + "_scale_inv")) return s;
            if (const SourceTensor* s = find_tensor(wname + "_scale")) return s;
            if (ends_with(wname, ".weight")) {
                const std::string stem = wname.substr(0, wname.size() - 7);
                if (const SourceTensor* s = find_tensor(stem + ".scale")) return s;
            }
            return nullptr;
        };
        if (info.kind == QuantConfigInfo::Kind::Fp8) {
            static const char* kActivationSuffixes[] = {".activation_scale", "_activation_scale",
                                                        ".input_scale", ".qscale_act"};
            for (const SourceTensor& tensor : input) {
                for (const char* suffix : kActivationSuffixes) {
                    if (ends_with(tensor.name, suffix)) {
                        dropped.push_back(tensor.name);
                        consumed.insert(tensor.name);
                        break;
                    }
                }
            }
        }
        bool saw_fp8 = false;
        for (size_t ti = 0; ti < input.size(); ++ti) {
            SourceTensor& tensor = input[ti];
            if (consumed.count(tensor.name) != 0) continue;
            const bool is_e4m3 = tensor.dtype == "F8_E4M3";
            const bool is_e5m2 = tensor.dtype == "F8_E5M2";
            const bool is_fp = tensor.dtype == "F32" || tensor.dtype == "F16" ||
                               tensor.dtype == "BF16";
            if (!is_e4m3 && !is_e5m2 && !(info.kind == QuantConfigInfo::Kind::Fp8 && is_fp)) {
                continue;
            }
            const SourceTensor* scale_t = scale_sibling(tensor.name);
            if (is_fp && scale_t == nullptr) continue; // plain FP tensor: normal path
            if (tensor.shape.size() > 2) {
                error = "fp8 adapter: weight '" + tensor.name + "' must be at most 2-D";
                return false;
            }
            const uint64_t rows = tensor.shape.empty() ? 1 : tensor.shape[0];
            const uint64_t cols = tensor.shape.size() > 1 ? tensor.shape[1] : 1;
            qa::Fp8ScaleMode mode = qa::Fp8ScaleMode::None;
            uint64_t block_rows = 0;
            uint64_t block_cols = 0;
            std::vector<float> scales;
            if (scale_t != nullptr) {
                if (!quant_tensor_floats(*scale_t, scales, error)) return false;
                if (!select_fp8_scale_mode(rows, cols, scale_t->shape, scales.size(), info, mode,
                                           block_rows, block_cols, error)) {
                    error = "fp8 adapter ('" + tensor.name + "'): " + error;
                    return false;
                }
                consumed.insert(scale_t->name);
            }
            saw_fp8 = true;
            std::vector<float> decoded;
            if (is_fp) {
                if (!quant_tensor_floats(tensor, decoded, error)) return false;
                for (uint64_t r = 0; r < rows; ++r) {
                    for (uint64_t c = 0; c < cols; ++c) {
                        const uint64_t idx = r * cols + c;
                        float scale = 1.0f;
                        if (mode == qa::Fp8ScaleMode::Scalar) scale = scales[0];
                        else if (mode == qa::Fp8ScaleMode::PerRow) scale = scales[static_cast<size_t>(r)];
                        else if (mode == qa::Fp8ScaleMode::Block2D) {
                            const uint64_t grid_cols = (cols + block_cols - 1) / block_cols;
                            scale = scales[static_cast<size_t>((r / block_rows) * grid_cols +
                                                               (c / block_cols))];
                        }
                        decoded[static_cast<size_t>(idx)] *= scale;
                    }
                }
            } else {
                if (!qa::dequant_fp8(tensor.raw_bytes, rows, cols, is_e4m3, mode, scales,
                                     block_rows, block_cols, decoded, error)) {
                    error = "fp8 adapter ('" + tensor.name + "'): " + error;
                    return false;
                }
            }
            output.push_back(make_f32_source(tensor.name, tensor.shape, std::move(decoded)));
            consumed.insert(tensor.name);
        }
        if (saw_fp8 && adapter_name.empty()) adapter_name = "fp8";
        if (info.kind == QuantConfigInfo::Kind::Fp8 && !saw_fp8) {
            error = "fp8 adapter: quantization_config declares fp8 but no FP8 or "
                    "scale-paired tensors were found in the checkpoint";
            return false;
        }
    }

    for (SourceTensor& tensor : input) {
        if (consumed.count(tensor.name) != 0) continue;
        if (tensor.dtype == "F32" || tensor.dtype == "F16" || tensor.dtype == "BF16") {
            output.push_back(std::move(tensor));
        } else if (allow_mxfp4_parts && tensor.dtype == "U8") {
            // MXFP4 packed blocks/scales pass through verbatim; the
            // gpt-oss/ergo converters repack them in their pre-passes.
            output.push_back(std::move(tensor));
        } else if (allow_eagle3_d2t && tensor.name == "d2t" &&
                   (tensor.dtype == "I64" || tensor.dtype == "I32")) {
            // Eagle3 d2t vocab mapping passes through verbatim; the
            // eagle3 converter offsets/range-checks it in its emit path.
            output.push_back(std::move(tensor));
        } else {
            error = "unsupported safetensors dtype '" + tensor.dtype + "' for tensor " +
                    tensor.name +
                    " (supported: F32, F16, BF16, F8_E4M3, F8_E5M2, plus packed "
                    "GPTQ/AWQ/bitsandbytes parts handled by the checkpoint adapters)";
            return false;
        }
    }
    return true;
}

// ---- sentencepiece (.model) tokenizer: minimal protobuf reader ----------
// The pinned converter reads tokenizer.model through the sentencepiece
// library (IdToPiece/GetScore/IsUnknown/...). The binary is a ModelProto:
// field 1 is the repeated SentencePiece message, whose field 1 is the piece
// string, field 2 the float score and field 3 the type enum
// (NORMAL=1 UNKNOWN=2 CONTROL=3 USER_DEFINED=4 UNUSED=5 BYTE=6). Only those
// fields are consumed; every other field is skipped by wire type. This is a
// read-only wire-format parser over the documented proto layout, written for
// this converter (no protobuf dependency).

struct SpmPiece {
    std::string piece;
    float score = 0.0f;
    int32_t type = 1; // NORMAL
};

struct ProtoCursor {
    const uint8_t* p = nullptr;
    const uint8_t* end = nullptr;

    bool varint(uint64_t& out) {
        out = 0;
        int shift = 0;
        while (p < end && shift < 70) {
            const uint8_t byte = *p++;
            out |= static_cast<uint64_t>(byte & 0x7F) << shift;
            if ((byte & 0x80) == 0) return true;
            shift += 7;
        }
        return false;
    }

    bool length_delimited(const uint8_t*& data, size_t& len) {
        uint64_t size = 0;
        if (!varint(size) || size > static_cast<uint64_t>(end - p)) return false;
        data = p;
        len = static_cast<size_t>(size);
        p += size;
        return true;
    }

    bool skip(uint32_t wire_type) {
        switch (wire_type) {
            case 0: {
                uint64_t ignored = 0;
                return varint(ignored);
            }
            case 1:
                if (static_cast<size_t>(end - p) < 8) return false;
                p += 8;
                return true;
            case 2: {
                const uint8_t* data = nullptr;
                size_t len = 0;
                return length_delimited(data, len);
            }
            case 5:
                if (static_cast<size_t>(end - p) < 4) return false;
                p += 4;
                return true;
            default:
                return false;
        }
    }
};

bool parse_spm_piece(const uint8_t* data, size_t len, SpmPiece& piece, std::string& error) {
    ProtoCursor cur{data, data + len};
    while (cur.p < cur.end) {
        uint64_t tag = 0;
        if (!cur.varint(tag)) { error = "truncated sentencepiece piece message"; return false; }
        const uint64_t field = tag >> 3;
        const uint32_t wire = static_cast<uint32_t>(tag & 7U);
        if (field == 0) { error = "sentencepiece piece message has field number 0"; return false; }
        if (field == 1 && wire == 2) {
            const uint8_t* bytes = nullptr;
            size_t size = 0;
            if (!cur.length_delimited(bytes, size)) { error = "truncated sentencepiece piece string"; return false; }
            piece.piece.assign(reinterpret_cast<const char*>(bytes), size);
        } else if (field == 2 && wire == 5) {
            if (static_cast<size_t>(cur.end - cur.p) < 4) { error = "truncated sentencepiece piece score"; return false; }
            uint32_t bits = 0;
            std::memcpy(&bits, cur.p, sizeof(bits));
            cur.p += 4;
            std::memcpy(&piece.score, &bits, sizeof(piece.score));
        } else if (field == 3 && wire == 0) {
            uint64_t value = 0;
            if (!cur.varint(value)) { error = "truncated sentencepiece piece type"; return false; }
            piece.type = static_cast<int32_t>(static_cast<uint32_t>(value));
        } else if (!cur.skip(wire)) {
            error = "unsupported wire type in sentencepiece piece message";
            return false;
        }
    }
    return cur.p == cur.end;
}

bool parse_spm_model(const std::string& bytes, std::vector<SpmPiece>& pieces, std::string& error,
                     std::optional<bool>* add_dummy_prefix_out = nullptr) {
    ProtoCursor cur{reinterpret_cast<const uint8_t*>(bytes.data()),
                    reinterpret_cast<const uint8_t*>(bytes.data() + bytes.size())};
    while (cur.p < cur.end) {
        uint64_t tag = 0;
        if (!cur.varint(tag)) { error = "truncated sentencepiece model (bad field tag)"; return false; }
        const uint64_t field = tag >> 3;
        const uint32_t wire = static_cast<uint32_t>(tag & 7U);
        if (field == 0) { error = "sentencepiece model has field number 0"; return false; }
        if (field == 1 && wire == 2) {
            const uint8_t* data = nullptr;
            size_t len = 0;
            if (!cur.length_delimited(data, len)) { error = "truncated sentencepiece piece entry"; return false; }
            SpmPiece piece;
            if (!parse_spm_piece(data, len, piece, error)) return false;
            pieces.push_back(std::move(piece));
        } else if (field == 3 && wire == 2 && add_dummy_prefix_out != nullptr) {
            // ModelProto.normalizer_spec (field 3); NormalizerSpec.add_dummy_prefix is field 3 (proto default true).
            const uint8_t* data = nullptr;
            size_t len = 0;
            if (!cur.length_delimited(data, len)) { error = "truncated sentencepiece normalizer spec"; return false; }
            ProtoCursor inner{data, data + len};
            while (inner.p < inner.end) {
                uint64_t inner_tag = 0;
                if (!inner.varint(inner_tag)) break;
                const uint64_t inner_field = inner_tag >> 3;
                const uint32_t inner_wire = static_cast<uint32_t>(inner_tag & 7U);
                if (inner_field == 3 && inner_wire == 0) {
                    uint64_t value = 0;
                    if (!inner.varint(value)) break;
                    *add_dummy_prefix_out = value != 0;
                } else if (!inner.skip(inner_wire)) {
                    break;
                }
            }
        } else if (!cur.skip(wire)) {
            error = "unsupported wire type in sentencepiece model";
            return false;
        }
    }
    if (pieces.empty()) { error = "sentencepiece model contains no pieces"; return false; }
    return true;
}

// Pinned does_token_look_special: token texts that the
// sentencepiece vocab builder promotes to CONTROL even when not flagged special.
bool spm_token_looks_special(const std::string& token) {
    if (token == "<pad>" || token == "<mask>" || token == "<2mass>" || token == "[@BOS@]") return true;
    if (starts_with(token, "<|") && ends_with(token, "|>")) return true;
    // U+FF5C fullwidth vertical bar, as in deepseek-coder style tokens.
    if (starts_with(token, "<\xef\xbd\x9c") && ends_with(token, "\xef\xbd\x9c>")) return true;
    if (starts_with(token, "<unused") && ends_with(token, ">")) return true;
    return false;
}

std::string replace_all_bytes(std::string text, const std::string& from, const std::string& to) {
    if (from.empty()) return text;
    size_t pos = 0;
    while ((pos = text.find(from, pos)) != std::string::npos) {
        text.replace(pos, from.size(), to);
        pos += to.size();
    }
    return text;
}

std::vector<float> to_floats(const SourceTensor& tensor) {
    std::vector<float> out(tensor.f32_bytes.size() / sizeof(float));
    if (!out.empty()) std::memcpy(out.data(), tensor.f32_bytes.data(), tensor.f32_bytes.size());
    return out;
}

void store_floats(SourceTensor& tensor, const std::vector<float>& values) {
    tensor.f32_bytes.resize(values.size() * sizeof(float));
    if (!values.empty()) std::memcpy(tensor.f32_bytes.data(), values.data(), values.size() * sizeof(float));
}

std::vector<float> transpose_floats(const std::vector<float>& data, uint64_t rows, uint64_t cols) {
    std::vector<float> out(data.size());
    for (uint64_t r = 0; r < rows; ++r) {
        for (uint64_t c = 0; c < cols; ++c) {
            out[static_cast<size_t>(c * rows + r)] = data[static_cast<size_t>(r * cols + c)];
        }
    }
    return out;
}

// Interleaved per-head qkv rows -> [all q heads, all k heads, all v heads].
std::vector<float> regroup_qkv_interleaved(const std::vector<float>& data, uint64_t rows, uint64_t cols, uint64_t n_head) {
    std::vector<float> out(data.size());
    const uint64_t head_dim = rows / (3 * n_head);
    for (uint64_t h = 0; h < n_head; ++h) {
        for (uint64_t part = 0; part < 3; ++part) {
            const uint64_t src_row = (h * 3 + part) * head_dim;
            const uint64_t dst_row = (part * n_head + h) * head_dim;
            std::memcpy(&out[static_cast<size_t>(dst_row * cols)],
                        &data[static_cast<size_t>(src_row * cols)],
                        static_cast<size_t>(head_dim * cols * sizeof(float)));
        }
    }
    return out;
}

// Falcon grouped qkv rows -> [all q, all k, all v] blocks.
std::vector<float> regroup_qkv_grouped(const std::vector<float>& data, uint64_t rows, uint64_t cols, uint64_t n_head, uint64_t n_kv) {
    std::vector<float> out(data.size());
    const uint64_t head_dim = rows / (n_head + 2 * n_kv);
    const uint64_t q_per_kv = n_head / n_kv;
    for (uint64_t g = 0; g < n_kv; ++g) {
        const uint64_t group_row = g * (q_per_kv + 2) * head_dim;
        const uint64_t q_dst = g * q_per_kv * head_dim;
        std::memcpy(&out[static_cast<size_t>(q_dst * cols)],
                    &data[static_cast<size_t>(group_row * cols)],
                    static_cast<size_t>(q_per_kv * head_dim * cols * sizeof(float)));
        const uint64_t k_dst = n_head * head_dim + g * head_dim;
        std::memcpy(&out[static_cast<size_t>(k_dst * cols)],
                    &data[static_cast<size_t>((group_row + q_per_kv * head_dim) * cols)],
                    static_cast<size_t>(head_dim * cols * sizeof(float)));
        const uint64_t v_dst = n_head * head_dim + n_kv * head_dim + g * head_dim;
        std::memcpy(&out[static_cast<size_t>(v_dst * cols)],
                    &data[static_cast<size_t>((group_row + (q_per_kv + 1) * head_dim) * cols)],
                    static_cast<size_t>(head_dim * cols * sizeof(float)));
    }
    return out;
}

} // namespace

// Chameleon _reverse_hf_permute: take x[0] (first head_dim floats), reverse
// the within-head interleave [view(2,k).t()], then replicate per head.
std::vector<float> chameleon_reverse_hf_permute(const std::vector<float>& in, uint64_t n_heads, uint64_t hidden_dim) {
    if (n_heads == 0 || in.empty()) return {};
    const uint64_t head_dim = hidden_dim / n_heads;
    if (head_dim == 0 || head_dim % 2 != 0) return {};
    if (in.size() < head_dim) return {};
    const uint64_t k = head_dim / 2;
    std::vector<float> row(static_cast<size_t>(head_dim));
    for (uint64_t a = 0; a < k; ++a) {
        for (uint64_t b = 0; b < 2; ++b) {
            row[static_cast<size_t>(a * 2 + b)] = in[static_cast<size_t>(b * k + a)];
        }
    }
    std::vector<float> out(static_cast<size_t>(n_heads * head_dim));
    for (uint64_t h = 0; h < n_heads; ++h) {
        std::copy(row.begin(), row.end(), out.begin() + static_cast<std::ptrdiff_t>(h * head_dim));
    }
    return out;
}

bool permute_attention_rows(std::vector<float>& data, uint64_t rows, uint64_t cols, uint64_t n_head) {
    if (n_head == 0 || rows % (2 * n_head) != 0) return false;
    if (data.size() != rows * cols) return false;
    const uint64_t half_rows = rows / (2 * n_head);
    std::vector<float> out(data.size());
    for (uint64_t head = 0; head < n_head; ++head) {
        for (uint64_t a = 0; a < 2; ++a) {
            for (uint64_t r = 0; r < half_rows; ++r) {
                const uint64_t src_row = (head * 2 + a) * half_rows + r;
                const uint64_t dst_row = (head * half_rows + r) * 2 + a;
                std::memcpy(&out[static_cast<size_t>(dst_row * cols)],
                            &data[static_cast<size_t>(src_row * cols)],
                            static_cast<size_t>(cols * sizeof(float)));
            }
        }
    }
    data = std::move(out);
    return true;
}

// Inverse of permute_attention_rows (rotate-half interleaved layout ->
// half-split layout), mirroring pinned _unpermute_for_rope.
bool unpermute_attention_rows(std::vector<float>& data, uint64_t rows, uint64_t cols, uint64_t n_head) {
    if (n_head == 0 || rows % (2 * n_head) != 0) return false;
    if (data.size() != rows * cols) return false;
    const uint64_t half_rows = rows / (2 * n_head);
    std::vector<float> out(data.size());
    for (uint64_t head = 0; head < n_head; ++head) {
        for (uint64_t a = 0; a < 2; ++a) {
            for (uint64_t r = 0; r < half_rows; ++r) {
                const uint64_t src_row = (head * half_rows + r) * 2 + a;
                const uint64_t dst_row = (head * 2 + a) * half_rows + r;
                std::memcpy(&out[static_cast<size_t>(dst_row * cols)],
                            &data[static_cast<size_t>(src_row * cols)],
                            static_cast<size_t>(cols * sizeof(float)));
            }
        }
    }
    data = std::move(out);
    return true;
}

namespace {

// ---- architecture registry ---------------------------------------------------
// Wire names below are the pinned TENSOR_NAMES / MODEL_ARCH_NAMES strings.
// HF patterns are the pinned tensor_mapping.py entries (comments there name
// the architecture each pattern was added for); per-class modify_tensors
// behavior (permute, norm shift, fused splits, regrouping) is encoded as
// spec flags / split handlers further below.

enum class SpecId {
    Llama, Qwen2, Qwen3, InternLm3, Granite, Gemma, Gemma2, Gemma3, Phi2, Phi3,
    InternLm2, Baichuan, Bitnet, StableLm, Exaone, Olmo2, GptNeoX, Falcon, Bloom,
    Gpt2, Qwen, Orion, Maincoder, Nanbeige, Arcee, Xverse, MiniCpm, Mpt, Refact, OpenElm,
    Qwen2Moe, Qwen3Moe, Mixtral, Olmoe, PhiMoe,
    Apertus, Apertus1p5, Afmoe, Kolibri1, CodeShell, StarCoder, StarCoder2, Dream,
    Dots1, Maple, Flint, DomynEdge, PanguEmbed, Olmo, SeedOss, RuGpt3xl,
    GraniteSwa, SmolLm3, LlamaEmbedNemotron,
    Arctic,
    Llada, LladaMoe, SmallThinker, Mellum, GroveMoe, K2Horizon, Laguna,
    BailingMoe, BailingMoe2, SarvamMoe,
    Spark2_5, Ernie4_5, Ernie4_5_Moe, Plm, Ricursive, HrmText, Talkie, Jais, Jais2,
    GraniteMoe, GraniteMoeSwa, Exaone4, ExaoneMoe, MiniCpm3, MiniCpm5Moe,
    Cohere, Helium, GraniteHybrid,
    Dbrx, Chameleon, Grok, Nemotron,
    Deci, Jamba, Cohere2, Limite,
    GptOss, Ergo, Cohere2Moe, ChatGlm, VaultGemma,
    Mamba, Mamba2, FalconH1, Step35,
    Deepseek, Deepseek2, Deepseek32,
    Glm4, Glm4Moe, GlmDsa, Glm4MoeLite,
    HunyuanDense, HunyuanMoe, Minimax01, MinimaxM2,
    Plamo, Plamo2, Plamo3,
    Mimo2, Zaya1,
    Sarashina2, Xing40, Dots3Note,
    HyV4, BailingMoe3,
    Ministral3, BioGpt, MuseSpark,
    Beam, Llama4, Qwen3Next, CloverMoe, Qwen35, Qwen35Moe,
    Metis16, Raon1Mini,
    KimiLinear,
    Lfm2, Lfm2Moe, Lfm3,
    GraniteSwitch,
    NemotronH, MinimaxM3, MistralMoe, Eagle3, MistralDense,
};

// Per-expert tensor pattern: hf contains "{bid}" and "{eid}"; wire contains "{bid}".
struct ExpertRule {
    const char* hf;
    const char* wire;
    // Config keys for this family's expected expert count (empty = fall back
    // to the shared num_local_experts/num_experts/n_routed_experts lookup).
    std::vector<const char*> count_keys;
    bool count_halved = false; // family count is half the routed count (grovemoe chunk experts)
};

struct NameRule {
    const char* hf;   // may contain "{bid}"
    const char* wire; // may contain "{bid}"
};

struct ArchSpec {
    SpecId id;
    const char* wire_arch;
    std::vector<const char*> hf_archs; // exact HF architectures[0] / model_type values
    std::vector<NameRule> rules;
    const char* tokenizer_model = "gpt2";
    bool legacy_meta = false;          // llama/qwen2 L8 metadata emission, preserved
    bool generic_meta = true;          // TextModel base emission (when not legacy/custom-only)
    bool permute_qk = false;           // LlamaModel.permute on q_proj/k_proj
    bool permute_qk_eff = false;       // reverse_hf_permute variant (xverse)
    bool norm_plus_one = false;        // gemma norm.weight += 1
    bool weight_quant = false;         // bitnet ternary quantize
    bool transpose_conv1d = false;     // gpt2 Conv1D weights
    bool regroup_interleaved = false;  // gptneox/bloom qkv regroup
    bool regroup_grouped = false;      // falcon qkv regroup
    bool skip_lm_head = false;         // gemma filters lm_head.weight out
    bool skip_buffers = false;         // gpt2 .attn.bias/.attn.masked_bias buffers
    bool multimodal_skip = true;       // TextModel.filter_tensors multimodal skip
    bool gen_rope_freqs = false;       // llama3 rope_freqs generation
    bool rope_factors_extra = false;   // phi3/minicpm long/short rope factors
    bool spm_tokenizer = false;        // upstream vocab is sentencepiece (tokenizer.model preferred when present)
    std::vector<ExpertRule> experts;   // per-expert tensors stacked into 3D wire tensors
    bool moe_gate_up_split = false;    // aggregated mlp.experts.gate_up_proj split (qwen moe)
    bool xielu_scalars = false;        // apertus per-layer act_fn scalars -> xielu.* arrays
    bool fuse_separate_qkv = false;    // rugpt3xl separate q/k/v projections fused on load
    bool tie_skip_lm_head = false;     // pangu: drop lm_head.weight only when embeddings tied
};

std::vector<NameRule> llama_family_rules(bool gemma2_norms, bool qk_norms, bool prefixless) {
    std::vector<NameRule> rules = {
        {"model.embed_tokens", "token_embd"},
        {"model.norm", "output_norm"},
        {"lm_head", "output"},
        {"model.layers.{bid}.input_layernorm", "blk.{bid}.attn_norm"},
        {"model.layers.{bid}.self_attn.q_proj", "blk.{bid}.attn_q"},
        {"model.layers.{bid}.self_attn.k_proj", "blk.{bid}.attn_k"},
        {"model.layers.{bid}.self_attn.v_proj", "blk.{bid}.attn_v"},
        {"model.layers.{bid}.self_attn.o_proj", "blk.{bid}.attn_output"},
        {"model.layers.{bid}.mlp.gate_proj", "blk.{bid}.ffn_gate"},
        {"model.layers.{bid}.mlp.down_proj", "blk.{bid}.ffn_down"},
        {"model.layers.{bid}.mlp.up_proj", "blk.{bid}.ffn_up"},
    };
    if (gemma2_norms) {
        rules.push_back({"model.layers.{bid}.post_attention_layernorm", "blk.{bid}.post_attention_norm"});
        rules.push_back({"model.layers.{bid}.pre_feedforward_layernorm", "blk.{bid}.ffn_norm"});
        rules.push_back({"model.layers.{bid}.post_feedforward_layernorm", "blk.{bid}.post_ffw_norm"});
    } else {
        rules.push_back({"model.layers.{bid}.post_attention_layernorm", "blk.{bid}.ffn_norm"});
    }
    if (qk_norms) {
        rules.push_back({"model.layers.{bid}.self_attn.q_norm", "blk.{bid}.attn_q_norm"});
        rules.push_back({"model.layers.{bid}.self_attn.k_norm", "blk.{bid}.attn_k_norm"});
    }
    if (prefixless) {
        // L8 llama/qwen2 behavior: names without the model. wrapper also map.
        rules.push_back({"embed_tokens", "token_embd"});
        rules.push_back({"norm", "output_norm"});
        rules.push_back({"layers.{bid}.input_layernorm", "blk.{bid}.attn_norm"});
        rules.push_back({"layers.{bid}.post_attention_layernorm", "blk.{bid}.ffn_norm"});
        rules.push_back({"layers.{bid}.self_attn.q_proj", "blk.{bid}.attn_q"});
        rules.push_back({"layers.{bid}.self_attn.k_proj", "blk.{bid}.attn_k"});
        rules.push_back({"layers.{bid}.self_attn.v_proj", "blk.{bid}.attn_v"});
        rules.push_back({"layers.{bid}.self_attn.o_proj", "blk.{bid}.attn_output"});
        rules.push_back({"layers.{bid}.mlp.gate_proj", "blk.{bid}.ffn_gate"});
        rules.push_back({"layers.{bid}.mlp.down_proj", "blk.{bid}.ffn_down"});
        rules.push_back({"layers.{bid}.mlp.up_proj", "blk.{bid}.ffn_up"});
    }
    return rules;
}

const std::vector<ArchSpec>& specs() {
    static const std::vector<ArchSpec> all = [] {
        std::vector<ArchSpec> out;

        {   // llama (also MistralForCausalLM dense, which the pinned registry
            // routes through LlamaModel with wire arch "llama")
            ArchSpec spec;
            spec.id = SpecId::Llama;
            spec.wire_arch = "llama";
            spec.hf_archs = {"LlamaForCausalLM", "LLaMAForCausalLM", "LlamaModel", "MistralForCausalLM", "llama",
                             "CwmForCausalLM", "CwmModel", "cwm"};
            spec.rules = llama_family_rules(false, false, true);
            spec.tokenizer_model = "llama";
            spec.legacy_meta = true;
            spec.permute_qk = true;
            spec.multimodal_skip = false;
            spec.gen_rope_freqs = true;
            out.push_back(std::move(spec));
        }
        {   // eagle3 (LlamaModel eagle3 branch: 1-layer draft head on the
            // llama base; fc + enc.output_norm + attn_norm_2 extras;
            // detection by draft_vocab_size requires --target-model-dir)
            ArchSpec spec;
            spec.id = SpecId::Eagle3;
            spec.wire_arch = "eagle3";
            spec.hf_archs = {"LlamaForCausalLMEagle3", "Eagle3LlamaForCausalLM",
                             "Eagle3Speculator", "Eagle3DraftModel", "eagle3"};
            spec.rules = llama_family_rules(false, false, false);
            spec.rules.push_back({"model.layers.{bid}.hidden_norm", "blk.{bid}.attn_norm_2"});
            spec.rules.push_back({"fc", "fc"});
            spec.rules.push_back({"input_norm", "enc.output_norm"});
            spec.rules.push_back({"embed_tokens", "token_embd"});
            spec.rules.push_back({"norm", "output_norm"});
            spec.tokenizer_model = "llama";
            spec.permute_qk = true;
            spec.gen_rope_freqs = true;
            out.push_back(std::move(spec));
        }
        {   // qwen2 (legacy L8 emission preserved)
            ArchSpec spec;
            spec.id = SpecId::Qwen2;
            spec.wire_arch = "qwen2";
            spec.hf_archs = {"Qwen2ForCausalLM", "Qwen2Model", "KORMoForCausalLM", "qwen2",
                             "MinistralForCausalLM", "MinistralModel", "ministral"};
            spec.rules = llama_family_rules(false, false, true);
            spec.tokenizer_model = "gpt2";
            spec.legacy_meta = true;
            spec.multimodal_skip = false;
            out.push_back(std::move(spec));
        }
        {   // qwen3 (Qwen3Model on Qwen2Model; q/k norm tensors are the delta)
            ArchSpec spec;
            spec.id = SpecId::Qwen3;
            spec.wire_arch = "qwen3";
            spec.hf_archs = {"Qwen3ForCausalLM", "Qwen3Model", "qwen3"};
            spec.rules = llama_family_rules(false, true, false);
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // internlm3 (wire arch "llama", permutes q/k like LlamaModel)
            ArchSpec spec;
            spec.id = SpecId::InternLm3;
            spec.wire_arch = "llama";
            spec.hf_archs = {"InternLM3ForCausalLM"};
            spec.rules = llama_family_rules(false, false, false);
            spec.tokenizer_model = "llama";
            spec.permute_qk = true;
            spec.spm_tokenizer = true;
            out.push_back(std::move(spec));
        }
        {   // granite (LlamaModel subclass; head_dim ignored for rope dim)
            ArchSpec spec;
            spec.id = SpecId::Granite;
            spec.wire_arch = "granite";
            spec.hf_archs = {"GraniteForCausalLM", "granite", "HyperCLOVAXForCausalLM", "hyperclovax"};
            spec.rules = llama_family_rules(false, false, false);
            // HyperCLOVAX peri-layer post norms (absent in plain granite).
            spec.rules.push_back({"model.layers.{bid}.post_norm1", "blk.{bid}.attn_post_norm"});
            spec.rules.push_back({"model.layers.{bid}.post_norm2", "blk.{bid}.ffn_post_norm"});
            spec.tokenizer_model = "llama";
            spec.permute_qk = true;
            spec.gen_rope_freqs = true;
            out.push_back(std::move(spec));
        }
        {   // gemma (custom metadata; lm_head filtered; norms +1)
            ArchSpec spec;
            spec.id = SpecId::Gemma;
            spec.wire_arch = "gemma";
            spec.hf_archs = {"GemmaForCausalLM", "gemma"};
            spec.rules = llama_family_rules(false, false, false);
            spec.tokenizer_model = "llama";
            spec.generic_meta = false;
            spec.norm_plus_one = true;
            spec.skip_lm_head = true;
            spec.spm_tokenizer = true;
            out.push_back(std::move(spec));
        }
        {   // gemma2 (gemma + pre/post norms, softcapping, sliding window)
            ArchSpec spec;
            spec.id = SpecId::Gemma2;
            spec.wire_arch = "gemma2";
            spec.hf_archs = {"Gemma2ForCausalLM", "gemma2"};
            spec.rules = llama_family_rules(true, false, false);
            spec.tokenizer_model = "llama";
            spec.generic_meta = false;
            spec.norm_plus_one = true;
            spec.skip_lm_head = true;
            spec.spm_tokenizer = true;
            out.push_back(std::move(spec));
        }
        {   // vaultgemma (gemma2 variant without post-attention/post-ffw
            // norms; per-layer sliding pattern + query_pre_attn_scalar)
            ArchSpec spec;
            spec.id = SpecId::VaultGemma;
            spec.wire_arch = "gemma2";
            spec.hf_archs = {"VaultGemmaForCausalLM", "vaultgemma"};
            spec.rules = llama_family_rules(true, false, false);
            spec.tokenizer_model = "llama";
            spec.generic_meta = false;
            spec.norm_plus_one = true;
            spec.skip_lm_head = true;
            spec.spm_tokenizer = true;
            out.push_back(std::move(spec));
        }
        {   // ministral3 (Mistral-attention dense decoder; yarn rope +
            // llama4-style per-token attention temperature scaling on Q,
            // emitted as mistral3 metadata for the builder IR)
            ArchSpec spec;
            spec.id = SpecId::Ministral3;
            spec.wire_arch = "mistral3";
            spec.hf_archs = {"Ministral3ForCausalLM", "Ministral3Model", "ministral3"};
            spec.rules = llama_family_rules(false, false, false);
            spec.tokenizer_model = "llama";
            spec.generic_meta = false;
            spec.permute_qk = true;
            out.push_back(std::move(spec));
        }
        {   // mistral consolidated dense (MistralModel on consolidated
            // shards: native tok_embeddings/layers.* names, no q/k
            // permute; mistral3 wire carries yarn + temperature metadata)
            ArchSpec spec;
            spec.id = SpecId::MistralDense;
            spec.wire_arch = "mistral3";
            spec.hf_archs = {"MistralConsolidatedDense"};
            spec.rules = {
                {"tok_embeddings", "token_embd"},
                {"norm", "output_norm"},
                {"output", "output"},
                {"layers.{bid}.attention_norm", "blk.{bid}.attn_norm"},
                {"layers.{bid}.ffn_norm", "blk.{bid}.ffn_norm"},
                {"layers.{bid}.attention.wq", "blk.{bid}.attn_q"},
                {"layers.{bid}.attention.wk", "blk.{bid}.attn_k"},
                {"layers.{bid}.attention.wv", "blk.{bid}.attn_v"},
                {"layers.{bid}.attention.wo", "blk.{bid}.attn_output"},
                {"layers.{bid}.feed_forward.w1", "blk.{bid}.ffn_gate"},
                {"layers.{bid}.feed_forward.w3", "blk.{bid}.ffn_up"},
                {"layers.{bid}.feed_forward.w2", "blk.{bid}.ffn_down"},
            };
            spec.tokenizer_model = "llama";
            spec.generic_meta = false;
            out.push_back(std::move(spec));
        }
        {   // gemma3 text (conditional-generation checkpoints: vision tensors
            // are skipped by the TextModel multimodal filter)
            ArchSpec spec;
            spec.id = SpecId::Gemma3;
            spec.wire_arch = "gemma3";
            spec.hf_archs = {"Gemma3ForCausalLM", "Gemma3ForConditionalGeneration", "gemma3"};
            spec.rules = llama_family_rules(true, false, false);
            spec.tokenizer_model = "llama";
            spec.generic_meta = false;
            spec.norm_plus_one = true;
            out.push_back(std::move(spec));
        }
        {   // phi2 (fused mixer.Wqkv kept fused on the wire)
            ArchSpec spec;
            spec.id = SpecId::Phi2;
            spec.wire_arch = "phi2";
            spec.hf_archs = {"PhiForCausalLM", "phi"};
            spec.rules = {
                {"transformer.embd.wte", "token_embd"},
                {"lm_head.linear", "output"},
                {"lm_head.ln", "output_norm"},
                {"transformer.h.{bid}.ln", "blk.{bid}.attn_norm"},
                {"transformer.h.{bid}.mixer.Wqkv", "blk.{bid}.attn_qkv"},
                {"transformer.h.{bid}.mixer.out_proj", "blk.{bid}.attn_output"},
                {"transformer.h.{bid}.mlp.fc1", "blk.{bid}.ffn_up"},
                {"transformer.h.{bid}.mlp.fc2", "blk.{bid}.ffn_down"},
            };
            spec.tokenizer_model = "gpt2";
            spec.generic_meta = false;
            out.push_back(std::move(spec));
        }
        {   // phi3 (fused qkv_proj / gate_up_proj kept fused on the wire)
            ArchSpec spec;
            spec.id = SpecId::Phi3;
            spec.wire_arch = "phi3";
            spec.hf_archs = {"Phi3ForCausalLM", "phi3"};
            spec.rules = {
                {"model.embed_tokens", "token_embd"},
                {"model.norm", "output_norm"},
                {"lm_head", "output"},
                {"model.layers.{bid}.input_layernorm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.post_attention_layernorm", "blk.{bid}.ffn_norm"},
                {"model.layers.{bid}.self_attn.qkv_proj", "blk.{bid}.attn_qkv"},
                {"model.layers.{bid}.self_attn.o_proj", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.mlp.gate_up_proj", "blk.{bid}.ffn_up"},
                {"model.layers.{bid}.mlp.down_proj", "blk.{bid}.ffn_down"},
            };
            spec.tokenizer_model = "llama";
            spec.generic_meta = false;
            spec.rope_factors_extra = true;
            spec.spm_tokenizer = true;
            out.push_back(std::move(spec));
        }
        {   // internlm2 (fused grouped wqkv split+permute in modify path)
            ArchSpec spec;
            spec.id = SpecId::InternLm2;
            spec.wire_arch = "internlm2";
            spec.hf_archs = {"InternLM2ForCausalLM", "internlm2"};
            spec.rules = {
                {"model.tok_embeddings", "token_embd"},
                {"output", "output"},
                {"model.norm", "output_norm"},
                {"model.layers.{bid}.attention_norm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.ffn_norm", "blk.{bid}.ffn_norm"},
                {"model.layers.{bid}.attention.wq", "blk.{bid}.attn_q"},
                {"model.layers.{bid}.attention.wk", "blk.{bid}.attn_k"},
                {"model.layers.{bid}.attention.wv", "blk.{bid}.attn_v"},
                {"model.layers.{bid}.attention.wo", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.feed_forward.w1", "blk.{bid}.ffn_gate"},
                {"model.layers.{bid}.feed_forward.w2", "blk.{bid}.ffn_down"},
                {"model.layers.{bid}.feed_forward.w3", "blk.{bid}.ffn_up"},
            };
            spec.tokenizer_model = "llama";
            spec.spm_tokenizer = true;
            out.push_back(std::move(spec));
        }
        {   // baichuan (W_pack fused qkv split+permute in modify path)
            ArchSpec spec;
            spec.id = SpecId::Baichuan;
            spec.wire_arch = "baichuan";
            spec.hf_archs = {"BaichuanForCausalLM", "BaiChuanForCausalLM", "baichuan"};
            spec.rules = llama_family_rules(false, false, false);
            spec.tokenizer_model = "llama";
            spec.spm_tokenizer = true;
            out.push_back(std::move(spec));
        }
        {   // bitnet (ternary weight quantize on attn/ffn weights)
            ArchSpec spec;
            spec.id = SpecId::Bitnet;
            spec.wire_arch = "bitnet";
            spec.hf_archs = {"BitnetForCausalLM", "BitNetForCausalLM", "bitnet"};
            spec.rules = llama_family_rules(false, false, false);
            spec.rules.push_back({"model.layers.{bid}.self_attn.inner_attn_ln", "blk.{bid}.attn_sub_norm"});
            spec.rules.push_back({"model.layers.{bid}.mlp.ffn_layernorm", "blk.{bid}.ffn_sub_norm"});
            spec.tokenizer_model = "llama";
            spec.weight_quant = true;
            spec.spm_tokenizer = true;
            out.push_back(std::move(spec));
        }
        {   // stablelm (per-head q/k layernorms stacked in modify path)
            ArchSpec spec;
            spec.id = SpecId::StableLm;
            spec.wire_arch = "stablelm";
            spec.hf_archs = {"StableLmForCausalLM", "StableLMEpochForCausalLM", "stablelm"};
            spec.rules = llama_family_rules(false, false, false);
            spec.rules.push_back({"model.layers.{bid}.self_attn.q_layernorm", "blk.{bid}.attn_q_norm"});
            spec.rules.push_back({"model.layers.{bid}.self_attn.k_layernorm", "blk.{bid}.attn_k_norm"});
            spec.tokenizer_model = "gpt2";
            spec.generic_meta = false;
            out.push_back(std::move(spec));
        }
        {   // exaone (v1; attn.attention.* projections, c_fc_0/1 mlp)
            ArchSpec spec;
            spec.id = SpecId::Exaone;
            spec.wire_arch = "exaone";
            spec.hf_archs = {"ExaoneForCausalLM", "exaone"};
            spec.rules = {
                {"transformer.wte", "token_embd"},
                {"lm_head", "output"},
                {"transformer.ln_f", "output_norm"},
                {"transformer.h.{bid}.ln_1", "blk.{bid}.attn_norm"},
                {"transformer.h.{bid}.ln_2", "blk.{bid}.ffn_norm"},
                {"transformer.h.{bid}.attn.attention.q_proj", "blk.{bid}.attn_q"},
                {"transformer.h.{bid}.attn.attention.k_proj", "blk.{bid}.attn_k"},
                {"transformer.h.{bid}.attn.attention.v_proj", "blk.{bid}.attn_v"},
                {"transformer.h.{bid}.attn.attention.out_proj", "blk.{bid}.attn_output"},
                {"transformer.h.{bid}.mlp.c_fc_0", "blk.{bid}.ffn_gate"},
                {"transformer.h.{bid}.mlp.c_fc_1", "blk.{bid}.ffn_up"},
                // Pinned table spells the down pattern "model.layers.h...";
                // the transformer.h form is included as well (same wire name).
                {"model.layers.h.{bid}.mlp.c_proj", "blk.{bid}.ffn_down"},
                {"transformer.h.{bid}.mlp.c_proj", "blk.{bid}.ffn_down"},
            };
            spec.tokenizer_model = "gpt2";
            spec.gen_rope_freqs = true;
            out.push_back(std::move(spec));
        }
        {   // olmo2 (also Olmo3ForCausalLM, same pinned class)
            ArchSpec spec;
            spec.id = SpecId::Olmo2;
            spec.wire_arch = "olmo2";
            spec.hf_archs = {"Olmo2ForCausalLM", "Olmo3ForCausalLM", "olmo2"};
            spec.rules = llama_family_rules(true, true, false);
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // gptneox (interleaved qkv regrouped to blocked layout)
            ArchSpec spec;
            spec.id = SpecId::GptNeoX;
            spec.wire_arch = "gptneox";
            spec.hf_archs = {"GPTNeoXForCausalLM", "gpt_neox"};
            spec.rules = {
                {"gpt_neox.embed_in", "token_embd"},
                {"embed_out", "output"},
                {"gpt_neox.final_layer_norm", "output_norm"},
                {"gpt_neox.layers.{bid}.input_layernorm", "blk.{bid}.attn_norm"},
                {"gpt_neox.layers.{bid}.post_attention_layernorm", "blk.{bid}.ffn_norm"},
                {"gpt_neox.layers.{bid}.attention.query_key_value", "blk.{bid}.attn_qkv"},
                {"gpt_neox.layers.{bid}.attention.dense", "blk.{bid}.attn_output"},
                {"gpt_neox.layers.{bid}.mlp.dense_h_to_4h", "blk.{bid}.ffn_up"},
                {"gpt_neox.layers.{bid}.mlp.dense_4h_to_h", "blk.{bid}.ffn_down"},
            };
            spec.tokenizer_model = "gpt2";
            spec.generic_meta = false;
            spec.regroup_interleaved = true;
            out.push_back(std::move(spec));
        }
        {   // falcon (grouped qkv regrouped; 7b and 40b norm variants)
            ArchSpec spec;
            spec.id = SpecId::Falcon;
            spec.wire_arch = "falcon";
            spec.hf_archs = {"FalconForCausalLM", "RWForCausalLM", "falcon"};
            spec.rules = {
                {"transformer.word_embeddings", "token_embd"},
                {"lm_head", "output"},
                {"transformer.ln_f", "output_norm"},
                {"transformer.h.{bid}.input_layernorm", "blk.{bid}.attn_norm"},
                {"transformer.h.{bid}.ln_mlp", "blk.{bid}.attn_norm"},
                {"transformer.h.{bid}.ln_attn", "blk.{bid}.attn_norm_2"},
                {"transformer.h.{bid}.self_attention.query_key_value", "blk.{bid}.attn_qkv"},
                {"transformer.h.{bid}.self_attention.dense", "blk.{bid}.attn_output"},
                {"transformer.h.{bid}.mlp.dense_h_to_4h", "blk.{bid}.ffn_up"},
                {"transformer.h.{bid}.mlp.dense_4h_to_h", "blk.{bid}.ffn_down"},
            };
            spec.tokenizer_model = "gpt2";
            spec.generic_meta = false;
            spec.regroup_grouped = true;
            out.push_back(std::move(spec));
        }
        {   // bloom (interleaved qkv regrouped; word_embeddings_layernorm)
            ArchSpec spec;
            spec.id = SpecId::Bloom;
            spec.wire_arch = "bloom";
            spec.hf_archs = {"BloomForCausalLM", "BloomModel", "bloom"};
            spec.rules = {
                {"word_embeddings", "token_embd"},
                {"word_embeddings_layernorm", "token_embd_norm"},
                {"ln_f", "output_norm"},
                {"lm_head", "output"},
                {"output", "output"},
                {"h.{bid}.input_layernorm", "blk.{bid}.attn_norm"},
                {"h.{bid}.post_attention_layernorm", "blk.{bid}.ffn_norm"},
                {"h.{bid}.self_attention.query_key_value", "blk.{bid}.attn_qkv"},
                {"h.{bid}.self_attention.dense", "blk.{bid}.attn_output"},
                {"h.{bid}.mlp.dense_h_to_4h", "blk.{bid}.ffn_up"},
                {"h.{bid}.mlp.dense_4h_to_h", "blk.{bid}.ffn_down"},
            };
            spec.tokenizer_model = "gpt2";
            spec.generic_meta = false;
            spec.regroup_interleaved = true;
            out.push_back(std::move(spec));
        }
        {   // gpt2 (Conv1D weights transposed; attn buffers skipped)
            ArchSpec spec;
            spec.id = SpecId::Gpt2;
            spec.wire_arch = "gpt2";
            spec.hf_archs = {"GPT2LMHeadModel", "gpt2"};
            spec.rules = {
                {"transformer.wte", "token_embd"},
                {"transformer.wpe", "position_embd"},
                {"transformer.ln_f", "output_norm"},
                {"ln_f", "output_norm"},
                {"lm_head", "output"},
                {"transformer.h.{bid}.ln_1", "blk.{bid}.attn_norm"},
                {"transformer.h.{bid}.ln_2", "blk.{bid}.ffn_norm"},
                {"transformer.h.{bid}.attn.c_attn", "blk.{bid}.attn_qkv"},
                {"transformer.h.{bid}.attn.c_proj", "blk.{bid}.attn_output"},
                {"transformer.h.{bid}.mlp.c_fc", "blk.{bid}.ffn_up"},
                {"transformer.h.{bid}.mlp.c_proj", "blk.{bid}.ffn_down"},
            };
            spec.tokenizer_model = "gpt2";
            spec.generic_meta = false;
            spec.transpose_conv1d = true;
            spec.skip_buffers = true;
            out.push_back(std::move(spec));
        }
        {   // qwen (v1; w1/w2 mlp naming)
            ArchSpec spec;
            spec.id = SpecId::Qwen;
            spec.wire_arch = "qwen";
            spec.hf_archs = {"QWenLMHeadModel", "qwen"};
            spec.rules = {
                {"transformer.wte", "token_embd"},
                {"transformer.ln_f", "output_norm"},
                {"ln_f", "output_norm"},
                {"lm_head", "output"},
                {"transformer.h.{bid}.ln_1", "blk.{bid}.attn_norm"},
                {"transformer.h.{bid}.ln_2", "blk.{bid}.ffn_norm"},
                {"transformer.h.{bid}.attn.c_attn", "blk.{bid}.attn_qkv"},
                {"transformer.h.{bid}.attn.c_proj", "blk.{bid}.attn_output"},
                {"transformer.h.{bid}.mlp.w1", "blk.{bid}.ffn_up"},
                {"transformer.h.{bid}.mlp.w2", "blk.{bid}.ffn_gate"},
                {"transformer.h.{bid}.mlp.c_proj", "blk.{bid}.ffn_down"},
            };
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // orion (llama-family names, custom metadata)
            ArchSpec spec;
            spec.id = SpecId::Orion;
            spec.wire_arch = "orion";
            spec.hf_archs = {"OrionForCausalLM", "orion"};
            spec.rules = llama_family_rules(false, false, false);
            spec.tokenizer_model = "llama";
            spec.generic_meta = false;
            spec.spm_tokenizer = true;
            out.push_back(std::move(spec));
        }
        {   // maincoder (TextModel base + optional head_dim rope dim)
            ArchSpec spec;
            spec.id = SpecId::Maincoder;
            spec.wire_arch = "maincoder";
            spec.hf_archs = {"MaincoderForCausalLM", "maincoder"};
            spec.rules = llama_family_rules(false, false, false);
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // nanbeige (LlamaModel subclass + loop metadata)
            ArchSpec spec;
            spec.id = SpecId::Nanbeige;
            spec.wire_arch = "nanbeige";
            spec.hf_archs = {"NanbeigeForCausalLM", "nanbeige"};
            spec.rules = llama_family_rules(false, false, false);
            spec.tokenizer_model = "llama";
            spec.permute_qk = true;
            spec.gen_rope_freqs = true;
            out.push_back(std::move(spec));
        }
        {   // arcee (LlamaModel subclass, wire arch "arcee")
            ArchSpec spec;
            spec.id = SpecId::Arcee;
            spec.wire_arch = "arcee";
            spec.hf_archs = {"ArceeForCausalLM", "arcee"};
            spec.rules = llama_family_rules(false, false, false);
            spec.tokenizer_model = "llama";
            spec.permute_qk = true;
            spec.gen_rope_freqs = true;
            out.push_back(std::move(spec));
        }
        {   // xverse (reverse_hf permute variant)
            ArchSpec spec;
            spec.id = SpecId::Xverse;
            spec.wire_arch = "xverse";
            spec.hf_archs = {"XverseForCausalLM", "xverse"};
            spec.rules = llama_family_rules(false, false, false);
            spec.tokenizer_model = "llama";
            spec.permute_qk = true;
            spec.permute_qk_eff = true;
            out.push_back(std::move(spec));
        }
        {   // minicpm (permutes q/k; scale metadata; rope factors extra)
            ArchSpec spec;
            spec.id = SpecId::MiniCpm;
            spec.wire_arch = "minicpm";
            spec.hf_archs = {"MiniCPMForCausalLM", "minicpm"};
            spec.rules = llama_family_rules(false, false, false);
            spec.tokenizer_model = "llama";
            spec.permute_qk = true;
            spec.rope_factors_extra = true;
            spec.spm_tokenizer = true;
            out.push_back(std::move(spec));
        }
        {   // mpt (attn_config nested metadata; act.scales passthrough)
            ArchSpec spec;
            spec.id = SpecId::Mpt;
            spec.wire_arch = "mpt";
            spec.hf_archs = {"MPTForCausalLM", "mpt"};
            spec.rules = {
                {"transformer.wte", "token_embd"},
                {"lm_head", "output"},
                {"transformer.norm_f", "output_norm"},
                {"transformer.blocks.{bid}.norm_1", "blk.{bid}.attn_norm"},
                {"transformer.blocks.{bid}.norm_2", "blk.{bid}.ffn_norm"},
                {"transformer.blocks.{bid}.attn.Wqkv", "blk.{bid}.attn_qkv"},
                {"transformer.blocks.{bid}.attn.out_proj", "blk.{bid}.attn_output"},
                {"transformer.blocks.{bid}.ffn.up_proj", "blk.{bid}.ffn_up"},
                {"transformer.blocks.{bid}.ffn.down_proj", "blk.{bid}.ffn_down"},
            };
            spec.tokenizer_model = "gpt2";
            spec.generic_meta = false;
            out.push_back(std::move(spec));
        }
        {   // refact (q surfaced separately, kv split, gate_up split)
            ArchSpec spec;
            spec.id = SpecId::Refact;
            spec.wire_arch = "refact";
            spec.hf_archs = {"GPTRefactForCausalLM", "refact"};
            spec.rules = {
                {"transformer.wte", "token_embd"},
                {"ln_f", "output_norm"},
                {"lm_head", "output"},
                {"transformer.h.{bid}.ln_1", "blk.{bid}.attn_norm"},
                {"transformer.h.{bid}.ln_2", "blk.{bid}.ffn_norm"},
                {"transformer.h.{bid}.attn.c_proj", "blk.{bid}.attn_output"},
                {"transformer.h.{bid}.mlp.c_proj", "blk.{bid}.ffn_down"},
                {"transformer.h.{bid}.mlp.linear_1", "blk.{bid}.ffn_gate"},
                {"transformer.h.{bid}.mlp.linear_3", "blk.{bid}.ffn_up"},
            };
            spec.tokenizer_model = "gpt2";
            spec.generic_meta = false;
            out.push_back(std::move(spec));
        }
        {   // openelm (per-layer head/ffn arrays; proj_1 gate/up split)
            ArchSpec spec;
            spec.id = SpecId::OpenElm;
            spec.wire_arch = "openelm";
            spec.hf_archs = {"OpenELMForCausalLM", "openelm"};
            spec.rules = {
                {"transformer.token_embeddings", "token_embd"},
                {"transformer.norm", "output_norm"},
                {"transformer.layers.{bid}.attn_norm", "blk.{bid}.attn_norm"},
                {"transformer.layers.{bid}.ffn_norm", "blk.{bid}.ffn_norm"},
                {"transformer.layers.{bid}.attn.qkv_proj", "blk.{bid}.attn_qkv"},
                {"transformer.layers.{bid}.attn.q_norm", "blk.{bid}.attn_q_norm"},
                {"transformer.layers.{bid}.attn.k_norm", "blk.{bid}.attn_k_norm"},
                {"transformer.layers.{bid}.attn.out_proj", "blk.{bid}.attn_output"},
                {"transformer.layers.{bid}.ffn.proj_2", "blk.{bid}.ffn_down"},
            };
            spec.tokenizer_model = "llama";
            spec.generic_meta = false;
            spec.spm_tokenizer = true;
            out.push_back(std::move(spec));
        }
        {   // qwen2moe (per-expert stacking; shared expert; gate_up split)
            ArchSpec spec;
            spec.id = SpecId::Qwen2Moe;
            spec.wire_arch = "qwen2moe";
            spec.hf_archs = {"Qwen2MoeForCausalLM", "qwen2_moe"};
            spec.rules = llama_family_rules(false, false, false);
            spec.rules.push_back({"model.layers.{bid}.mlp.gate", "blk.{bid}.ffn_gate_inp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.gate_proj", "blk.{bid}.ffn_gate_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.up_proj", "blk.{bid}.ffn_up_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.shared_expert.gate_proj", "blk.{bid}.ffn_gate_shexp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.shared_expert.down_proj", "blk.{bid}.ffn_down_shexp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.shared_expert.up_proj", "blk.{bid}.ffn_up_shexp"});
            spec.experts = {
                {"model.layers.{bid}.mlp.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.mlp.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.mlp.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps"},
            };
            spec.moe_gate_up_split = true;
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // qwen3moe (qwen2moe mechanics + q/k norms)
            ArchSpec spec;
            spec.id = SpecId::Qwen3Moe;
            spec.wire_arch = "qwen3moe";
            spec.hf_archs = {"Qwen3MoeForCausalLM", "qwen3_moe"};
            spec.rules = llama_family_rules(false, true, false);
            spec.rules.push_back({"model.layers.{bid}.mlp.gate", "blk.{bid}.ffn_gate_inp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.gate_proj", "blk.{bid}.ffn_gate_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.up_proj", "blk.{bid}.ffn_up_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.shared_expert.gate_proj", "blk.{bid}.ffn_gate_shexp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.shared_expert.down_proj", "blk.{bid}.ffn_down_shexp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.shared_expert.up_proj", "blk.{bid}.ffn_up_shexp"});
            spec.experts = {
                {"model.layers.{bid}.mlp.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.mlp.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.mlp.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps"},
            };
            spec.moe_gate_up_split = true;
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // mixtral (LlamaModel-routed MoE; wire arch stays "llama")
            ArchSpec spec;
            spec.id = SpecId::Mixtral;
            spec.wire_arch = "llama";
            spec.hf_archs = {"MixtralForCausalLM", "mixtral"};
            spec.rules = llama_family_rules(false, false, false);
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.gate", "blk.{bid}.ffn_gate_inp"});
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.experts.w1", "blk.{bid}.ffn_gate_exps"});
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.experts.w2", "blk.{bid}.ffn_down_exps"});
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.experts.w3", "blk.{bid}.ffn_up_exps"});
            spec.experts = {
                {"model.layers.{bid}.block_sparse_moe.experts.{eid}.w1", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.block_sparse_moe.experts.{eid}.w2", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.block_sparse_moe.experts.{eid}.w3", "blk.{bid}.ffn_up_exps"},
            };
            spec.tokenizer_model = "llama";
            spec.permute_qk = true;
            spec.gen_rope_freqs = true;
            out.push_back(std::move(spec));
        }
        {   // olmoe (qwen2moe-style expert stacking)
            ArchSpec spec;
            spec.id = SpecId::Olmoe;
            spec.wire_arch = "olmoe";
            spec.hf_archs = {"OlmoeForCausalLM", "olmoe"};
            spec.rules = llama_family_rules(false, false, false);
            spec.rules.push_back({"model.layers.{bid}.mlp.gate", "blk.{bid}.ffn_gate_inp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.gate_proj", "blk.{bid}.ffn_gate_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.up_proj", "blk.{bid}.ffn_up_exps"});
            spec.experts = {
                {"model.layers.{bid}.mlp.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.mlp.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.mlp.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps"},
            };
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // phimoe (phi3 base + block_sparse_moe expert stacking)
            ArchSpec spec;
            spec.id = SpecId::PhiMoe;
            spec.wire_arch = "phimoe";
            spec.hf_archs = {"PhiMoEForCausalLM", "phimoe"};
            spec.rules = {
                {"model.embed_tokens", "token_embd"},
                {"model.norm", "output_norm"},
                {"lm_head", "output"},
                {"model.layers.{bid}.input_layernorm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.post_attention_layernorm", "blk.{bid}.ffn_norm"},
                {"model.layers.{bid}.self_attn.qkv_proj", "blk.{bid}.attn_qkv"},
                {"model.layers.{bid}.self_attn.o_proj", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.mlp.gate_up_proj", "blk.{bid}.ffn_up"},
                {"model.layers.{bid}.mlp.down_proj", "blk.{bid}.ffn_down"},
                {"model.layers.{bid}.block_sparse_moe.gate", "blk.{bid}.ffn_gate_inp"},
                {"model.layers.{bid}.block_sparse_moe.experts.w1", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.block_sparse_moe.experts.w2", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.block_sparse_moe.experts.w3", "blk.{bid}.ffn_up_exps"},
            };
            spec.experts = {
                {"model.layers.{bid}.block_sparse_moe.experts.{eid}.w1", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.block_sparse_moe.experts.{eid}.w2", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.block_sparse_moe.experts.{eid}.w3", "blk.{bid}.ffn_up_exps"},
            };
            spec.tokenizer_model = "llama";
            spec.generic_meta = false;
            spec.rope_factors_extra = true;
            spec.spm_tokenizer = true;
            out.push_back(std::move(spec));
        }
        {   // apertus (LlamaModel subclass; undo_permute=False; xIELU scalars)
            ArchSpec spec;
            spec.id = SpecId::Apertus;
            spec.wire_arch = "apertus";
            spec.hf_archs = {"ApertusForCausalLM", "apertus"};
            spec.rules = {
                {"model.embed_tokens", "token_embd"},
                {"model.norm", "output_norm"},
                {"lm_head", "output"},
                {"model.layers.{bid}.attention_layernorm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.attention.query_layernorm", "blk.{bid}.attn_q_norm"},
                {"model.layers.{bid}.attention.key_layernorm", "blk.{bid}.attn_k_norm"},
                {"model.layers.{bid}.self_attn.q_proj", "blk.{bid}.attn_q"},
                {"model.layers.{bid}.self_attn.k_proj", "blk.{bid}.attn_k"},
                {"model.layers.{bid}.self_attn.v_proj", "blk.{bid}.attn_v"},
                {"model.layers.{bid}.self_attn.o_proj", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.attention.q_proj", "blk.{bid}.attn_q"},
                {"model.layers.{bid}.attention.k_proj", "blk.{bid}.attn_k"},
                {"model.layers.{bid}.attention.v_proj", "blk.{bid}.attn_v"},
                {"model.layers.{bid}.attention.o_proj", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.feedforward_layernorm", "blk.{bid}.ffn_norm"},
                {"model.layers.{bid}.mlp.gate_proj", "blk.{bid}.ffn_gate"},
                {"model.layers.{bid}.mlp.down_proj", "blk.{bid}.ffn_down"},
                {"model.layers.{bid}.mlp.up_proj", "blk.{bid}.ffn_up"},
            };
            spec.tokenizer_model = "llama";
            spec.spm_tokenizer = true;
            spec.xielu_scalars = true;
            out.push_back(std::move(spec));
        }
        {   // apertus1p5 (Apertus subclass + added-token eot/eom + vocab_size_out)
            ArchSpec spec;
            spec.id = SpecId::Apertus1p5;
            spec.wire_arch = "apertus";
            spec.hf_archs = {"Apertus1p5ForConditionalGeneration", "Apertus1p5TextForCausalLM", "apertus1p5"};
            spec.rules = {
                {"model.embed_tokens", "token_embd"},
                {"model.norm", "output_norm"},
                {"lm_head", "output"},
                {"model.layers.{bid}.attention_layernorm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.attention.query_layernorm", "blk.{bid}.attn_q_norm"},
                {"model.layers.{bid}.attention.key_layernorm", "blk.{bid}.attn_k_norm"},
                {"model.layers.{bid}.self_attn.q_proj", "blk.{bid}.attn_q"},
                {"model.layers.{bid}.self_attn.k_proj", "blk.{bid}.attn_k"},
                {"model.layers.{bid}.self_attn.v_proj", "blk.{bid}.attn_v"},
                {"model.layers.{bid}.self_attn.o_proj", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.attention.q_proj", "blk.{bid}.attn_q"},
                {"model.layers.{bid}.attention.k_proj", "blk.{bid}.attn_k"},
                {"model.layers.{bid}.attention.v_proj", "blk.{bid}.attn_v"},
                {"model.layers.{bid}.attention.o_proj", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.feedforward_layernorm", "blk.{bid}.ffn_norm"},
                {"model.layers.{bid}.mlp.gate_proj", "blk.{bid}.ffn_gate"},
                {"model.layers.{bid}.mlp.down_proj", "blk.{bid}.ffn_down"},
                {"model.layers.{bid}.mlp.up_proj", "blk.{bid}.ffn_up"},
            };
            spec.tokenizer_model = "llama";
            spec.spm_tokenizer = true;
            spec.xielu_scalars = true;
            out.push_back(std::move(spec));
        }
        {   // afmoe (LlamaModel subclass routed via ModelBase.modify: no q/k permute)
            ArchSpec spec;
            spec.id = SpecId::Afmoe;
            spec.wire_arch = "afmoe";
            spec.hf_archs = {"AfmoeForCausalLM", "afmoe"};
            spec.rules = {
                {"model.embed_tokens", "token_embd"},
                {"model.norm", "output_norm"},
                {"lm_head", "output"},
                {"model.layers.{bid}.input_layernorm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.self_attn.q_proj", "blk.{bid}.attn_q"},
                {"model.layers.{bid}.self_attn.k_proj", "blk.{bid}.attn_k"},
                {"model.layers.{bid}.self_attn.v_proj", "blk.{bid}.attn_v"},
                {"model.layers.{bid}.self_attn.o_proj", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.self_attn.q_norm", "blk.{bid}.attn_q_norm"},
                {"model.layers.{bid}.self_attn.k_norm", "blk.{bid}.attn_k_norm"},
                {"model.layers.{bid}.self_attn.gate_proj", "blk.{bid}.attn_gate"},
                {"model.layers.{bid}.post_attention_layernorm", "blk.{bid}.post_attention_norm"},
                {"model.layers.{bid}.pre_mlp_layernorm", "blk.{bid}.ffn_norm"},
                {"model.layers.{bid}.post_mlp_layernorm", "blk.{bid}.post_ffw_norm"},
                {"model.layers.{bid}.mlp.gate_proj", "blk.{bid}.ffn_gate"},
                {"model.layers.{bid}.mlp.down_proj", "blk.{bid}.ffn_down"},
                {"model.layers.{bid}.mlp.up_proj", "blk.{bid}.ffn_up"},
                {"model.layers.{bid}.mlp.router.gate", "blk.{bid}.ffn_gate_inp"},
                {"model.layers.{bid}.mlp.shared_expert.gate_proj", "blk.{bid}.ffn_gate_shexp"},
                {"model.layers.{bid}.mlp.shared_expert.down_proj", "blk.{bid}.ffn_down_shexp"},
                {"model.layers.{bid}.mlp.shared_expert.up_proj", "blk.{bid}.ffn_up_shexp"},
                {"model.layers.{bid}.mlp.experts.gate_proj", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.mlp.experts.up_proj", "blk.{bid}.ffn_up_exps"},
            };
            spec.experts = {
                {"model.layers.{bid}.mlp.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.mlp.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.mlp.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps"},
            };
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // kolibri1 (AfmoeModel subclass; config keys aliased in its __init__)
            ArchSpec spec;
            spec.id = SpecId::Kolibri1;
            spec.wire_arch = "kolibri1";
            spec.hf_archs = {"Kolibri1ForCausalLM", "kolibri1"};
            spec.rules = {
                {"model.embed_tokens", "token_embd"},
                {"model.norm", "output_norm"},
                {"lm_head", "output"},
                {"model.layers.{bid}.input_layernorm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.self_attn.q_proj", "blk.{bid}.attn_q"},
                {"model.layers.{bid}.self_attn.k_proj", "blk.{bid}.attn_k"},
                {"model.layers.{bid}.self_attn.v_proj", "blk.{bid}.attn_v"},
                {"model.layers.{bid}.self_attn.o_proj", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.self_attn.q_norm", "blk.{bid}.attn_q_norm"},
                {"model.layers.{bid}.self_attn.k_norm", "blk.{bid}.attn_k_norm"},
                {"model.layers.{bid}.post_attn_norm", "blk.{bid}.post_attention_norm"},
                {"model.layers.{bid}.pre_mlp_layernorm", "blk.{bid}.ffn_norm"},
                {"model.layers.{bid}.post_ffn_norm", "blk.{bid}.post_ffw_norm"},
                {"model.layers.{bid}.mlp.gate_proj", "blk.{bid}.ffn_gate"},
                {"model.layers.{bid}.mlp.down_proj", "blk.{bid}.ffn_down"},
                {"model.layers.{bid}.mlp.up_proj", "blk.{bid}.ffn_up"},
                {"model.layers.{bid}.mlp.router.gate", "blk.{bid}.ffn_gate_inp"},
                {"model.layers.{bid}.moe.router.gate", "blk.{bid}.ffn_gate_inp"},
                {"model.layers.{bid}.mlp.gate", "blk.{bid}.ffn_gate_inp"},
                {"model.layers.{bid}.mlp.shared_expert.gate_proj", "blk.{bid}.ffn_gate_shexp"},
                {"model.layers.{bid}.mlp.shared_expert.down_proj", "blk.{bid}.ffn_down_shexp"},
                {"model.layers.{bid}.mlp.shared_expert.up_proj", "blk.{bid}.ffn_up_shexp"},
                {"model.layers.{bid}.mlp.experts.gate_proj", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.mlp.experts.up_proj", "blk.{bid}.ffn_up_exps"},
            };
            spec.experts = {
                {"model.layers.{bid}.mlp.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.mlp.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.mlp.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps"},
            };
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // codeshell (TextModel, custom metadata; GPT2-style tensor names, no transpose)
            ArchSpec spec;
            spec.id = SpecId::CodeShell;
            spec.wire_arch = "codeshell";
            spec.hf_archs = {"CodeShellForCausalLM", "codeshell"};
            spec.rules = {
                {"transformer.wte", "token_embd"},
                {"transformer.wpe", "position_embd"},
                {"transformer.ln_f", "output_norm"},
                {"ln_f", "output_norm"},
                {"lm_head", "output"},
                {"transformer.h.{bid}.ln_1", "blk.{bid}.attn_norm"},
                {"transformer.h.{bid}.attn.c_attn", "blk.{bid}.attn_qkv"},
                {"transformer.h.{bid}.attn.c_proj", "blk.{bid}.attn_output"},
                {"transformer.h.{bid}.ln_2", "blk.{bid}.ffn_norm"},
                {"transformer.h.{bid}.mlp.c_fc", "blk.{bid}.ffn_up"},
                {"transformer.h.{bid}.mlp.c_proj", "blk.{bid}.ffn_down"},
            };
            spec.tokenizer_model = "gpt2";
            spec.generic_meta = false;
            out.push_back(std::move(spec));
        }
        {   // starcoder v1 (GPTBigCode; TextModel, custom metadata, kv=1)
            ArchSpec spec;
            spec.id = SpecId::StarCoder;
            spec.wire_arch = "starcoder";
            spec.hf_archs = {"GPTBigCodeForCausalLM", "gpt_bigcode"};
            spec.rules = {
                {"transformer.wte", "token_embd"},
                {"transformer.wpe", "position_embd"},
                {"transformer.ln_f", "output_norm"},
                {"ln_f", "output_norm"},
                {"lm_head", "output"},
                {"transformer.h.{bid}.ln_1", "blk.{bid}.attn_norm"},
                {"transformer.h.{bid}.attn.c_attn", "blk.{bid}.attn_qkv"},
                {"transformer.h.{bid}.attn.c_proj", "blk.{bid}.attn_output"},
                {"transformer.h.{bid}.ln_2", "blk.{bid}.ffn_norm"},
                {"transformer.h.{bid}.mlp.c_fc", "blk.{bid}.ffn_up"},
                {"transformer.h.{bid}.mlp.c_proj", "blk.{bid}.ffn_down"},
            };
            spec.tokenizer_model = "gpt2";
            spec.generic_meta = false;
            out.push_back(std::move(spec));
        }
        {   // starcoder2 (TextModel generic metadata; llama-style attn, c_fc/c_proj mlp)
            ArchSpec spec;
            spec.id = SpecId::StarCoder2;
            spec.wire_arch = "starcoder2";
            spec.hf_archs = {"Starcoder2ForCausalLM", "starcoder2"};
            spec.rules = {
                {"model.embed_tokens", "token_embd"},
                {"model.norm", "output_norm"},
                {"lm_head", "output"},
                {"model.layers.{bid}.input_layernorm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.attention_norm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.self_attn.q_proj", "blk.{bid}.attn_q"},
                {"model.layers.{bid}.self_attn.k_proj", "blk.{bid}.attn_k"},
                {"model.layers.{bid}.self_attn.v_proj", "blk.{bid}.attn_v"},
                {"model.layers.{bid}.self_attn.o_proj", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.attention.q_proj", "blk.{bid}.attn_q"},
                {"model.layers.{bid}.attention.k_proj", "blk.{bid}.attn_k"},
                {"model.layers.{bid}.attention.v_proj", "blk.{bid}.attn_v"},
                {"model.layers.{bid}.attention.o_proj", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.post_attention_layernorm", "blk.{bid}.ffn_norm"},
                {"model.layers.{bid}.ffn_norm", "blk.{bid}.ffn_norm"},
                {"model.layers.{bid}.mlp.c_fc", "blk.{bid}.ffn_up"},
                {"model.layers.{bid}.mlp.c_proj", "blk.{bid}.ffn_down"},
            };
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // dream (TextModel over Qwen2-style tensors; non-causal + mask token metadata)
            ArchSpec spec;
            spec.id = SpecId::Dream;
            spec.wire_arch = "dream";
            spec.hf_archs = {"DreamModel", "dream"};
            spec.rules = llama_family_rules(false, false, false);
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // dots1 (Qwen2MoeModel subclass; shared_experts plural, e_score_correction bias)
            ArchSpec spec;
            spec.id = SpecId::Dots1;
            spec.wire_arch = "dots1";
            spec.hf_archs = {"Dots1ForCausalLM", "dots1"};
            spec.rules = llama_family_rules(false, false, false);
            spec.rules.push_back({"model.layers.{bid}.mlp.gate", "blk.{bid}.ffn_gate_inp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.gate.e_score_correction", "blk.{bid}.exp_probs_b"});
            spec.rules.push_back({"model.layers.{bid}.mlp.shared_experts.gate_proj", "blk.{bid}.ffn_gate_shexp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.shared_experts.down_proj", "blk.{bid}.ffn_down_shexp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.shared_experts.up_proj", "blk.{bid}.ffn_up_shexp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.gate_proj", "blk.{bid}.ffn_gate_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.up_proj", "blk.{bid}.ffn_up_exps"});
            spec.experts = {
                {"model.layers.{bid}.mlp.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.mlp.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.mlp.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps"},
            };
            spec.moe_gate_up_split = true;
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // maple (TextModel MoE; expert stacking, swiglu clamp metadata)
            ArchSpec spec;
            spec.id = SpecId::Maple;
            spec.wire_arch = "maple";
            spec.hf_archs = {"MapleForCausalLM", "maple"};
            spec.rules = llama_family_rules(false, true, false);
            spec.rules.push_back({"model.layers.{bid}.mlp.gate", "blk.{bid}.ffn_gate_inp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.gate_proj", "blk.{bid}.ffn_gate_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.up_proj", "blk.{bid}.ffn_up_exps"});
            spec.experts = {
                {"model.layers.{bid}.mlp.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.mlp.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.mlp.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps"},
            };
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // flint (Qwen2MoeModel subclass; softmax_offset sinks, expert bias)
            ArchSpec spec;
            spec.id = SpecId::Flint;
            spec.wire_arch = "flint";
            spec.hf_archs = {"FlintForCausalLM", "flint"};
            spec.rules = llama_family_rules(false, true, false);
            spec.rules.push_back({"model.layers.{bid}.mlp.gate", "blk.{bid}.ffn_gate_inp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.shared_expert.gate_proj", "blk.{bid}.ffn_gate_shexp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.shared_expert.down_proj", "blk.{bid}.ffn_down_shexp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.shared_expert.up_proj", "blk.{bid}.ffn_up_shexp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.gate_proj", "blk.{bid}.ffn_gate_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.up_proj", "blk.{bid}.ffn_up_exps"});
            spec.experts = {
                {"model.layers.{bid}.mlp.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.mlp.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.mlp.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps"},
            };
            spec.moe_gate_up_split = true;
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // domynedge (TextModel; sandwich norms, feedforward.* projections)
            ArchSpec spec;
            spec.id = SpecId::DomynEdge;
            spec.wire_arch = "domynedge";
            spec.hf_archs = {"DomynEdgeForCausalLM", "domynedge"};
            spec.rules = {
                {"model.embed_tokens", "token_embd"},
                {"model.norm", "output_norm"},
                {"lm_head", "output"},
                {"model.layers.{bid}.pre_attention_norm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.attention.q_proj", "blk.{bid}.attn_q"},
                {"model.layers.{bid}.attention.k_proj", "blk.{bid}.attn_k"},
                {"model.layers.{bid}.attention.v_proj", "blk.{bid}.attn_v"},
                {"model.layers.{bid}.attention.o_proj", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.attention.dense", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.self_attn.q_proj", "blk.{bid}.attn_q"},
                {"model.layers.{bid}.self_attn.k_proj", "blk.{bid}.attn_k"},
                {"model.layers.{bid}.self_attn.v_proj", "blk.{bid}.attn_v"},
                {"model.layers.{bid}.self_attn.o_proj", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.attention.q_norm", "blk.{bid}.attn_q_norm"},
                {"model.layers.{bid}.attention.k_norm", "blk.{bid}.attn_k_norm"},
                {"model.layers.{bid}.post_attention_norm", "blk.{bid}.post_attention_norm"},
                {"model.layers.{bid}.pre_feedforward_norm", "blk.{bid}.ffn_norm"},
                {"model.layers.{bid}.post_feedforward_norm", "blk.{bid}.post_ffw_norm"},
                {"model.layers.{bid}.feedforward.gate_proj", "blk.{bid}.ffn_gate"},
                {"model.layers.{bid}.feedforward.up_proj", "blk.{bid}.ffn_up"},
                {"model.layers.{bid}.feedforward.down_proj", "blk.{bid}.ffn_down"},
            };
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // pangu-embedded (TextModel; generic + SPM vocab path, tied lm_head skip)
            ArchSpec spec;
            spec.id = SpecId::PanguEmbed;
            spec.wire_arch = "pangu-embedded";
            spec.hf_archs = {"PanguEmbeddedForCausalLM", "pangu_embedded"};
            spec.rules = llama_family_rules(false, false, false);
            spec.tokenizer_model = "llama";
            spec.spm_tokenizer = true;
            spec.tie_skip_lm_head = true;
            out.push_back(std::move(spec));
        }
        {   // olmo v1 (TextModel; no norm tensors in wire set, q/k permuted)
            ArchSpec spec;
            spec.id = SpecId::Olmo;
            spec.wire_arch = "olmo";
            spec.hf_archs = {"OlmoForCausalLM", "OLMoForCausalLM", "olmo"};
            spec.rules = {
                {"model.embed_tokens", "token_embd"},
                {"lm_head", "output"},
                {"model.layers.{bid}.self_attn.q_proj", "blk.{bid}.attn_q"},
                {"model.layers.{bid}.self_attn.k_proj", "blk.{bid}.attn_k"},
                {"model.layers.{bid}.self_attn.v_proj", "blk.{bid}.attn_v"},
                {"model.layers.{bid}.self_attn.o_proj", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.mlp.gate_proj", "blk.{bid}.ffn_gate"},
                {"model.layers.{bid}.mlp.down_proj", "blk.{bid}.ffn_down"},
                {"model.layers.{bid}.mlp.up_proj", "blk.{bid}.ffn_up"},
            };
            spec.tokenizer_model = "gpt2";
            spec.permute_qk = true;
            out.push_back(std::move(spec));
        }
        {   // seed_oss (TextModel; post_attention_layernorm is attn_post_norm on the wire)
            ArchSpec spec;
            spec.id = SpecId::SeedOss;
            spec.wire_arch = "seed_oss";
            spec.hf_archs = {"SeedOssForCausalLM", "seed_oss"};
            spec.rules = {
                {"model.embed_tokens", "token_embd"},
                {"model.norm", "output_norm"},
                {"lm_head", "output"},
                {"model.layers.{bid}.input_layernorm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.self_attn.q_proj", "blk.{bid}.attn_q"},
                {"model.layers.{bid}.self_attn.k_proj", "blk.{bid}.attn_k"},
                {"model.layers.{bid}.self_attn.v_proj", "blk.{bid}.attn_v"},
                {"model.layers.{bid}.self_attn.o_proj", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.post_attention_layernorm", "blk.{bid}.post_attention_norm"},
                {"model.layers.{bid}.mlp.gate_proj", "blk.{bid}.ffn_gate"},
                {"model.layers.{bid}.mlp.down_proj", "blk.{bid}.ffn_down"},
                {"model.layers.{bid}.mlp.up_proj", "blk.{bid}.ffn_up"},
            };
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // rugpt3xl (TextModel on the gpt2 wire arch; separate q/k/v fused on load)
            ArchSpec spec;
            spec.id = SpecId::RuGpt3xl;
            spec.wire_arch = "gpt2";
            spec.hf_archs = {"RuGPT3XLForCausalLM"};
            spec.rules = {
                {"transformer.wte", "token_embd"},
                {"transformer.wpe", "position_embd"},
                {"model.embed_positions", "position_embd"},
                {"transformer.ln_f", "output_norm"},
                {"ln_f", "output_norm"},
                {"lm_head", "output"},
                {"transformer.h.{bid}.ln_1", "blk.{bid}.attn_norm"},
                {"transformer.h.{bid}.ln_2", "blk.{bid}.ffn_norm"},
                {"model.layers.{bid}.self_attn.qkv_proj", "blk.{bid}.attn_qkv"},
                {"transformer.h.{bid}.attn.c_proj", "blk.{bid}.attn_output"},
                {"transformer.h.{bid}.self_attn.c_proj", "blk.{bid}.attn_output"},
                {"transformer.h.{bid}.self_attn.out_proj", "blk.{bid}.attn_output"},
                {"transformer.h.{bid}.mlp.c_fc", "blk.{bid}.ffn_up"},
                {"transformer.h.{bid}.mlp.c_proj", "blk.{bid}.ffn_down"},
            };
            spec.tokenizer_model = "gpt2";
            spec.fuse_separate_qkv = true;
            out.push_back(std::move(spec));
        }
        {   // granite_swa (GraniteModel subclass + sinks + sliding window metadata)
            ArchSpec spec;
            spec.id = SpecId::GraniteSwa;
            spec.wire_arch = "granite_swa";
            spec.hf_archs = {"GraniteSWAForCausalLM", "granite_swa"};
            spec.rules = llama_family_rules(false, false, false);
            spec.tokenizer_model = "llama";
            spec.permute_qk = true;
            spec.gen_rope_freqs = true;
            out.push_back(std::move(spec));
        }
        {   // smollm3 (LlamaModel subclass, wire arch "smollm3")
            ArchSpec spec;
            spec.id = SpecId::SmolLm3;
            spec.wire_arch = "smollm3";
            spec.hf_archs = {"SmolLM3ForCausalLM", "smollm3"};
            spec.rules = llama_family_rules(false, false, false);
            spec.tokenizer_model = "gpt2";
            spec.permute_qk = true;
            out.push_back(std::move(spec));
        }
        {   // llama-embed (LlamaEmbedNemotronModel(LlamaModel); block_sparse_moe experts)
            ArchSpec spec;
            spec.id = SpecId::LlamaEmbedNemotron;
            spec.wire_arch = "llama-embed";
            spec.hf_archs = {"LlamaBidirectionalModel", "llama_bidirectional"};
            spec.rules = llama_family_rules(false, false, false);
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.gate", "blk.{bid}.ffn_gate_inp"});
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.experts.w1", "blk.{bid}.ffn_gate_exps"});
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.experts.w2", "blk.{bid}.ffn_down_exps"});
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.experts.w3", "blk.{bid}.ffn_up_exps"});
            spec.experts = {
                {"model.layers.{bid}.block_sparse_moe.experts.{eid}.w1", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.block_sparse_moe.experts.{eid}.w2", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.block_sparse_moe.experts.{eid}.w3", "blk.{bid}.ffn_up_exps"},
            };
            spec.tokenizer_model = "llama";
            spec.permute_qk = true;
            out.push_back(std::move(spec));
        }
        {   // biogpt (BioGptForCausalLM on the gpt2 wire; separate q/k/v
            // fused on load like rugpt3xl; scaled word embedding via
            // embedding_scale metadata)
            ArchSpec spec;
            spec.id = SpecId::BioGpt;
            spec.wire_arch = "gpt2";
            spec.hf_archs = {"BioGptForCausalLM", "biogpt"};
            spec.rules = {
                {"model.embed_tokens", "token_embd"},
                {"model.embed_positions", "position_embd"},
                {"model.layer_norm", "output_norm"},
                {"lm_head", "output"},
                {"model.layers.{bid}.self_attn_layer_norm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.self_attn.qkv_proj", "blk.{bid}.attn_qkv"},
                {"model.layers.{bid}.self_attn.out_proj", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.final_layer_norm", "blk.{bid}.ffn_norm"},
                {"model.layers.{bid}.fc1", "blk.{bid}.ffn_up"},
                {"model.layers.{bid}.fc2", "blk.{bid}.ffn_down"},
            };
            spec.tokenizer_model = "gpt2";
            spec.fuse_separate_qkv = true;
            out.push_back(std::move(spec));
        }
        {   // muse-spark (MuseSparkModel: latent-space MoE, residual
            // alpha/beta gates decomposed in handlers below, q/k norms
            // synthesized from qk_scale_factor, offset norms +1 except
            // the output norm; checkpoints carry model.language_model.*
            // prefix, text-only exports model.* - both rule sets included)
            ArchSpec spec;
            spec.id = SpecId::MuseSpark;
            spec.wire_arch = "muse-spark";
            spec.hf_archs = {"MuseSparkForConditionalGeneration", "MuseSparkTextForCausalLM", "muse_spark"};
            spec.rules = {
                {"model.language_model.embed_tokens", "token_embd"},
                {"model.language_model.norm", "output_norm"},
                {"model.embed_tokens", "token_embd"},
                {"model.norm", "output_norm"},
                {"lm_head", "output"},
                {"model.language_model.layers.{bid}.input_layernorm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.input_layernorm", "blk.{bid}.attn_norm"},
                {"model.language_model.layers.{bid}.self_attn.q_proj", "blk.{bid}.attn_q"},
                {"model.layers.{bid}.self_attn.q_proj", "blk.{bid}.attn_q"},
                {"model.language_model.layers.{bid}.self_attn.k_proj", "blk.{bid}.attn_k"},
                {"model.layers.{bid}.self_attn.k_proj", "blk.{bid}.attn_k"},
                {"model.language_model.layers.{bid}.self_attn.v_proj", "blk.{bid}.attn_v"},
                {"model.layers.{bid}.self_attn.v_proj", "blk.{bid}.attn_v"},
                {"model.language_model.layers.{bid}.self_attn.o_proj", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.self_attn.o_proj", "blk.{bid}.attn_output"},
                {"model.language_model.layers.{bid}.self_attn.gate_proj", "blk.{bid}.attn_gate"},
                {"model.layers.{bid}.self_attn.gate_proj", "blk.{bid}.attn_gate"},
                {"model.language_model.layers.{bid}.pre_feedforward_layernorm", "blk.{bid}.ffn_norm"},
                {"model.layers.{bid}.pre_feedforward_layernorm", "blk.{bid}.ffn_norm"},
                {"model.language_model.layers.{bid}.post_feedforward_layernorm", "blk.{bid}.ffn_post_norm"},
                {"model.layers.{bid}.post_feedforward_layernorm", "blk.{bid}.ffn_post_norm"},
                {"model.language_model.layers.{bid}.mlp.gate", "blk.{bid}.ffn_gate_inp"},
                {"model.layers.{bid}.mlp.gate", "blk.{bid}.ffn_gate_inp"},
                {"model.language_model.layers.{bid}.mlp.gate.e_score_correction_bias", "blk.{bid}.exp_probs_b"},
                {"model.layers.{bid}.mlp.gate.e_score_correction_bias", "blk.{bid}.exp_probs_b"},
                {"model.language_model.layers.{bid}.mlp.pre_expert_proj", "blk.{bid}.ffn_latent_down"},
                {"model.layers.{bid}.mlp.pre_expert_proj", "blk.{bid}.ffn_latent_down"},
                {"model.language_model.layers.{bid}.mlp.post_expert_proj", "blk.{bid}.ffn_latent_up"},
                {"model.layers.{bid}.mlp.post_expert_proj", "blk.{bid}.ffn_latent_up"},
                {"model.language_model.layers.{bid}.mlp.pre_expert_norm", "blk.{bid}.ffn_pre_exp_norm"},
                {"model.layers.{bid}.mlp.pre_expert_norm", "blk.{bid}.ffn_pre_exp_norm"},
                {"model.language_model.layers.{bid}.mlp.experts.post_expert_norm", "blk.{bid}.ffn_post_exp_norm"},
                {"model.layers.{bid}.mlp.experts.post_expert_norm", "blk.{bid}.ffn_post_exp_norm"},
                {"model.language_model.layers.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"},
            };
            spec.experts = {
                {"model.language_model.layers.{bid}.mlp.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps"},
                {"model.language_model.layers.{bid}.mlp.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps"},
                {"model.language_model.layers.{bid}.mlp.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps"},
                {"model.layers.{bid}.mlp.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.mlp.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.mlp.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps"},
            };
            spec.tokenizer_model = "gpt2";
            spec.generic_meta = false;
            spec.multimodal_skip = true;
            out.push_back(std::move(spec));
        }
        {   // llada (dense diffusion LM; model.transformer.* names, q/k undo-permute)
            ArchSpec spec;
            spec.id = SpecId::Llada;
            spec.wire_arch = "llada";
            spec.hf_archs = {"LLaDAModelLM", "llada"};
            spec.rules = {
                {"model.transformer.wte", "token_embd"},
                {"model.transformer.ff_out", "output"},
                {"model.transformer.ln_f", "output_norm"},
                {"model.transformer.blocks.{bid}.attn_norm", "blk.{bid}.attn_norm"},
                {"model.transformer.blocks.{bid}.q_proj", "blk.{bid}.attn_q"},
                {"model.transformer.blocks.{bid}.k_proj", "blk.{bid}.attn_k"},
                {"model.transformer.blocks.{bid}.v_proj", "blk.{bid}.attn_v"},
                {"model.transformer.blocks.{bid}.attn_out", "blk.{bid}.attn_output"},
                {"model.transformer.blocks.{bid}.ff_norm", "blk.{bid}.ffn_norm"},
                {"model.transformer.blocks.{bid}.up_proj", "blk.{bid}.ffn_up"},
                {"model.transformer.blocks.{bid}.ff_proj", "blk.{bid}.ffn_gate"},
                {"model.transformer.blocks.{bid}.ff_out", "blk.{bid}.ffn_down"},
            };
            spec.tokenizer_model = "gpt2";
            spec.permute_qk = true;
            out.push_back(std::move(spec));
        }
        {   // llada-moe (LLaDAMoEModel; per-expert stacking, no q/k permute)
            ArchSpec spec;
            spec.id = SpecId::LladaMoe;
            spec.wire_arch = "llada-moe";
            spec.hf_archs = {"LLaDAMoEModel", "LLaDAMoEModelLM", "llada_moe"};
            spec.rules = {
                {"model.transformer.wte", "token_embd"},
                {"model.transformer.ff_out", "output"},
                {"model.transformer.ln_f", "output_norm"},
                {"model.transformer.blocks.{bid}.attn_norm", "blk.{bid}.attn_norm"},
                {"model.transformer.blocks.{bid}.q_proj", "blk.{bid}.attn_q"},
                {"model.transformer.blocks.{bid}.k_proj", "blk.{bid}.attn_k"},
                {"model.transformer.blocks.{bid}.v_proj", "blk.{bid}.attn_v"},
                {"model.transformer.blocks.{bid}.attn_out", "blk.{bid}.attn_output"},
                {"model.transformer.blocks.{bid}.ff_norm", "blk.{bid}.ffn_norm"},
                {"model.transformer.blocks.{bid}.up_proj", "blk.{bid}.ffn_up"},
                {"model.transformer.blocks.{bid}.ff_proj", "blk.{bid}.ffn_gate"},
                {"model.transformer.blocks.{bid}.ff_out", "blk.{bid}.ffn_down"},
                {"model.embed_tokens", "token_embd"},
                {"model.norm", "output_norm"},
                {"lm_head", "output"},
                {"model.layers.{bid}.input_layernorm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.self_attn.q_proj", "blk.{bid}.attn_q"},
                {"model.layers.{bid}.self_attn.k_proj", "blk.{bid}.attn_k"},
                {"model.layers.{bid}.self_attn.v_proj", "blk.{bid}.attn_v"},
                {"model.layers.{bid}.self_attn.o_proj", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.post_attention_layernorm", "blk.{bid}.ffn_norm"},
                {"model.layers.{bid}.mlp.gate", "blk.{bid}.ffn_gate_inp"},
                {"model.layers.{bid}.mlp.gate_proj", "blk.{bid}.ffn_gate"},
                {"model.layers.{bid}.mlp.up_proj", "blk.{bid}.ffn_up"},
                {"model.layers.{bid}.mlp.down_proj", "blk.{bid}.ffn_down"},
                {"model.layers.{bid}.mlp.experts.gate_proj", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.mlp.experts.up_proj", "blk.{bid}.ffn_up_exps"},
                {"model.transformer.blocks.{bid}.mlp.experts.gate_proj", "blk.{bid}.ffn_gate_exps"},
                {"model.transformer.blocks.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"},
                {"model.transformer.blocks.{bid}.mlp.experts.up_proj", "blk.{bid}.ffn_up_exps"},
            };
            spec.experts = {
                {"model.layers.{bid}.mlp.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.mlp.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.mlp.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps"},
                {"model.transformer.blocks.{bid}.mlp.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps"},
                {"model.transformer.blocks.{bid}.mlp.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps"},
                {"model.transformer.blocks.{bid}.mlp.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps"},
            };
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // smallthinker (primary-expert MoE under block_sparse_moe)
            ArchSpec spec;
            spec.id = SpecId::SmallThinker;
            spec.wire_arch = "smallthinker";
            spec.hf_archs = {"SmallThinkerForCausalLM", "smallthinker"};
            spec.rules = llama_family_rules(false, false, false);
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.primary_router", "blk.{bid}.ffn_gate_inp"});
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.up", "blk.{bid}.ffn_up"});
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.down", "blk.{bid}.ffn_down"});
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.experts.gate", "blk.{bid}.ffn_gate_exps"});
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.experts.down", "blk.{bid}.ffn_down_exps"});
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.experts.up", "blk.{bid}.ffn_up_exps"});
            spec.experts = {
                {"model.layers.{bid}.block_sparse_moe.experts.{eid}.gate", "blk.{bid}.ffn_gate_exps", {"moe_num_primary_experts"}},
                {"model.layers.{bid}.block_sparse_moe.experts.{eid}.down", "blk.{bid}.ffn_down_exps", {"moe_num_primary_experts"}},
                {"model.layers.{bid}.block_sparse_moe.experts.{eid}.up", "blk.{bid}.ffn_up_exps", {"moe_num_primary_experts"}},
            };
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // mellum (Qwen3-style MoE + optional MTP blocks remapped to nextn)
            ArchSpec spec;
            spec.id = SpecId::Mellum;
            spec.wire_arch = "mellum";
            spec.hf_archs = {"MellumForCausalLM", "mellum"};
            spec.rules = llama_family_rules(false, true, false);
            spec.rules.push_back({"model.layers.{bid}.mlp.gate", "blk.{bid}.ffn_gate_inp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.gate_proj", "blk.{bid}.ffn_gate_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.up_proj", "blk.{bid}.ffn_up_exps"});
            spec.rules.push_back({"model.layers.{bid}.eh_proj", "blk.{bid}.nextn.eh_proj"});
            spec.rules.push_back({"model.layers.{bid}.enorm", "blk.{bid}.nextn.enorm"});
            spec.rules.push_back({"model.layers.{bid}.hnorm", "blk.{bid}.nextn.hnorm"});
            spec.rules.push_back({"model.layers.{bid}.shared_head.norm", "blk.{bid}.nextn.shared_head_norm"});
            spec.experts = {
                {"model.layers.{bid}.mlp.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.mlp.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.mlp.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps"},
            };
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // grovemoe (routed experts + chunk experts, two stacking families)
            ArchSpec spec;
            spec.id = SpecId::GroveMoe;
            spec.wire_arch = "grovemoe";
            spec.hf_archs = {"GroveMoeForCausalLM", "modeling_grove_moe.GroveMoeForCausalLM", "grovemoe"};
            spec.rules = llama_family_rules(false, false, false);
            spec.rules.push_back({"model.layers.{bid}.mlp.gate", "blk.{bid}.ffn_gate_inp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.gate_proj", "blk.{bid}.ffn_gate_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.up_proj", "blk.{bid}.ffn_up_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.chunk_experts.gate_proj", "blk.{bid}.ffn_gate_chexps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.chunk_experts.down_proj", "blk.{bid}.ffn_down_chexps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.chunk_experts.up_proj", "blk.{bid}.ffn_up_chexps"});
            spec.experts = {
                {"model.layers.{bid}.mlp.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.mlp.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.mlp.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps"},
                {"model.layers.{bid}.mlp.chunk_experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_chexps", {}, true},
                {"model.layers.{bid}.mlp.chunk_experts.{eid}.down_proj", "blk.{bid}.ffn_down_chexps", {}, true},
                {"model.layers.{bid}.mlp.chunk_experts.{eid}.up_proj", "blk.{bid}.ffn_up_chexps", {}, true},
            };
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // k2-horizon (MoE + MoVA value experts + gate correction bias)
            ArchSpec spec;
            spec.id = SpecId::K2Horizon;
            spec.wire_arch = "k2-horizon";
            spec.hf_archs = {"K2HorizonForCausalLM", "k2_horizon"};
            spec.rules = llama_family_rules(false, false, false);
            spec.rules.push_back({"model.layers.{bid}.mlp.gate", "blk.{bid}.ffn_gate_inp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.gate_proj", "blk.{bid}.ffn_gate_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.up_proj", "blk.{bid}.ffn_up_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.shared_experts.gate_proj", "blk.{bid}.ffn_gate_shexp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.shared_experts.down_proj", "blk.{bid}.ffn_down_shexp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.shared_experts.up_proj", "blk.{bid}.ffn_up_shexp"});
            spec.rules.push_back({"model.layers.{bid}.self_attn.attn_gate_proj", "blk.{bid}.attn_gate"});
            spec.rules.push_back({"model.layers.{bid}.self_attn.v_router", "blk.{bid}.attn_v_gate"});
            spec.rules.push_back({"model.layers.{bid}.self_attn.v_experts", "blk.{bid}.attn_v_exps"});
            spec.experts = {
                {"model.layers.{bid}.mlp.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.mlp.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.mlp.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps"},
                {"model.layers.{bid}.self_attn.v_experts.{eid}", "blk.{bid}.attn_v_exps", {"mova_num_experts"}},
            };
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // laguna (MoE with attention-output gate, per-layer head counts)
            ArchSpec spec;
            spec.id = SpecId::Laguna;
            spec.wire_arch = "laguna";
            spec.hf_archs = {"LagunaForCausalLM", "laguna"};
            spec.rules = llama_family_rules(false, false, false);
            spec.rules.push_back({"model.layers.{bid}.self_attn.g_proj", "blk.{bid}.attn_gate"});
            spec.rules.push_back({"model.layers.{bid}.mlp.gate", "blk.{bid}.ffn_gate_inp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.e_score_correction", "blk.{bid}.exp_probs_b"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.gate_proj", "blk.{bid}.ffn_gate_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.up_proj", "blk.{bid}.ffn_up_exps"});
            spec.experts = {
                {"model.layers.{bid}.mlp.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.mlp.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.mlp.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps"},
            };
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // bailingmoe v1 (fused query_key_value split + permute, Ling-lite layout)
            ArchSpec spec;
            spec.id = SpecId::BailingMoe;
            spec.wire_arch = "bailingmoe";
            spec.hf_archs = {"BailingMoeForCausalLM", "bailingmoe"};
            spec.rules = {
                {"model.word_embeddings", "token_embd"},
                {"model.norm", "output_norm"},
                {"lm_head", "output"},
                {"model.layers.{bid}.input_layernorm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.post_attention_layernorm", "blk.{bid}.ffn_norm"},
                {"model.layers.{bid}.attention.dense", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.mlp.gate", "blk.{bid}.ffn_gate_inp"},
                {"model.layers.{bid}.mlp.gate_proj", "blk.{bid}.ffn_gate"},
                {"model.layers.{bid}.mlp.up_proj", "blk.{bid}.ffn_up"},
                {"model.layers.{bid}.mlp.down_proj", "blk.{bid}.ffn_down"},
                {"model.layers.{bid}.mlp.experts.gate_proj", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.mlp.experts.up_proj", "blk.{bid}.ffn_up_exps"},
                {"model.layers.{bid}.mlp.shared_experts.gate_proj", "blk.{bid}.ffn_gate_shexp"},
                {"model.layers.{bid}.mlp.shared_experts.down_proj", "blk.{bid}.ffn_down_shexp"},
                {"model.layers.{bid}.mlp.shared_experts.up_proj", "blk.{bid}.ffn_up_shexp"},
            };
            spec.experts = {
                {"model.layers.{bid}.mlp.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.mlp.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.mlp.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps"},
            };
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        // bailingmoe2 / sarvam share rules and wire arch (sarvam differs in
        // rope dim handling and expert-bias normalization, handled per-spec).
        const std::vector<NameRule> bailingmoe2_rules = {
            {"model.word_embeddings", "token_embd"},
            {"model.norm", "output_norm"},
            {"lm_head", "output"},
            {"model.layers.{bid}.input_layernorm", "blk.{bid}.attn_norm"},
            {"model.layers.{bid}.post_attention_layernorm", "blk.{bid}.ffn_norm"},
            {"model.layers.{bid}.attention.query_key_value", "blk.{bid}.attn_qkv"},
            {"model.layers.{bid}.attention.dense", "blk.{bid}.attn_output"},
            {"model.layers.{bid}.attention.query_layernorm", "blk.{bid}.attn_q_norm"},
            {"model.layers.{bid}.attention.key_layernorm", "blk.{bid}.attn_k_norm"},
            {"model.layers.{bid}.final_layernorm", "blk.{bid}.layer_output_norm"},
            {"model.layers.{bid}.mlp.gate", "blk.{bid}.ffn_gate_inp"},
            {"model.layers.{bid}.mlp.gate.expert_bias", "blk.{bid}.exp_probs_b"},
            {"model.layers.{bid}.mlp.gate_proj", "blk.{bid}.ffn_gate"},
            {"model.layers.{bid}.mlp.up_proj", "blk.{bid}.ffn_up"},
            {"model.layers.{bid}.mlp.down_proj", "blk.{bid}.ffn_down"},
            {"model.layers.{bid}.mlp.experts.gate_proj", "blk.{bid}.ffn_gate_exps"},
            {"model.layers.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"},
            {"model.layers.{bid}.mlp.experts.up_proj", "blk.{bid}.ffn_up_exps"},
            {"model.layers.{bid}.mlp.shared_experts.gate_proj", "blk.{bid}.ffn_gate_shexp"},
            {"model.layers.{bid}.mlp.shared_experts.down_proj", "blk.{bid}.ffn_down_shexp"},
            {"model.layers.{bid}.mlp.shared_experts.up_proj", "blk.{bid}.ffn_up_shexp"},
        };
        const std::vector<ExpertRule> bailingmoe2_experts = {
            {"model.layers.{bid}.mlp.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps"},
            {"model.layers.{bid}.mlp.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps"},
            {"model.layers.{bid}.mlp.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps"},
        };
        {   // bailingmoe2 (Ling-mini; fused query_key_value kept fused)
            ArchSpec spec;
            spec.id = SpecId::BailingMoe2;
            spec.wire_arch = "bailingmoe2";
            spec.hf_archs = {"BailingMoeV2ForCausalLM", "bailingmoe2"};
            spec.rules = bailingmoe2_rules;
            spec.experts = bailingmoe2_experts;
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // sarvam-moe (shares the bailingmoe2 wire arch; see above)
            ArchSpec spec;
            spec.id = SpecId::SarvamMoe;
            spec.wire_arch = "bailingmoe2";
            spec.hf_archs = {"SarvamMoEForCausalLM", "modeling_sarvam_moe.SarvamMoEForCausalLM", "sarvam_moe"};
            spec.rules = bailingmoe2_rules;
            spec.experts = bailingmoe2_experts;
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // spark2_5 (fused q_k_v_proj + per-head attention gate g_proj)
            ArchSpec spec;
            spec.id = SpecId::Spark2_5;
            spec.wire_arch = "spark2_5";
            spec.hf_archs = {"Spark2_5ForCausalLM", "spark2_5"};
            spec.rules = llama_family_rules(false, true, false);
            spec.rules.push_back({"model.layers.{bid}.self_attn.q_k_v_proj", "blk.{bid}.attn_qkv"});
            spec.rules.push_back({"model.layers.{bid}.self_attn.g_proj", "blk.{bid}.attn_gate"});
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // arctic (sentencepiece vocab, permuted q/k, w1/w2/w3 experts)
            ArchSpec spec;
            spec.id = SpecId::Arctic;
            spec.wire_arch = "arctic";
            spec.hf_archs = {"ArcticForCausalLM", "arctic"};
            spec.rules = llama_family_rules(false, false, false);
            spec.rules.push_back({"model.layers.{bid}.residual_mlp.w1", "blk.{bid}.ffn_gate"});
            spec.rules.push_back({"model.layers.{bid}.residual_mlp.w2", "blk.{bid}.ffn_down"});
            spec.rules.push_back({"model.layers.{bid}.residual_mlp.w3", "blk.{bid}.ffn_up"});
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.gate", "blk.{bid}.ffn_gate_inp"});
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.experts.w1", "blk.{bid}.ffn_gate_exps"});
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.experts.w2", "blk.{bid}.ffn_down_exps"});
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.experts.w3", "blk.{bid}.ffn_up_exps"});
            spec.experts = {
                {"model.layers.{bid}.block_sparse_moe.experts.{eid}.w1", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.block_sparse_moe.experts.{eid}.w2", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.block_sparse_moe.experts.{eid}.w3", "blk.{bid}.ffn_up_exps"},
            };
            spec.tokenizer_model = "llama";
            spec.permute_qk = true;
            spec.spm_tokenizer = true;
            out.push_back(std::move(spec));
        }
        {   // ernie4_5 dense (sentencepiece vocab; fused qkv/up_gate splits)
            ArchSpec spec;
            spec.id = SpecId::Ernie4_5;
            spec.wire_arch = "ernie4_5";
            spec.hf_archs = {"Ernie4_5_ForCausalLM", "Ernie4_5ForCausalLM", "ernie4_5"};
            spec.rules = llama_family_rules(false, false, false);
            spec.tokenizer_model = "llama";
            spec.spm_tokenizer = true;
            out.push_back(std::move(spec));
        }
        {   // ernie4_5-moe (dense splits + per-expert stacking, MTP skipped)
            ArchSpec spec;
            spec.id = SpecId::Ernie4_5_Moe;
            spec.wire_arch = "ernie4_5-moe";
            spec.hf_archs = {"Ernie4_5_MoeForCausalLM", "ernie4_5_moe"};
            spec.rules = llama_family_rules(false, false, false);
            spec.rules.push_back({"model.layers.{bid}.mlp.moe_statics.e_score_correction", "blk.{bid}.exp_probs_b"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.gate_proj", "blk.{bid}.ffn_gate_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.up_proj", "blk.{bid}.ffn_up_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.shared_experts.gate_proj", "blk.{bid}.ffn_gate_shexp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.shared_experts.down_proj", "blk.{bid}.ffn_down_shexp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.shared_experts.up_proj", "blk.{bid}.ffn_up_shexp"});
            spec.experts = {
                {"model.layers.{bid}.mlp.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps", {"moe_num_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps", {"moe_num_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps", {"moe_num_experts"}},
            };
            spec.tokenizer_model = "llama";
            spec.spm_tokenizer = true;
            out.push_back(std::move(spec));
        }
        {   // plm (MLA latent attention, deepseek2-style tensor names)
            ArchSpec spec;
            spec.id = SpecId::Plm;
            spec.wire_arch = "plm";
            spec.hf_archs = {"PLMForCausalLM", "plm"};
            spec.rules = {
                {"model.embed_tokens", "token_embd"},
                {"model.norm", "output_norm"},
                {"lm_head", "output"},
                {"model.layers.{bid}.input_layernorm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.post_attention_layernorm", "blk.{bid}.ffn_norm"},
                {"model.layers.{bid}.self_attn.q_a_proj", "blk.{bid}.attn_q_a"},
                {"model.layers.{bid}.self_attn.q_b_proj", "blk.{bid}.attn_q_b"},
                {"model.layers.{bid}.self_attn.kv_a_proj_with_mqa", "blk.{bid}.attn_kv_a_mqa"},
                {"model.layers.{bid}.self_attn.kv_b_proj", "blk.{bid}.attn_kv_b"},
                {"model.layers.{bid}.self_attn.k_b_proj", "blk.{bid}.attn_k_b"},
                {"model.layers.{bid}.self_attn.v_b_proj", "blk.{bid}.attn_v_b"},
                {"model.layers.{bid}.self_attn.o_proj", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.self_attn.q_a_layernorm", "blk.{bid}.attn_q_a_norm"},
                {"model.layers.{bid}.self_attn.kv_a_layernorm", "blk.{bid}.attn_kv_a_norm"},
                {"model.layers.{bid}.mlp.gate_proj", "blk.{bid}.ffn_gate"},
                {"model.layers.{bid}.mlp.up_proj", "blk.{bid}.ffn_up"},
                {"model.layers.{bid}.mlp.down_proj", "blk.{bid}.ffn_down"},
            };
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // ricursive (hybrid sliding/full attention, value-residual lambda)
            ArchSpec spec;
            spec.id = SpecId::Ricursive;
            spec.wire_arch = "ricursive";
            spec.hf_archs = {"RicursiveForCausalLM", "ricursive"};
            spec.rules = llama_family_rules(false, false, false);
            spec.rules.push_back({"model.layers.{bid}.self_attn.g_proj", "blk.{bid}.attn_gate"});
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // hrm_text (dual-stack recurrent blocks; renamed in a pre-pass)
            ArchSpec spec;
            spec.id = SpecId::HrmText;
            spec.wire_arch = "hrm_text";
            spec.hf_archs = {"HrmTextForCausalLM", "hrm_text"};
            spec.rules = llama_family_rules(false, false, false);
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // talkie (gain tensors instead of norms; sign-flipped q/k halves)
            ArchSpec spec;
            spec.id = SpecId::Talkie;
            spec.wire_arch = "talkie";
            spec.hf_archs = {"TalkieForCausalLM", "talkie"};
            spec.rules = {
                {"model.embed", "token_embd"},
                {"lm_head", "output"},
                {"model.blocks.{bid}.attn.attn_query", "blk.{bid}.attn_q"},
                {"model.blocks.{bid}.attn.attn_key", "blk.{bid}.attn_k"},
                {"model.blocks.{bid}.attn.attn_value", "blk.{bid}.attn_v"},
                {"model.blocks.{bid}.attn.attn_resid", "blk.{bid}.attn_output"},
                {"model.blocks.{bid}.mlp.mlp_linear", "blk.{bid}.ffn_up"},
                {"model.blocks.{bid}.mlp.mlp_gate", "blk.{bid}.ffn_gate"},
                {"model.blocks.{bid}.mlp.mlp_resid", "blk.{bid}.ffn_down"},
                {"model.blocks.{bid}.embed_skip.a_g", "blk.{bid}.layer_output_scale"},
            };
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // jais (gpt2-style names, ALiBi slopes, embed/output scaling)
            ArchSpec spec;
            spec.id = SpecId::Jais;
            spec.wire_arch = "jais";
            spec.hf_archs = {"JAISLMHeadModel", "jais"};
            spec.rules = {
                {"transformer.wte", "token_embd"},
                {"transformer.ln_f", "output_norm"},
                {"lm_head", "output"},
                {"transformer.h.{bid}.ln_1", "blk.{bid}.attn_norm"},
                {"transformer.h.{bid}.attn.c_attn", "blk.{bid}.attn_qkv"},
                {"transformer.h.{bid}.attn.c_proj", "blk.{bid}.attn_output"},
                {"transformer.h.{bid}.ln_2", "blk.{bid}.ffn_norm"},
                {"transformer.h.{bid}.mlp.c_fc", "blk.{bid}.ffn_up"},
                {"transformer.h.{bid}.mlp.c_fc2", "blk.{bid}.ffn_gate"},
                {"transformer.h.{bid}.mlp.c_proj", "blk.{bid}.ffn_down"},
            };
            spec.tokenizer_model = "gpt2";
            spec.generic_meta = false;
            spec.transpose_conv1d = true;
            out.push_back(std::move(spec));
        }
        {   // jais2 (LayerNorm-with-bias llama-style layout, simple MLP)
            ArchSpec spec;
            spec.id = SpecId::Jais2;
            spec.wire_arch = "jais2";
            spec.hf_archs = {"Jais2ForCausalLM", "jais2"};
            spec.rules = llama_family_rules(false, false, false);
            spec.rules.push_back({"model.layers.{bid}.mlp.dense_h_to_4h", "blk.{bid}.ffn_up"});
            spec.rules.push_back({"model.layers.{bid}.mlp.dense_4h_to_h", "blk.{bid}.ffn_down"});
            spec.rules.push_back({"transformer.h.{bid}.mlp.dense_h_to_4h", "blk.{bid}.ffn_up"});
            spec.rules.push_back({"transformer.h.{bid}.mlp.dense_4h_to_h", "blk.{bid}.ffn_down"});
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // granitemoe (GraniteModel + JetMoe aggregated expert tensors)
            ArchSpec spec;
            spec.id = SpecId::GraniteMoe;
            spec.wire_arch = "granitemoe";
            spec.hf_archs = {"GraniteMoeForCausalLM", "GraniteMoeSharedForCausalLM", "granitemoe"};
            spec.rules = llama_family_rules(false, false, false);
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.router.layer", "blk.{bid}.ffn_gate_inp"});
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.router", "blk.{bid}.ffn_gate_inp"});
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.output_linear", "blk.{bid}.ffn_down_exps"});
            spec.rules.push_back({"model.layers.{bid}.shared_mlp.output_linear", "blk.{bid}.ffn_down_shexp"});
            spec.tokenizer_model = "llama";
            spec.permute_qk = true;
            spec.gen_rope_freqs = true;
            out.push_back(std::move(spec));
        }
        {   // granitemoe-swa (wire arch granite_swa; fused gate_up/shared
            // experts split like GraniteMoe for the MoE granite_swa builder)
            ArchSpec spec;
            spec.id = SpecId::GraniteMoeSwa;
            spec.wire_arch = "granite_swa";
            spec.hf_archs = {"GraniteMoeSWAForCausalLM", "granitemoe_swa"};
            spec.rules = llama_family_rules(false, false, false);
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.router", "blk.{bid}.ffn_gate_inp"});
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.output_linear", "blk.{bid}.ffn_down_exps"});
            spec.tokenizer_model = "llama";
            spec.permute_qk = true;
            spec.gen_rope_freqs = true;
            out.push_back(std::move(spec));
        }
        {   // granitemoehybrid + bamba (per-layer Mamba2/attention hybrid;
            // fused routed experts + shared MLP split like GraniteMoe.
            // Bamba (dense MLP) shares this conversion in pinned
            // llama.cpp GraniteHybridModel with disjoint tensor names:
            // final_layernorm, pre_ff_layernorm, feed_forward.*)
            ArchSpec spec;
            spec.id = SpecId::GraniteHybrid;
            spec.wire_arch = "granitehybrid";
            spec.hf_archs = {"GraniteMoeHybridForCausalLM", "granitemoehybrid", "BambaForCausalLM", "bamba"};
            spec.rules = llama_family_rules(false, false, false);
            spec.rules.push_back({"model.final_layernorm", "output_norm"});
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.router", "blk.{bid}.ffn_gate_inp"});
            spec.rules.push_back({"model.layers.{bid}.mamba.in_proj", "blk.{bid}.ssm_in"});
            spec.rules.push_back({"model.layers.{bid}.mamba.conv1d", "blk.{bid}.ssm_conv1d"});
            spec.rules.push_back({"model.layers.{bid}.mamba.out_proj", "blk.{bid}.ssm_out"});
            spec.rules.push_back({"model.layers.{bid}.mamba.dt_proj", "blk.{bid}.ssm_dt"});
            spec.rules.push_back({"model.layers.{bid}.mamba.A_log", "blk.{bid}.ssm_a"});
            spec.rules.push_back({"model.layers.{bid}.mamba.D", "blk.{bid}.ssm_d"});
            spec.rules.push_back({"model.layers.{bid}.mamba.norm", "blk.{bid}.ssm_norm"});
            spec.rules.push_back({"model.layers.{bid}.pre_ff_layernorm", "blk.{bid}.ffn_norm"});
            spec.rules.push_back({"model.layers.{bid}.feed_forward.gate_proj", "blk.{bid}.ffn_gate"});
            spec.rules.push_back({"model.layers.{bid}.feed_forward.up_proj", "blk.{bid}.ffn_up"});
            spec.rules.push_back({"model.layers.{bid}.feed_forward.down_proj", "blk.{bid}.ffn_down"});
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.router.layer", "blk.{bid}.ffn_gate_inp"});
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.output_linear", "blk.{bid}.ffn_down_exps"});
            spec.rules.push_back({"model.layers.{bid}.shared_mlp.output_linear", "blk.{bid}.ffn_down_shexp"});
            spec.rules.push_back({"model.layers.{bid}.attention.qkv_proj", "blk.{bid}.attn_qkv"});
            spec.rules.push_back({"model.layers.{bid}.attention.dense", "blk.{bid}.attn_output"});
            spec.rules.push_back({"model.layers.{bid}.attention.q_proj", "blk.{bid}.attn_q"});
            spec.rules.push_back({"model.layers.{bid}.attention.k_proj", "blk.{bid}.attn_k"});
            spec.rules.push_back({"model.layers.{bid}.attention.v_proj", "blk.{bid}.attn_v"});
            spec.rules.push_back({"model.layers.{bid}.attention.o_proj", "blk.{bid}.attn_output"});
            spec.tokenizer_model = "llama";
            spec.permute_qk = true;
            out.push_back(std::move(spec));
        }
        {   // exaone4 (llama-style names, sliding window pattern variants)
            ArchSpec spec;
            spec.id = SpecId::Exaone4;
            spec.wire_arch = "exaone4";
            spec.hf_archs = {"Exaone4ForCausalLM", "exaone4"};
            spec.rules = llama_family_rules(false, true, false);
            spec.tokenizer_model = "gpt2";
            spec.gen_rope_freqs = true;
            out.push_back(std::move(spec));
        }
        {   // exaone-moe (exaone4 + routed experts + MTP nextn remapping)
            ArchSpec spec;
            spec.id = SpecId::ExaoneMoe;
            spec.wire_arch = "exaone-moe";
            spec.hf_archs = {"ExaoneMoEForCausalLM", "ExaoneMoeForCausalLM", "exaone_moe"};
            spec.rules = llama_family_rules(false, true, false);
            spec.rules.push_back({"model.layers.{bid}.mlp.gate", "blk.{bid}.ffn_gate_inp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.gate_proj", "blk.{bid}.ffn_gate_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.up_proj", "blk.{bid}.ffn_up_exps"});
            spec.rules.push_back({"model.layers.{bid}.eh_proj", "blk.{bid}.nextn.eh_proj"});
            spec.rules.push_back({"model.layers.{bid}.enorm", "blk.{bid}.nextn.enorm"});
            spec.rules.push_back({"model.layers.{bid}.hnorm", "blk.{bid}.nextn.hnorm"});
            spec.rules.push_back({"model.layers.{bid}.shared_head.norm", "blk.{bid}.nextn.shared_head_norm"});
            spec.experts = {
                {"model.layers.{bid}.mlp.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.mlp.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.mlp.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps"},
            };
            spec.tokenizer_model = "gpt2";
            spec.gen_rope_freqs = true;
            out.push_back(std::move(spec));
        }
        {   // minicpm3 (MLA latent attention, sentencepiece vocab, custom metadata)
            ArchSpec spec;
            spec.id = SpecId::MiniCpm3;
            spec.wire_arch = "minicpm3";
            spec.hf_archs = {"MiniCPM3ForCausalLM", "minicpm3"};
            spec.rules = {
                {"model.embed_tokens", "token_embd"},
                {"model.norm", "output_norm"},
                {"lm_head", "output"},
                {"model.layers.{bid}.input_layernorm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.post_attention_layernorm", "blk.{bid}.ffn_norm"},
                {"model.layers.{bid}.self_attn.q_a_proj", "blk.{bid}.attn_q_a"},
                {"model.layers.{bid}.self_attn.q_b_proj", "blk.{bid}.attn_q_b"},
                {"model.layers.{bid}.self_attn.kv_a_proj_with_mqa", "blk.{bid}.attn_kv_a_mqa"},
                {"model.layers.{bid}.self_attn.kv_b_proj", "blk.{bid}.attn_kv_b"},
                {"model.layers.{bid}.self_attn.k_b_proj", "blk.{bid}.attn_k_b"},
                {"model.layers.{bid}.self_attn.v_b_proj", "blk.{bid}.attn_v_b"},
                {"model.layers.{bid}.self_attn.o_proj", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.self_attn.q_a_layernorm", "blk.{bid}.attn_q_a_norm"},
                {"model.layers.{bid}.self_attn.kv_a_layernorm", "blk.{bid}.attn_kv_a_norm"},
                {"model.layers.{bid}.mlp.gate_proj", "blk.{bid}.ffn_gate"},
                {"model.layers.{bid}.mlp.up_proj", "blk.{bid}.ffn_up"},
                {"model.layers.{bid}.mlp.down_proj", "blk.{bid}.ffn_down"},
            };
            spec.tokenizer_model = "llama";
            spec.generic_meta = false;
            spec.rope_factors_extra = true;
            spec.spm_tokenizer = true;
            out.push_back(std::move(spec));
        }
        {   // minicpm5_moe (per-head query+gate fused q_proj, routed experts)
            ArchSpec spec;
            spec.id = SpecId::MiniCpm5Moe;
            spec.wire_arch = "minicpm5_moe";
            spec.hf_archs = {"MiniCPM5MoEForCausalLM", "MiniCPM5MoeForCausalLM", "minicpm5_moe"};
            spec.rules = llama_family_rules(false, false, false);
            spec.rules.push_back({"model.layers.{bid}.mlp.gate", "blk.{bid}.ffn_gate_inp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.gate_proj", "blk.{bid}.ffn_gate_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.up_proj", "blk.{bid}.ffn_up_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.shared_experts.gate_proj", "blk.{bid}.ffn_gate_shexp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.shared_experts.down_proj", "blk.{bid}.ffn_down_shexp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.shared_experts.up_proj", "blk.{bid}.ffn_up_shexp"});
            spec.experts = {
                {"model.layers.{bid}.mlp.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps", {"n_routed_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps", {"n_routed_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps", {"n_routed_experts"}},
            };
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // cohere (parallel-residual layer-norm llama layout, interleaved rope,
            // no qk norms on Cohere v1, logit_scale; output tied to token_embd;
            // single attention-normed input per layer, no ffn_norm)
            ArchSpec spec;
            spec.id = SpecId::Cohere;
            spec.wire_arch = "command-r";
            spec.hf_archs = {"CohereForCausalLM", "cohere", "CommandRForCausalLM"};
            spec.rules = {
                {"model.embed_tokens", "token_embd"},
                {"model.norm", "output_norm"},
                {"lm_head", "output"},
                {"model.layers.{bid}.input_layernorm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.self_attn.q_proj", "blk.{bid}.attn_q"},
                {"model.layers.{bid}.self_attn.k_proj", "blk.{bid}.attn_k"},
                {"model.layers.{bid}.self_attn.v_proj", "blk.{bid}.attn_v"},
                {"model.layers.{bid}.self_attn.o_proj", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.mlp.gate_proj", "blk.{bid}.ffn_gate"},
                {"model.layers.{bid}.mlp.down_proj", "blk.{bid}.ffn_down"},
                {"model.layers.{bid}.mlp.up_proj", "blk.{bid}.ffn_up"},
            };
            spec.tokenizer_model = "gpt2";
            spec.tie_skip_lm_head = true;
            out.push_back(std::move(spec));
        }
        {   // helium (llama backbone; HF checkpoints store interleaved-rope
            // q/k layout, so no permute_qk; rms norms without +1; untied output;
            // no attention/mlp biases; silu)
            ArchSpec spec;
            spec.id = SpecId::Helium;
            spec.wire_arch = "llama";
            spec.hf_archs = {"HeliumForCausalLM", "helium"};
            spec.rules = llama_family_rules(false, false, true);
            spec.tokenizer_model = "llama";
            out.push_back(std::move(spec));
        }
        {   // dbrx (Databricks DBRX: fused qkv, router, stacked experts,
            // w2 inner transpose; clamp_kqv; layernorm epsilon; nested
            // attn_config/ffn_config keys; norm_1/norm_2 attention norms)
            ArchSpec spec;
            spec.id = SpecId::Dbrx;
            spec.wire_arch = "dbrx";
            spec.hf_archs = {"DbrxForCausalLM", "dbrx"};
            spec.rules = {
                {"transformer.wte", "token_embd"},
                {"lm_head", "output"},
                {"transformer.norm_f", "output_norm"},
                {"transformer.blocks.{bid}.norm_attn_norm.norm_1", "blk.{bid}.attn_norm"},
                {"transformer.blocks.{bid}.norm_attn_norm.attn.Wqkv", "blk.{bid}.attn_qkv"},
                {"transformer.blocks.{bid}.norm_attn_norm.attn.out_proj", "blk.{bid}.attn_output"},
                {"transformer.blocks.{bid}.norm_attn_norm.norm_2", "blk.{bid}.attn_output_norm"},
                {"transformer.blocks.{bid}.ffn.router.layer", "blk.{bid}.ffn_gate_inp"},
                {"transformer.blocks.{bid}.ffn.experts.mlp.v1", "blk.{bid}.ffn_up_exps"},
                {"transformer.blocks.{bid}.ffn.experts.mlp.w1", "blk.{bid}.ffn_gate_exps"},
                {"transformer.blocks.{bid}.ffn.experts.mlp.w2", "blk.{bid}.ffn_down_exps"},
            };
            spec.tokenizer_model = "gpt2";
            spec.generic_meta = false;
            out.push_back(std::move(spec));
        }
        {   // chameleon (LlamaModel-style, q/k permute, q/k-norm repeat-
            // interleave reverse-permute, swin_norm; image tokenizer skipped)
            ArchSpec spec;
            spec.id = SpecId::Chameleon;
            spec.wire_arch = "chameleon";
            spec.hf_archs = {"ChameleonForConditionalGeneration", "ChameleonForCausalLM", "chameleon"};
            spec.rules = llama_family_rules(false, true, false);
            spec.tokenizer_model = "gpt2";
            spec.permute_qk = true;
            out.push_back(std::move(spec));
        }
        {   // grok (Grok-1 transformer.decoder_layer + Grok-2 model.layers
            // checkpoint variants; per-expert stacking; softcapping, expert
            // feed-forward, rope scaling, attn output scale, logit scales)
            ArchSpec spec;
            spec.id = SpecId::Grok;
            spec.wire_arch = "grok";
            spec.hf_archs = {"GrokForCausalLM", "Grok1ForCausalLM", "grok"};
            spec.rules = {
                {"transformer.in_out_embed", "token_embd"},
                {"model.embed_tokens", "token_embd"},
                {"transformer.rms_norm", "output_norm"},
                {"model.norm", "output_norm"},
                {"lm_head", "output"},
                {"transformer.decoder_layer.{bid}.rms_norm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.pre_attn_norm", "blk.{bid}.attn_norm"},
                {"transformer.decoder_layer.{bid}.multi_head_attention.query", "blk.{bid}.attn_q"},
                {"model.layers.{bid}.self_attn.q_proj", "blk.{bid}.attn_q"},
                {"transformer.decoder_layer.{bid}.multi_head_attention.key", "blk.{bid}.attn_k"},
                {"model.layers.{bid}.self_attn.k_proj", "blk.{bid}.attn_k"},
                {"transformer.decoder_layer.{bid}.multi_head_attention.value", "blk.{bid}.attn_v"},
                {"model.layers.{bid}.self_attn.v_proj", "blk.{bid}.attn_v"},
                {"transformer.decoder_layer.{bid}.multi_head_attention.linear", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.self_attn.o_proj", "blk.{bid}.attn_output"},
                {"transformer.decoder_layer.{bid}.rms_norm_1", "blk.{bid}.attn_output_norm"},
                {"model.layers.{bid}.post_attn_norm", "blk.{bid}.attn_output_norm"},
                {"transformer.decoder_layer.{bid}.rms_norm_2", "blk.{bid}.ffn_norm"},
                {"model.layers.{bid}.pre_moe_norm", "blk.{bid}.ffn_norm"},
                {"transformer.decoder_layer.{bid}.router", "blk.{bid}.ffn_gate_inp"},
                {"model.layers.{bid}.block_sparse_moe.gate", "blk.{bid}.ffn_gate_inp"},
                {"transformer.decoder_layer.{bid}.rms_norm_3", "blk.{bid}.layer_output_norm"},
                {"model.layers.{bid}.post_moe_norm", "blk.{bid}.post_ffw_norm"},
                // Per-expert split produces these merged names; they map here.
                {"transformer.decoder_layer.{bid}.moe.linear", "blk.{bid}.ffn_gate_exps"},
                {"transformer.decoder_layer.{bid}.moe.linear_1", "blk.{bid}.ffn_down_exps"},
                {"transformer.decoder_layer.{bid}.moe.linear_v", "blk.{bid}.ffn_up_exps"},
                {"model.layers.{bid}.block_sparse_moe.experts.w1", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.block_sparse_moe.experts.w2", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.block_sparse_moe.experts.w3", "blk.{bid}.ffn_up_exps"},
            };
            spec.experts = {
                {"transformer.decoder_layer.{bid}.moe.{eid}.linear", "blk.{bid}.ffn_gate_exps", {"num_local_experts"}},
                {"transformer.decoder_layer.{bid}.moe.{eid}.linear_1", "blk.{bid}.ffn_down_exps", {"num_local_experts"}},
                {"transformer.decoder_layer.{bid}.moe.{eid}.linear_v", "blk.{bid}.ffn_up_exps", {"num_local_experts"}},
                {"model.layers.{bid}.block_sparse_moe.experts.{eid}.w1", "blk.{bid}.ffn_gate_exps", {"num_local_experts"}},
                {"model.layers.{bid}.block_sparse_moe.experts.{eid}.w2", "blk.{bid}.ffn_down_exps", {"num_local_experts"}},
                {"model.layers.{bid}.block_sparse_moe.experts.{eid}.w3", "blk.{bid}.ffn_up_exps", {"num_local_experts"}},
            };
            spec.tokenizer_model = "llama";  // pinned GrokModel: sentencepiece when tokenizer.model present; gpt2 otherwise (see convert fn override)
            spec.spm_tokenizer = true;       // pinned set_vocab picks _set_vocab_sentencepiece when tokenizer.model exists
            out.push_back(std::move(spec));
        }
        {   // nemotron (NemotronForCausalLM; layernorm1p norm shift,
            // squared-ReLU style tensor set, partial rope, rope scaling,
            // layer-norm epsilon, vocab size; NemotronH etc. are separate
            // classes in pinned nemotron.py, deferred)
            ArchSpec spec;
            spec.id = SpecId::Nemotron;
            spec.wire_arch = "nemotron";
            spec.hf_archs = {"NemotronForCausalLM", "nemotron"};
            spec.rules = llama_family_rules(false, false, false);
            spec.tokenizer_model = "llama";  // pinned NemotronModel.set_vocab picks sentencepiece when tokenizer.model exists
            spec.spm_tokenizer = true;
            spec.generic_meta = true;
            spec.norm_plus_one = true;
            out.push_back(std::move(spec));
        }
        {   // deci (DeciLMForCausalLM: llama names, per-layer head counts_cache
            // from block_configs / num_key_value_heads_per_layer, llama3
            // rope_freqs; linear-attention layers expose attn_output via
            // self_attn.linear_attn; merged-expert rules for completeness)
            ArchSpec spec;
            spec.id = SpecId::Deci;
            spec.wire_arch = "deci";
            spec.hf_archs = {"DeciLMForCausalLM", "deci"};
            spec.rules = llama_family_rules(false, false, false);
            spec.rules.push_back({"model.layers.{bid}.self_attn.linear_attn", "blk.{bid}.attn_output"});
            spec.rules.push_back({"model.layers.{bid}.mlp.gate", "blk.{bid}.ffn_gate_inp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.gate_proj", "blk.{bid}.ffn_gate_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.up_proj", "blk.{bid}.ffn_up_exps"});
            spec.tokenizer_model = "llama";  // DeciLM-7B llama SPM; 128256 branch overrides to gpt2
            spec.spm_tokenizer = true;
            spec.gen_rope_freqs = true;
            out.push_back(std::move(spec));
        }
        {   // jamba (JambaForCausalLM: hybrid mamba + attention layers,
            // feed_forward experts, per-layer kv array; A_log -> -exp,
            // conv1d squeeze; sentencepiece or llama_hf vocab)
            ArchSpec spec;
            spec.id = SpecId::Jamba;
            spec.wire_arch = "jamba";
            spec.hf_archs = {"JambaForCausalLM", "jamba"};
            spec.rules = {
                {"model.embed_tokens", "token_embd"},
                {"model.norm", "output_norm"},
                {"lm_head", "output"},
                {"model.layers.{bid}.input_layernorm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.self_attn.q_proj", "blk.{bid}.attn_q"},
                {"model.layers.{bid}.self_attn.k_proj", "blk.{bid}.attn_k"},
                {"model.layers.{bid}.self_attn.v_proj", "blk.{bid}.attn_v"},
                {"model.layers.{bid}.self_attn.o_proj", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.pre_ff_layernorm", "blk.{bid}.ffn_norm"},
                {"model.layers.{bid}.pre_moe_layernorm", "blk.{bid}.ffn_norm"},
                {"model.layers.{bid}.feed_forward.router", "blk.{bid}.ffn_gate_inp"},
                {"model.layers.{bid}.feed_forward.gate_proj", "blk.{bid}.ffn_gate"},
                {"model.layers.{bid}.feed_forward.up_proj", "blk.{bid}.ffn_up"},
                {"model.layers.{bid}.feed_forward.down_proj", "blk.{bid}.ffn_down"},
                {"model.layers.{bid}.feed_forward.experts.gate_proj", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.feed_forward.experts.down_proj", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.feed_forward.experts.up_proj", "blk.{bid}.ffn_up_exps"},
                {"model.layers.{bid}.mlp.experts.gate_proj", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.mlp.experts.up_proj", "blk.{bid}.ffn_up_exps"},
                {"model.layers.{bid}.mamba.in_proj", "blk.{bid}.ssm_in"},
                {"model.layers.{bid}.mamba.conv1d", "blk.{bid}.ssm_conv1d"},
                {"model.layers.{bid}.mamba.x_proj", "blk.{bid}.ssm_x"},
                {"model.layers.{bid}.mamba.dt_proj", "blk.{bid}.ssm_dt"},
                {"model.layers.{bid}.mamba.dt_layernorm", "blk.{bid}.ssm_dt_norm"},
                {"model.layers.{bid}.mamba.A_log", "blk.{bid}.ssm_a"},
                {"model.layers.{bid}.mamba.b_layernorm", "blk.{bid}.ssm_b_norm"},
                {"model.layers.{bid}.mamba.B_layernorm", "blk.{bid}.ssm_b_norm"},
                {"model.layers.{bid}.mamba.c_layernorm", "blk.{bid}.ssm_c_norm"},
                {"model.layers.{bid}.mamba.C_layernorm", "blk.{bid}.ssm_c_norm"},
                {"model.layers.{bid}.mamba.D", "blk.{bid}.ssm_d"},
                {"model.layers.{bid}.mamba.out_proj", "blk.{bid}.ssm_out"},
            };
            spec.experts = {
                {"model.layers.{bid}.feed_forward.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps", {"num_local_experts", "num_experts"}},
                {"model.layers.{bid}.feed_forward.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps", {"num_local_experts", "num_experts"}},
                {"model.layers.{bid}.feed_forward.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps", {"num_local_experts", "num_experts"}},
            };
            spec.tokenizer_model = "llama";  // sentencepiece when present; llama_hf otherwise
            spec.spm_tokenizer = true;
            spec.generic_meta = false;
            out.push_back(std::move(spec));
        }
        {   // cohere2 (Cohere2ForCausalLM dense; zero biases dropped loudly,
            // tied lm_head, no rope scaling, rotary_pct dimension count;
            // Cohere2Moe + Cohere2Vision remain deferred in command_r.py)
            ArchSpec spec;
            spec.id = SpecId::Cohere2;
            spec.wire_arch = "cohere2";
            spec.hf_archs = {"Cohere2ForCausalLM", "cohere2"};
            spec.rules = llama_family_rules(false, false, false);
            spec.tokenizer_model = "gpt2";
            spec.tie_skip_lm_head = true;
            out.push_back(std::move(spec));
        }
        {   // limite (LimiteForCausalLM: llama names; weightless norms;
            // per-tensor scale folding, rope pair swap, value embeddings,
            // mudd generated tensors; tied embeddings)
            ArchSpec spec;
            spec.id = SpecId::Limite;
            spec.wire_arch = "limite";
            spec.hf_archs = {"LimiteForCausalLM", "limite"};
            spec.rules = llama_family_rules(false, false, false);
            spec.tokenizer_model = "gpt2";
            spec.tie_skip_lm_head = true;
            out.push_back(std::move(spec));
        }
        {   // gpt-oss (GptOssForCausalLM: llama names + sinks + post-attention
            // norm; MXFP4 expert blocks/scales repacked to wire type 39, or
            // dense transpose/split path for non-MXFP4 checkpoints)
            ArchSpec spec;
            spec.id = SpecId::GptOss;
            spec.wire_arch = "gpt-oss";
            spec.hf_archs = {"GptOssForCausalLM", "gpt_oss"};
            spec.rules = {
                {"model.embed_tokens", "token_embd"},
                {"model.norm", "output_norm"},
                {"lm_head", "output"},
                {"model.layers.{bid}.input_layernorm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.post_attention_layernorm", "blk.{bid}.post_attention_norm"},
                {"model.layers.{bid}.self_attn.q_proj", "blk.{bid}.attn_q"},
                {"model.layers.{bid}.self_attn.k_proj", "blk.{bid}.attn_k"},
                {"model.layers.{bid}.self_attn.v_proj", "blk.{bid}.attn_v"},
                {"model.layers.{bid}.self_attn.o_proj", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.self_attn.sinks", "blk.{bid}.attn_sinks"},
                {"model.layers.{bid}.mlp.gate", "blk.{bid}.ffn_gate_inp"},
                {"model.layers.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.mlp.experts.gate_proj", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.mlp.experts.up_proj", "blk.{bid}.ffn_up_exps"},
            };
            spec.tokenizer_model = "gpt2";
            spec.generic_meta = true;
            out.push_back(std::move(spec));
        }
        {   // ergo (ErgoForCausalLM: bare layers.* names, fused wqkv,
            // leading dense + MoE layers, shared expert, residual-gate
            // merged post norms/scales; MXFP4 *_proj_scale repack or BF16
            // transpose paths; sentencepiece vocab)
            ArchSpec spec;
            spec.id = SpecId::Ergo;
            spec.wire_arch = "ergo";
            spec.hf_archs = {"ErgoForCausalLM", "ergo"};
            spec.rules = {
                {"embed_tokens", "token_embd"},
                {"model.embed_tokens", "token_embd"},
                {"tok_embeddings", "token_embd"},
                {"model.tok_embeddings", "token_embd"},
                {"norm", "output_norm"},
                {"model.norm", "output_norm"},
                {"lm_head", "output"},
                {"layers.{bid}.input_layernorm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.input_layernorm", "blk.{bid}.attn_norm"},
                {"layers.{bid}.attention_norm", "blk.{bid}.attn_norm"},
                {"layers.{bid}.attn_norm", "blk.{bid}.attn_norm"},
                {"layers.{bid}.attention.wqkv", "blk.{bid}.attn_qkv"},
                {"model.layers.{bid}.attention.wqkv", "blk.{bid}.attn_qkv"},
                {"layers.{bid}.attention.wo", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.attention.wo", "blk.{bid}.attn_output"},
                {"layers.{bid}.attention.out_proj", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.attention.out_proj", "blk.{bid}.attn_output"},
                {"layers.{bid}.attention.q_norm", "blk.{bid}.attn_q_norm"},
                {"model.layers.{bid}.attention.q_norm", "blk.{bid}.attn_q_norm"},
                {"layers.{bid}.attention.k_norm", "blk.{bid}.attn_k_norm"},
                {"model.layers.{bid}.attention.k_norm", "blk.{bid}.attn_k_norm"},
                {"layers.{bid}.ffn_norm", "blk.{bid}.ffn_norm"},
                {"model.layers.{bid}.ffn_norm", "blk.{bid}.ffn_norm"},
                {"layers.{bid}.feed_forward.gate_kernel", "blk.{bid}.ffn_gate_inp"},
                {"model.layers.{bid}.feed_forward.gate_kernel", "blk.{bid}.ffn_gate_inp"},
                {"layers.{bid}.feed_forward.router_bias", "blk.{bid}.exp_probs_b"},
                {"model.layers.{bid}.feed_forward.router_bias", "blk.{bid}.exp_probs_b"},
                {"layers.{bid}.feed_forward.up", "blk.{bid}.ffn_up"},
                {"model.layers.{bid}.feed_forward.up", "blk.{bid}.ffn_up"},
                {"layers.{bid}.feed_forward.down", "blk.{bid}.ffn_down"},
                {"model.layers.{bid}.feed_forward.down", "blk.{bid}.ffn_down"},
                {"layers.{bid}.feed_forward.up_proj", "blk.{bid}.ffn_up_exps"},
                {"model.layers.{bid}.feed_forward.up_proj", "blk.{bid}.ffn_up_exps"},
                {"layers.{bid}.feed_forward.down_proj", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.feed_forward.down_proj", "blk.{bid}.ffn_down_exps"},
                {"layers.{bid}.feed_forward.shared_up_proj", "blk.{bid}.ffn_up_shexp"},
                {"model.layers.{bid}.feed_forward.shared_up_proj", "blk.{bid}.ffn_up_shexp"},
                {"layers.{bid}.feed_forward.shared_down_proj", "blk.{bid}.ffn_down_shexp"},
                {"model.layers.{bid}.feed_forward.shared_down_proj", "blk.{bid}.ffn_down_shexp"},
                {"layers.{bid}.feed_forward.expert_output_norm", "blk.{bid}.ffn_post_exp_norm"},
                {"model.layers.{bid}.feed_forward.expert_output_norm", "blk.{bid}.ffn_post_exp_norm"},
                {"layers.{bid}.feed_forward.shared_expert_output_norm", "blk.{bid}.ffn_post_shexp_norm"},
                {"model.layers.{bid}.feed_forward.shared_expert_output_norm", "blk.{bid}.ffn_post_shexp_norm"},
            };
            spec.tokenizer_model = "llama";
            spec.spm_tokenizer = true;
            out.push_back(std::move(spec));
        }
        {   // cohere2moe (Cohere2MoeForCausalLM: leading dense layers +
            // routed experts + shared experts + MTP nextn layers; zero
            // biases dropped loudly; GPT2 vocab)
            ArchSpec spec;
            spec.id = SpecId::Cohere2Moe;
            spec.wire_arch = "cohere2moe";
            spec.hf_archs = {"Cohere2MoeForCausalLM", "cohere2moe"};
            spec.rules = llama_family_rules(false, false, false);
            spec.rules.push_back({"model.layers.{bid}.mlp.gate", "blk.{bid}.ffn_gate_inp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.gate_proj", "blk.{bid}.ffn_gate_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.up_proj", "blk.{bid}.ffn_up_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.shared_experts.gate_proj", "blk.{bid}.ffn_gate_shexp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.shared_experts.down_proj", "blk.{bid}.ffn_down_shexp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.shared_experts.up_proj", "blk.{bid}.ffn_up_shexp"});
            spec.rules.push_back({"model.layers.{bid}.eh_proj", "blk.{bid}.nextn.eh_proj"});
            spec.rules.push_back({"model.layers.{bid}.enorm", "blk.{bid}.nextn.enorm"});
            spec.rules.push_back({"model.layers.{bid}.hnorm", "blk.{bid}.nextn.hnorm"});
            spec.rules.push_back({"model.layers.{bid}.shared_head.norm", "blk.{bid}.nextn.shared_head_norm"});
            spec.experts = {
                {"model.layers.{bid}.mlp.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps", {"num_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps", {"num_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps", {"num_experts"}},
            };
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // chatglm (GlmForCausalLM/ChatGLMModel: transformer.-stripped
            // names, fused query_key_value, weightless-ish GLM layout;
            // chatglm3 SPM vocab branch vs GPT2 vocab branch. Modern HF
            // `glm` modeling (model.* llama-style names, separate q/k/v,
            // fused gate_up_proj) shares this wire; its disjoint tensor
            // names are appended below.)
            ArchSpec spec;
            spec.id = SpecId::ChatGlm;
            spec.wire_arch = "chatglm";
            spec.hf_archs = {"GlmForCausalLM", "ChatGLMModel", "ChatGLMForConditionalGeneration", "chatglm", "glm"};
            spec.rules = {
                {"embedding.word_embeddings", "token_embd"},
                {"final_layer_norm", "output_norm"},
                {"output_layer", "output"},
                {"encoder.layers.{bid}.input_layernorm", "blk.{bid}.attn_norm"},
                {"encoder.layers.{bid}.attention.query_key_value", "blk.{bid}.attn_qkv"},
                {"encoder.layers.{bid}.attention.dense", "blk.{bid}.attn_output"},
                {"encoder.layers.{bid}.post_attention_layernorm", "blk.{bid}.ffn_norm"},
                {"encoder.layers.{bid}.mlp.dense_h_to_4h", "blk.{bid}.ffn_up"},
                {"encoder.layers.{bid}.mlp.dense_4h_to_h", "blk.{bid}.ffn_down"},
                {"model.embed_tokens", "token_embd"},
                {"model.norm", "output_norm"},
                {"lm_head", "output"},
                {"model.layers.{bid}.input_layernorm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.self_attn.q_proj", "blk.{bid}.attn_q"},
                {"model.layers.{bid}.self_attn.k_proj", "blk.{bid}.attn_k"},
                {"model.layers.{bid}.self_attn.v_proj", "blk.{bid}.attn_v"},
                {"model.layers.{bid}.self_attn.o_proj", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.post_attention_layernorm", "blk.{bid}.ffn_norm"},
                {"model.layers.{bid}.mlp.gate_up_proj", "blk.{bid}.ffn_up"},
                {"model.layers.{bid}.mlp.down_proj", "blk.{bid}.ffn_down"},
            };
            spec.tokenizer_model = "gpt2";  // chatglm3 SPM branch overrides to llama below
            spec.spm_tokenizer = true;
            spec.generic_meta = false;
            out.push_back(std::move(spec));
        }
        {   // mamba (MambaForCausalLM/MambaLMHeadModel/FalconMamba: backbone
            // SSM blocks; A_log -> -exp; conv1d squeeze; tied output drop;
            // padded vocab tokenizer)
            ArchSpec spec;
            spec.id = SpecId::Mamba;
            spec.wire_arch = "mamba";
            spec.hf_archs = {"MambaForCausalLM", "MambaLMHeadModel", "FalconMambaForCausalLM", "mamba"};
            spec.rules = {
                {"backbone.embedding", "token_embd"},
                {"backbone.embeddings", "token_embd"},
                {"model.embedding", "token_embd"},
                {"lm_head", "output"},
                {"backbone.norm_f", "output_norm"},
                {"model.norm_f", "output_norm"},
                {"backbone.layers.{bid}.norm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.norm", "blk.{bid}.attn_norm"},
                {"backbone.layers.{bid}.mixer.in_proj", "blk.{bid}.ssm_in"},
                {"model.layers.{bid}.in_proj", "blk.{bid}.ssm_in"},
                {"backbone.layers.{bid}.mixer.conv1d", "blk.{bid}.ssm_conv1d"},
                {"model.layers.{bid}.conv1d", "blk.{bid}.ssm_conv1d"},
                {"backbone.layers.{bid}.mixer.x_proj", "blk.{bid}.ssm_x"},
                {"model.layers.{bid}.x_proj", "blk.{bid}.ssm_x"},
                {"backbone.layers.{bid}.mixer.dt_proj", "blk.{bid}.ssm_dt"},
                {"model.layers.{bid}.dt_proj", "blk.{bid}.ssm_dt"},
                {"backbone.layers.{bid}.mixer.A_log", "blk.{bid}.ssm_a"},
                {"model.layers.{bid}.A_log", "blk.{bid}.ssm_a"},
                {"backbone.layers.{bid}.mixer.D", "blk.{bid}.ssm_d"},
                {"model.layers.{bid}.D", "blk.{bid}.ssm_d"},
                {"backbone.layers.{bid}.mixer.out_proj", "blk.{bid}.ssm_out"},
                {"model.layers.{bid}.out_proj", "blk.{bid}.ssm_out"},
            };
            spec.tokenizer_model = "gpt2";
            spec.spm_tokenizer = true;
            spec.generic_meta = false;
            out.push_back(std::move(spec));
        }
        {   // mamba2 (Mamba2ForCausalLM: backbone SSM blocks; A/D unsqueeze,
            // norm reshape per group; Codestral model. prefix stripping;
            // dt_bias -> dt_proj.bias rename)
            ArchSpec spec;
            spec.id = SpecId::Mamba2;
            spec.wire_arch = "mamba2";
            spec.hf_archs = {"Mamba2ForCausalLM", "mamba2"};
            spec.rules = {
                {"backbone.embedding", "token_embd"},
                {"backbone.embeddings", "token_embd"},
                {"model.embedding", "token_embd"},
                {"lm_head", "output"},
                {"backbone.norm_f", "output_norm"},
                {"model.norm_f", "output_norm"},
                {"backbone.layers.{bid}.norm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.norm", "blk.{bid}.attn_norm"},
                {"backbone.layers.{bid}.mixer.in_proj", "blk.{bid}.ssm_in"},
                {"model.layers.{bid}.in_proj", "blk.{bid}.ssm_in"},
                {"backbone.layers.{bid}.mixer.conv1d", "blk.{bid}.ssm_conv1d"},
                {"model.layers.{bid}.conv1d", "blk.{bid}.ssm_conv1d"},
                {"backbone.layers.{bid}.mixer.dt_proj", "blk.{bid}.ssm_dt"},
                {"model.layers.{bid}.dt_proj", "blk.{bid}.ssm_dt"},
                {"backbone.layers.{bid}.mixer.A_log", "blk.{bid}.ssm_a"},
                {"model.layers.{bid}.A_log", "blk.{bid}.ssm_a"},
                {"backbone.layers.{bid}.mixer.D", "blk.{bid}.ssm_d"},
                {"model.layers.{bid}.D", "blk.{bid}.ssm_d"},
                {"backbone.layers.{bid}.mixer.norm", "blk.{bid}.ssm_norm"},
                {"backbone.layers.{bid}.mixer.out_proj", "blk.{bid}.ssm_out"},
                {"model.layers.{bid}.out_proj", "blk.{bid}.ssm_out"},
            };
            spec.tokenizer_model = "llama";
            spec.spm_tokenizer = true;
            spec.generic_meta = false;
            out.push_back(std::move(spec));
        }
        {   // falcon-h1 (FalconH1ForCausalLM: hybrid mamba2 + llama attention
            // + mlp; multiplier scaling; mamba.-prefixed hparams)
            ArchSpec spec;
            spec.id = SpecId::FalconH1;
            spec.wire_arch = "falcon-h1";
            spec.hf_archs = {"FalconH1ForCausalLM", "falcon_h1"};
            spec.rules = {
                {"model.embed_tokens", "token_embd"},
                {"model.norm", "output_norm"},
                {"lm_head", "output"},
                {"model.layers.{bid}.input_layernorm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.self_attn.q_proj", "blk.{bid}.attn_q"},
                {"model.layers.{bid}.self_attn.k_proj", "blk.{bid}.attn_k"},
                {"model.layers.{bid}.self_attn.v_proj", "blk.{bid}.attn_v"},
                {"model.layers.{bid}.self_attn.o_proj", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.pre_feedforward_layernorm", "blk.{bid}.ffn_norm"},
                {"model.layers.{bid}.mlp.gate_proj", "blk.{bid}.ffn_gate"},
                {"model.layers.{bid}.mlp.up_proj", "blk.{bid}.ffn_up"},
                {"model.layers.{bid}.mlp.down_proj", "blk.{bid}.ffn_down"},
                {"model.layers.{bid}.mamba.in_proj", "blk.{bid}.ssm_in"},
                {"model.layers.{bid}.mamba.conv1d", "blk.{bid}.ssm_conv1d"},
                {"model.layers.{bid}.mamba.dt_proj", "blk.{bid}.ssm_dt"},
                {"model.layers.{bid}.mamba.A_log", "blk.{bid}.ssm_a"},
                {"model.layers.{bid}.mamba.D", "blk.{bid}.ssm_d"},
                {"model.layers.{bid}.mamba.norm", "blk.{bid}.ssm_norm"},
                {"model.layers.{bid}.mamba.out_proj", "blk.{bid}.ssm_out"},
            };
            spec.tokenizer_model = "gpt2";
            spec.permute_qk = true;
            spec.generic_meta = false;
            out.push_back(std::move(spec));
        }
        {   // step35 (Step3p5ForCausalLM: llama/qwen3 names + norm+1,
            // head-wise attn gate, routed+shared experts, per-layer
            // head/kv arrays, MTP nextn layers appended)
            ArchSpec spec;
            spec.id = SpecId::Step35;
            spec.wire_arch = "step35";
            spec.hf_archs = {"Step3p5ForCausalLM", "step35"};
            spec.rules = llama_family_rules(false, true, false);
            spec.rules.push_back({"model.layers.{bid}.self_attn.g_proj", "blk.{bid}.attn_gate"});
            spec.rules.push_back({"model.layers.{bid}.moe.gate", "blk.{bid}.ffn_gate_inp"});
            spec.rules.push_back({"model.layers.{bid}.moe.router_bias", "blk.{bid}.exp_probs_b"});
            spec.rules.push_back({"model.layers.{bid}.moe.gate_proj", "blk.{bid}.ffn_gate_exps"});
            spec.rules.push_back({"model.layers.{bid}.moe.down_proj", "blk.{bid}.ffn_down_exps"});
            spec.rules.push_back({"model.layers.{bid}.moe.up_proj", "blk.{bid}.ffn_up_exps"});
            spec.rules.push_back({"model.layers.{bid}.moe.experts.gate_proj", "blk.{bid}.ffn_gate_exps"});
            spec.rules.push_back({"model.layers.{bid}.moe.experts.down_proj", "blk.{bid}.ffn_down_exps"});
            spec.rules.push_back({"model.layers.{bid}.moe.experts.up_proj", "blk.{bid}.ffn_up_exps"});
            spec.rules.push_back({"model.layers.{bid}.share_expert.gate_proj", "blk.{bid}.ffn_gate_shexp"});
            spec.rules.push_back({"model.layers.{bid}.share_expert.down_proj", "blk.{bid}.ffn_down_shexp"});
            spec.rules.push_back({"model.layers.{bid}.share_expert.up_proj", "blk.{bid}.ffn_up_shexp"});
            spec.rules.push_back({"model.layers.{bid}.eh_proj", "blk.{bid}.nextn.eh_proj"});
            spec.rules.push_back({"model.layers.{bid}.enorm", "blk.{bid}.nextn.enorm"});
            spec.rules.push_back({"model.layers.{bid}.hnorm", "blk.{bid}.nextn.hnorm"});
            spec.rules.push_back({"model.layers.{bid}.shared_head.norm", "blk.{bid}.nextn.shared_head_norm"});
            spec.rules.push_back({"model.layers.{bid}.shared_head.head", "blk.{bid}.nextn.shared_head_head"});
            spec.experts = {
                {"model.layers.{bid}.moe.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps", {"moe_num_experts"}},
                {"model.layers.{bid}.moe.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps", {"moe_num_experts"}},
                {"model.layers.{bid}.moe.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps", {"moe_num_experts"}},
            };
            spec.tokenizer_model = "gpt2";
            spec.norm_plus_one = true;
            out.push_back(std::move(spec));
        }
        {   // deepseek (DeepseekModel v1: llama names + q/k permute,
            // routed+shared experts, gate router, leading dense)
            ArchSpec spec;
            spec.id = SpecId::Deepseek;
            spec.wire_arch = "deepseek";
            spec.hf_archs = {"DeepseekForCausalLM", "deepseek"};
            spec.rules = llama_family_rules(false, false, false);
            spec.rules.push_back({"model.layers.{bid}.mlp.gate", "blk.{bid}.ffn_gate_inp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.gate_proj", "blk.{bid}.ffn_gate_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.up_proj", "blk.{bid}.ffn_up_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.shared_experts.gate_proj", "blk.{bid}.ffn_gate_shexp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.shared_experts.down_proj", "blk.{bid}.ffn_down_shexp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.shared_experts.up_proj", "blk.{bid}.ffn_up_shexp"});
            spec.experts = {
                {"model.layers.{bid}.mlp.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps", {"n_routed_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps", {"n_routed_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps", {"n_routed_experts"}},
            };
            spec.tokenizer_model = "llama";
            spec.permute_qk = true;
            spec.spm_tokenizer = true;
            out.push_back(std::move(spec));
        }
        {   // deepseek2 (DeepseekV2Model: MLA latent attention with fused
            // kv_b split, routed+shared experts, e_score_correction;
            // OCR/KimiVL variants vision-owned, excluded)
            ArchSpec spec;
            spec.id = SpecId::Deepseek2;
            spec.wire_arch = "deepseek2";
            spec.hf_archs = {"DeepseekV2ForCausalLM", "DeepseekV3ForCausalLM", "YoutuForCausalLM", "deepseek2"};
            spec.rules = {
                {"model.embed_tokens", "token_embd"},
                {"model.norm", "output_norm"},
                {"lm_head", "output"},
                {"model.layers.{bid}.input_layernorm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.post_attention_layernorm", "blk.{bid}.ffn_norm"},
                {"model.layers.{bid}.self_attn.q_a_proj", "blk.{bid}.attn_q_a"},
                {"model.layers.{bid}.self_attn.q_b_proj", "blk.{bid}.attn_q_b"},
                {"model.layers.{bid}.self_attn.kv_a_proj_with_mqa", "blk.{bid}.attn_kv_a_mqa"},
                {"model.layers.{bid}.self_attn.kv_b_proj", "blk.{bid}.attn_kv_b"},
                {"model.layers.{bid}.self_attn.k_b_proj", "blk.{bid}.attn_k_b"},
                {"model.layers.{bid}.self_attn.v_b_proj", "blk.{bid}.attn_v_b"},
                {"model.layers.{bid}.self_attn.o_proj", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.self_attn.q_a_layernorm", "blk.{bid}.attn_q_a_norm"},
                {"model.layers.{bid}.self_attn.kv_a_layernorm", "blk.{bid}.attn_kv_a_norm"},
                {"model.layers.{bid}.mlp.gate", "blk.{bid}.ffn_gate_inp"},
                {"model.layers.{bid}.mlp.gate.e_score_correction", "blk.{bid}.exp_probs_b"},
                {"model.layers.{bid}.mlp.gate.e_score_correction_bias", "blk.{bid}.exp_probs_b"},
                {"model.layers.{bid}.mlp.gate_proj", "blk.{bid}.ffn_gate"},
                {"model.layers.{bid}.mlp.up_proj", "blk.{bid}.ffn_up"},
                {"model.layers.{bid}.mlp.down_proj", "blk.{bid}.ffn_down"},
                {"model.layers.{bid}.mlp.experts.gate_proj", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.mlp.experts.up_proj", "blk.{bid}.ffn_up_exps"},
                {"model.layers.{bid}.mlp.shared_experts.gate_proj", "blk.{bid}.ffn_gate_shexp"},
                {"model.layers.{bid}.mlp.shared_experts.down_proj", "blk.{bid}.ffn_down_shexp"},
                {"model.layers.{bid}.mlp.shared_experts.up_proj", "blk.{bid}.ffn_up_shexp"},
                {"model.layers.{bid}.eh_proj", "blk.{bid}.nextn.eh_proj"},
                {"model.layers.{bid}.enorm", "blk.{bid}.nextn.enorm"},
                {"model.layers.{bid}.hnorm", "blk.{bid}.nextn.hnorm"},
                {"model.layers.{bid}.shared_head.norm", "blk.{bid}.nextn.shared_head_norm"},
                {"model.layers.{bid}.shared_head_head", "blk.{bid}.nextn.shared_head_head"},
            };
            spec.experts = {
                {"model.layers.{bid}.mlp.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps", {"n_routed_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps", {"n_routed_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps", {"n_routed_experts"}},
            };
            spec.tokenizer_model = "gpt2";
            spec.tie_skip_lm_head = true;
            out.push_back(std::move(spec));
        }
        {   // deepseek32 (DeepseekV32Model: deepseek2 + DSA indexer +
            // NextN/MTP kept past num_hidden_layers)
            ArchSpec spec;
            spec.id = SpecId::Deepseek32;
            spec.wire_arch = "deepseek32";
            spec.hf_archs = {"DeepseekV32ForCausalLM", "deepseek32"};
            spec.rules = {
                {"model.embed_tokens", "token_embd"},
                {"model.norm", "output_norm"},
                {"lm_head", "output"},
                {"model.layers.{bid}.input_layernorm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.post_attention_layernorm", "blk.{bid}.ffn_norm"},
                {"model.layers.{bid}.self_attn.q_a_proj", "blk.{bid}.attn_q_a"},
                {"model.layers.{bid}.self_attn.q_b_proj", "blk.{bid}.attn_q_b"},
                {"model.layers.{bid}.self_attn.kv_a_proj_with_mqa", "blk.{bid}.attn_kv_a_mqa"},
                {"model.layers.{bid}.self_attn.kv_b_proj", "blk.{bid}.attn_kv_b"},
                {"model.layers.{bid}.self_attn.k_b_proj", "blk.{bid}.attn_k_b"},
                {"model.layers.{bid}.self_attn.v_b_proj", "blk.{bid}.attn_v_b"},
                {"model.layers.{bid}.self_attn.o_proj", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.self_attn.q_a_layernorm", "blk.{bid}.attn_q_a_norm"},
                {"model.layers.{bid}.self_attn.kv_a_layernorm", "blk.{bid}.attn_kv_a_norm"},
                {"model.layers.{bid}.self_attn.indexer.k_norm", "blk.{bid}.indexer.k_norm"},
                {"model.layers.{bid}.self_attn.indexer.weights_proj", "blk.{bid}.indexer.proj"},
                {"model.layers.{bid}.self_attn.indexer.wk", "blk.{bid}.indexer.attn_k"},
                {"model.layers.{bid}.self_attn.indexer.wq_b", "blk.{bid}.indexer.attn_q_b"},
                {"model.layers.{bid}.mlp.gate", "blk.{bid}.ffn_gate_inp"},
                {"model.layers.{bid}.mlp.gate.e_score_correction_bias", "blk.{bid}.exp_probs_b"},
                {"model.layers.{bid}.mlp.gate.e_score_correction", "blk.{bid}.exp_probs_b"},
                {"model.layers.{bid}.mlp.shared_experts.gate_proj", "blk.{bid}.ffn_gate_shexp"},
                {"model.layers.{bid}.mlp.shared_experts.down_proj", "blk.{bid}.ffn_down_shexp"},
                {"model.layers.{bid}.mlp.shared_experts.up_proj", "blk.{bid}.ffn_up_shexp"},
                {"model.layers.{bid}.mlp.experts.gate_proj", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.mlp.experts.up_proj", "blk.{bid}.ffn_up_exps"},
                {"model.layers.{bid}.eh_proj", "blk.{bid}.nextn.eh_proj"},
                {"model.layers.{bid}.enorm", "blk.{bid}.nextn.enorm"},
                {"model.layers.{bid}.hnorm", "blk.{bid}.nextn.hnorm"},
                {"model.layers.{bid}.shared_head.norm", "blk.{bid}.nextn.shared_head_norm"},
            };
            spec.experts = {
                {"model.layers.{bid}.mlp.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps", {"n_routed_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps", {"n_routed_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps", {"n_routed_experts"}},
            };
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // glm4 (Glm4Model + GlmOCR: llama names with pre/post norms,
            // partial rotary, mrope neox permute when mrope_section set)
            ArchSpec spec;
            spec.id = SpecId::Glm4;
            spec.wire_arch = "glm4";
            spec.hf_archs = {"Glm4ForCausalLM", "Glm4vForConditionalGeneration", "GlmOcrForConditionalGeneration", "glm4"};
            spec.rules = llama_family_rules(true, false, false);
            spec.rules.push_back({"model.layers.{bid}.eh_proj", "blk.{bid}.nextn.eh_proj"});
            spec.rules.push_back({"model.layers.{bid}.enorm", "blk.{bid}.nextn.enorm"});
            spec.rules.push_back({"model.layers.{bid}.hnorm", "blk.{bid}.nextn.hnorm"});
            spec.rules.push_back({"model.layers.{bid}.shared_head.norm", "blk.{bid}.nextn.shared_head_norm"});
            spec.rules.push_back({"model.layers.{bid}.shared_head.head", "blk.{bid}.nextn.shared_head_head"});
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // glm4moe (Glm4MoeModel + SolarOpenModel: llama names, pre/post
            // norms, q/k norms, routed+shared experts, sigmoid gating,
            // NextN kept; no q/k permute (Neox already))
            ArchSpec spec;
            spec.id = SpecId::Glm4Moe;
            spec.wire_arch = "glm4moe";
            spec.hf_archs = {"Glm4MoeForCausalLM", "Glm4vMoeForConditionalGeneration", "SolarOpenForCausalLM", "glm4moe"};
            spec.rules = llama_family_rules(true, true, false);
            spec.rules.push_back({"model.layers.{bid}.mlp.gate", "blk.{bid}.ffn_gate_inp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.gate_proj", "blk.{bid}.ffn_gate_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.up_proj", "blk.{bid}.ffn_up_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.shared_experts.gate_proj", "blk.{bid}.ffn_gate_shexp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.shared_experts.down_proj", "blk.{bid}.ffn_down_shexp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.shared_experts.up_proj", "blk.{bid}.ffn_up_shexp"});
            spec.rules.push_back({"model.layers.{bid}.eh_proj", "blk.{bid}.nextn.eh_proj"});
            spec.rules.push_back({"model.layers.{bid}.enorm", "blk.{bid}.nextn.enorm"});
            spec.rules.push_back({"model.layers.{bid}.hnorm", "blk.{bid}.nextn.hnorm"});
            spec.rules.push_back({"model.layers.{bid}.shared_head.norm", "blk.{bid}.nextn.shared_head_norm"});
            spec.rules.push_back({"model.layers.{bid}.shared_head.head", "blk.{bid}.nextn.shared_head_head"});
            spec.experts = {
                {"model.layers.{bid}.mlp.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps", {"n_routed_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps", {"n_routed_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps", {"n_routed_experts"}},
            };
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // glm-dsa (GlmMoeDsaModel: DeepseekV2 MLA + DSA indexer +
            // NextN kept; partial rotary applied to rope dim)
            ArchSpec spec;
            spec.id = SpecId::GlmDsa;
            spec.wire_arch = "glm-dsa";
            spec.hf_archs = {"GlmMoeDsaForCausalLM", "glm_dsa"};
            spec.rules = {
                {"model.embed_tokens", "token_embd"},
                {"model.norm", "output_norm"},
                {"lm_head", "output"},
                {"model.layers.{bid}.input_layernorm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.post_attention_layernorm", "blk.{bid}.ffn_norm"},
                {"model.layers.{bid}.self_attn.q_a_proj", "blk.{bid}.attn_q_a"},
                {"model.layers.{bid}.self_attn.q_b_proj", "blk.{bid}.attn_q_b"},
                {"model.layers.{bid}.self_attn.kv_a_proj_with_mqa", "blk.{bid}.attn_kv_a_mqa"},
                {"model.layers.{bid}.self_attn.kv_b_proj", "blk.{bid}.attn_kv_b"},
                {"model.layers.{bid}.self_attn.k_b_proj", "blk.{bid}.attn_k_b"},
                {"model.layers.{bid}.self_attn.v_b_proj", "blk.{bid}.attn_v_b"},
                {"model.layers.{bid}.self_attn.o_proj", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.self_attn.q_a_layernorm", "blk.{bid}.attn_q_a_norm"},
                {"model.layers.{bid}.self_attn.kv_a_layernorm", "blk.{bid}.attn_kv_a_norm"},
                {"model.layers.{bid}.self_attn.indexer.k_norm", "blk.{bid}.indexer.k_norm"},
                {"model.layers.{bid}.self_attn.indexer.weights_proj", "blk.{bid}.indexer.proj"},
                {"model.layers.{bid}.self_attn.indexer.wk", "blk.{bid}.indexer.attn_k"},
                {"model.layers.{bid}.self_attn.indexer.wq_b", "blk.{bid}.indexer.attn_q_b"},
                {"model.layers.{bid}.mlp.gate", "blk.{bid}.ffn_gate_inp"},
                {"model.layers.{bid}.mlp.gate.e_score_correction_bias", "blk.{bid}.exp_probs_b"},
                {"model.layers.{bid}.mlp.gate.e_score_correction", "blk.{bid}.exp_probs_b"},
                {"model.layers.{bid}.mlp.experts.gate_proj", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.mlp.experts.up_proj", "blk.{bid}.ffn_up_exps"},
                {"model.layers.{bid}.mlp.shared_experts.gate_proj", "blk.{bid}.ffn_gate_shexp"},
                {"model.layers.{bid}.mlp.shared_experts.down_proj", "blk.{bid}.ffn_down_shexp"},
                {"model.layers.{bid}.mlp.shared_experts.up_proj", "blk.{bid}.ffn_up_shexp"},
                {"model.layers.{bid}.eh_proj", "blk.{bid}.nextn.eh_proj"},
                {"model.layers.{bid}.enorm", "blk.{bid}.nextn.enorm"},
                {"model.layers.{bid}.hnorm", "blk.{bid}.nextn.hnorm"},
                {"model.layers.{bid}.shared_head.norm", "blk.{bid}.nextn.shared_head_norm"},
                {"model.layers.{bid}.shared_head.head", "blk.{bid}.nextn.shared_head_head"},
            };
            spec.experts = {
                {"model.layers.{bid}.mlp.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps", {"n_routed_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps", {"n_routed_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps", {"n_routed_experts"}},
            };
            spec.tokenizer_model = "gpt2";
            spec.tie_skip_lm_head = true;
            out.push_back(std::move(spec));
        }
        {   // glm4moe-lite (Glm4MoeLiteModel: DeepseekV2Model subclass,
            // wire arch deepseek2, NextN kept instead of dropped)
            ArchSpec spec;
            spec.id = SpecId::Glm4MoeLite;
            spec.wire_arch = "deepseek2";
            spec.hf_archs = {"Glm4MoeLiteForCausalLM"};
            spec.rules = {
                {"model.embed_tokens", "token_embd"},
                {"model.norm", "output_norm"},
                {"lm_head", "output"},
                {"model.layers.{bid}.input_layernorm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.post_attention_layernorm", "blk.{bid}.ffn_norm"},
                {"model.layers.{bid}.self_attn.q_a_proj", "blk.{bid}.attn_q_a"},
                {"model.layers.{bid}.self_attn.q_b_proj", "blk.{bid}.attn_q_b"},
                {"model.layers.{bid}.self_attn.kv_a_proj_with_mqa", "blk.{bid}.attn_kv_a_mqa"},
                {"model.layers.{bid}.self_attn.kv_b_proj", "blk.{bid}.attn_kv_b"},
                {"model.layers.{bid}.self_attn.k_b_proj", "blk.{bid}.attn_k_b"},
                {"model.layers.{bid}.self_attn.v_b_proj", "blk.{bid}.attn_v_b"},
                {"model.layers.{bid}.self_attn.o_proj", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.self_attn.q_a_layernorm", "blk.{bid}.attn_q_a_norm"},
                {"model.layers.{bid}.self_attn.kv_a_layernorm", "blk.{bid}.attn_kv_a_norm"},
                {"model.layers.{bid}.mlp.gate", "blk.{bid}.ffn_gate_inp"},
                {"model.layers.{bid}.mlp.gate.e_score_correction", "blk.{bid}.exp_probs_b"},
                {"model.layers.{bid}.mlp.gate.e_score_correction_bias", "blk.{bid}.exp_probs_b"},
                {"model.layers.{bid}.mlp.shared_experts.gate_proj", "blk.{bid}.ffn_gate_shexp"},
                {"model.layers.{bid}.mlp.shared_experts.down_proj", "blk.{bid}.ffn_down_shexp"},
                {"model.layers.{bid}.mlp.shared_experts.up_proj", "blk.{bid}.ffn_up_shexp"},
                {"model.layers.{bid}.mlp.experts.gate_proj", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.mlp.experts.up_proj", "blk.{bid}.ffn_up_exps"},
                {"model.layers.{bid}.eh_proj", "blk.{bid}.nextn.eh_proj"},
                {"model.layers.{bid}.enorm", "blk.{bid}.nextn.enorm"},
                {"model.layers.{bid}.hnorm", "blk.{bid}.nextn.hnorm"},
                {"model.layers.{bid}.shared_head.norm", "blk.{bid}.nextn.shared_head_norm"},
                {"model.layers.{bid}.shared_head.head", "blk.{bid}.nextn.shared_head_head"},
            };
            spec.experts = {
                {"model.layers.{bid}.mlp.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps", {"n_routed_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps", {"n_routed_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps", {"n_routed_experts"}},
            };
            spec.tokenizer_model = "gpt2";
            spec.tie_skip_lm_head = true;
            out.push_back(std::move(spec));
        }
        {   // hunyuan-dense (HunYuanModel: llama names + q/k layernorms;
            // dynamic rope NTK scaling; tied lm_head optional)
            ArchSpec spec;
            spec.id = SpecId::HunyuanDense;
            spec.wire_arch = "hunyuan-dense";
            spec.hf_archs = {"HunYuanDenseV1ForCausalLM", "hunyuan_dense"};
            spec.rules = llama_family_rules(false, false, false);
            spec.rules.push_back({"model.layers.{bid}.self_attn.query_layernorm", "blk.{bid}.attn_q_norm"});
            spec.rules.push_back({"model.layers.{bid}.self_attn.key_layernorm", "blk.{bid}.attn_k_norm"});
            spec.tokenizer_model = "gpt2";
            spec.tie_skip_lm_head = true;
            out.push_back(std::move(spec));
        }
        {   // hunyuan-moe (HunYuanMoEModel: llama names + q/k layernorms,
            // routed+shared experts, wg router; per-layer moe arrays must
            // be uniform; dynamic rope)
            ArchSpec spec;
            spec.id = SpecId::HunyuanMoe;
            spec.wire_arch = "hunyuan-moe";
            spec.hf_archs = {"HunYuanMoEV1ForCausalLM", "hunyuan_moe"};
            spec.rules = llama_family_rules(false, false, false);
            spec.rules.push_back({"model.layers.{bid}.self_attn.query_layernorm", "blk.{bid}.attn_q_norm"});
            spec.rules.push_back({"model.layers.{bid}.self_attn.key_layernorm", "blk.{bid}.attn_k_norm"});
            spec.rules.push_back({"model.layers.{bid}.mlp.gate.wg", "blk.{bid}.ffn_gate_inp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.gate", "blk.{bid}.ffn_gate_inp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.gate_proj", "blk.{bid}.ffn_gate_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.up_proj", "blk.{bid}.ffn_up_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.shared_mlp.gate_proj", "blk.{bid}.ffn_gate_shexp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.shared_mlp.down_proj", "blk.{bid}.ffn_down_shexp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.shared_mlp.up_proj", "blk.{bid}.ffn_up_shexp"});
            spec.experts = {
                {"model.layers.{bid}.mlp.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps", {"num_local_experts", "num_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps", {"num_local_experts", "num_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps", {"num_local_experts", "num_experts"}},
            };
            spec.tokenizer_model = "gpt2";
            spec.tie_skip_lm_head = true;
            out.push_back(std::move(spec));
        }
        {   // minimax-01 (MiniMaxText01Model + MiniMaxM1: llama names +
            // attn norm2/gate, lightning experts w1/w2/w3, suppress tokens
            // from zero embedding rows, residual scale)
            ArchSpec spec;
            spec.id = SpecId::Minimax01;
            spec.wire_arch = "minimax-01";
            spec.hf_archs = {"MiniMaxText01ForCausalLM", "MiniMaxM1ForCausalLM", "minimax01"};
            spec.rules = llama_family_rules(false, false, false);
            spec.rules.push_back({"model.layers.{bid}.self_attn.norm", "blk.{bid}.attn_norm_2"});
            spec.rules.push_back({"model.layers.{bid}.self_attn.output_gate", "blk.{bid}.attn_gate"});
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.gate", "blk.{bid}.ffn_gate_inp"});
            spec.rules.push_back({"model.layers.{bid}.feed_forward.experts.w1", "blk.{bid}.ffn_gate_exps"});
            spec.rules.push_back({"model.layers.{bid}.feed_forward.experts.w2", "blk.{bid}.ffn_down_exps"});
            spec.rules.push_back({"model.layers.{bid}.feed_forward.experts.w3", "blk.{bid}.ffn_up_exps"});
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.experts.w1", "blk.{bid}.ffn_gate_exps"});
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.experts.w2", "blk.{bid}.ffn_down_exps"});
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.experts.w3", "blk.{bid}.ffn_up_exps"});
            spec.experts = {
                {"model.layers.{bid}.block_sparse_moe.experts.{eid}.w1", "blk.{bid}.ffn_gate_exps", {"num_local_experts"}},
                {"model.layers.{bid}.block_sparse_moe.experts.{eid}.w2", "blk.{bid}.ffn_down_exps", {"num_local_experts"}},
                {"model.layers.{bid}.block_sparse_moe.experts.{eid}.w3", "blk.{bid}.ffn_up_exps", {"num_local_experts"}},
            };
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // minimax-m2 (MiniMaxM2Model: llama names + q/k norms, w1/w2/w3
            // expert stacking, e_score_correction bias)
            ArchSpec spec;
            spec.id = SpecId::MinimaxM2;
            spec.wire_arch = "minimax-m2";
            spec.hf_archs = {"MiniMaxM2ForCausalLM", "minimax_m2"};
            spec.rules = llama_family_rules(false, true, false);
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.gate", "blk.{bid}.ffn_gate_inp"});
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.e_score_correction", "blk.{bid}.exp_probs_b"});
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.experts.gate_proj", "blk.{bid}.ffn_gate_exps"});
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.experts.down_proj", "blk.{bid}.ffn_down_exps"});
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.experts.up_proj", "blk.{bid}.ffn_up_exps"});
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.experts.w1", "blk.{bid}.ffn_gate_exps"});
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.experts.w2", "blk.{bid}.ffn_down_exps"});
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.experts.w3", "blk.{bid}.ffn_up_exps"});
            spec.experts = {
                {"model.layers.{bid}.block_sparse_moe.experts.{eid}.w1", "blk.{bid}.ffn_gate_exps", {"num_local_experts", "num_experts"}},
                {"model.layers.{bid}.block_sparse_moe.experts.{eid}.w2", "blk.{bid}.ffn_down_exps", {"num_local_experts", "num_experts"}},
                {"model.layers.{bid}.block_sparse_moe.experts.{eid}.w3", "blk.{bid}.ffn_up_exps", {"num_local_experts", "num_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps", {"num_local_experts", "num_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps", {"num_local_experts", "num_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps", {"num_local_experts", "num_experts"}},
            };
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // plamo (PlamoModel: double-layer names, GQA-shuffled q/output
            // rows, sentencepiece vocab, hardcoded 4096 context / 5 kv)
            ArchSpec spec;
            spec.id = SpecId::Plamo;
            spec.wire_arch = "plamo";
            spec.hf_archs = {"PlamoForCausalLM", "plamo"};
            spec.rules = {
                {"model.embed_tokens", "token_embd"},
                {"model.norm", "output_norm"},
                {"lm_head", "output"},
                {"model.layers.layers.{bid}.norm", "blk.{bid}.attn_norm"},
                {"model.layers.layers.{bid}.self_attn.q_proj", "blk.{bid}.attn_q"},
                {"model.layers.layers.{bid}.self_attn.k_proj", "blk.{bid}.attn_k"},
                {"model.layers.layers.{bid}.self_attn.v_proj", "blk.{bid}.attn_v"},
                {"model.layers.layers.{bid}.self_attn.o_proj", "blk.{bid}.attn_output"},
                {"model.layers.layers.{bid}.mlp.gate_proj", "blk.{bid}.ffn_gate"},
                {"model.layers.layers.{bid}.mlp.up_proj", "blk.{bid}.ffn_up"},
                {"model.layers.layers.{bid}.mlp.down_proj", "blk.{bid}.ffn_down"},
            };
            spec.tokenizer_model = "llama";
            spec.spm_tokenizer = true;
            spec.generic_meta = false;
            out.push_back(std::move(spec));
        }
        {   // plamo2 (Plamo2Model: hybrid mamba/attention double-layer names,
            // norm shifts, SSM metadata, jsonl vocab)
            ArchSpec spec;
            spec.id = SpecId::Plamo2;
            spec.wire_arch = "plamo2";
            spec.hf_archs = {"Plamo2ForCausalLM", "PLaMo2ForCausalLM", "plamo2"};
            spec.rules = {
                {"model.embed_tokens", "token_embd"},
                {"model.norm", "output_norm"},
                {"lm_head", "output"},
                {"model.layers.layers.{bid}.pre_mixer_norm", "blk.{bid}.attn_norm"},
                {"model.layers.layers.{bid}.mixer.qkv_proj", "blk.{bid}.attn_qkv"},
                {"model.layers.layers.{bid}.mixer.o_proj", "blk.{bid}.attn_output"},
                {"model.layers.layers.{bid}.post_mixer_norm", "blk.{bid}.post_attention_norm"},
                {"model.layers.layers.{bid}.self_attn.q_proj", "blk.{bid}.attn_q"},
                {"model.layers.layers.{bid}.self_attn.k_proj", "blk.{bid}.attn_k"},
                {"model.layers.layers.{bid}.self_attn.v_proj", "blk.{bid}.attn_v"},
                {"model.layers.layers.{bid}.self_attn.o_proj", "blk.{bid}.attn_output"},
                {"model.layers.layers.{bid}.mixer.q", "blk.{bid}.attn_q_norm"},
                {"model.layers.layers.{bid}.mixer.k", "blk.{bid}.attn_k_norm"},
                {"model.layers.layers.{bid}.pre_mlp_norm", "blk.{bid}.ffn_norm"},
                {"model.layers.layers.{bid}.post_mlp_norm", "blk.{bid}.post_ffw_norm"},
                {"model.layers.layers.{bid}.mlp.gate_up_proj", "blk.{bid}.ffn_up"},
                {"model.layers.layers.{bid}.mlp.gate_proj", "blk.{bid}.ffn_gate"},
                {"model.layers.layers.{bid}.mlp.up_proj", "blk.{bid}.ffn_up"},
                {"model.layers.layers.{bid}.mlp.down_proj", "blk.{bid}.ffn_down"},
                {"model.layers.layers.{bid}.mixer.in_proj", "blk.{bid}.ssm_in"},
                {"model.layers.layers.{bid}.mixer.conv1d", "blk.{bid}.ssm_conv1d"},
                {"model.layers.layers.{bid}.mixer.bcdt_proj", "blk.{bid}.ssm_x"},
                {"model.layers.layers.{bid}.mixer.dt_proj", "blk.{bid}.ssm_dt"},
                {"model.layers.layers.{bid}.mixer.dt_norm", "blk.{bid}.ssm_dt_norm"},
                {"model.layers.layers.{bid}.mixer.A_log", "blk.{bid}.ssm_a"},
                {"model.layers.layers.{bid}.mixer.B_norm", "blk.{bid}.ssm_b_norm"},
                {"model.layers.layers.{bid}.mixer.C_norm", "blk.{bid}.ssm_c_norm"},
                {"model.layers.layers.{bid}.mixer.D", "blk.{bid}.ssm_d"},
                {"model.layers.layers.{bid}.mixer.out_proj", "blk.{bid}.ssm_out"},
            };
            spec.tokenizer_model = "plamo2";
            spec.generic_meta = false;
            out.push_back(std::move(spec));
        }
        {   // plamo3 (Plamo3Model: plamo2-style names, norm shifts only;
            // jsonl vocab with <|plamo:tag|> eot; yarn from flat keys)
            ArchSpec spec;
            spec.id = SpecId::Plamo3;
            spec.wire_arch = "plamo3";
            spec.hf_archs = {"Plamo3ForCausalLM", "PLaMo3ForCausalLM", "plamo3"};
            spec.rules = {
                {"model.embed_tokens", "token_embd"},
                {"model.norm", "output_norm"},
                {"lm_head", "output"},
                {"model.layers.layers.{bid}.pre_mixer_norm", "blk.{bid}.attn_norm"},
                {"model.layers.layers.{bid}.mixer.qkv_proj", "blk.{bid}.attn_qkv"},
                {"model.layers.layers.{bid}.mixer.o_proj", "blk.{bid}.attn_output"},
                {"model.layers.layers.{bid}.post_mixer_norm", "blk.{bid}.post_attention_norm"},
                {"model.layers.layers.{bid}.self_attn.q_proj", "blk.{bid}.attn_q"},
                {"model.layers.layers.{bid}.self_attn.k_proj", "blk.{bid}.attn_k"},
                {"model.layers.layers.{bid}.self_attn.v_proj", "blk.{bid}.attn_v"},
                {"model.layers.layers.{bid}.self_attn.o_proj", "blk.{bid}.attn_output"},
                {"model.layers.layers.{bid}.mixer.q_norm", "blk.{bid}.attn_q_norm"},
                {"model.layers.layers.{bid}.mixer.k_norm", "blk.{bid}.attn_k_norm"},
                {"model.layers.layers.{bid}.pre_mlp_norm", "blk.{bid}.ffn_norm"},
                {"model.layers.layers.{bid}.post_mlp_norm", "blk.{bid}.post_ffw_norm"},
                {"model.layers.layers.{bid}.mlp.gate_up_proj", "blk.{bid}.ffn_up"},
                {"model.layers.layers.{bid}.mlp.gate_proj", "blk.{bid}.ffn_gate"},
                {"model.layers.layers.{bid}.mlp.up_proj", "blk.{bid}.ffn_up"},
                {"model.layers.layers.{bid}.mlp.down_proj", "blk.{bid}.ffn_down"},
                {"model.layers.layers.{bid}.mixer.in_proj", "blk.{bid}.ssm_in"},
                {"model.layers.layers.{bid}.mixer.conv1d", "blk.{bid}.ssm_conv1d"},
                {"model.layers.layers.{bid}.mixer.bcdt_proj", "blk.{bid}.ssm_x"},
                {"model.layers.layers.{bid}.mixer.dt_proj", "blk.{bid}.ssm_dt"},
                {"model.layers.layers.{bid}.mixer.dt_norm", "blk.{bid}.ssm_dt_norm"},
                {"model.layers.layers.{bid}.mixer.A_log", "blk.{bid}.ssm_a"},
                {"model.layers.layers.{bid}.mixer.B_norm", "blk.{bid}.ssm_b_norm"},
                {"model.layers.layers.{bid}.mixer.C_norm", "blk.{bid}.ssm_c_norm"},
                {"model.layers.layers.{bid}.mixer.D", "blk.{bid}.ssm_d"},
                {"model.layers.layers.{bid}.mixer.out_proj", "blk.{bid}.ssm_out"},
            };
            spec.tokenizer_model = "plamo3";
            spec.generic_meta = false;
            out.push_back(std::move(spec));
        }
        {   // mimo2 (MimoV2Model: llama names with fused qkv_proj split at
            // distinct v head dim, hybrid SWA pattern, attention sinks,
            // routed experts (FP8 dequant via adapters / MXFP4 repack),
            // MTP layers remapped from model.mtp.*)
            ArchSpec spec;
            spec.id = SpecId::Mimo2;
            spec.wire_arch = "mimo2";
            spec.hf_archs = {"MiMoV2FlashForCausalLM", "MiMoV2ForCausalLM", "mimo2"};
            spec.rules = {
                {"model.embed_tokens", "token_embd"},
                {"model.norm", "output_norm"},
                {"lm_head", "output"},
                {"model.layers.{bid}.input_layernorm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.post_attention_layernorm", "blk.{bid}.ffn_norm"},
                {"model.layers.{bid}.self_attn.q_proj", "blk.{bid}.attn_q"},
                {"model.layers.{bid}.self_attn.k_proj", "blk.{bid}.attn_k"},
                {"model.layers.{bid}.self_attn.v_proj", "blk.{bid}.attn_v"},
                {"model.layers.{bid}.self_attn.o_proj", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.self_attn.attention_sink_bias", "blk.{bid}.attn_sinks"},
                {"model.layers.{bid}.mlp.gate_proj", "blk.{bid}.ffn_gate"},
                {"model.layers.{bid}.mlp.down_proj", "blk.{bid}.ffn_down"},
                {"model.layers.{bid}.mlp.up_proj", "blk.{bid}.ffn_up"},
                {"model.layers.{bid}.mlp.gate", "blk.{bid}.ffn_gate_inp"},
                {"model.layers.{bid}.mlp.experts.gate_proj", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.mlp.experts.up_proj", "blk.{bid}.ffn_up_exps"},
                {"model.layers.{bid}.eh_proj", "blk.{bid}.nextn.eh_proj"},
                {"model.layers.{bid}.enorm", "blk.{bid}.nextn.enorm"},
                {"model.layers.{bid}.hnorm", "blk.{bid}.nextn.hnorm"},
                {"model.layers.{bid}.shared_head.norm", "blk.{bid}.nextn.shared_head_norm"},
                {"model.layers.{bid}.shared_head.head", "blk.{bid}.nextn.shared_head_head"},
                {"model.layers.{bid}.layer_output_norm", "blk.{bid}.layer_output_norm"},
            };
            spec.experts = {
                {"model.layers.{bid}.mlp.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps", {"n_routed_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps", {"n_routed_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps", {"n_routed_experts"}},
            };
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // zaya1 (ZayaModel: qkv_proj sub-projections incl. delayed-v
            // concat, cca grouped conv permute, residual-scale folding,
            // router MLP tensors; gemma4 tokenizer export)
            ArchSpec spec;
            spec.id = SpecId::Zaya1;
            spec.wire_arch = "zaya1";
            spec.hf_archs = {"ZayaForCausalLM", "zaya1"};
            spec.rules = {
                {"model.embed_tokens", "token_embd"},
                {"model.norm", "output_norm"},
                {"lm_head", "output"},
                {"model.input_hidden_states", "res_scale_in"},
                {"model.layers.{bid}.input_layernorm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.post_attention_layernorm", "blk.{bid}.ffn_norm"},
                {"model.layers.{bid}.self_attn.qkv_proj.q_proj", "blk.{bid}.attn_q"},
                {"model.layers.{bid}.self_attn.qkv_proj.k_proj", "blk.{bid}.attn_k"},
                {"model.layers.{bid}.self_attn.qkv_proj.v_proj_current", "blk.{bid}.attn_v"},
                {"model.layers.{bid}.self_attn.qkv_proj.conv_qk_depthwise", "blk.{bid}.ssm_conv1d"},
                {"model.layers.{bid}.self_attn.qkv_proj.conv_qk_grouped", "blk.{bid}.cca_conv_grp"},
                {"model.layers.{bid}.self_attn.qk_norm.temp", "blk.{bid}.cca_temp"},
                {"model.layers.{bid}.self_attn.o_proj", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.mlp.gate.down_proj", "blk.{bid}.ffn_gate_inp"},
                {"model.layers.{bid}.mlp.gate.balancing_biases", "blk.{bid}.exp_probs_b"},
                {"model.layers.{bid}.mlp.gate.router_states_scale", "blk.{bid}.ffn_router_eda"},
                {"model.layers.{bid}.mlp.gate.router_mlp.norm", "blk.{bid}.ffn_router_norm"},
                {"model.layers.{bid}.mlp.gate.router_mlp.fc1", "blk.{bid}.ffn_router_fc1"},
                {"model.layers.{bid}.mlp.gate.router_mlp.fc2", "blk.{bid}.ffn_router_fc2"},
                {"model.layers.{bid}.mlp.gate.router_mlp.out_proj", "blk.{bid}.ffn_router_out"},
                {"model.layers.{bid}.mlp.gate_proj", "blk.{bid}.ffn_gate"},
                {"model.layers.{bid}.mlp.up_proj", "blk.{bid}.ffn_up"},
                {"model.layers.{bid}.mlp.down_proj", "blk.{bid}.ffn_down"},
                {"model.layers.{bid}.mlp.experts.gate_up_proj", "blk.{bid}.ffn_gate_up_exps"},
                {"model.layers.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"},
            };
            spec.tokenizer_model = "gemma4";
            spec.generic_meta = false;
            out.push_back(std::move(spec));
        }
        {   // sarashina2 (Sarashina2VLTextModel: LlamaModel with llm. prefix
            // stripped and norm. tensors dropped; wire arch llama)
            ArchSpec spec;
            spec.id = SpecId::Sarashina2;
            spec.wire_arch = "llama";
            spec.hf_archs = {"Sarashina2VisionForCausalLM"};
            spec.rules = llama_family_rules(false, false, false);
            spec.tokenizer_model = "llama";
            spec.permute_qk = true;
            spec.gen_rope_freqs = true;
            out.push_back(std::move(spec));
        }
        {   // xing4_0 (Xing4_0Model: DeepseekV2 MLA base + mHC tensors,
            // NextN kept, sentencepiece vocab, hc metadata)
            ArchSpec spec;
            spec.id = SpecId::Xing40;
            spec.wire_arch = "xing4_0";
            spec.hf_archs = {"Xing4_0ForCausalLM", "xing4_0"};
            spec.rules = {
                {"model.embed_tokens", "token_embd"},
                {"model.norm", "output_norm"},
                {"lm_head", "output"},
                {"model.layers.{bid}.input_layernorm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.post_attention_layernorm", "blk.{bid}.ffn_norm"},
                {"model.layers.{bid}.self_attn.q_a_proj", "blk.{bid}.attn_q_a"},
                {"model.layers.{bid}.self_attn.q_b_proj", "blk.{bid}.attn_q_b"},
                {"model.layers.{bid}.self_attn.kv_a_proj_with_mqa", "blk.{bid}.attn_kv_a_mqa"},
                {"model.layers.{bid}.self_attn.kv_b_proj", "blk.{bid}.attn_kv_b"},
                {"model.layers.{bid}.self_attn.k_b_proj", "blk.{bid}.attn_k_b"},
                {"model.layers.{bid}.self_attn.v_b_proj", "blk.{bid}.attn_v_b"},
                {"model.layers.{bid}.self_attn.o_proj", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.self_attn.q_a_layernorm", "blk.{bid}.attn_q_a_norm"},
                {"model.layers.{bid}.self_attn.kv_a_layernorm", "blk.{bid}.attn_kv_a_norm"},
                {"model.layers.{bid}.attn_hc.hc_fn", "blk.{bid}.hc_attn_fn"},
                {"model.layers.{bid}.attn_hc.hc_base", "blk.{bid}.hc_attn_base"},
                {"model.layers.{bid}.attn_hc.hc_scale", "blk.{bid}.hc_attn_scale"},
                {"model.layers.{bid}.ffn_hc.hc_fn", "blk.{bid}.hc_ffn_fn"},
                {"model.layers.{bid}.ffn_hc.hc_base", "blk.{bid}.hc_ffn_base"},
                {"model.layers.{bid}.ffn_hc.hc_scale", "blk.{bid}.hc_ffn_scale"},
                {"model.layers.{bid}.mlp.gate", "blk.{bid}.ffn_gate_inp"},
                {"model.layers.{bid}.mlp.gate.e_score_correction_bias", "blk.{bid}.exp_probs_b"},
                {"model.layers.{bid}.mlp.gate.e_score_correction", "blk.{bid}.exp_probs_b"},
                {"model.layers.{bid}.mlp.experts.gate_proj", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.mlp.experts.up_proj", "blk.{bid}.ffn_up_exps"},
                {"model.layers.{bid}.mlp.shared_experts.gate_proj", "blk.{bid}.ffn_gate_shexp"},
                {"model.layers.{bid}.mlp.shared_experts.down_proj", "blk.{bid}.ffn_down_shexp"},
                {"model.layers.{bid}.mlp.shared_experts.up_proj", "blk.{bid}.ffn_up_shexp"},
                {"model.layers.{bid}.eh_proj", "blk.{bid}.nextn.eh_proj"},
                {"model.layers.{bid}.enorm", "blk.{bid}.nextn.enorm"},
                {"model.layers.{bid}.hnorm", "blk.{bid}.nextn.hnorm"},
                {"model.layers.{bid}.shared_head.norm", "blk.{bid}.nextn.shared_head_norm"},
                {"model.layers.{bid}.shared_head.head", "blk.{bid}.nextn.shared_head_head"},
            };
            spec.experts = {
                {"model.layers.{bid}.mlp.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps", {"n_routed_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps", {"n_routed_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps", {"n_routed_experts"}},
            };
            spec.tokenizer_model = "llama";
            spec.spm_tokenizer = true;
            spec.tie_skip_lm_head = true;
            out.push_back(std::move(spec));
        }
        {   // dots3note (Dots3NoteModel: DeepseekV2 MLA with per-kind SWA
            // geometry, lora rescale folding, DSA indexer, MTP embed remap)
            ArchSpec spec;
            spec.id = SpecId::Dots3Note;
            spec.wire_arch = "dots3note";
            spec.hf_archs = {"Dots3NoteForCausalLM", "Dots3NoteTextForCausalLM", "dots3note"};
            spec.rules = {
                {"model.embed_tokens", "token_embd"},
                {"model.norm", "output_norm"},
                {"lm_head", "output"},
                {"model.layers.{bid}.input_layernorm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.post_attention_layernorm", "blk.{bid}.ffn_norm"},
                {"model.layers.{bid}.self_attn.q_a_proj", "blk.{bid}.attn_q_a"},
                {"model.layers.{bid}.self_attn.q_b_proj", "blk.{bid}.attn_q_b"},
                {"model.layers.{bid}.self_attn.kv_a_proj_with_mqa", "blk.{bid}.attn_kv_a_mqa"},
                {"model.layers.{bid}.self_attn.kv_b_proj", "blk.{bid}.attn_kv_b"},
                {"model.layers.{bid}.self_attn.k_b_proj", "blk.{bid}.attn_k_b"},
                {"model.layers.{bid}.self_attn.v_b_proj", "blk.{bid}.attn_v_b"},
                {"model.layers.{bid}.self_attn.o_proj", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.self_attn.q_a_layernorm", "blk.{bid}.attn_q_a_norm"},
                {"model.layers.{bid}.self_attn.kv_a_layernorm", "blk.{bid}.attn_kv_a_norm"},
                {"model.layers.{bid}.self_attn.k_rope_only_layernorm", "blk.{bid}.attn_k_norm"},
                {"model.layers.{bid}.self_attn.gate_proj", "blk.{bid}.attn_gate"},
                {"model.layers.{bid}.self_attn.g_proj", "blk.{bid}.attn_gate"},
                {"model.layers.{bid}.self_attn.indexer.k_norm", "blk.{bid}.indexer.k_norm"},
                {"model.layers.{bid}.self_attn.indexer.weights_proj", "blk.{bid}.indexer.proj"},
                {"model.layers.{bid}.self_attn.indexer.wk", "blk.{bid}.indexer.attn_k"},
                {"model.layers.{bid}.self_attn.indexer.wq_b", "blk.{bid}.indexer.attn_q_b"},
                {"model.layers.{bid}.mlp.gate", "blk.{bid}.ffn_gate_inp"},
                {"model.layers.{bid}.mlp.gate.e_score_correction_bias", "blk.{bid}.exp_probs_b"},
                {"model.layers.{bid}.mlp.gate.e_score_correction", "blk.{bid}.exp_probs_b"},
                {"model.layers.{bid}.mlp.experts.gate_proj", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.mlp.experts.up_proj", "blk.{bid}.ffn_up_exps"},
                {"model.layers.{bid}.mlp.shared_experts.gate_proj", "blk.{bid}.ffn_gate_shexp"},
                {"model.layers.{bid}.mlp.shared_experts.down_proj", "blk.{bid}.ffn_down_shexp"},
                {"model.layers.{bid}.mlp.shared_experts.up_proj", "blk.{bid}.ffn_up_shexp"},
                {"model.layers.{bid}.eh_proj", "blk.{bid}.nextn.eh_proj"},
                {"model.layers.{bid}.enorm", "blk.{bid}.nextn.enorm"},
                {"model.layers.{bid}.hnorm", "blk.{bid}.nextn.hnorm"},
                {"model.layers.{bid}.shared_head.norm", "blk.{bid}.nextn.shared_head_norm"},
                {"model.layers.{bid}.embed_tokens", "blk.{bid}.nextn.embed_tokens"},
            };
            spec.experts = {
                {"model.layers.{bid}.mlp.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps", {"n_routed_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps", {"n_routed_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps", {"n_routed_experts"}},
            };
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // hy_v4 (HYV4Model: DeepSeek-V3 MLA + MoE with iHC tensors,
            // gated MLA output, learnable sink, fused stacked gate_up
            // experts, DSA indexer on full layers; MTP dropped)
            ArchSpec spec;
            spec.id = SpecId::HyV4;
            spec.wire_arch = "hy_v4";
            spec.hf_archs = {"HYV4ForCausalLM", "hy_v4"};
            spec.rules = {
                {"model.embed_tokens", "token_embd"},
                {"model.norm", "output_norm"},
                {"lm_head", "output"},
                {"model.hc_head.hc_head_fn", "output_hc_fn"},
                {"model.hc_head.hc_head_base", "output_hc_base"},
                {"model.hc_head.hc_head_scale", "output_hc_scale"},
                {"model.layers.{bid}.input_layernorm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.post_attention_layernorm", "blk.{bid}.ffn_norm"},
                {"model.layers.{bid}.self_attn.q_a_proj", "blk.{bid}.attn_q_a"},
                {"model.layers.{bid}.self_attn.q_b_proj", "blk.{bid}.attn_q_b"},
                {"model.layers.{bid}.self_attn.kv_a_proj_with_mqa", "blk.{bid}.attn_kv_a_mqa"},
                {"model.layers.{bid}.self_attn.kv_b_proj", "blk.{bid}.attn_kv_b"},
                {"model.layers.{bid}.self_attn.k_b_proj", "blk.{bid}.attn_k_b"},
                {"model.layers.{bid}.self_attn.v_b_proj", "blk.{bid}.attn_v_b"},
                {"model.layers.{bid}.self_attn.o_proj", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.self_attn.linear_gate", "blk.{bid}.attn_gate"},
                {"model.layers.{bid}.self_attn.learnable_sink_param", "blk.{bid}.attn_sinks"},
                {"model.layers.{bid}.self_attn.q_a_layernorm", "blk.{bid}.attn_q_a_norm"},
                {"model.layers.{bid}.self_attn.kv_a_layernorm", "blk.{bid}.attn_kv_a_norm"},
                {"model.layers.{bid}.self_attn.indexer.k_norm", "blk.{bid}.indexer.k_norm"},
                {"model.layers.{bid}.self_attn.indexer.weights_proj", "blk.{bid}.indexer.proj"},
                {"model.layers.{bid}.self_attn.indexer.wk", "blk.{bid}.indexer.attn_k"},
                {"model.layers.{bid}.self_attn.indexer.wq_b", "blk.{bid}.indexer.attn_q_b"},
                {"model.layers.{bid}.hc_attn_layer.hc_pre.hc_fn", "blk.{bid}.hc_attn_fn"},
                {"model.layers.{bid}.hc_attn_layer.hc_pre.hc_base", "blk.{bid}.hc_attn_base"},
                {"model.layers.{bid}.hc_attn_layer.hc_pre.hc_scale", "blk.{bid}.hc_attn_scale"},
                {"model.layers.{bid}.hc_mlp_layer.hc_pre.hc_fn", "blk.{bid}.hc_ffn_fn"},
                {"model.layers.{bid}.hc_mlp_layer.hc_pre.hc_base", "blk.{bid}.hc_ffn_base"},
                {"model.layers.{bid}.hc_mlp_layer.hc_pre.hc_scale", "blk.{bid}.hc_ffn_scale"},
                {"model.layers.{bid}.mlp.gate", "blk.{bid}.ffn_gate_inp"},
                {"model.layers.{bid}.mlp.gate.e_score_correction_bias", "blk.{bid}.exp_probs_b"},
                {"model.layers.{bid}.mlp.gate.e_score_correction", "blk.{bid}.exp_probs_b"},
                {"model.layers.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.gate_proj", "blk.{bid}.ffn_gate"},
                {"model.layers.{bid}.gate_proj.weight", "blk.{bid}.ffn_gate"},
                {"model.layers.{bid}.up_proj", "blk.{bid}.ffn_up"},
                {"model.layers.{bid}.down_proj", "blk.{bid}.ffn_down"},
                {"model.layers.{bid}.mlp.shared_experts.gate_proj", "blk.{bid}.ffn_gate_shexp"},
                {"model.layers.{bid}.mlp.shared_experts.down_proj", "blk.{bid}.ffn_down_shexp"},
                {"model.layers.{bid}.mlp.shared_experts.up_proj", "blk.{bid}.ffn_up_shexp"},
            };
            spec.tokenizer_model = "gpt2";
            spec.tie_skip_lm_head = true;
            out.push_back(std::move(spec));
        }
        {   // bailingmoe3 (BailingMoeV3Model: hybrid KDA linear-attention +
            // MLA full-attention layers, routed+shared experts, NextN kept)
            ArchSpec spec;
            spec.id = SpecId::BailingMoe3;
            spec.wire_arch = "bailingmoe3";
            spec.hf_archs = {"BailingMoeV3ForCausalLM", "bailingmoe3"};
            spec.rules = {
                {"model.word_embeddings", "token_embd"},
                {"model.embed_tokens", "token_embd"},
                {"model.norm", "output_norm"},
                {"lm_head", "output"},
                {"model.layers.{bid}.input_layernorm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.post_attention_layernorm", "blk.{bid}.ffn_norm"},
                {"model.layers.{bid}.attention.q_proj", "blk.{bid}.attn_q"},
                {"model.layers.{bid}.attention.k_proj", "blk.{bid}.attn_k"},
                {"model.layers.{bid}.attention.v_proj", "blk.{bid}.attn_v"},
                {"model.layers.{bid}.attention.o_proj", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.attention.dense", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.attention.q_a_proj", "blk.{bid}.attn_q_a"},
                {"model.layers.{bid}.attention.q_b_proj", "blk.{bid}.attn_q_b"},
                {"model.layers.{bid}.attention.kv_a_proj_with_mqa", "blk.{bid}.attn_kv_a_mqa"},
                {"model.layers.{bid}.attention.kv_b_proj", "blk.{bid}.attn_kv_b"},
                {"model.layers.{bid}.attention.k_b_proj", "blk.{bid}.attn_k_b"},
                {"model.layers.{bid}.attention.v_b_proj", "blk.{bid}.attn_v_b"},
                {"model.layers.{bid}.attention.q_a_layernorm", "blk.{bid}.attn_q_a_norm"},
                {"model.layers.{bid}.attention.kv_a_layernorm", "blk.{bid}.attn_kv_a_norm"},
                {"model.layers.{bid}.attention.q_conv1d", "blk.{bid}.ssm_conv1d_q"},
                {"model.layers.{bid}.attention.k_conv1d", "blk.{bid}.ssm_conv1d_k"},
                {"model.layers.{bid}.attention.v_conv1d", "blk.{bid}.ssm_conv1d_v"},
                {"model.layers.{bid}.self_attn.q_conv1d", "blk.{bid}.ssm_conv1d_q"},
                {"model.layers.{bid}.self_attn.k_conv1d", "blk.{bid}.ssm_conv1d_k"},
                {"model.layers.{bid}.self_attn.v_conv1d", "blk.{bid}.ssm_conv1d_v"},
                {"model.layers.{bid}.attention.dt_proj", "blk.{bid}.ssm_dt"},
                {"model.layers.{bid}.attention.A_log", "blk.{bid}.ssm_a"},
                {"model.layers.{bid}.attention.o_norm", "blk.{bid}.ssm_norm"},
                {"model.layers.{bid}.attention.b_proj", "blk.{bid}.ssm_beta"},
                {"model.layers.{bid}.mlp.gate", "blk.{bid}.ffn_gate_inp"},
                {"model.layers.{bid}.mlp.expert_bias", "blk.{bid}.exp_probs_b"},
                {"model.layers.{bid}.mlp.gate_proj", "blk.{bid}.ffn_gate"},
                {"model.layers.{bid}.mlp.up_proj", "blk.{bid}.ffn_up"},
                {"model.layers.{bid}.mlp.down_proj", "blk.{bid}.ffn_down"},
                {"model.layers.{bid}.mlp.experts.gate_proj", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.mlp.experts.up_proj", "blk.{bid}.ffn_up_exps"},
                {"model.layers.{bid}.mlp.shared_experts.gate_proj", "blk.{bid}.ffn_gate_shexp"},
                {"model.layers.{bid}.mlp.shared_experts.down_proj", "blk.{bid}.ffn_down_shexp"},
                {"model.layers.{bid}.mlp.shared_experts.up_proj", "blk.{bid}.ffn_up_shexp"},
                {"model.layers.{bid}.eh_proj", "blk.{bid}.nextn.eh_proj"},
                {"model.layers.{bid}.enorm", "blk.{bid}.nextn.enorm"},
                {"model.layers.{bid}.hnorm", "blk.{bid}.nextn.hnorm"},
                {"model.layers.{bid}.shared_head.norm", "blk.{bid}.nextn.shared_head_norm"},
                {"model.layers.{bid}.shared_head.head", "blk.{bid}.nextn.shared_head_head"},
                {"model.layers.{bid}.final_layernorm", "blk.{bid}.layer_output_norm"},
            };
            spec.experts = {
                {"model.layers.{bid}.mlp.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps", {"num_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps", {"num_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps", {"num_experts"}},
            };
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // beam (BeamModel: llama names + q/k norms + head-wise attn
            // gate, NoPE full layers / SWA sliding layers, temperature
            // scale keys, leading dense MoE with sigmoid gating)
            ArchSpec spec;
            spec.id = SpecId::Beam;
            spec.wire_arch = "beam";
            spec.hf_archs = {"BeamForCausalLM", "beam"};
            spec.rules = llama_family_rules(true, true, false);
            spec.rules.push_back({"model.layers.{bid}.self_attn.gate_proj", "blk.{bid}.attn_gate"});
            spec.rules.push_back({"model.layers.{bid}.mlp.gate", "blk.{bid}.ffn_gate_inp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.gate.e_score_correction", "blk.{bid}.exp_probs_b"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.gate_proj", "blk.{bid}.ffn_gate_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.up_proj", "blk.{bid}.ffn_up_exps"});
            spec.experts = {
                {"model.layers.{bid}.mlp.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps", {"num_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps", {"num_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps", {"num_experts"}},
            };
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // llama4 (Llama4Model text decoder: LlamaModel names/permute,
            // fused expert gate_up split+transpose, down transpose,
            // intermediate_size_mlp rename, interleave moe step)
            ArchSpec spec;
            spec.id = SpecId::Llama4;
            spec.wire_arch = "llama4";
            spec.hf_archs = {"Llama4ForConditionalGeneration", "Llama4ForCausalLM", "llama4"};
            spec.rules = llama_family_rules(false, false, false);
            spec.rules.push_back({"model.layers.{bid}.mlp.gate", "blk.{bid}.ffn_gate_inp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.gate_proj", "blk.{bid}.ffn_gate_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.up_proj", "blk.{bid}.ffn_up_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.shared_experts.gate_proj", "blk.{bid}.ffn_gate_shexp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.shared_experts.down_proj", "blk.{bid}.ffn_down_shexp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.shared_experts.up_proj", "blk.{bid}.ffn_up_shexp"});
            spec.experts = {
                {"model.layers.{bid}.mlp.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps", {"num_local_experts", "num_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps", {"num_local_experts", "num_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps", {"num_local_experts", "num_experts"}},
            };
            spec.tokenizer_model = "gpt2";
            spec.permute_qk = true;
            spec.gen_rope_freqs = true;
            spec.multimodal_skip = true;
            out.push_back(std::move(spec));
        }
        {   // qwen3next (Qwen3NextModel: Qwen2Moe base + linear-attention
            // layers with fused in_proj_qkvz split, norm+1, recurrent array)
            ArchSpec spec;
            spec.id = SpecId::Qwen3Next;
            spec.wire_arch = "qwen3next";
            spec.hf_archs = {"Qwen3NextForCausalLM", "qwen3_next"};
            spec.rules = llama_family_rules(true, true, false);
            spec.rules.push_back({"model.layers.{bid}.linear_attn.in_proj_qkvz", "blk.{bid}.attn_qkv"});
            spec.rules.push_back({"model.layers.{bid}.linear_attn.in_proj_qkv", "blk.{bid}.attn_qkv"});
            spec.rules.push_back({"model.layers.{bid}.linear_attn.in_proj_z", "blk.{bid}.attn_gate"});
            spec.rules.push_back({"model.layers.{bid}.linear_attn.conv1d", "blk.{bid}.ssm_conv1d"});
            spec.rules.push_back({"model.layers.{bid}.linear_attn.dt_proj", "blk.{bid}.ssm_dt"});
            spec.rules.push_back({"model.layers.{bid}.linear_attn.A_log", "blk.{bid}.ssm_a"});
            spec.rules.push_back({"model.layers.{bid}.linear_attn.norm", "blk.{bid}.ssm_norm"});
            spec.rules.push_back({"model.layers.{bid}.linear_attn.out_proj", "blk.{bid}.ssm_out"});
            spec.rules.push_back({"model.layers.{bid}.linear_attn.in_proj_a", "blk.{bid}.ssm_alpha"});
            spec.rules.push_back({"model.layers.{bid}.linear_attn.in_proj_b", "blk.{bid}.ssm_beta"});
            spec.rules.push_back({"model.layers.{bid}.linear_attn.in_proj_ba", "blk.{bid}.ssm_ba"});
            spec.rules.push_back({"model.layers.{bid}.mlp.gate", "blk.{bid}.ffn_gate_inp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.gate_proj", "blk.{bid}.ffn_gate_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.up_proj", "blk.{bid}.ffn_up_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.shared_expert.gate_proj", "blk.{bid}.ffn_gate_shexp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.shared_expert.down_proj", "blk.{bid}.ffn_down_shexp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.shared_expert.up_proj", "blk.{bid}.ffn_up_shexp"});
            spec.rules.push_back({"model.layers.{bid}.eh_proj", "blk.{bid}.nextn.eh_proj"});
            spec.rules.push_back({"model.layers.{bid}.enorm", "blk.{bid}.nextn.enorm"});
            spec.rules.push_back({"model.layers.{bid}.hnorm", "blk.{bid}.nextn.hnorm"});
            spec.rules.push_back({"model.layers.{bid}.shared_head.norm", "blk.{bid}.nextn.shared_head_norm"});
            spec.rules.push_back({"model.layers.{bid}.shared_head.head", "blk.{bid}.nextn.shared_head_head"});
            spec.experts = {
                {"model.layers.{bid}.mlp.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps", {"num_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps", {"num_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps", {"num_experts"}},
            };
            spec.tokenizer_model = "gpt2";
            spec.moe_gate_up_split = true;
            out.push_back(std::move(spec));
        }
        {   // clover_moe (CloverMoeModel: Qwen3Next base + V-head reorder
            // to tiled order for ggml broadcast; bd_* tensors dropped)
            ArchSpec spec;
            spec.id = SpecId::CloverMoe;
            spec.wire_arch = "clover_moe";
            spec.hf_archs = {"CloverMoeModelLM", "clover_moe"};
            spec.rules = {
                {"model.embed_tokens", "token_embd"},
                {"model.norm", "output_norm"},
                {"lm_head", "output"},
                {"model.layers.{bid}.input_layernorm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.post_attention_layernorm", "blk.{bid}.post_attention_norm"},
                {"model.layers.{bid}.self_attn.q_proj", "blk.{bid}.attn_q"},
                {"model.layers.{bid}.self_attn.k_proj", "blk.{bid}.attn_k"},
                {"model.layers.{bid}.self_attn.v_proj", "blk.{bid}.attn_v"},
                {"model.layers.{bid}.self_attn.o_proj", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.self_attn.q_norm", "blk.{bid}.attn_q_norm"},
                {"model.layers.{bid}.self_attn.k_norm", "blk.{bid}.attn_k_norm"},
                {"model.layers.{bid}.linear_attn.in_proj_qkv", "blk.{bid}.attn_qkv"},
                {"model.layers.{bid}.linear_attn.in_proj_qkvz", "blk.{bid}.attn_qkv"},
                {"model.layers.{bid}.linear_attn.in_proj_z", "blk.{bid}.attn_gate"},
                {"model.layers.{bid}.linear_attn.conv1d", "blk.{bid}.ssm_conv1d"},
                {"model.layers.{bid}.linear_attn.dt_proj", "blk.{bid}.ssm_dt"},
                {"model.layers.{bid}.linear_attn.A_log", "blk.{bid}.ssm_a"},
                {"model.layers.{bid}.linear_attn.norm", "blk.{bid}.ssm_norm"},
                {"model.layers.{bid}.linear_attn.out_proj", "blk.{bid}.ssm_out"},
                {"model.layers.{bid}.linear_attn.in_proj_a", "blk.{bid}.ssm_alpha"},
                {"model.layers.{bid}.linear_attn.in_proj_b", "blk.{bid}.ssm_beta"},
                {"model.layers.{bid}.linear_attn.in_proj_ba", "blk.{bid}.ssm_ba"},
                {"model.layers.{bid}.mlp.gate", "blk.{bid}.ffn_gate_inp"},
                {"model.layers.{bid}.mlp.gate_proj", "blk.{bid}.ffn_gate"},
                {"model.layers.{bid}.mlp.up_proj", "blk.{bid}.ffn_up"},
                {"model.layers.{bid}.mlp.down_proj", "blk.{bid}.ffn_down"},
                {"model.layers.{bid}.mlp.experts.gate_proj", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.mlp.experts.up_proj", "blk.{bid}.ffn_up_exps"},
                {"model.layers.{bid}.mlp.shared_expert.gate_proj", "blk.{bid}.ffn_gate_shexp"},
                {"model.layers.{bid}.mlp.shared_expert.down_proj", "blk.{bid}.ffn_down_shexp"},
                {"model.layers.{bid}.mlp.shared_expert.up_proj", "blk.{bid}.ffn_up_shexp"},
            };
            spec.experts = {
                {"model.layers.{bid}.mlp.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps", {"num_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps", {"num_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps", {"num_experts"}},
            };
            spec.tokenizer_model = "gpt2";
            spec.moe_gate_up_split = true;
            out.push_back(std::move(spec));
        }
        {   // qwen35 (Qwen3_5TextModel: Qwen3Next base + V-head tiled
            // reorder, shared-input merges (QKV+GATE, BETA+ALPHA) on linear
            // layers, MTP remap, default mrope sections)
            ArchSpec spec;
            spec.id = SpecId::Qwen35;
            spec.wire_arch = "qwen35";
            spec.hf_archs = {"Qwen3_5ForCausalLM", "Qwen3_5TextModel", "qwen3_5"};
            spec.rules = llama_family_rules(false, true, false);
            spec.rules.push_back({"model.layers.{bid}.linear_attn.in_proj_qkvz", "blk.{bid}.attn_qkv"});
            spec.rules.push_back({"model.layers.{bid}.linear_attn.in_proj_qkv", "blk.{bid}.attn_qkv"});
            spec.rules.push_back({"model.layers.{bid}.linear_attn.in_proj_qkv_gate", "blk.{bid}.attn_qkv_gate"});
            spec.rules.push_back({"model.layers.{bid}.linear_attn.in_proj_z", "blk.{bid}.attn_gate"});
            spec.rules.push_back({"model.layers.{bid}.linear_attn.conv1d", "blk.{bid}.ssm_conv1d"});
            spec.rules.push_back({"model.layers.{bid}.linear_attn.dt_proj", "blk.{bid}.ssm_dt"});
            spec.rules.push_back({"model.layers.{bid}.linear_attn.A_log", "blk.{bid}.ssm_a"});
            spec.rules.push_back({"model.layers.{bid}.linear_attn.norm", "blk.{bid}.ssm_norm"});
            spec.rules.push_back({"model.layers.{bid}.linear_attn.out_proj", "blk.{bid}.ssm_out"});
            spec.rules.push_back({"model.layers.{bid}.linear_attn.in_proj_a", "blk.{bid}.ssm_alpha"});
            spec.rules.push_back({"model.layers.{bid}.linear_attn.in_proj_b", "blk.{bid}.ssm_beta"});
            spec.rules.push_back({"model.layers.{bid}.linear_attn.in_proj_ba", "blk.{bid}.ssm_beta_alpha"});
            spec.rules.push_back({"model.layers.{bid}.eh_proj", "blk.{bid}.nextn.eh_proj"});
            spec.rules.push_back({"model.layers.{bid}.enorm", "blk.{bid}.nextn.enorm"});
            spec.rules.push_back({"model.layers.{bid}.hnorm", "blk.{bid}.nextn.hnorm"});
            spec.rules.push_back({"model.layers.{bid}.shared_head.norm", "blk.{bid}.nextn.shared_head_norm"});
            spec.rules.push_back({"model.layers.{bid}.shared_head.head", "blk.{bid}.nextn.shared_head_head"});
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // qwen35moe (Qwen3_5MoeTextModel: Qwen3Next base + MoE wire,
            // V-head tiled reorder, MTP remap, default mrope sections;
            // no shared-input merges - separate qkv/gate/beta/alpha)
            ArchSpec spec;
            spec.id = SpecId::Qwen35Moe;
            spec.wire_arch = "qwen35moe";
            spec.hf_archs = {"Qwen3_5MoeForCausalLM", "qwen3_5_moe", "qwen3_5moe"};
            spec.rules = llama_family_rules(false, true, false);
            spec.rules.push_back({"model.layers.{bid}.linear_attn.in_proj_qkvz", "blk.{bid}.attn_qkv"});
            spec.rules.push_back({"model.layers.{bid}.linear_attn.in_proj_qkv", "blk.{bid}.attn_qkv"});
            spec.rules.push_back({"model.layers.{bid}.linear_attn.in_proj_z", "blk.{bid}.attn_gate"});
            spec.rules.push_back({"model.layers.{bid}.linear_attn.conv1d", "blk.{bid}.ssm_conv1d"});
            spec.rules.push_back({"model.layers.{bid}.linear_attn.dt_proj", "blk.{bid}.ssm_dt"});
            spec.rules.push_back({"model.layers.{bid}.linear_attn.A_log", "blk.{bid}.ssm_a"});
            spec.rules.push_back({"model.layers.{bid}.linear_attn.norm", "blk.{bid}.ssm_norm"});
            spec.rules.push_back({"model.layers.{bid}.linear_attn.out_proj", "blk.{bid}.ssm_out"});
            spec.rules.push_back({"model.layers.{bid}.linear_attn.in_proj_a", "blk.{bid}.ssm_alpha"});
            spec.rules.push_back({"model.layers.{bid}.linear_attn.in_proj_b", "blk.{bid}.ssm_beta"});
            spec.rules.push_back({"model.layers.{bid}.mlp.gate", "blk.{bid}.ffn_gate_inp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.gate_proj", "blk.{bid}.ffn_gate_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.experts.up_proj", "blk.{bid}.ffn_up_exps"});
            spec.rules.push_back({"model.layers.{bid}.mlp.shared_expert.gate_proj", "blk.{bid}.ffn_gate_shexp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.shared_expert.down_proj", "blk.{bid}.ffn_down_shexp"});
            spec.rules.push_back({"model.layers.{bid}.mlp.shared_expert.up_proj", "blk.{bid}.ffn_up_shexp"});
            spec.rules.push_back({"model.layers.{bid}.eh_proj", "blk.{bid}.nextn.eh_proj"});
            spec.rules.push_back({"model.layers.{bid}.enorm", "blk.{bid}.nextn.enorm"});
            spec.rules.push_back({"model.layers.{bid}.hnorm", "blk.{bid}.nextn.hnorm"});
            spec.rules.push_back({"model.layers.{bid}.shared_head.norm", "blk.{bid}.nextn.shared_head_norm"});
            spec.rules.push_back({"model.layers.{bid}.shared_head.head", "blk.{bid}.nextn.shared_head_head"});
            spec.experts = {
                {"model.layers.{bid}.mlp.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps", {"num_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps", {"num_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps", {"num_experts"}},
            };
            spec.tokenizer_model = "gpt2";
            spec.moe_gate_up_split = true;
            out.push_back(std::move(spec));
        }
        {   // metis16 (Metis16Model: pass-expanded hybrid mamba/attention/
            // MoE; Sinkhorn-generated HC mixes; depth-memory + continuation
            // feature splits; folded controller tensors dropped)
            ArchSpec spec;
            spec.id = SpecId::Metis16;
            spec.wire_arch = "metis16";
            spec.hf_archs = {"Metis16ForCausalLM", "metis16"};
            spec.rules = {
                {"embedding", "token_embd"},
                {"norm", "output_norm"},
                {"lm_head", "output"},
                {"stream_embeddings", "stream_embd"},
                {"depth_memory.state_write", "depth_mem_state_write"},
                {"depth_memory.metadata_write", "depth_mem_meta_write"},
                {"depth_memory.query", "depth_mem_query"},
                {"depth_memory.key", "depth_mem_key"},
                {"depth_memory.value", "depth_mem_value"},
                {"depth_memory.output", "depth_mem_out"},
                {"depth_memory.route_state", "depth_mem_route_state"},
                {"depth_memory.route_retr", "depth_mem_route_retr"},
                {"depth_memory.route_diff", "depth_mem_route_diff"},
                {"depth_memory.route_hist", "depth_mem_route_hist"},
                {"depth_memory.route_projection", "depth_mem_route"},
                {"depth_memory.stream_gate", "depth_mem_stream_gate"},
                {"continuation.hidden_state", "cont_hidden_state"},
                {"continuation.hidden_retr", "cont_hidden_retr"},
                {"continuation.hidden_diff", "cont_hidden_diff"},
                {"continuation.hidden_route", "cont_hidden_route"},
                {"continuation.hidden", "cont_hidden"},
                {"continuation.output", "cont_output"},
                {"layers.{bid}.mixer_connection.norm", "blk.{bid}.attn_norm"},
                {"layers.{bid}.mixer.qkv", "blk.{bid}.attn_qkv"},
                {"layers.{bid}.mixer.out", "blk.{bid}.attn_output"},
                {"layers.{bid}.mixer.pass_lora_down", "blk.{bid}.attn_pass_lora_down"},
                {"layers.{bid}.mixer.pass_lora_up", "blk.{bid}.attn_pass_lora_up"},
                {"layers.{bid}.mixer.pass_gates", "blk.{bid}.attn_pass_gate"},
                {"layers.{bid}.mixer.impl.mixer.in_proj", "blk.{bid}.ssm_in"},
                {"layers.{bid}.mixer.impl.mixer.conv1d", "blk.{bid}.ssm_conv1d"},
                {"layers.{bid}.mixer.impl.mixer.dt_bias", "blk.{bid}.ssm_dt"},
                {"layers.{bid}.mixer.impl.mixer.A_log", "blk.{bid}.ssm_a"},
                {"layers.{bid}.mixer.impl.mixer.D", "blk.{bid}.ssm_d"},
                {"layers.{bid}.mixer.impl.mixer.norm", "blk.{bid}.ssm_norm"},
                {"layers.{bid}.mixer.impl.mixer.out_proj", "blk.{bid}.ssm_out"},
                {"layers.{bid}.moe_connection.norm", "blk.{bid}.ffn_norm"},
                {"layers.{bid}.moe.expert_router", "blk.{bid}.ffn_gate_inp"},
                {"layers.{bid}.moe.selection_bias", "blk.{bid}.exp_probs_b"},
                {"layers.{bid}.moe.expert_embeddings", "blk.{bid}.ffn_exp_embd"},
                {"layers.{bid}.moe.latent_down", "blk.{bid}.ffn_latent_down"},
                {"layers.{bid}.moe.latent_up", "blk.{bid}.ffn_latent_up"},
                {"layers.{bid}.moe.local_experts.gate_up", "blk.{bid}.ffn_gate_up_exps"},
                {"layers.{bid}.moe.local_experts.down", "blk.{bid}.ffn_down_exps"},
                {"layers.{bid}.moe.shared_expert.gate", "blk.{bid}.ffn_gate_shexp"},
                {"layers.{bid}.moe.shared_expert.up", "blk.{bid}.ffn_up_shexp"},
                {"layers.{bid}.moe.shared_expert.down", "blk.{bid}.ffn_down_shexp"},
                {"layers.{bid}.moe.shared_expert.gate_up", "blk.{bid}.ffn_gate_shexp"},
            };
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // raon1 (Raon1MiniModel: hybrid RDA linear-attention + MLA
            // layers, mHC part concatenation, routed+shared experts)
            ArchSpec spec;
            spec.id = SpecId::Raon1Mini;
            spec.wire_arch = "raon1";
            spec.hf_archs = {"Raon1MiniForCausalLM", "raon1_mini"};
            spec.rules = {
                {"model.embed_tokens", "token_embd"},
                {"model.norm", "output_norm"},
                {"lm_head", "output"},
                {"model.layers.{bid}.input_layernorm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.post_attention_layernorm", "blk.{bid}.ffn_norm"},
                {"model.layers.{bid}.self_attn.q_proj", "blk.{bid}.attn_q"},
                {"model.layers.{bid}.self_attn.k_proj", "blk.{bid}.attn_k"},
                {"model.layers.{bid}.self_attn.v_proj", "blk.{bid}.attn_v"},
                {"model.layers.{bid}.self_attn.o_proj", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.self_attn.q_a_proj", "blk.{bid}.attn_q_a"},
                {"model.layers.{bid}.self_attn.q_b_proj", "blk.{bid}.attn_q_b"},
                {"model.layers.{bid}.self_attn.kv_a_proj_with_mqa", "blk.{bid}.attn_kv_a_mqa"},
                {"model.layers.{bid}.self_attn.kv_b_proj", "blk.{bid}.attn_kv_b"},
                {"model.layers.{bid}.self_attn.k_b_proj", "blk.{bid}.attn_k_b"},
                {"model.layers.{bid}.self_attn.v_b_proj", "blk.{bid}.attn_v_b"},
                {"model.layers.{bid}.self_attn.q_a_layernorm", "blk.{bid}.attn_q_a_norm"},
                {"model.layers.{bid}.self_attn.kv_a_layernorm", "blk.{bid}.attn_kv_a_norm"},
                {"model.layers.{bid}.self_attn.q_conv1d", "blk.{bid}.ssm_conv1d_q"},
                {"model.layers.{bid}.self_attn.k_conv1d", "blk.{bid}.ssm_conv1d_k"},
                {"model.layers.{bid}.self_attn.v_conv1d", "blk.{bid}.ssm_conv1d_v"},
                {"model.layers.{bid}.self_attn.dt_proj", "blk.{bid}.ssm_dt"},
                {"model.layers.{bid}.self_attn.A_log", "blk.{bid}.ssm_a"},
                {"model.layers.{bid}.self_attn.o_norm", "blk.{bid}.ssm_norm"},
                {"model.layers.{bid}.self_attn.b_proj", "blk.{bid}.ssm_beta"},
                {"model.layers.{bid}.self_attn.f_a_proj", "blk.{bid}.ssm_f_a"},
                {"model.layers.{bid}.self_attn.f_b_proj", "blk.{bid}.ssm_f_b"},
                {"model.layers.{bid}.self_attn.rda_w_proj", "blk.{bid}.ssm_rda"},
                {"model.layers.{bid}.mlp.gate_proj", "blk.{bid}.ffn_gate"},
                {"model.layers.{bid}.mlp.up_proj", "blk.{bid}.ffn_up"},
                {"model.layers.{bid}.mlp.down_proj", "blk.{bid}.ffn_down"},
                {"model.layers.{bid}.moe.gate", "blk.{bid}.ffn_gate_inp"},
                {"model.layers.{bid}.mlp.gate", "blk.{bid}.ffn_gate_inp"},
                {"model.layers.{bid}.moe.gate.e_score_correction", "blk.{bid}.exp_probs_b"},
                {"model.layers.{bid}.mlp.gate.e_score_correction", "blk.{bid}.exp_probs_b"},
                {"model.layers.{bid}.moe.experts.gate_proj", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.moe.experts.down_proj", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.moe.experts.up_proj", "blk.{bid}.ffn_up_exps"},
                {"model.layers.{bid}.block_sparse_moe.experts.w1", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.block_sparse_moe.experts.w2", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.block_sparse_moe.experts.w3", "blk.{bid}.ffn_up_exps"},
                {"model.layers.{bid}.moe.shared_experts.gate_proj", "blk.{bid}.ffn_gate_shexp"},
                {"model.layers.{bid}.moe.shared_experts.down_proj", "blk.{bid}.ffn_down_shexp"},
                {"model.layers.{bid}.moe.shared_experts.up_proj", "blk.{bid}.ffn_up_shexp"},
                {"model.layers.{bid}.mlp.shared_experts.gate_proj", "blk.{bid}.ffn_gate_shexp"},
                {"model.layers.{bid}.mlp.shared_experts.down_proj", "blk.{bid}.ffn_down_shexp"},
                {"model.layers.{bid}.mlp.shared_experts.up_proj", "blk.{bid}.ffn_up_shexp"},
            };
            spec.experts = {
                {"model.layers.{bid}.moe.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps", {"num_experts"}},
                {"model.layers.{bid}.moe.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps", {"num_experts"}},
                {"model.layers.{bid}.moe.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps", {"num_experts"}},
                {"model.layers.{bid}.block_sparse_moe.experts.{eid}.w1", "blk.{bid}.ffn_gate_exps", {"num_experts"}},
                {"model.layers.{bid}.block_sparse_moe.experts.{eid}.w2", "blk.{bid}.ffn_down_exps", {"num_experts"}},
                {"model.layers.{bid}.block_sparse_moe.experts.{eid}.w3", "blk.{bid}.ffn_up_exps", {"num_experts"}},
            };
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // kimi-linear (KimiLinearModel: hybrid MLA + KDA layers,
            // block_sparse_moe w1/w2/w3 stacking, conv1d (1,inner,1,conv) views)
            ArchSpec spec;
            spec.id = SpecId::KimiLinear;
            spec.wire_arch = "kimi-linear";
            spec.hf_archs = {"KimiLinearModel", "KimiLinearForCausalLM", "kimi_linear"};
            spec.rules = {
                {"model.embed_tokens", "token_embd"},
                {"model.norm", "output_norm"},
                {"lm_head", "output"},
                {"model.layers.{bid}.input_layernorm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.post_attention_layernorm", "blk.{bid}.ffn_norm"},
                {"model.layers.{bid}.self_attn.q_a_proj", "blk.{bid}.attn_q_a"},
                {"model.layers.{bid}.self_attn.q_b_proj", "blk.{bid}.attn_q_b"},
                {"model.layers.{bid}.self_attn.kv_a_proj_with_mqa", "blk.{bid}.attn_kv_a_mqa"},
                {"model.layers.{bid}.self_attn.kv_b_proj", "blk.{bid}.attn_kv_b"},
                {"model.layers.{bid}.self_attn.k_b_proj", "blk.{bid}.attn_k_b"},
                {"model.layers.{bid}.self_attn.v_b_proj", "blk.{bid}.attn_v_b"},
                {"model.layers.{bid}.self_attn.o_proj", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.self_attn.q_a_layernorm", "blk.{bid}.attn_q_a_norm"},
                {"model.layers.{bid}.self_attn.kv_a_layernorm", "blk.{bid}.attn_kv_a_norm"},
                {"model.layers.{bid}.self_attn.q_conv1d", "blk.{bid}.ssm_conv1d_q"},
                {"model.layers.{bid}.self_attn.k_conv1d", "blk.{bid}.ssm_conv1d_k"},
                {"model.layers.{bid}.self_attn.v_conv1d", "blk.{bid}.ssm_conv1d_v"},
                {"model.layers.{bid}.self_attn.dt_proj", "blk.{bid}.ssm_dt"},
                {"model.layers.{bid}.self_attn.A_log", "blk.{bid}.ssm_a"},
                {"model.layers.{bid}.self_attn.o_norm", "blk.{bid}.ssm_norm"},
                {"model.layers.{bid}.self_attn.f_a_proj", "blk.{bid}.ssm_f_a"},
                {"model.layers.{bid}.self_attn.f_b_proj", "blk.{bid}.ssm_f_b"},
                {"model.layers.{bid}.self_attn.b_proj", "blk.{bid}.ssm_beta"},
                {"model.layers.{bid}.self_attn.g_a_proj", "blk.{bid}.ssm_g_a"},
                {"model.layers.{bid}.self_attn.g_b_proj", "blk.{bid}.ssm_g_b"},
                {"model.layers.{bid}.mlp.gate_proj", "blk.{bid}.ffn_gate"},
                {"model.layers.{bid}.mlp.up_proj", "blk.{bid}.ffn_up"},
                {"model.layers.{bid}.mlp.down_proj", "blk.{bid}.ffn_down"},
                {"model.layers.{bid}.block_sparse_moe.gate", "blk.{bid}.ffn_gate_inp"},
                {"model.layers.{bid}.block_sparse_moe.gate.e_score_correction", "blk.{bid}.exp_probs_b"},
                {"model.layers.{bid}.block_sparse_moe.experts.w1", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.block_sparse_moe.experts.w2", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.block_sparse_moe.experts.w3", "blk.{bid}.ffn_up_exps"},
                {"model.layers.{bid}.block_sparse_moe.shared_experts.gate_proj", "blk.{bid}.ffn_gate_shexp"},
                {"model.layers.{bid}.block_sparse_moe.shared_experts.down_proj", "blk.{bid}.ffn_down_shexp"},
                {"model.layers.{bid}.block_sparse_moe.shared_experts.up_proj", "blk.{bid}.ffn_up_shexp"},
            };
            spec.experts = {
                {"model.layers.{bid}.block_sparse_moe.experts.{eid}.w1", "blk.{bid}.ffn_gate_exps", {"num_local_experts", "num_experts"}},
                {"model.layers.{bid}.block_sparse_moe.experts.{eid}.w2", "blk.{bid}.ffn_down_exps", {"num_local_experts", "num_experts"}},
                {"model.layers.{bid}.block_sparse_moe.experts.{eid}.w3", "blk.{bid}.ffn_up_exps", {"num_local_experts", "num_experts"}},
            };
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // lfm2 (LFM2Model + D1Model: hybrid conv/attention layers,
            // shortconv tensors, operator_norm, per-layer kv array)
            ArchSpec spec;
            spec.id = SpecId::Lfm2;
            spec.wire_arch = "lfm2";
            spec.hf_archs = {"Lfm2ForCausalLM", "LFM2ForCausalLM", "D1Model", "lfm2"};
            spec.rules = {
                {"model.embed_tokens", "token_embd"},
                {"model.embedding_norm", "token_embd_norm"},
                {"model.norm", "output_norm"},
                {"lm_head", "output"},
                {"model.layers.{bid}.operator_norm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.post_attention_layernorm", "blk.{bid}.ffn_norm"},
                {"model.layers.{bid}.feed_forward_norm", "blk.{bid}.ffn_norm"},
                {"model.layers.{bid}.conv.conv", "blk.{bid}.shortconv.conv"},
                {"model.layers.{bid}.conv.in_proj", "blk.{bid}.shortconv.in_proj"},
                {"model.layers.{bid}.conv.out_proj", "blk.{bid}.shortconv.out_proj"},
                {"model.layers.{bid}.self_attn.q_proj", "blk.{bid}.attn_q"},
                {"model.layers.{bid}.self_attn.k_proj", "blk.{bid}.attn_k"},
                {"model.layers.{bid}.self_attn.v_proj", "blk.{bid}.attn_v"},
                {"model.layers.{bid}.self_attn.out_proj", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.self_attn.q_norm", "blk.{bid}.attn_q_norm"},
                {"model.layers.{bid}.self_attn.k_norm", "blk.{bid}.attn_k_norm"},
                {"model.layers.{bid}.feed_forward.w1", "blk.{bid}.ffn_gate"},
                {"model.layers.{bid}.feed_forward.gate_proj", "blk.{bid}.ffn_gate"},
                {"model.layers.{bid}.feed_forward.w3", "blk.{bid}.ffn_up"},
                {"model.layers.{bid}.feed_forward.up_proj", "blk.{bid}.ffn_up"},
                {"model.layers.{bid}.feed_forward.w2", "blk.{bid}.ffn_down"},
                {"model.layers.{bid}.feed_forward.down_proj", "blk.{bid}.ffn_down"},
                {"model.layers.{bid}.feed_forward.gate_up_proj", "blk.{bid}.ffn_up"},
            };
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // lfm2moe (LFM2MoeModel: lfm2 base + routed experts)
            ArchSpec spec;
            spec.id = SpecId::Lfm2Moe;
            spec.wire_arch = "lfm2moe";
            spec.hf_archs = {"Lfm2MoeForCausalLM", "lfm2moe"};
            spec.rules = {
                {"model.embed_tokens", "token_embd"},
                {"model.embedding_norm", "token_embd_norm"},
                {"model.norm", "output_norm"},
                {"lm_head", "output"},
                {"model.layers.{bid}.operator_norm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.post_attention_layernorm", "blk.{bid}.ffn_norm"},
                {"model.layers.{bid}.feed_forward_norm", "blk.{bid}.ffn_norm"},
                {"model.layers.{bid}.conv.conv", "blk.{bid}.shortconv.conv"},
                {"model.layers.{bid}.conv.in_proj", "blk.{bid}.shortconv.in_proj"},
                {"model.layers.{bid}.conv.out_proj", "blk.{bid}.shortconv.out_proj"},
                {"model.layers.{bid}.self_attn.q_proj", "blk.{bid}.attn_q"},
                {"model.layers.{bid}.self_attn.k_proj", "blk.{bid}.attn_k"},
                {"model.layers.{bid}.self_attn.v_proj", "blk.{bid}.attn_v"},
                {"model.layers.{bid}.self_attn.out_proj", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.self_attn.q_norm", "blk.{bid}.attn_q_norm"},
                {"model.layers.{bid}.self_attn.k_norm", "blk.{bid}.attn_k_norm"},
                {"model.layers.{bid}.feed_forward.w1", "blk.{bid}.ffn_gate"},
                {"model.layers.{bid}.feed_forward.w3", "blk.{bid}.ffn_up"},
                {"model.layers.{bid}.feed_forward.w2", "blk.{bid}.ffn_down"},
                {"model.layers.{bid}.feed_forward.gate", "blk.{bid}.ffn_gate_inp"},
                {"model.layers.{bid}.feed_forward.expert_bias", "blk.{bid}.exp_probs_b"},
                {"model.layers.{bid}.feed_forward.experts.w1", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.feed_forward.experts.w2", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.feed_forward.experts.w3", "blk.{bid}.ffn_up_exps"},
            };
            spec.experts = {
                {"model.layers.{bid}.feed_forward.experts.{eid}.w1", "blk.{bid}.ffn_gate_exps", {"num_experts"}},
                {"model.layers.{bid}.feed_forward.experts.{eid}.w2", "blk.{bid}.ffn_down_exps", {"num_experts"}},
                {"model.layers.{bid}.feed_forward.experts.{eid}.w3", "blk.{bid}.ffn_up_exps", {"num_experts"}},
            };
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // lfm3 (LFM3Model text: hybrid conv/attention, post norms,
            // partial-rope freqs generation, sliding pattern)
            ArchSpec spec;
            spec.id = SpecId::Lfm3;
            spec.wire_arch = "lfm3";
            spec.hf_archs = {"Lfm3ForCausalLM", "lfm3"};
            spec.rules = {
                {"model.embed_tokens", "token_embd"},
                {"model.embedding_norm", "output_norm"},
                {"model.norm", "output_norm"},
                {"lm_head", "output"},
                {"model.layers.{bid}.operator_norm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.post_operator_norm", "blk.{bid}.post_attention_norm"},
                {"model.layers.{bid}.post_ffn_norm", "blk.{bid}.post_ffw_norm"},
                {"model.layers.{bid}.feed_forward_norm", "blk.{bid}.ffn_norm"},
                {"model.layers.{bid}.conv.conv", "blk.{bid}.shortconv.conv"},
                {"model.layers.{bid}.conv.in_proj", "blk.{bid}.shortconv.in_proj"},
                {"model.layers.{bid}.conv.out_proj", "blk.{bid}.shortconv.out_proj"},
                {"model.layers.{bid}.self_attn.q_proj", "blk.{bid}.attn_q"},
                {"model.layers.{bid}.self_attn.k_proj", "blk.{bid}.attn_k"},
                {"model.layers.{bid}.self_attn.v_proj", "blk.{bid}.attn_v"},
                {"model.layers.{bid}.self_attn.out_proj", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.self_attn.q_norm", "blk.{bid}.attn_q_norm"},
                {"model.layers.{bid}.self_attn.k_norm", "blk.{bid}.attn_k_norm"},
                {"model.layers.{bid}.self_attn.attn_gate_proj", "blk.{bid}.attn_gate"},
                {"model.layers.{bid}.feed_forward.w1", "blk.{bid}.ffn_gate"},
                {"model.layers.{bid}.feed_forward.w3", "blk.{bid}.ffn_up"},
                {"model.layers.{bid}.feed_forward.w2", "blk.{bid}.ffn_down"},
                {"model.layers.{bid}.feed_forward.gate_proj", "blk.{bid}.ffn_gate"},
                {"model.layers.{bid}.feed_forward.up_proj", "blk.{bid}.ffn_up"},
                {"model.layers.{bid}.feed_forward.down_proj", "blk.{bid}.ffn_down"},
            };
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }
        {   // graniteswitch (GraniteSwitchModel: dense granite + stacked
            // per-token LoRA adapters over qkv/o/shared_mlp slices)
            ArchSpec spec;
            spec.id = SpecId::GraniteSwitch;
            spec.wire_arch = "graniteswitch";
            spec.hf_archs = {"GraniteSwitchForCausalLM", "granite_switch"};
            spec.rules = {
                {"model.embed_tokens", "token_embd"},
                {"embed_tokens", "token_embd"},
                {"model.norm", "output_norm"},
                {"norm", "output_norm"},
                {"lm_head", "output"},
                {"model.layers.{bid}.input_layernorm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.post_attention_layernorm", "blk.{bid}.ffn_norm"},
            };
            spec.tokenizer_model = "llama";
            spec.tie_skip_lm_head = true;
            out.push_back(std::move(spec));
        }
        {   // nemotron_h (NemotronHModel: GraniteHybrid base with
            // backbone.* names; MoE variant wire nemotron_h_moe selected
            // by num_experts_per_tok presence)
            ArchSpec spec;
            spec.id = SpecId::NemotronH;
            spec.wire_arch = "nemotron_h";
            spec.hf_archs = {"NemotronHForCausalLM", "nemotron_h"};
            spec.rules = {
                {"backbone.embeddings", "token_embd"},
                {"backbone.norm_f", "output_norm"},
                {"lm_head", "output"},
                {"backbone.layers.{bid}.norm", "blk.{bid}.attn_norm"},
                {"backbone.layers.{bid}.mixer.in_proj", "blk.{bid}.ssm_in"},
                {"backbone.layers.{bid}.mixer.conv1d", "blk.{bid}.ssm_conv1d"},
                {"backbone.layers.{bid}.mixer.dt_proj", "blk.{bid}.ssm_dt"},
                {"backbone.layers.{bid}.mixer.A_log", "blk.{bid}.ssm_a"},
                {"backbone.layers.{bid}.mixer.D", "blk.{bid}.ssm_d"},
                {"backbone.layers.{bid}.mixer.norm", "blk.{bid}.ssm_norm"},
                {"backbone.layers.{bid}.mixer.out_proj", "blk.{bid}.ssm_out"},
                {"backbone.layers.{bid}.mixer.qkv_proj", "blk.{bid}.attn_qkv"},
                {"backbone.layers.{bid}.mixer.q_proj", "blk.{bid}.attn_q"},
                {"backbone.layers.{bid}.mixer.k_proj", "blk.{bid}.attn_k"},
                {"backbone.layers.{bid}.mixer.v_proj", "blk.{bid}.attn_v"},
                {"backbone.layers.{bid}.mixer.o_proj", "blk.{bid}.attn_output"},
                {"backbone.layers.{bid}.mixer.dense", "blk.{bid}.attn_output"},
                {"backbone.layers.{bid}.mixer.gate_proj", "blk.{bid}.ffn_gate"},
                {"backbone.layers.{bid}.mixer.up_proj", "blk.{bid}.ffn_up"},
                {"backbone.layers.{bid}.mixer.down_proj", "blk.{bid}.ffn_down"},
                {"backbone.layers.{bid}.mlp.gate_proj", "blk.{bid}.ffn_gate"},
                {"backbone.layers.{bid}.mlp.up_proj", "blk.{bid}.ffn_up"},
                {"backbone.layers.{bid}.mlp.down_proj", "blk.{bid}.ffn_down"},
                {"backbone.layers.{bid}.mlp.shared_experts.gate_proj", "blk.{bid}.ffn_gate_shexp"},
                {"backbone.layers.{bid}.mlp.shared_experts.up_proj", "blk.{bid}.ffn_up_shexp"},
                {"backbone.layers.{bid}.mlp.shared_experts.down_proj", "blk.{bid}.ffn_down_shexp"},
                {"backbone.layers.{bid}.mixer.experts.down_proj", "blk.{bid}.ffn_down_exps"},
                {"backbone.layers.{bid}.mixer.experts.up_proj", "blk.{bid}.ffn_up_exps"},
                {"backbone.layers.{bid}.mixer.gate", "blk.{bid}.ffn_gate_inp"},
                {"backbone.layers.{bid}.mixer.gate.e_score_correction.bias", "blk.{bid}.exp_probs_b"},
                {"backbone.layers.{bid}.mixer.gate.e_score_correction", "blk.{bid}.exp_probs_b"},
                {"backbone.layers.{bid}.mixer.latent_down", "blk.{bid}.ffn_latent_down"},
                {"backbone.layers.{bid}.mixer.latent_up", "blk.{bid}.ffn_latent_up"},
                {"backbone.layers.{bid}.post_attention_norm", "blk.{bid}.post_attention_norm"},
                {"backbone.layers.{bid}.post_attention_layernorm", "blk.{bid}.post_attention_norm"},
                {"backbone.layers.{bid}.eh_proj", "blk.{bid}.nextn.eh_proj"},
                {"backbone.layers.{bid}.enorm", "blk.{bid}.nextn.enorm"},
                {"backbone.layers.{bid}.hnorm", "blk.{bid}.nextn.hnorm"},
                {"backbone.layers.{bid}.shared_head.norm", "blk.{bid}.nextn.shared_head_norm"},
                {"embedding", "token_embd"},
                {"norm_f", "output_norm"},
                {"model.norm_f", "output_norm"},
                {"model.layers.{bid}.mixer.in_proj", "blk.{bid}.ssm_in"},
                {"model.layers.{bid}.mixer.conv1d", "blk.{bid}.ssm_conv1d"},
                {"model.layers.{bid}.mixer.dt_proj", "blk.{bid}.ssm_dt"},
                {"model.layers.{bid}.mixer.A_log", "blk.{bid}.ssm_a"},
                {"model.layers.{bid}.mixer.D", "blk.{bid}.ssm_d"},
                {"model.layers.{bid}.mixer.norm", "blk.{bid}.ssm_norm_2x"},
                {"model.layers.{bid}.mixer.out_proj", "blk.{bid}.ssm_out"},
                {"model.layers.{bid}.mixer.qkv_proj", "blk.{bid}.attn_qkv"},
                {"model.layers.{bid}.mixer.q_proj", "blk.{bid}.attn_q"},
                {"model.layers.{bid}.mixer.k_proj", "blk.{bid}.attn_k"},
                {"model.layers.{bid}.mixer.v_proj", "blk.{bid}.attn_v"},
                {"model.layers.{bid}.mixer.o_proj", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.mixer.dense", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.mlp.gate_proj", "blk.{bid}.ffn_gate"},
                {"model.layers.{bid}.mlp.up_proj", "blk.{bid}.ffn_up"},
                {"model.layers.{bid}.mlp.down_proj", "blk.{bid}.ffn_down"},
                {"model.layers.{bid}.mlp.shared_experts.gate_proj", "blk.{bid}.ffn_gate_shexp"},
                {"model.layers.{bid}.mlp.shared_experts.up_proj", "blk.{bid}.ffn_up_shexp"},
                {"model.layers.{bid}.mlp.shared_experts.down_proj", "blk.{bid}.ffn_down_shexp"},
            };
            spec.experts = {
                {"backbone.layers.{bid}.mixer.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps", {"n_routed_experts"}},
                {"backbone.layers.{bid}.mixer.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps", {"n_routed_experts"}},
                {"model.layers.{bid}.mixer.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps", {"n_routed_experts"}},
                {"model.layers.{bid}.mixer.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps", {"n_routed_experts"}},
            };
            spec.tokenizer_model = "gpt2";
            spec.permute_qk = true;
            out.push_back(std::move(spec));
        }
        {   // minimax-m3 (MiniMaxM3Model: MiniMaxM2 base + norm+1 shift,
            // sparse-attention indexer metadata, shared experts)
            ArchSpec spec;
            spec.id = SpecId::MinimaxM3;
            spec.wire_arch = "minimax-m3";
            spec.hf_archs = {"MiniMaxM3SparseForCausalLM", "minimax_m3"};
            spec.rules = llama_family_rules(false, true, false);
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.gate", "blk.{bid}.ffn_gate_inp"});
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.e_score_correction", "blk.{bid}.exp_probs_b"});
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.experts.gate_proj", "blk.{bid}.ffn_gate_exps"});
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.experts.down_proj", "blk.{bid}.ffn_down_exps"});
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.experts.up_proj", "blk.{bid}.ffn_up_exps"});
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.experts.w1", "blk.{bid}.ffn_gate_exps"});
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.experts.w2", "blk.{bid}.ffn_down_exps"});
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.experts.w3", "blk.{bid}.ffn_up_exps"});
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.shared_experts.gate_proj", "blk.{bid}.ffn_gate_shexp"});
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.shared_experts.down_proj", "blk.{bid}.ffn_down_shexp"});
            spec.rules.push_back({"model.layers.{bid}.block_sparse_moe.shared_experts.up_proj", "blk.{bid}.ffn_up_shexp"});
            spec.rules.push_back({"model.layers.{bid}.self_attn.indexer.q_proj", "blk.{bid}.indexer.q_proj"});
            spec.rules.push_back({"model.layers.{bid}.self_attn.indexer.k_proj", "blk.{bid}.indexer.k_proj"});
            spec.rules.push_back({"model.layers.{bid}.self_attn.indexer.q_norm", "blk.{bid}.indexer.q_norm"});
            spec.rules.push_back({"model.layers.{bid}.self_attn.indexer.k_norm", "blk.{bid}.indexer.k_norm"});
            spec.experts = {
                {"model.layers.{bid}.block_sparse_moe.experts.{eid}.w1", "blk.{bid}.ffn_gate_exps", {"num_local_experts", "num_experts"}},
                {"model.layers.{bid}.block_sparse_moe.experts.{eid}.w2", "blk.{bid}.ffn_down_exps", {"num_local_experts", "num_experts"}},
                {"model.layers.{bid}.block_sparse_moe.experts.{eid}.w3", "blk.{bid}.ffn_up_exps", {"num_local_experts", "num_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps", {"num_local_experts", "num_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps", {"num_local_experts", "num_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps", {"num_local_experts", "num_experts"}},
            };
            spec.tokenizer_model = "gpt2";
            spec.norm_plus_one = true;
            out.push_back(std::move(spec));
        }
        {   // mistralmoe (MistralMoeModel: DeepseekV2 MLA base with mistral
            // consolidated tensor renames; wire arch deepseek2)
            ArchSpec spec;
            spec.id = SpecId::MistralMoe;
            spec.wire_arch = "deepseek2";
            spec.hf_archs = {"MistralMoeForCausalLM", "mistral_moe"};
            spec.rules = {
                {"model.embed_tokens", "token_embd"},
                {"model.norm", "output_norm"},
                {"lm_head", "output"},
                {"model.layers.{bid}.input_layernorm", "blk.{bid}.attn_norm"},
                {"model.layers.{bid}.post_attention_layernorm", "blk.{bid}.ffn_norm"},
                {"model.layers.{bid}.self_attn.q_a_proj", "blk.{bid}.attn_q_a"},
                {"model.layers.{bid}.self_attn.q_b_proj", "blk.{bid}.attn_q_b"},
                {"model.layers.{bid}.self_attn.kv_a_proj_with_mqa", "blk.{bid}.attn_kv_a_mqa"},
                {"model.layers.{bid}.self_attn.kv_b_proj", "blk.{bid}.attn_kv_b"},
                {"model.layers.{bid}.self_attn.wkv_b", "blk.{bid}.attn_kv_b"},
                {"model.layers.{bid}.self_attn.k_b_proj", "blk.{bid}.attn_k_b"},
                {"model.layers.{bid}.self_attn.v_b_proj", "blk.{bid}.attn_v_b"},
                {"model.layers.{bid}.self_attn.o_proj", "blk.{bid}.attn_output"},
                {"model.layers.{bid}.self_attn.q_a_layernorm", "blk.{bid}.attn_q_a_norm"},
                {"model.layers.{bid}.self_attn.kv_a_layernorm", "blk.{bid}.attn_kv_a_norm"},
                {"model.layers.{bid}.mlp.gate", "blk.{bid}.ffn_gate_inp"},
                {"model.layers.{bid}.mlp.gate.e_score_correction", "blk.{bid}.exp_probs_b"},
                {"model.layers.{bid}.mlp.experts.gate_proj", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.mlp.experts.up_proj", "blk.{bid}.ffn_up_exps"},
                {"model.layers.{bid}.mlp.shared_experts.gate_proj", "blk.{bid}.ffn_gate_shexp"},
                {"model.layers.{bid}.mlp.shared_experts.down_proj", "blk.{bid}.ffn_down_shexp"},
                {"model.layers.{bid}.mlp.shared_experts.up_proj", "blk.{bid}.ffn_up_shexp"},
                {"model.layers.{bid}.eh_proj", "blk.{bid}.nextn.eh_proj"},
                {"model.layers.{bid}.enorm", "blk.{bid}.nextn.enorm"},
                {"model.layers.{bid}.hnorm", "blk.{bid}.nextn.hnorm"},
                {"model.layers.{bid}.shared_head.norm", "blk.{bid}.nextn.shared_head_norm"},
                // Mistral consolidated native names (pinned tensor_map
                // mistral-large patterns; experts arrive via the spec
                // pre-pass renames to model.layers.*.mlp.experts.* form).
                {"tok_embeddings", "token_embd"},
                {"norm", "output_norm"},
                {"output", "output"},
                {"layers.{bid}.attention_norm", "blk.{bid}.attn_norm"},
                {"layers.{bid}.ffn_norm", "blk.{bid}.ffn_norm"},
                {"layers.{bid}.attention.wq_a", "blk.{bid}.attn_q_a"},
                {"layers.{bid}.attention.wq_b", "blk.{bid}.attn_q_b"},
                {"layers.{bid}.attention.wkv_a_with_mqa", "blk.{bid}.attn_kv_a_mqa"},
                {"layers.{bid}.attention.kv_b_proj", "blk.{bid}.attn_kv_b"},
                {"layers.{bid}.attention.k_b_proj", "blk.{bid}.attn_k_b"},
                {"layers.{bid}.attention.v_b_proj", "blk.{bid}.attn_v_b"},
                {"layers.{bid}.attention.wo", "blk.{bid}.attn_output"},
                {"layers.{bid}.attention.q_a_norm", "blk.{bid}.attn_q_a_norm"},
                {"layers.{bid}.attention.kv_a_norm", "blk.{bid}.attn_kv_a_norm"},
                {"layers.{bid}.gate", "blk.{bid}.ffn_gate_inp"},
                {"layers.{bid}.block_sparse_moe.gate", "blk.{bid}.ffn_gate_inp"},
                {"layers.{bid}.block_sparse_moe.gate.e_score_correction", "blk.{bid}.exp_probs_b"},
                {"layers.{bid}.feed_forward.w1", "blk.{bid}.ffn_gate"},
                {"layers.{bid}.feed_forward.w3", "blk.{bid}.ffn_up"},
                {"layers.{bid}.feed_forward.w2", "blk.{bid}.ffn_down"},
                {"layers.{bid}.shared_experts.w1", "blk.{bid}.ffn_gate_shexp"},
                {"layers.{bid}.shared_experts.w3", "blk.{bid}.ffn_up_shexp"},
                {"layers.{bid}.shared_experts.w2", "blk.{bid}.ffn_down_shexp"},
                {"model.layers.{bid}.block_sparse_moe.mlp.experts.gate_proj", "blk.{bid}.ffn_gate_exps"},
                {"model.layers.{bid}.block_sparse_moe.mlp.experts.down_proj", "blk.{bid}.ffn_down_exps"},
                {"model.layers.{bid}.block_sparse_moe.mlp.experts.up_proj", "blk.{bid}.ffn_up_exps"},
            };
            spec.experts = {
                {"model.layers.{bid}.mlp.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps", {"n_routed_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps", {"n_routed_experts"}},
                {"model.layers.{bid}.mlp.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps", {"n_routed_experts"}},
                {"model.layers.{bid}.block_sparse_moe.mlp.experts.{eid}.gate_proj", "blk.{bid}.ffn_gate_exps", {"n_routed_experts"}},
                {"model.layers.{bid}.block_sparse_moe.mlp.experts.{eid}.down_proj", "blk.{bid}.ffn_down_exps", {"n_routed_experts"}},
                {"model.layers.{bid}.block_sparse_moe.mlp.experts.{eid}.up_proj", "blk.{bid}.ffn_up_exps", {"n_routed_experts"}},
            };
            spec.tokenizer_model = "gpt2";
            out.push_back(std::move(spec));
        }

        return out;
    }();
    return all;
}

const ArchSpec* find_spec_by_wire(const std::string& wire_arch) {
    for (const ArchSpec& spec : specs()) {
        if (wire_arch == spec.wire_arch) return &spec;
    }
    return nullptr;
}

const ArchSpec* find_spec_by_hf(const std::string& hf_arch, const std::string& model_type) {
    const std::string& key = !hf_arch.empty() ? hf_arch : model_type;
    if (key.empty()) return nullptr;
    for (const ArchSpec& spec : specs()) {
        for (const char* candidate : spec.hf_archs) {
            if (key == candidate) return &spec;
        }
    }
    return nullptr;
}

// Match a stem view against a rule pattern view. On a "{bid}" match the
// captured digit run is returned as a view into the stem (no allocation);
// a miss allocates nothing, which matters when scanning every rule.
bool match_pattern_view(std::string_view stem, std::string_view pat, std::string_view& bid_digits) {
    const size_t pos = pat.find("{bid}");
    if (pos == std::string_view::npos) {
        bid_digits = {};
        return stem == pat;
    }
    const std::string_view post = pat.substr(pos + 5);
    if (stem.size() < pos + post.size()) return false;
    if (stem.substr(0, pos) != pat.substr(0, pos)) return false;
    size_t i = pos;
    const size_t digit_begin = i;
    while (i < stem.size() && stem[i] >= '0' && stem[i] <= '9') ++i;
    if (i == digit_begin) return false;
    if (stem.substr(i) != post) return false;
    bid_digits = stem.substr(digit_begin, i - digit_begin);
    return true;
}

bool map_with_rules(const std::string& hf_name, const std::vector<NameRule>& rules, std::string& wire_name) {
    // ".weight" first: nearly every safetensors tensor carries it.
    static constexpr std::string_view suffixes[] = {".weight", ".bias", ""};
    const std::string_view name_view(hf_name);
    for (const std::string_view suffix : suffixes) {
        if (!suffix.empty() &&
            (name_view.size() < suffix.size() ||
             name_view.substr(name_view.size() - suffix.size()) != suffix)) {
            continue;
        }
        const std::string_view stem = name_view.substr(0, name_view.size() - suffix.size());
        for (const NameRule& rule : rules) {
            std::string_view bid_digits;
            if (!match_pattern_view(stem, rule.hf, bid_digits)) continue;
            const std::string_view wire_pat(rule.wire);
            const size_t pos = wire_pat.find("{bid}");
            if (pos == std::string_view::npos) {
                wire_name.assign(wire_pat);
            } else {
                wire_name.assign(wire_pat.substr(0, pos));
                wire_name.append(bid_digits);
                wire_name.append(wire_pat.substr(pos + 5));
            }
            wire_name.append(suffix);
            return true;
        }
    }
    return false;
}

// Match a per-expert HF pattern ("...{bid}...{eid}...") against a tensor
// stem (suffix already stripped), capturing both digit runs.
bool match_expert_pattern(const std::string& stem, const char* pattern, std::string& bid, std::string& eid) {
    const std::string_view pat(pattern);
    size_t pos = 0;
    size_t i = 0;
    while (i < pat.size()) {
        if (pat.compare(i, 5, "{bid}") == 0 || pat.compare(i, 5, "{eid}") == 0) {
            const bool is_bid = pat[i + 1] == 'b';
            size_t j = pos;
            while (j < stem.size() && stem[j] >= '0' && stem[j] <= '9') ++j;
            if (j == pos) return false;
            (is_bid ? bid : eid) = stem.substr(pos, j - pos);
            pos = j;
            i += 5;
            continue;
        }
        size_t next = pat.find('{', i);
        if (next == std::string::npos) next = pat.size();
        const std::string_view literal = pat.substr(i, next - i);
        if (stem.compare(pos, literal.size(), literal) != 0) return false;
        pos += literal.size();
        i = next;
    }
    return pos == stem.size();
}

std::string substitute_bid(const char* wire_template, const std::string& bid) {
    std::string out(wire_template);
    const size_t pos = out.find("{bid}");
    if (pos != std::string::npos) out.replace(pos, 5, bid);
    return out;
}

// TextModel.filter_tensors multimodal skip (pinned base.py), applied to the
// name with a leading "model." stripped, exactly as pinned.
bool is_multimodal_skipped(const std::string& hf_name) {
    std::string name = hf_name;
    if (starts_with(name, "model.")) name = name.substr(6);
    if (starts_with(name, "mlp") || starts_with(name, "vit.") || starts_with(name, "vpm.") ||
        starts_with(name, "siglip2.") || starts_with(name, "conformer.") || starts_with(name, "connector.") ||
        starts_with(name, "merger.") || starts_with(name, "resampler.") || starts_with(name, "sound_encoder.") ||
        starts_with(name, "sound_projection.") || starts_with(name, "speech_embeddings.")) {
        return true;
    }
    const char* needles[] = {"visual.", "vision.", "audio.", "talker.", "vision_", "audio_",
                             "token2wav.", "code2wav.", "projector.", "pre_mm_projector_norm",
                             "image_newline", "view_seperator", "patch_embed", "patch_embedding",
                             "patch_merger.", "patch_merge_mlp."};
    for (const char* needle : needles) {
        if (name.find(needle) != std::string::npos) return true;
    }
    return false;
}

// Eagle3 target-model facts (pinned --target-model-dir): target layers
// feeding the draft head, target hidden size, target vocab size, and the
// two norm-placement flags from the draft config.
struct EagleTargetInfo {
    std::vector<uint32_t> layers;
    uint64_t hidden = 0;
    uint64_t vocab = 0;
    bool norm_before_residual = false;
    bool norm_before_fc = false;
};

struct Geometry {
    std::optional<uint64_t> hidden;
    std::optional<uint64_t> layers;
    std::optional<uint64_t> heads;
    std::optional<uint64_t> kv_heads;
    std::optional<uint64_t> head_dim_cfg;
    std::optional<uint64_t> head_dim; // cfg head_dim or hidden/heads
};

Geometry read_geometry(const HfConfigView& cfg) {
    Geometry geom;
    geom.hidden = cfg.u64({"hidden_size", "n_embd", "dim", "model_dim", "d_model"});
    geom.layers = cfg.u64({"n_layers", "num_hidden_layers", "n_layer", "num_layers", "num_transformer_layers"});
    geom.heads = cfg.u64({"num_attention_heads", "n_head", "n_heads"});
    geom.kv_heads = cfg.u64({"num_key_value_heads", "n_kv_heads", "n_head_kv"});
    geom.head_dim_cfg = cfg.u64({"head_dim"});
    if (geom.head_dim_cfg) {
        geom.head_dim = geom.head_dim_cfg;
    } else if (geom.hidden && geom.heads && *geom.heads != 0) {
        geom.head_dim = *geom.hidden / *geom.heads;
    }
    return geom;
}

// The pinned writer is a key->value map: re-adding a key (a per-class
// override after the TextModel base emission) replaces the earlier value.
// Mirror that here so arch overrides win instead of emitting duplicates.
void erase_meta_key(ModelWireFile& file, const std::string& key) {
    file.metadata.erase(std::remove_if(file.metadata.begin(), file.metadata.end(),
                                       [&key](const auto& entry) { return entry.first == key; }),
                        file.metadata.end());
}
void meta_u32(ModelWireFile& file, const std::string& key, uint64_t value) {
    erase_meta_key(file, key);
    file.metadata.emplace_back(key, ModelWireValue::make_uint32(static_cast<uint32_t>(value)));
}
void meta_f32(ModelWireFile& file, const std::string& key, double value) {
    erase_meta_key(file, key);
    file.metadata.emplace_back(key, ModelWireValue::make_float32(static_cast<float>(value)));
}
void meta_bool(ModelWireFile& file, const std::string& key, bool value) {
    erase_meta_key(file, key);
    file.metadata.emplace_back(key, ModelWireValue::make_bool(value));
}
void meta_str(ModelWireFile& file, const std::string& key, const std::string& value) {
    erase_meta_key(file, key);
    file.metadata.emplace_back(key, ModelWireValue::make_string(value));
}
void meta_u32_array(ModelWireFile& file, const std::string& key, const std::vector<uint32_t>& values) {
    erase_meta_key(file, key);
    file.metadata.emplace_back(key, ModelWireValue::make_uint32_array(values));
}
void meta_f32_array(ModelWireFile& file, const std::string& key, const std::vector<float>& values) {
    erase_meta_key(file, key);
    file.metadata.emplace_back(key, ModelWireValue::make_float32_array(values));
}
void meta_bool_array(ModelWireFile& file, const std::string& key, const std::vector<bool>& values) {
    erase_meta_key(file, key);
    file.metadata.emplace_back(key, ModelWireValue::make_bool_array(values));
}

std::string arch_key(const std::string& arch, const char* suffix) {
    return arch + suffix;
}

// TextModel base metadata emission (pinned base.py set_gguf_parameters
// subset used by L8: scalars only when present in config). Returns false
// (with `error`) on an unsupported gating value.
// NOTE: pinned set_gguf_parameters has no attention.bias emission; that key
// is legacy llama/qwen2 only (see emit_legacy_metadata).
bool emit_generic_metadata(const ArchSpec& spec, const HfConfigView& cfg, const Geometry& geom,
                           ModelWireFile& file, std::string& error) {
    const std::string arch = spec.wire_arch;
    if (geom.layers) meta_u32(file, arch_key(arch, ".block_count"), *geom.layers);
    if (auto ctx = cfg.u64({"max_position_embeddings", "n_ctx", "n_positions", "max_length",
                            "max_sequence_length", "model_max_length"})) {
        meta_u32(file, arch_key(arch, ".context_length"), *ctx);
    }
    if (geom.hidden) meta_u32(file, arch_key(arch, ".embedding_length"), *geom.hidden);
    if (auto ffn = cfg.u64({"prefix_dense_intermediate_size", "dense_intermediate_size",
                            "intermediate_size", "n_inner", "hidden_dim"})) {
        meta_u32(file, arch_key(arch, ".feed_forward_length"), *ffn);
    }
    if (geom.heads) meta_u32(file, arch_key(arch, ".attention.head_count"), *geom.heads);
    if (geom.kv_heads) meta_u32(file, arch_key(arch, ".attention.head_count_kv"), *geom.kv_heads);
    const auto causal = cfg.boolean("is_causal");
    const auto bidir = cfg.boolean("use_bidirectional_attention");
    if ((causal && !*causal) || (bidir && *bidir)) {
        meta_bool(file, arch_key(arch, ".attention.causal"), false);
    }
    std::optional<double> rope_theta = cfg.rope_f64({"rope_theta"});
    if (!rope_theta) rope_theta = cfg.f64({"rope_theta", "rotary_emb_base", "global_rope_theta",
                                           "rope_global_theta", "rope_theta_global"});
    if (rope_theta) meta_f32(file, arch_key(arch, ".rope.freq_base"), *rope_theta);
    if (const Json* rope = cfg.rope_obj()) {
        if (const Json* swa = rope->find("sliding_attention")) {
            if (auto theta = json_f64(swa->find("rope_theta"))) {
                meta_f32(file, arch_key(arch, ".rope.freq_base_swa"), *theta);
            }
        }
    }
    if (auto eps = cfg.f64({"rms_norm_eps", "norm_eps"})) {
        meta_f32(file, arch_key(arch, ".attention.layer_norm_rms_epsilon"), *eps);
    }
    if (auto eps = cfg.f64({"layer_norm_eps", "layer_norm_epsilon", "norm_epsilon"})) {
        meta_f32(file, arch_key(arch, ".attention.layer_norm_epsilon"), *eps);
    }
    if (auto experts = cfg.u64({"num_local_experts", "num_experts", "n_routed_experts"})) {
        meta_u32(file, arch_key(arch, ".expert_count"), *experts);
    }
    if (auto used = cfg.u64({"num_experts_per_tok", "num_experts_per_token", "top_k_experts"})) {
        meta_u32(file, arch_key(arch, ".expert_used_count"), *used);
    }
    if (auto groups = cfg.u64({"n_group"})) meta_u32(file, arch_key(arch, ".expert_group_count"), *groups);
    if (auto groups = cfg.u64({"topk_group"})) meta_u32(file, arch_key(arch, ".expert_group_used_count"), *groups);
    for (const char* key : {"score_function", "scoring_func", "score_func", "moe_router_activation",
                            "moe_router_activation_func", "expert_selection_fn", "router_score_func",
                            "router_score_function"}) {
        const Json* value = cfg.find(key);
        if (value == nullptr) continue;
        std::string name;
        if (value->type == Json::Type::String) {
            name = value->str;
        } else {
            error = std::string("unsupported expert score gating value for key: ") + key;
            return false;
        }
        uint32_t gating = 0;
        if (name == "sigmoid") gating = 2;
        else if (name == "softmax") gating = 1;
        else if (name == "sqrtsoftplus") gating = 4;
        else {
            error = "unsupported expert score gating function value: " + name;
            return false;
        }
        meta_u32(file, arch_key(arch, ".expert_gating_func"), gating);
        break;
    }
    if (geom.head_dim_cfg) {
        meta_u32(file, arch_key(arch, ".attention.key_length"), *geom.head_dim_cfg);
        meta_u32(file, arch_key(arch, ".attention.value_length"), *geom.head_dim_cfg);
    }
    return true;
}

uint64_t refact_ff_dim(uint64_t n_embd) {
    const uint64_t inner_dim = 4 * n_embd;
    const uint64_t hidden_dim = static_cast<uint64_t>(2.0 * static_cast<double>(inner_dim) / 3.0);
    const uint64_t multiple = 256;
    return multiple * ((hidden_dim + multiple - 1) / multiple);
}

uint64_t openelm_make_divisible(double value, uint64_t divisor) {
    double rounded = std::max(static_cast<double>(divisor),
                              std::floor((value + static_cast<double>(divisor) / 2.0) /
                                         static_cast<double>(divisor)) * static_cast<double>(divisor));
    if (rounded < 0.9 * value) rounded += static_cast<double>(divisor);
    return static_cast<uint64_t>(rounded);
}

std::vector<uint64_t> openelm_ffn_dims(const HfConfigView& cfg) {
    std::vector<uint64_t> dims;
    const Json* mults = cfg.find("ffn_multipliers");
    auto divisor = cfg.u64({"ffn_dim_divisor"});
    auto model_dim = cfg.u64({"model_dim"});
    if (mults == nullptr || mults->type != Json::Type::Array || !divisor || !model_dim || *divisor == 0) return dims;
    for (const Json& item : mults->array) {
        auto multiplier = json_f64(&item);
        if (!multiplier) return {};
        dims.push_back(openelm_make_divisible(*multiplier * static_cast<double>(*model_dim), *divisor));
    }
    return dims;
}

// Deci per-layer head counts (pinned DeciModel._num_heads / _num_kv_heads):
// block_configs variant derives them per block; DeciLM-7B uses
// num_key_value_heads_per_layer for kv and the scalar head counts.
struct DeciLayerHeads {
    uint64_t heads = 0;
    uint64_t kv = 0;
    bool valid = false;
};

DeciLayerHeads deci_layer_heads(const HfConfigView& cfg, uint64_t bid) {
    DeciLayerHeads out;
    const uint64_t n_heads = cfg.u64({"num_attention_heads"}).value_or(0);
    out.heads = n_heads;
    out.kv = cfg.u64({"num_key_value_heads"}).value_or(n_heads);
    out.valid = n_heads != 0;
    if (const Json* per_layer = cfg.find("num_key_value_heads_per_layer");
        per_layer != nullptr && per_layer->type == Json::Type::Array && bid < per_layer->array.size()) {
        if (auto n = json_u64(&per_layer->array[static_cast<size_t>(bid)])) out.kv = *n;
        return out;
    }
    const Json* blocks = cfg.find("block_configs");
    if (blocks != nullptr && blocks->type == Json::Type::Array && bid < blocks->array.size()) {
        const Json& block = blocks->array[static_cast<size_t>(bid)];
        const Json* attn = block.find("attention");
        if (attn == nullptr || attn->type != Json::Type::Object) return out;
        const Json* group = attn->find("n_heads_in_group");
        if (group == nullptr) return out;
        if (group->type == Json::Type::Null) {
            const Json* linear = attn->find("replace_with_linear");
            const bool is_linear = linear != nullptr && linear->type == Json::Type::Bool && linear->boolean;
            out.kv = 0;
            out.heads = is_linear ? n_heads : 0;
        } else if (auto g = json_u64(group); g && *g != 0) {
            out.kv = n_heads / *g;
            out.heads = n_heads;
        }
        return out;
    }
    return out;
}

// Deci block_configs ffn dims: int(2*mult*n_embd/3) rounded up to multiple of 256
// (pinned _ffn_mult_to_intermediate_size / _find_multiple; mult None -> 0).
std::vector<uint64_t> deci_block_ffn_dims(const HfConfigView& cfg, uint64_t n_embd) {
    std::vector<uint64_t> dims;
    const Json* blocks = cfg.find("block_configs");
    if (blocks == nullptr || blocks->type != Json::Type::Array) return dims;
    for (const Json& block : blocks->array) {
        const Json* ffn = block.find("ffn");
        const Json* mult = ffn != nullptr ? ffn->find("ffn_mult") : nullptr;
        double m = 0.0;
        if (mult != nullptr && mult->type != Json::Type::Null) {
            auto v = json_f64(mult);
            if (!v) return {};
            m = *v;
        }
        uint64_t intermediate = static_cast<uint64_t>(2.0 * m * static_cast<double>(n_embd) / 3.0);
        if (intermediate % 256 != 0) intermediate += 256 - (intermediate % 256);
        dims.push_back(intermediate);
    }
    return dims;
}

std::optional<double> partial_rotary_factor(const HfConfigView& cfg) {
    if (auto v = cfg.f64({"partial_rotary_factor", "rope_pct", "rope_percent"})) return v;
    if (auto v = cfg.rope_f64({"partial_rotary_factor", "rope_pct", "rope_percent"})) return v;
    return std::nullopt;
}

// String-array config pattern, e.g. layer_types -> sliding_attention booleans.
// Returns nullopt when the key is absent or not an array of strings.
std::optional<std::vector<bool>> cfg_bool_pattern(const HfConfigView& cfg, const char* key, const char* positive) {
    const Json* arr = cfg.find(key);
    if (arr == nullptr || arr->type != Json::Type::Array) return std::nullopt;
    std::vector<bool> out;
    for (const Json& item : arr->array) {
        if (item.type != Json::Type::String) return std::nullopt;
        out.push_back(item.str == positive);
    }
    return out;
}

// Per-architecture metadata extras (pinned set_gguf_parameters overrides).
// For custom-only specs (generic_meta == false) this emits the full
// architecture-specific set. `rope_attn_factor` is the phi3 long-context
// factor computed by the caller (nullopt otherwise).
void emit_arch_metadata(const ArchSpec& spec, const HfConfigView& cfg, const Geometry& geom,
                        ModelWireFile& file, std::optional<double> rope_attn_factor,
                        const EagleTargetInfo* eagle_target = nullptr) {
    const std::string arch = spec.wire_arch;
    switch (spec.id) {
        case SpecId::Granite:
        case SpecId::GraniteSwa:
        case SpecId::GraniteMoe:
        case SpecId::GraniteMoeSwa:
        case SpecId::GraniteHybrid:
        case SpecId::Nanbeige:
        case SpecId::Arcee:
        case SpecId::InternLm3:
        case SpecId::Mixtral:
        case SpecId::Apertus:
        case SpecId::Apertus1p5:
        case SpecId::SmolLm3:
        case SpecId::LlamaEmbedNemotron: {
            if (auto vocab = cfg.u64({"vocab_size"})) meta_u32(file, arch_key(arch, ".vocab_size"), *vocab);
            std::optional<uint64_t> rope_dim;
            if (spec.id == SpecId::Granite || spec.id == SpecId::GraniteSwa ||
                spec.id == SpecId::GraniteMoe || spec.id == SpecId::GraniteMoeSwa ||
                spec.id == SpecId::GraniteHybrid) {
                if (geom.hidden && geom.heads && *geom.heads != 0) rope_dim = *geom.hidden / *geom.heads;
            } else {
                rope_dim = geom.head_dim;
            }
            if (rope_dim) meta_u32(file, arch_key(arch, ".rope.dimension_count"), *rope_dim);
            if (spec.id == SpecId::Granite || spec.id == SpecId::GraniteSwa ||
                spec.id == SpecId::GraniteMoe || spec.id == SpecId::GraniteMoeSwa ||
                spec.id == SpecId::GraniteHybrid) {
                if (auto v = cfg.f64({"attention_multiplier"})) meta_f32(file, arch_key(arch, ".attention.scale"), *v);
                if (auto v = cfg.f64({"embedding_multiplier"})) meta_f32(file, arch_key(arch, ".embedding_scale"), *v);
                if (auto v = cfg.f64({"residual_multiplier"})) meta_f32(file, arch_key(arch, ".residual_scale"), *v);
                if (auto v = cfg.f64({"logits_scaling"})) meta_f32(file, arch_key(arch, ".logit_scale"), *v);
            }
            if (spec.id == SpecId::Nanbeige) {
                meta_u32(file, arch_key(arch, ".num_loops"), cfg.u64({"num_loops"}).value_or(1));
                meta_bool(file, arch_key(arch, ".skip_loop_final_norm"),
                          cfg.boolean("skip_loop_final_norm").value_or(false));
            }
            if (spec.id == SpecId::GraniteMoe || spec.id == SpecId::GraniteMoeSwa ||
                spec.id == SpecId::GraniteHybrid) {
                if (auto v = cfg.u64({"shared_intermediate_size"})) {
                    meta_u32(file, arch_key(arch, ".expert_shared_feed_forward_length"), *v);
                    meta_u32(file, arch_key(arch, ".feed_forward_length_shexp"), *v);
                }
            }
            if (spec.id == SpecId::GraniteSwa || spec.id == SpecId::GraniteMoeSwa) {
                meta_u32(file, arch_key(arch, ".attention.sliding_window"),
                         cfg.u64({"sliding_window"}).value_or(128));
                std::vector<bool> pattern;
                const Json* layer_types = cfg.find("layer_types");
                const uint64_t blocks = geom.layers.value_or(0);
                if (layer_types != nullptr && layer_types->type == Json::Type::Array) {
                    for (const Json& item : layer_types->array) {
                        pattern.push_back(item.type == Json::Type::String && item.str == "sliding_attention");
                    }
                } else {
                    for (uint64_t i = 0; i < blocks; ++i) pattern.push_back((i % 4) != 0);
                }
                file.metadata.emplace_back(arch_key(arch, ".attention.sliding_window_pattern"),
                                           ModelWireValue::make_bool_array(pattern));
            }
            if (spec.id == SpecId::GraniteHybrid) {
                if (auto v = cfg.u64({"mamba_d_conv"})) meta_u32(file, arch_key(arch, ".ssm.conv_kernel"), *v);
                if (geom.hidden) {
                    const double expand = cfg.f64({"mamba_expand"}).value_or(2.0);
                    meta_u32(file, arch_key(arch, ".ssm.inner_size"),
                             static_cast<uint64_t>(expand * static_cast<double>(*geom.hidden)));
                }
                if (auto v = cfg.u64({"mamba_d_state"})) meta_u32(file, arch_key(arch, ".ssm.state_size"), *v);
                if (auto v = cfg.u64({"mamba_n_heads"})) meta_u32(file, arch_key(arch, ".ssm.time_step_rank"), *v);
                if (auto v = cfg.u64({"mamba_n_groups"})) meta_u32(file, arch_key(arch, ".ssm.group_count"), *v);
                const Json* layer_types = cfg.find("layer_types");
                if (layer_types == nullptr) layer_types = cfg.find("layers_block_type");
                if (layer_types != nullptr && layer_types->type == Json::Type::Array) {
                    std::vector<uint32_t> recurrent;
                    std::vector<uint32_t> kv_arr;
                    const uint64_t kv = cfg.u64({"num_key_value_heads", "n_head_kv"}).value_or(0);
                    for (const Json& item : layer_types->array) {
                        const bool is_recurrent = item.type == Json::Type::String &&
                                                  (item.str == "mamba" || item.str == "linear_attention");
                        recurrent.push_back(is_recurrent ? 1u : 0u);
                        kv_arr.push_back(is_recurrent ? 0u : static_cast<uint32_t>(kv));
                    }
                    file.metadata.emplace_back(arch_key(arch, ".attention.recurrent_layers"),
                                               ModelWireValue::make_uint32_array(recurrent));
                    meta_u32_array(file, arch_key(arch, ".attention.head_count_kv"), kv_arr);
                }
                bool is_bamba = false;
                if (const Json* a = cfg.find("architectures");
                    a != nullptr && a->type == Json::Type::Array) {
                    for (const Json& item : a->array) {
                        if (item.type == Json::Type::String && item.str == "BambaForCausalLM") is_bamba = true;
                    }
                }
                meta_bool(file, arch_key(arch, ".rope.scaling.finetuned"), is_bamba);
                if (!is_bamba && cfg.find("max_position_embeddings") == nullptr) {
                    meta_u32(file, arch_key(arch, ".context_length"), 1048576);
                }
                if (auto v = cfg.u64({"attn_rotary_emb"})) {
                    meta_u32(file, arch_key(arch, ".rope.dimension_count"), *v);
                }
            }
            if (spec.id == SpecId::Apertus1p5) {
                // Range-validated before conversion (see convert_hf_dir_to_model_wire).
                const uint64_t vocab_out = cfg.u64({"output_vocab_size"})
                                               .value_or(cfg.u64({"vocab_size"}).value_or(0));
                meta_u32(file, arch_key(arch, ".vocab_size_out"), vocab_out);
            }
            break;
        }
        case SpecId::Baichuan:
        case SpecId::Xverse: {
            meta_str(file, arch_key(arch, ".tensor_data_layout"), "Meta AI original pth");
            if (geom.hidden && geom.heads && *geom.heads != 0) {
                meta_u32(file, arch_key(arch, ".rope.dimension_count"), *geom.hidden / *geom.heads);
            }
            break;
        }
        case SpecId::Bitnet: {
            meta_str(file, arch_key(arch, ".rope.scaling.type"), "linear");
            meta_f32(file, arch_key(arch, ".rope.scaling.factor"), 1.0);
            break;
        }
        case SpecId::Exaone: {
            const double factor = partial_rotary_factor(cfg).value_or(1.0);
            if (geom.hidden && geom.heads && *geom.heads != 0) {
                meta_u32(file, arch_key(arch, ".rope.dimension_count"),
                         static_cast<uint64_t>(factor * static_cast<double>(*geom.hidden / *geom.heads)));
            }
            break;
        }
        case SpecId::Olmo2: {
            if (auto window = cfg.u64({"sliding_window"})) {
                meta_u32(file, arch_key(arch, ".attention.sliding_window"), *window);
                std::vector<bool> pattern;
                const Json* layer_types = cfg.find("layer_types");
                const uint64_t blocks = geom.layers.value_or(0);
                if (layer_types != nullptr && layer_types->type == Json::Type::Array) {
                    for (const Json& item : layer_types->array) {
                        pattern.push_back(item.type == Json::Type::String && item.str == "sliding_attention");
                    }
                } else {
                    for (uint64_t i = 0; i < blocks; ++i) pattern.push_back(((i + 1) % 4) != 0);
                }
                file.metadata.emplace_back(arch_key(arch, ".attention.sliding_window_pattern"),
                                           ModelWireValue::make_bool_array(pattern));
            }
            break;
        }
        case SpecId::Maincoder: {
            if (auto head_dim = cfg.u64({"head_dim"})) {
                meta_u32(file, arch_key(arch, ".rope.dimension_count"), *head_dim);
            }
            break;
        }
        case SpecId::Cohere: {
            if (auto v = cfg.f64({"logit_scale"})) meta_f32(file, arch_key(arch, ".logit_scale"), *v);
            break;
        }
        case SpecId::MiniCpm: {
            if (auto v = cfg.f64({"scale_emb"})) meta_f32(file, arch_key(arch, ".embedding_scale"), *v);
            if (auto depth = cfg.f64({"scale_depth"}); depth && geom.layers && *geom.layers > 0) {
                meta_f32(file, arch_key(arch, ".residual_scale"),
                         *depth / std::sqrt(static_cast<double>(*geom.layers)));
            }
            if (auto base = cfg.u64({"dim_model_base"}); base && geom.hidden && *base != 0) {
                meta_f32(file, arch_key(arch, ".logit_scale"),
                         static_cast<double>(*geom.hidden) / static_cast<double>(*base));
            }
            break;
        }
        case SpecId::Gemma:
        case SpecId::Gemma2:
        case SpecId::VaultGemma: {
            if (auto ctx = cfg.u64({"max_position_embeddings"})) meta_u32(file, arch_key(arch, ".context_length"), *ctx);
            if (geom.hidden) meta_u32(file, arch_key(arch, ".embedding_length"), *geom.hidden);
            if (geom.layers) meta_u32(file, arch_key(arch, ".block_count"), *geom.layers);
            if (auto ffn = cfg.u64({"intermediate_size"})) meta_u32(file, arch_key(arch, ".feed_forward_length"), *ffn);
            if (geom.heads) meta_u32(file, arch_key(arch, ".attention.head_count"), *geom.heads);
            if (geom.heads) meta_u32(file, arch_key(arch, ".attention.head_count_kv"), geom.kv_heads.value_or(*geom.heads));
            if (auto eps = cfg.f64({"rms_norm_eps"})) meta_f32(file, arch_key(arch, ".attention.layer_norm_rms_epsilon"), *eps);
            if (geom.head_dim) {
                meta_u32(file, arch_key(arch, ".attention.key_length"), *geom.head_dim);
                meta_u32(file, arch_key(arch, ".attention.value_length"), *geom.head_dim);
            }
            meta_bool(file, "tokenizer.ggml.add_space_prefix", false);
            if (spec.id == SpecId::Gemma2 || spec.id == SpecId::VaultGemma) {
                if (auto v = cfg.f64({"attn_logit_softcapping"})) meta_f32(file, arch_key(arch, ".attn_logit_softcapping"), *v);
                if (auto v = cfg.f64({"final_logit_softcapping"})) meta_f32(file, arch_key(arch, ".final_logit_softcapping"), *v);
                if (auto v = cfg.u64({"sliding_window"})) meta_u32(file, arch_key(arch, ".attention.sliding_window"), *v);
            }
            if (spec.id == SpecId::VaultGemma) {
                if (auto v = cfg.f64({"query_pre_attn_scalar"}); v && *v > 0.0) {
                    meta_f32(file, arch_key(arch, ".attention.scale"),
                             1.0 / std::sqrt(*v));
                }
                const Json* layer_types = cfg.find("layer_types");
                if (layer_types != nullptr && layer_types->type == Json::Type::Array) {
                    std::vector<uint32_t> pattern;
                    for (const Json& item : layer_types->array) {
                        pattern.push_back(item.type == Json::Type::String && item.str == "sliding_attention" ? 1u : 0u);
                    }
                    file.metadata.emplace_back(arch_key(arch, ".attention.sliding_window_pattern"),
                                               ModelWireValue::make_uint32_array(pattern));
                }
            }
            break;
        }
        case SpecId::Ministral3:
        case SpecId::MistralDense: {
            if (geom.layers) meta_u32(file, arch_key(arch, ".block_count"), *geom.layers);
            if (auto ctx = cfg.u64({"max_position_embeddings"})) meta_u32(file, arch_key(arch, ".context_length"), *ctx);
            if (geom.hidden) meta_u32(file, arch_key(arch, ".embedding_length"), *geom.hidden);
            if (auto ffn = cfg.u64({"intermediate_size"})) meta_u32(file, arch_key(arch, ".feed_forward_length"), *ffn);
            if (geom.heads) meta_u32(file, arch_key(arch, ".attention.head_count"), *geom.heads);
            if (geom.heads) meta_u32(file, arch_key(arch, ".attention.head_count_kv"), geom.kv_heads.value_or(*geom.heads));
            if (auto eps = cfg.f64({"rms_norm_eps"})) meta_f32(file, arch_key(arch, ".attention.layer_norm_rms_epsilon"), *eps);
            if (geom.head_dim) {
                meta_u32(file, arch_key(arch, ".attention.key_length"), *geom.head_dim);
                meta_u32(file, arch_key(arch, ".attention.value_length"), *geom.head_dim);
                meta_u32(file, arch_key(arch, ".rope.dimension_count"), *geom.head_dim);
            }
            double theta = cfg.rope_f64({"rope_theta"}).value_or(cfg.f64({"rope_theta"}).value_or(10000.0));
            meta_f32(file, arch_key(arch, ".rope.freq_base"), theta);
            if (spec.id == SpecId::Ministral3 || cfg.rope_obj() != nullptr) {
                meta_str(file, arch_key(arch, ".rope.scaling.type"), "yarn");
            }
            if (auto v = cfg.rope_f64({"factor"})) meta_f32(file, arch_key(arch, ".rope.scaling.factor"), *v);
            if (auto v = cfg.rope_u64({"original_max_position_embeddings"})) {
                meta_u32(file, arch_key(arch, ".rope.scaling.original_context_length"), *v);
            }
            if (auto v = cfg.rope_f64({"mscale_all_dim"})) meta_f32(file, arch_key(arch, ".rope.scaling.attn_factor"), *v);
            if (auto v = cfg.rope_f64({"beta_fast"})) meta_f32(file, arch_key(arch, ".rope.scaling.beta_fast"), *v);
            if (auto v = cfg.rope_f64({"beta_slow"})) meta_f32(file, arch_key(arch, ".rope.scaling.beta_slow"), *v);
            if (auto v = cfg.rope_f64({"yarn_log_multiplier"})) {
                meta_f32(file, arch_key(arch, ".rope.scaling.yarn_log_multiplier"), *v);
            }
            if (auto v = cfg.rope_f64({"llama_4_scaling_beta"})) {
                meta_f32(file, arch_key(arch, ".attention.temperature_scale"), *v);
            }
            if (auto v = cfg.u64({"sliding_window"})) meta_u32(file, arch_key(arch, ".attention.sliding_window"), *v);
            const Json* layer_types = cfg.find("layer_types");
            if (layer_types != nullptr && layer_types->type == Json::Type::Array) {
                std::vector<uint32_t> pattern;
                for (const Json& item : layer_types->array) {
                    pattern.push_back(item.type == Json::Type::String && item.str == "sliding_attention" ? 1u : 0u);
                }
                file.metadata.emplace_back(arch_key(arch, ".attention.sliding_window_pattern"),
                                           ModelWireValue::make_uint32_array(pattern));
            }
            break;
        }
        case SpecId::Gemma3: {
            if (geom.layers) meta_u32(file, arch_key(arch, ".block_count"), *geom.layers);
            meta_u32(file, arch_key(arch, ".context_length"), cfg.u64({"max_position_embeddings"}).value_or(131072));
            if (geom.hidden) meta_u32(file, arch_key(arch, ".embedding_length"), *geom.hidden);
            if (auto ffn = cfg.u64({"intermediate_size", "n_inner", "hidden_dim"})) {
                meta_u32(file, arch_key(arch, ".feed_forward_length"), *ffn);
            }
            meta_u32(file, arch_key(arch, ".attention.head_count"), geom.heads.value_or(8));
            meta_u32(file, arch_key(arch, ".attention.head_count_kv"), geom.kv_heads.value_or(4));
            meta_f32(file, arch_key(arch, ".attention.layer_norm_rms_epsilon"),
                     cfg.f64({"rms_norm_eps"}).value_or(1e-6));
            const uint64_t key_length = geom.head_dim_cfg.value_or(256);
            meta_u32(file, arch_key(arch, ".attention.key_length"), key_length);
            meta_u32(file, arch_key(arch, ".attention.value_length"), key_length);
            std::optional<double> theta = cfg.rope_f64({"rope_theta"});
            if (!theta) theta = cfg.f64({"rope_theta"});
            meta_f32(file, arch_key(arch, ".rope.freq_base"), theta.value_or(1000000.0));
            if (auto eps = cfg.f64({"layer_norm_eps", "layer_norm_epsilon", "norm_epsilon"})) {
                meta_f32(file, arch_key(arch, ".attention.layer_norm_epsilon"), *eps);
            }
            if (auto experts = cfg.u64({"num_local_experts", "num_experts", "n_routed_experts"})) {
                meta_u32(file, arch_key(arch, ".expert_count"), *experts);
            }
            if (auto v = cfg.f64({"final_logit_softcapping"}); v && *v != 0.0) {
                meta_f32(file, arch_key(arch, ".final_logit_softcapping"), *v);
            }
            const Json* pattern = cfg.find("sliding_window_pattern");
            const bool pattern_is_one = pattern != nullptr && pattern->type == Json::Type::Number && pattern->number == 1.0;
            if (!pattern_is_one) {
                if (auto v = cfg.u64({"sliding_window"})) meta_u32(file, arch_key(arch, ".attention.sliding_window"), *v);
            }
            break;
        }
        case SpecId::Phi2: {
            if (geom.layers) meta_u32(file, arch_key(arch, ".block_count"), *geom.layers);
            if (auto ctx = cfg.u64({"n_positions", "max_position_embeddings"})) {
                meta_u32(file, arch_key(arch, ".context_length"), *ctx);
            }
            if (geom.hidden) {
                meta_u32(file, arch_key(arch, ".embedding_length"), *geom.hidden);
                meta_u32(file, arch_key(arch, ".feed_forward_length"), 4 * *geom.hidden);
            }
            if (geom.heads) {
                meta_u32(file, arch_key(arch, ".attention.head_count"), *geom.heads);
                meta_u32(file, arch_key(arch, ".attention.head_count_kv"), *geom.heads);
            }
            if (auto eps = cfg.f64({"layer_norm_epsilon", "layer_norm_eps"})) {
                meta_f32(file, arch_key(arch, ".attention.layer_norm_epsilon"), *eps);
            }
            const double pct = partial_rotary_factor(cfg).value_or(1.0);
            if (geom.hidden && geom.heads && *geom.heads != 0) {
                meta_u32(file, arch_key(arch, ".rope.dimension_count"),
                         static_cast<uint64_t>(static_cast<uint64_t>(pct * static_cast<double>(*geom.hidden)) / *geom.heads));
            }
            meta_bool(file, "tokenizer.ggml.add_bos_token", false);
            break;
        }
        case SpecId::Phi3:
        case SpecId::PhiMoe: {
            if (auto ctx = cfg.u64({"n_positions", "max_position_embeddings"})) {
                meta_u32(file, arch_key(arch, ".context_length"), *ctx);
            }
            if (auto orig = cfg.rope_u64({"original_max_position_embeddings"})) {
                meta_u32(file, arch_key(arch, ".rope.scaling.original_context_length"), *orig);
            }
            if (geom.hidden) meta_u32(file, arch_key(arch, ".embedding_length"), *geom.hidden);
            if (auto ffn = cfg.u64({"intermediate_size"})) meta_u32(file, arch_key(arch, ".feed_forward_length"), *ffn);
            if (geom.layers) meta_u32(file, arch_key(arch, ".block_count"), *geom.layers);
            if (geom.heads) meta_u32(file, arch_key(arch, ".attention.head_count"), *geom.heads);
            if (auto kv = cfg.u64({"num_key_value_heads", "n_head_kv"})) {
                meta_u32(file, arch_key(arch, ".attention.head_count_kv"), *kv);
            }
            if (auto eps = cfg.f64({"rms_norm_eps"})) {
                meta_f32(file, arch_key(arch, ".attention.layer_norm_rms_epsilon"), *eps);
            }
            const double pct = cfg.rope_f64({"partial_rotary_factor"}).value_or(partial_rotary_factor(cfg).value_or(1.0));
            if (geom.hidden && geom.heads && *geom.heads != 0) {
                meta_u32(file, arch_key(arch, ".rope.dimension_count"),
                         static_cast<uint64_t>(static_cast<uint64_t>(pct * static_cast<double>(*geom.hidden)) / *geom.heads));
            }
            std::optional<double> theta = cfg.rope_f64({"rope_theta"});
            if (!theta) theta = cfg.f64({"rope_theta"});
            if (theta) meta_f32(file, arch_key(arch, ".rope.freq_base"), *theta);
            if (rope_attn_factor) meta_f32(file, arch_key(arch, ".rope.scaling.attn_factor"), *rope_attn_factor);
            meta_u32(file, arch_key(arch, ".attention.sliding_window"), cfg.u64({"sliding_window"}).value_or(0));
            if (spec.id == SpecId::PhiMoe) {
                if (auto used = cfg.u64({"num_experts_per_tok", "num_experts_per_token"})) {
                    meta_u32(file, arch_key(arch, ".expert_used_count"), *used);
                }
                if (auto count = cfg.u64({"num_local_experts", "num_experts"})) {
                    meta_u32(file, arch_key(arch, ".expert_count"), *count);
                }
            }
            break;
        }
        case SpecId::Qwen2Moe:
        case SpecId::Qwen3Moe: {
            if (auto v = cfg.u64({"moe_intermediate_size"})) {
                meta_u32(file, arch_key(arch, ".expert_feed_forward_length"), *v);
            }
            if (auto v = cfg.u64({"shared_expert_intermediate_size"})) {
                meta_u32(file, arch_key(arch, ".expert_shared_feed_forward_length"), *v);
            }
            break;
        }
        case SpecId::Olmoe: {
            if (!cfg.f64({"rms_norm_eps", "norm_eps"})) {
                meta_f32(file, arch_key(arch, ".attention.layer_norm_rms_epsilon"), 1e-5);
            }
            break;
        }
        case SpecId::StableLm: {
            if (auto ctx = cfg.u64({"max_position_embeddings"})) meta_u32(file, arch_key(arch, ".context_length"), *ctx);
            if (auto embd = cfg.u64({"hidden_size"})) meta_u32(file, arch_key(arch, ".embedding_length"), *embd);
            if (geom.layers) meta_u32(file, arch_key(arch, ".block_count"), *geom.layers);
            if (auto ffn = cfg.u64({"intermediate_size"})) meta_u32(file, arch_key(arch, ".feed_forward_length"), *ffn);
            const double factor = cfg.rope_f64({"partial_rotary_factor"}).value_or(partial_rotary_factor(cfg).value_or(1.0));
            if (auto hidden = cfg.u64({"hidden_size"}); hidden && geom.heads && *geom.heads != 0) {
                meta_u32(file, arch_key(arch, ".rope.dimension_count"),
                         static_cast<uint64_t>(factor * static_cast<double>(*hidden / *geom.heads)));
            }
            if (geom.heads) meta_u32(file, arch_key(arch, ".attention.head_count"), *geom.heads);
            if (auto kv = cfg.u64({"num_key_value_heads"})) meta_u32(file, arch_key(arch, ".attention.head_count_kv"), *kv);
            meta_bool(file, arch_key(arch, ".use_parallel_residual"),
                      cfg.boolean("use_parallel_residual").value_or(true));
            if (auto eps = cfg.f64({"layer_norm_eps", "norm_eps"})) {
                meta_f32(file, arch_key(arch, ".attention.layer_norm_epsilon"), *eps);
            }
            break;
        }
        case SpecId::GptNeoX: {
            if (auto ctx = cfg.u64({"max_position_embeddings"})) meta_u32(file, arch_key(arch, ".context_length"), *ctx);
            if (auto embd = cfg.u64({"hidden_size"})) meta_u32(file, arch_key(arch, ".embedding_length"), *embd);
            if (geom.layers) meta_u32(file, arch_key(arch, ".block_count"), *geom.layers);
            if (auto ffn = cfg.u64({"intermediate_size"})) meta_u32(file, arch_key(arch, ".feed_forward_length"), *ffn);
            const double pct = cfg.f64({"rotary_pct"}).value_or(1.0);
            if (auto hidden = cfg.u64({"hidden_size"}); hidden && geom.heads && *geom.heads != 0) {
                meta_u32(file, arch_key(arch, ".rope.dimension_count"),
                         static_cast<uint64_t>(pct * static_cast<double>(*hidden / *geom.heads)));
            }
            if (geom.heads) meta_u32(file, arch_key(arch, ".attention.head_count"), *geom.heads);
            meta_bool(file, arch_key(arch, ".use_parallel_residual"),
                      cfg.boolean("use_parallel_residual").value_or(true));
            if (auto eps = cfg.f64({"layer_norm_eps"})) {
                meta_f32(file, arch_key(arch, ".attention.layer_norm_epsilon"), *eps);
            }
            break;
        }
        case SpecId::Falcon: {
            meta_u32(file, arch_key(arch, ".context_length"), 2048);
            meta_str(file, arch_key(arch, ".tensor_data_layout"), "jploski");
            auto embd = cfg.u64({"hidden_size"});
            if (embd) {
                meta_u32(file, arch_key(arch, ".embedding_length"), *embd);
                meta_u32(file, arch_key(arch, ".feed_forward_length"), 4 * *embd);
            }
            if (geom.layers) meta_u32(file, arch_key(arch, ".block_count"), *geom.layers);
            if (geom.heads) meta_u32(file, arch_key(arch, ".attention.head_count"), *geom.heads);
            meta_u32(file, arch_key(arch, ".attention.head_count_kv"),
                     cfg.u64({"num_kv_heads", "n_head_kv"}).value_or(1));
            if (auto eps = cfg.f64({"layer_norm_epsilon"})) {
                meta_f32(file, arch_key(arch, ".attention.layer_norm_epsilon"), *eps);
            }
            break;
        }
        case SpecId::Bloom: {
            auto embd = cfg.u64({"hidden_size", "n_embed"});
            if (embd) {
                meta_u32(file, arch_key(arch, ".context_length"), cfg.u64({"seq_length"}).value_or(*embd));
                meta_u32(file, arch_key(arch, ".embedding_length"), *embd);
                meta_u32(file, arch_key(arch, ".feed_forward_length"), 4 * *embd);
            }
            if (geom.layers) meta_u32(file, arch_key(arch, ".block_count"), *geom.layers);
            if (geom.heads) {
                meta_u32(file, arch_key(arch, ".attention.head_count"), *geom.heads);
                meta_u32(file, arch_key(arch, ".attention.head_count_kv"), *geom.heads);
            }
            if (auto eps = cfg.f64({"layer_norm_epsilon"})) {
                meta_f32(file, arch_key(arch, ".attention.layer_norm_epsilon"), *eps);
            }
            break;
        }
        case SpecId::MuseSpark: {
            if (geom.layers) meta_u32(file, arch_key(arch, ".block_count"), *geom.layers);
            if (auto ctx = cfg.u64({"max_position_embeddings"})) meta_u32(file, arch_key(arch, ".context_length"), *ctx);
            if (geom.hidden) meta_u32(file, arch_key(arch, ".embedding_length"), *geom.hidden);
            if (auto ffn = cfg.u64({"moe_intermediate_size"})) meta_u32(file, arch_key(arch, ".expert_feed_forward_length"), *ffn);
            if (auto ffn = cfg.u64({"intermediate_size"})) meta_u32(file, arch_key(arch, ".feed_forward_length"), *ffn);
            if (geom.heads) meta_u32(file, arch_key(arch, ".attention.head_count"), *geom.heads);
            if (geom.heads) meta_u32(file, arch_key(arch, ".attention.head_count_kv"), geom.kv_heads.value_or(*geom.heads));
            if (auto eps = cfg.f64({"rms_norm_eps"})) meta_f32(file, arch_key(arch, ".attention.layer_norm_rms_epsilon"), *eps);
            if (auto eps = cfg.f64({"post_norm_eps"})) meta_f32(file, arch_key(arch, ".post_norm_epsilon"), *eps);
            if (geom.head_dim) {
                meta_u32(file, arch_key(arch, ".attention.key_length"), *geom.head_dim);
                meta_u32(file, arch_key(arch, ".attention.value_length"), *geom.head_dim);
                const double partial = cfg.rope_f64({"partial_rotary_factor"}).value_or(1.0);
                meta_u32(file, arch_key(arch, ".rope.dimension_count"),
                         static_cast<uint64_t>(static_cast<double>(*geom.head_dim) * partial));
            }
            const double theta = cfg.rope_f64({"rope_theta"}).value_or(cfg.f64({"rope_theta"}).value_or(10000.0));
            meta_f32(file, arch_key(arch, ".rope.freq_base"), theta);
            meta_f32(file, arch_key(arch, ".rope.freq_base_swa"), theta);
            if (auto v = cfg.f64({"output_multiplier"})) meta_f32(file, arch_key(arch, ".logit_scale"), *v);
            if (auto v = cfg.f64({"final_logit_softcapping"})) meta_f32(file, arch_key(arch, ".final_logit_softcapping"), *v);
            if (auto v = cfg.u64({"sliding_window"})) meta_u32(file, arch_key(arch, ".attention.sliding_window"), *v);
            const Json* layer_types = cfg.find("layer_types");
            if (layer_types != nullptr && layer_types->type == Json::Type::Array) {
                std::vector<uint32_t> pattern;
                for (const Json& item : layer_types->array) {
                    pattern.push_back(item.type == Json::Type::String && item.str == "sliding_attention" ? 1u : 0u);
                }
                file.metadata.emplace_back(arch_key(arch, ".attention.sliding_window_pattern"),
                                           ModelWireValue::make_uint32_array(pattern));
            }
            if (auto v = cfg.u64({"moe_hidden_size"})) meta_u32(file, arch_key(arch, ".moe_latent_size"), *v);
            if (auto v = cfg.f64({"routed_scaling_factor"})) meta_f32(file, arch_key(arch, ".expert_weights_scale"), *v);
            meta_bool(file, arch_key(arch, ".expert_weights_norm"), true);
            meta_u32(file, arch_key(arch, ".expert_gating_func"), 2);
            if (auto v = cfg.u64({"num_local_experts", "num_experts"})) meta_u32(file, arch_key(arch, ".expert_count"), *v);
            if (auto v = cfg.u64({"num_experts_per_tok"})) meta_u32(file, arch_key(arch, ".expert_used_count"), *v);
            break;
        }
        case SpecId::BioGpt: {
            if (cfg.boolean("scale_embedding").value_or(false) && geom.hidden) {
                meta_f32(file, arch_key(arch, ".embedding_scale"),
                         std::sqrt(static_cast<double>(*geom.hidden)));
            }
            break;
        }
        case SpecId::Gpt2: {
            if (geom.layers) meta_u32(file, arch_key(arch, ".block_count"), *geom.layers);
            if (auto ctx = cfg.u64({"n_ctx"})) meta_u32(file, arch_key(arch, ".context_length"), *ctx);
            if (auto embd = cfg.u64({"n_embd"})) {
                meta_u32(file, arch_key(arch, ".embedding_length"), *embd);
                meta_u32(file, arch_key(arch, ".feed_forward_length"), 4 * *embd);
            }
            if (auto heads = cfg.u64({"n_head"})) meta_u32(file, arch_key(arch, ".attention.head_count"), *heads);
            if (auto eps = cfg.f64({"layer_norm_epsilon"})) {
                meta_f32(file, arch_key(arch, ".attention.layer_norm_epsilon"), *eps);
            }
            break;
        }
        case SpecId::Refact: {
            auto embd = cfg.u64({"n_embd"});
            if (auto ctx = cfg.u64({"n_positions"})) meta_u32(file, arch_key(arch, ".context_length"), *ctx);
            if (embd) {
                meta_u32(file, arch_key(arch, ".embedding_length"), *embd);
                meta_u32(file, arch_key(arch, ".feed_forward_length"), refact_ff_dim(*embd));
            }
            if (geom.layers) meta_u32(file, arch_key(arch, ".block_count"), *geom.layers);
            if (auto heads = cfg.u64({"n_head"})) meta_u32(file, arch_key(arch, ".attention.head_count"), *heads);
            meta_u32(file, arch_key(arch, ".attention.head_count_kv"), 1);
            if (auto eps = cfg.f64({"layer_norm_epsilon"})) {
                meta_f32(file, arch_key(arch, ".attention.layer_norm_rms_epsilon"), *eps);
            }
            break;
        }
        case SpecId::Mpt: {
            if (auto ctx = cfg.u64({"max_seq_len"})) meta_u32(file, arch_key(arch, ".context_length"), *ctx);
            auto embd = cfg.u64({"d_model"});
            if (embd) {
                meta_u32(file, arch_key(arch, ".embedding_length"), *embd);
                meta_u32(file, arch_key(arch, ".feed_forward_length"), 4 * *embd);
            }
            if (geom.layers) meta_u32(file, arch_key(arch, ".block_count"), *geom.layers);
            if (auto heads = cfg.u64({"n_heads"})) meta_u32(file, arch_key(arch, ".attention.head_count"), *heads);
            const Json* attn_cfg = cfg.find("attn_config");
            if (attn_cfg != nullptr && attn_cfg->type == Json::Type::Object) {
                if (auto kv = json_u64(attn_cfg->find("kv_n_heads"))) {
                    meta_u32(file, arch_key(arch, ".attention.head_count_kv"), *kv);
                }
                if (auto clamp = json_f64(attn_cfg->find("clip_qkv"))) {
                    meta_f32(file, arch_key(arch, ".attention.clamp_kqv"), *clamp);
                }
                const Json* alibi = attn_cfg->find("alibi");
                const bool use_alibi = alibi != nullptr && alibi->type == Json::Type::Bool && alibi->boolean;
                meta_f32(file, arch_key(arch, ".attention.max_alibi_bias"),
                         use_alibi ? json_f64(attn_cfg->find("alibi_bias_max")).value_or(0.0) : 0.0);
            }
            meta_f32(file, arch_key(arch, ".attention.layer_norm_epsilon"), 1e-5);
            break;
        }
        case SpecId::OpenElm: {
            if (geom.layers) meta_u32(file, arch_key(arch, ".block_count"), *geom.layers);
            if (auto ctx = cfg.u64({"max_context_length"})) meta_u32(file, arch_key(arch, ".context_length"), *ctx);
            if (auto embd = cfg.u64({"model_dim"})) meta_u32(file, arch_key(arch, ".embedding_length"), *embd);
            const std::vector<uint64_t> ff_dims = openelm_ffn_dims(cfg);
            if (!ff_dims.empty()) {
                std::vector<uint32_t> values(ff_dims.begin(), ff_dims.end());
                file.metadata.emplace_back(arch_key(arch, ".feed_forward_length"),
                                           ModelWireValue::make_uint32_array(values));
            }
            auto heads_array = [&](const char* key, const char* suffix) {
                const Json* arr = cfg.find(key);
                if (arr == nullptr || arr->type != Json::Type::Array || arr->array.empty()) return;
                std::vector<uint32_t> values;
                for (const Json& item : arr->array) {
                    auto v = json_u64(&item);
                    if (!v) return;
                    values.push_back(static_cast<uint32_t>(*v));
                }
                file.metadata.emplace_back(arch_key(arch, suffix), ModelWireValue::make_uint32_array(values));
            };
            heads_array("num_query_heads", ".attention.head_count");
            heads_array("num_kv_heads", ".attention.head_count_kv");
            if (auto theta = cfg.f64({"rope_freq_constant"})) {
                meta_f32(file, arch_key(arch, ".rope.freq_base"), *theta);
            }
            meta_f32(file, arch_key(arch, ".attention.layer_norm_rms_epsilon"), 1e-6);
            if (auto head_dim = cfg.u64({"head_dim"})) {
                meta_u32(file, arch_key(arch, ".rope.dimension_count"), *head_dim);
                meta_u32(file, arch_key(arch, ".attention.key_length"), *head_dim);
                meta_u32(file, arch_key(arch, ".attention.value_length"), *head_dim);
            }
            break;
        }
        case SpecId::Orion: {
            meta_str(file, arch_key(arch, ".tensor_data_layout"), "Meta AI original pth");
            if (auto ctx = cfg.u64({"max_sequence_length", "max_position_embeddings", "model_max_length"})) {
                meta_u32(file, arch_key(arch, ".context_length"), *ctx);
            }
            if (auto embd = cfg.u64({"hidden_size"})) meta_u32(file, arch_key(arch, ".embedding_length"), *embd);
            if (geom.layers) meta_u32(file, arch_key(arch, ".block_count"), *geom.layers);
            if (auto ffn = cfg.u64({"intermediate_size"})) meta_u32(file, arch_key(arch, ".feed_forward_length"), *ffn);
            if (auto heads = cfg.u64({"num_attention_heads"})) {
                meta_u32(file, arch_key(arch, ".attention.head_count"), *heads);
                meta_u32(file, arch_key(arch, ".attention.head_count_kv"),
                         cfg.u64({"num_key_value_heads"}).value_or(*heads));
            }
            if (auto eps = cfg.f64({"rms_norm_eps"})) {
                meta_f32(file, arch_key(arch, ".attention.layer_norm_epsilon"), *eps);
            }
            break;
        }
        case SpecId::Afmoe: {
            if (auto vocab = cfg.u64({"vocab_size"})) meta_u32(file, arch_key(arch, ".vocab_size"), *vocab);
            if (geom.head_dim) meta_u32(file, arch_key(arch, ".rope.dimension_count"), *geom.head_dim);
            if (auto v = cfg.u64({"num_shared_experts"})) meta_u32(file, arch_key(arch, ".expert_shared_count"), *v);
            if (auto v = cfg.u64({"moe_intermediate_size"})) meta_u32(file, arch_key(arch, ".expert_feed_forward_length"), *v);
            if (auto v = cfg.u64({"num_dense_layers"})) meta_u32(file, arch_key(arch, ".leading_dense_block_count"), *v);
            if (auto v = cfg.boolean("route_norm")) meta_bool(file, arch_key(arch, ".expert_weights_norm"), *v);
            if (auto v = cfg.f64({"route_scale"})) meta_f32(file, arch_key(arch, ".expert_weights_scale"), *v);
            if (auto v = cfg.u64({"sliding_window"})) meta_u32(file, arch_key(arch, ".attention.sliding_window"), *v);
            break;
        }
        case SpecId::Kolibri1: {
            if (auto vocab = cfg.u64({"vocab_size"})) meta_u32(file, arch_key(arch, ".vocab_size"), *vocab);
            if (geom.head_dim) meta_u32(file, arch_key(arch, ".rope.dimension_count"), *geom.head_dim);
            // __init__ aliases: num_shared_experts=1, route_norm=norm_topk_prob,
            // intermediate_size=moe_intermediate_size.
            meta_u32(file, arch_key(arch, ".expert_shared_count"), 1);
            if (auto v = cfg.u64({"moe_intermediate_size"})) meta_u32(file, arch_key(arch, ".expert_feed_forward_length"), *v);
            if (auto v = cfg.u64({"shared_expert_intermediate_size"})) {
                meta_u32(file, arch_key(arch, ".expert_shared_feed_forward_length"), *v);
            }
            if (auto v = cfg.u64({"num_dense_layers"})) meta_u32(file, arch_key(arch, ".leading_dense_block_count"), *v);
            if (auto v = cfg.boolean("norm_topk_prob")) meta_bool(file, arch_key(arch, ".expert_weights_norm"), *v);
            if (auto v = cfg.f64({"route_scale"})) meta_f32(file, arch_key(arch, ".expert_weights_scale"), *v);
            if (auto v = cfg.u64({"sliding_window"})) meta_u32(file, arch_key(arch, ".attention.sliding_window"), *v);
            if (auto pattern = cfg_bool_pattern(cfg, "layer_types", "sliding_attention")) {
                file.metadata.emplace_back(arch_key(arch, ".attention.sliding_window_pattern"),
                                           ModelWireValue::make_bool_array(*pattern));
            }
            meta_u32(file, arch_key(arch, ".expert_gating_func"), 2); // SIGMOID
            if (!cfg.u64({"intermediate_size", "dense_intermediate_size", "n_inner", "hidden_dim"})) {
                if (auto v = cfg.u64({"moe_intermediate_size"})) {
                    meta_u32(file, arch_key(arch, ".feed_forward_length"), *v);
                }
            }
            break;
        }
        case SpecId::CodeShell: {
            if (auto ctx = cfg.u64({"n_positions"})) meta_u32(file, arch_key(arch, ".context_length"), *ctx);
            if (geom.hidden) {
                meta_u32(file, arch_key(arch, ".embedding_length"), *geom.hidden);
                meta_u32(file, arch_key(arch, ".feed_forward_length"), 4 * *geom.hidden);
            }
            if (geom.layers) meta_u32(file, arch_key(arch, ".block_count"), *geom.layers);
            if (geom.heads) meta_u32(file, arch_key(arch, ".attention.head_count"), *geom.heads);
            if (auto kv = cfg.u64({"num_query_groups"})) meta_u32(file, arch_key(arch, ".attention.head_count_kv"), *kv);
            if (auto eps = cfg.f64({"layer_norm_epsilon"})) {
                meta_f32(file, arch_key(arch, ".attention.layer_norm_epsilon"), *eps);
            }
            meta_f32(file, arch_key(arch, ".rope.freq_base"), 10000.0);
            meta_str(file, arch_key(arch, ".rope.scaling.type"), "linear");
            meta_f32(file, arch_key(arch, ".rope.scaling.factor"), 1.0);
            break;
        }
        case SpecId::StarCoder: {
            if (auto ctx = cfg.u64({"n_positions"})) meta_u32(file, arch_key(arch, ".context_length"), *ctx);
            if (geom.hidden) {
                meta_u32(file, arch_key(arch, ".embedding_length"), *geom.hidden);
                meta_u32(file, arch_key(arch, ".feed_forward_length"), 4 * *geom.hidden);
            }
            if (geom.layers) meta_u32(file, arch_key(arch, ".block_count"), *geom.layers);
            if (geom.heads) meta_u32(file, arch_key(arch, ".attention.head_count"), *geom.heads);
            meta_u32(file, arch_key(arch, ".attention.head_count_kv"), 1);
            if (auto eps = cfg.f64({"layer_norm_epsilon"})) {
                meta_f32(file, arch_key(arch, ".attention.layer_norm_epsilon"), *eps);
            }
            break;
        }
        case SpecId::Dream: {
            const auto causal = cfg.boolean("is_causal");
            if (!(causal && !*causal)) meta_bool(file, arch_key(arch, ".attention.causal"), false);
            if (auto mask = cfg.u64({"mask_token_id"})) {
                file.metadata.emplace_back("tokenizer.ggml.mask_token_id",
                                           ModelWireValue::make_uint32(static_cast<uint32_t>(*mask)));
            }
            break;
        }
        case SpecId::Dots1: {
            if (auto v = cfg.u64({"moe_intermediate_size"})) meta_u32(file, arch_key(arch, ".expert_feed_forward_length"), *v);
            if (auto v = cfg.u64({"shared_expert_intermediate_size"})) {
                meta_u32(file, arch_key(arch, ".expert_shared_feed_forward_length"), *v);
            }
            if (auto v = cfg.u64({"first_k_dense_replace"})) meta_u32(file, arch_key(arch, ".leading_dense_block_count"), *v);
            if (auto v = cfg.u64({"n_shared_experts"})) meta_u32(file, arch_key(arch, ".expert_shared_count"), *v);
            if (auto v = cfg.f64({"routed_scaling_factor"})) meta_f32(file, arch_key(arch, ".expert_weights_scale"), *v);
            if (auto v = cfg.boolean("norm_topk_prob")) meta_bool(file, arch_key(arch, ".expert_weights_norm"), *v);
            break;
        }
        case SpecId::Maple: {
            if (auto vocab = cfg.u64({"vocab_size"})) meta_u32(file, arch_key(arch, ".vocab_size"), *vocab);
            if (geom.head_dim) {
                const double factor = cfg.rope_f64({"partial_rotary_factor"}).value_or(1.0);
                meta_u32(file, arch_key(arch, ".rope.dimension_count"),
                         static_cast<uint64_t>(factor * static_cast<double>(*geom.head_dim)));
            }
            if (auto v = cfg.u64({"sliding_window"})) meta_u32(file, arch_key(arch, ".attention.sliding_window"), *v);
            if (auto pattern = cfg_bool_pattern(cfg, "layer_types", "sliding_attention")) {
                file.metadata.emplace_back(arch_key(arch, ".attention.sliding_window_pattern"),
                                           ModelWireValue::make_bool_array(*pattern));
            }
            if (auto v = cfg.u64({"moe_intermediate_size"})) meta_u32(file, arch_key(arch, ".expert_feed_forward_length"), *v);
            file.metadata.emplace_back(arch_key(arch, ".swiglu_clamp_exp"),
                                       ModelWireValue::make_float32_array(
                                           std::vector<float>(static_cast<size_t>(geom.layers.value_or(0)), 7.0f)));
            break;
        }
        case SpecId::Flint: {
            if (auto v = cfg.u64({"moe_intermediate_size"})) meta_u32(file, arch_key(arch, ".expert_feed_forward_length"), *v);
            if (auto v = cfg.u64({"shared_expert_intermediate_size"})) {
                meta_u32(file, arch_key(arch, ".expert_shared_feed_forward_length"), *v);
            }
            // mlp_only_layers and intermediate sizes validated before conversion.
            const Json* dense = cfg.find("mlp_only_layers");
            if (dense != nullptr && dense->type == Json::Type::Array) {
                meta_u32(file, arch_key(arch, ".leading_dense_block_count"), dense->array.size());
            }
            const auto shared_ff = cfg.u64({"shared_expert_intermediate_size"});
            const auto moe_ff = cfg.u64({"moe_intermediate_size"});
            if (shared_ff && moe_ff && *moe_ff != 0) {
                meta_u32(file, arch_key(arch, ".expert_shared_count"), *shared_ff / *moe_ff);
            }
            if (auto v = cfg.boolean("norm_topk_prob")) meta_bool(file, arch_key(arch, ".expert_weights_norm"), *v);
            meta_f32(file, arch_key(arch, ".expert_weights_scale"), 1.0);
            if (auto v = cfg.u64({"sliding_window"})) meta_u32(file, arch_key(arch, ".attention.sliding_window"), *v);
            if (auto pattern = cfg_bool_pattern(cfg, "layer_types", "sliding_attention")) {
                file.metadata.emplace_back(arch_key(arch, ".attention.sliding_window_pattern"),
                                           ModelWireValue::make_bool_array(*pattern));
            }
            const Json* no_rope = cfg.find("no_rope_layer_indices");
            if (no_rope != nullptr && no_rope->type == Json::Type::Array) {
                std::vector<bool> pattern(static_cast<size_t>(geom.layers.value_or(0)), true);
                for (const Json& item : no_rope->array) {
                    if (auto idx = json_u64(&item); idx && *idx < pattern.size()) {
                        pattern[static_cast<size_t>(*idx)] = false;
                    }
                }
                file.metadata.emplace_back(arch_key(arch, ".attention.rope_pattern"),
                                           ModelWireValue::make_bool_array(pattern));
            }
            break;
        }
        case SpecId::DomynEdge: {
            if (auto vocab = cfg.u64({"vocab_size"})) meta_u32(file, arch_key(arch, ".vocab_size"), *vocab);
            // position_layers/window geometry validated before conversion.
            if (auto pattern = cfg_bool_pattern(cfg, "position_layers", "rope")) {
                file.metadata.emplace_back(arch_key(arch, ".attention.rope_pattern"),
                                           ModelWireValue::make_bool_array(*pattern));
                file.metadata.emplace_back(arch_key(arch, ".attention.sliding_window_pattern"),
                                           ModelWireValue::make_bool_array(*pattern));
            }
            std::optional<uint64_t> swa_window = cfg.u64({"sliding_window"});
            if (!swa_window) {
                const Json* sizes = cfg.find("window_sizes");
                const Json* layers_cfg = cfg.find("position_layers");
                if (sizes != nullptr && sizes->type == Json::Type::Array &&
                    layers_cfg != nullptr && layers_cfg->type == Json::Type::Array) {
                    const size_t count = std::min(sizes->array.size(), layers_cfg->array.size());
                    for (size_t i = 0; i < count; ++i) {
                        if (layers_cfg->array[i].type == Json::Type::String &&
                            layers_cfg->array[i].str == "rope" &&
                            sizes->array[i].type == Json::Type::Array && !sizes->array[i].array.empty()) {
                            const auto left = json_u64(&sizes->array[i].array[0]);
                            if (left && *left > 0) swa_window = *left + 1;
                            break;
                        }
                    }
                }
            }
            if (swa_window) meta_u32(file, arch_key(arch, ".attention.sliding_window"), *swa_window);
            const Json* head_sizes = cfg.find("head_sizes");
            const Json* position_layers = cfg.find("position_layers");
            if (head_sizes != nullptr && head_sizes->type == Json::Type::Array &&
                position_layers != nullptr && position_layers->type == Json::Type::Array) {
                std::optional<uint64_t> full_dim;
                std::optional<uint64_t> swa_dim;
                const size_t count = std::min(head_sizes->array.size(), position_layers->array.size());
                for (size_t i = 0; i < count; ++i) {
                    const auto dim = json_u64(&head_sizes->array[i]);
                    if (!dim) continue;
                    if (position_layers->array[i].type == Json::Type::String &&
                        position_layers->array[i].str == "nope") full_dim = dim;
                    if (position_layers->array[i].type == Json::Type::String &&
                        position_layers->array[i].str == "rope") swa_dim = dim;
                }
                if (full_dim) {
                    meta_u32(file, arch_key(arch, ".attention.key_length"), *full_dim);
                    meta_u32(file, arch_key(arch, ".attention.value_length"), *full_dim);
                }
                if (swa_dim) {
                    meta_u32(file, arch_key(arch, ".attention.key_length_swa"), *swa_dim);
                    meta_u32(file, arch_key(arch, ".attention.value_length_swa"), *swa_dim);
                    meta_u32(file, arch_key(arch, ".rope.dimension_count_swa"), *swa_dim);
                }
            }
            break;
        }
        case SpecId::PanguEmbed: {
            if (auto vocab = cfg.u64({"vocab_size"})) meta_u32(file, arch_key(arch, ".vocab_size"), *vocab);
            std::optional<uint64_t> rope_dim = cfg.u64({"head_dim"});
            if (!rope_dim && geom.hidden && geom.heads && *geom.heads != 0) {
                rope_dim = *geom.hidden / *geom.heads;
            }
            if (rope_dim) {
                meta_u32(file, arch_key(arch, ".rope.dimension_count"), *rope_dim);
                if (!cfg.u64({"head_dim"})) {
                    meta_u32(file, arch_key(arch, ".attention.key_length"), *rope_dim);
                    meta_u32(file, arch_key(arch, ".attention.value_length"), *rope_dim);
                }
            }
            break;
        }
        case SpecId::Olmo: {
            meta_f32(file, arch_key(arch, ".attention.layer_norm_epsilon"), 1e-5);
            if (auto v = cfg.f64({"clip_qkv"})) meta_f32(file, arch_key(arch, ".attention.clamp_kqv"), *v);
            break;
        }
        case SpecId::Llada: {
            if (auto v = cfg.u64({"vocab_size"})) meta_u32(file, arch_key(arch, ".vocab_size"), *v);
            if (geom.head_dim) meta_u32(file, arch_key(arch, ".rope.dimension_count"), *geom.head_dim);
            // Pinned LLaDAModel overrides the base emission with config
            // fallbacks (max_sequence_length/d_model/mlp_hidden_size).
            meta_u32(file, arch_key(arch, ".context_length"),
                     cfg.u64({"max_sequence_length"}).value_or(4096));
            meta_u32(file, arch_key(arch, ".embedding_length"),
                     cfg.u64({"d_model"}).value_or(4096));
            meta_u32(file, arch_key(arch, ".feed_forward_length"),
                     cfg.u64({"mlp_hidden_size"}).value_or(12288));
            meta_bool(file, arch_key(arch, ".attention.causal"), false);
            meta_bool(file, "diffusion.shift_logits", false);
            meta_bool(file, "tokenizer.ggml.add_bos_token", true);
            break;
        }
        case SpecId::LladaMoe: {
            if (auto v = cfg.u64({"expert_intermediate_size"})) {
                meta_u32(file, arch_key(arch, ".expert_feed_forward_length"), *v);
            }
            meta_u32(file, "tokenizer.ggml.mask_token_id", 156895);
            meta_bool(file, arch_key(arch, ".attention.causal"), false);
            meta_bool(file, "diffusion.shift_logits", false);
            break;
        }
        case SpecId::SmallThinker: {
            if (auto v = cfg.u64({"moe_num_primary_experts"})) {
                meta_u32(file, arch_key(arch, ".expert_count"), *v);
            }
            if (auto v = cfg.u64({"moe_num_active_primary_experts"})) {
                meta_u32(file, arch_key(arch, ".expert_used_count"), *v);
            }
            if (auto v = cfg.u64({"moe_ffn_hidden_size"})) {
                meta_u32(file, arch_key(arch, ".expert_feed_forward_length"), *v);
                meta_u32(file, arch_key(arch, ".feed_forward_length"), *v);
            }
            meta_u32(file, arch_key(arch, ".expert_gating_func"),
                     cfg.boolean("moe_primary_router_apply_softmax").value_or(false) ? 1 : 2);
            const Json* layout = cfg.find("sliding_window_layout");
            bool any_nonzero = false;
            if (layout != nullptr && layout->type == Json::Type::Array) {
                for (const Json& item : layout->array) {
                    if (auto n = json_f64(&item); n && *n != 0.0) any_nonzero = true;
                }
            }
            if (any_nonzero) {
                if (auto v = cfg.u64({"sliding_window_size"})) {
                    meta_u32(file, arch_key(arch, ".attention.sliding_window"), *v);
                }
            }
            break;
        }
        case SpecId::Mellum: {
            if (auto v = cfg.u64({"moe_intermediate_size"})) {
                meta_u32(file, arch_key(arch, ".expert_feed_forward_length"), *v);
            }
            const uint64_t n_nextn = cfg.u64({"num_nextn_predict_layers", "num_mtp_layers"}).value_or(0);
            const bool use_swa = cfg.boolean("use_sliding_window").value_or(true);
            if (use_swa) {
                if (auto window = cfg.u64({"sliding_window"})) {
                    meta_u32(file, arch_key(arch, ".attention.sliding_window"), *window);
                    if (auto pattern = cfg_bool_pattern(cfg, "layer_types", "sliding_attention")) {
                        std::vector<bool> full = *pattern;
                        if (n_nextn > 0) {
                            if (auto mtp_pattern = cfg_bool_pattern(cfg, "mtp_layer_types", "sliding_attention")) {
                                full.insert(full.end(), mtp_pattern->begin(), mtp_pattern->end());
                            } else {
                                for (uint64_t i = 0; i < n_nextn; ++i) full.push_back(true);
                            }
                        }
                        meta_bool_array(file, arch_key(arch, ".attention.sliding_window_pattern"), full);
                    }
                }
            }
            if (auto v = cfg.boolean("norm_topk_prob")) {
                meta_bool(file, arch_key(arch, ".expert_weights_norm"), *v);
            }
            if (n_nextn > 0) {
                meta_u32(file, arch_key(arch, ".nextn_predict_layers"), n_nextn);
                if (geom.layers) {
                    meta_u32(file, arch_key(arch, ".block_count"), *geom.layers + n_nextn);
                }
            }
            break;
        }
        case SpecId::GroveMoe: {
            if (auto v = cfg.u64({"moe_intermediate_size"})) {
                meta_u32(file, arch_key(arch, ".expert_feed_forward_length"), *v);
            }
            meta_u32(file, arch_key(arch, ".expert_chunk_feed_forward_length"),
                     cfg.u64({"head_dim"}).value_or(128));
            meta_u32(file, arch_key(arch, ".experts_per_group"), 2);
            meta_f32(file, arch_key(arch, ".expert_group_scale"), 0.05);
            break;
        }
        case SpecId::K2Horizon: {
            meta_u32(file, arch_key(arch, ".attention.group_norm_groups"),
                     cfg.u64({"layernorm_num_groups"}).value_or(1));
            if (auto v = cfg.u64({"rope_head_dim"})) {
                meta_u32(file, arch_key(arch, ".rope.dimension_count"), *v);
            }
            if (cfg.u64({"num_experts"}).value_or(0) > 0) {
                const uint64_t ff_exp = cfg.u64({"moe_intermediate_size"}).value_or(0);
                if (ff_exp != 0) meta_u32(file, arch_key(arch, ".expert_feed_forward_length"), ff_exp);
                uint64_t n_dense = 0;
                if (auto explicit_dense = cfg.u64({"num_dense_layers"})) {
                    n_dense = *explicit_dense;
                } else if (const Json* only = cfg.find("mlp_only_layers");
                           only != nullptr && only->type == Json::Type::Array) {
                    std::set<uint64_t> only_set;
                    for (const Json& item : only->array) {
                        if (auto n = json_u64(&item)) only_set.insert(*n);
                    }
                    while (only_set.count(n_dense) != 0) ++n_dense;
                }
                meta_u32(file, arch_key(arch, ".leading_dense_block_count"), n_dense);
                meta_u32(file, arch_key(arch, ".moe_every_n_layers"),
                         cfg.u64({"decoder_sparse_step"}).value_or(1));
                const uint64_t n_shared = cfg.u64({"num_shared_experts"}).value_or(0);
                meta_u32(file, arch_key(arch, ".expert_shared_count"), n_shared);
                meta_bool(file, arch_key(arch, ".expert_weights_norm"),
                          cfg.boolean("norm_topk_prob").value_or(false));
                if (n_shared > 0 && ff_exp != 0) {
                    meta_u32(file, arch_key(arch, ".expert_shared_feed_forward_length"), ff_exp * n_shared);
                }
                if (auto v = cfg.f64({"router_scaling_factor"})) {
                    meta_f32(file, arch_key(arch, ".expert_weights_scale"), *v);
                }
            }
            const uint64_t mova = cfg.u64({"mova_num_experts"}).value_or(0);
            const uint64_t mova_used = cfg.u64({"mova_num_experts_per_tok"}).value_or(0);
            if (mova > 0 && mova_used > 0) {
                meta_u32(file, arch_key(arch, ".attention.value_expert_count"), mova);
                meta_u32(file, arch_key(arch, ".attention.value_expert_used_count"), mova_used);
            }
            break;
        }
        case SpecId::Laguna: {
            if (auto v = cfg.u64({"vocab_size"})) meta_u32(file, arch_key(arch, ".vocab_size"), *v);
            const uint64_t layers = geom.layers.value_or(0);
            std::vector<uint32_t> heads_per_layer;
            if (const Json* arr = cfg.find("num_attention_heads_per_layer");
                arr != nullptr && arr->type == Json::Type::Array && arr->array.size() == layers) {
                for (const Json& item : arr->array) {
                    auto n = json_u64(&item);
                    heads_per_layer.push_back(n ? static_cast<uint32_t>(*n) : 0);
                }
            } else {
                heads_per_layer.assign(static_cast<size_t>(layers),
                                       static_cast<uint32_t>(geom.heads.value_or(0)));
            }
            if (!heads_per_layer.empty()) {
                meta_u32_array(file, arch_key(arch, ".attention.head_count"), heads_per_layer);
            }
            if (auto v = cfg.u64({"moe_intermediate_size"})) {
                meta_u32(file, arch_key(arch, ".expert_feed_forward_length"), *v);
            }
            if (auto v = cfg.u64({"shared_expert_intermediate_size"})) {
                meta_u32(file, arch_key(arch, ".expert_shared_feed_forward_length"), *v);
            }
            meta_bool(file, arch_key(arch, ".expert_weights_norm"), true);
            if (auto v = cfg.f64({"moe_routed_scaling_factor"})) {
                meta_f32(file, arch_key(arch, ".expert_weights_scale"), *v);
            }
            meta_u32(file, arch_key(arch, ".expert_gating_func"), 2); // SIGMOID
            if (const Json* types = cfg.find("mlp_layer_types");
                types != nullptr && types->type == Json::Type::Array) {
                uint32_t leading = 0;
                for (const Json& item : types->array) {
                    if (item.type == Json::Type::String && item.str == "dense") ++leading;
                    else break;
                }
                meta_u32(file, arch_key(arch, ".leading_dense_block_count"), leading);
            }
            const uint64_t head_dim = geom.head_dim.value_or(0);
            if (head_dim != 0) {
                const double full_factor = cfg.rope_f64({"partial_rotary_factor"}).value_or(1.0);
                meta_u32(file, arch_key(arch, ".rope.dimension_count"),
                         static_cast<uint64_t>(static_cast<double>(head_dim) * full_factor));
                const Json* rope = cfg.rope_obj();
                if (rope != nullptr && rope->type == Json::Type::Object) {
                    if (const Json* swa = rope->find("sliding_attention");
                        swa != nullptr && swa->type == Json::Type::Object) {
                        const double swa_factor = json_f64(swa->find("partial_rotary_factor")).value_or(1.0);
                        meta_u32(file, arch_key(arch, ".rope.dimension_count_swa"),
                                 static_cast<uint64_t>(static_cast<double>(head_dim) * swa_factor));
                    }
                }
            }
            if (auto v = cfg.u64({"sliding_window"}); v && *v > 0) {
                meta_u32(file, arch_key(arch, ".attention.sliding_window"), *v);
            }
            break;
        }
        case SpecId::BailingMoe: {
            if (geom.head_dim) meta_u32(file, arch_key(arch, ".rope.dimension_count"), *geom.head_dim);
            if (auto v = cfg.u64({"first_k_dense_replace"})) {
                meta_u32(file, arch_key(arch, ".leading_dense_block_count"), *v);
            }
            if (auto v = cfg.u64({"vocab_size"})) meta_u32(file, arch_key(arch, ".vocab_size"), *v);
            if (auto v = cfg.u64({"moe_intermediate_size"})) {
                meta_u32(file, arch_key(arch, ".expert_feed_forward_length"), *v);
            }
            meta_f32(file, arch_key(arch, ".expert_weights_scale"), 1.0);
            if (auto v = cfg.u64({"num_shared_experts"})) {
                meta_u32(file, arch_key(arch, ".expert_shared_count"), *v);
            }
            if (auto v = cfg.boolean("norm_topk_prob")) {
                meta_bool(file, arch_key(arch, ".expert_weights_norm"), *v);
            }
            break;
        }
        case SpecId::BailingMoe2:
        case SpecId::SarvamMoe: {
            if (geom.head_dim) {
                uint64_t rope_dim = *geom.head_dim;
                if (spec.id == SpecId::BailingMoe2) {
                    const double factor = cfg.rope_f64({"partial_rotary_factor"})
                                              .value_or(partial_rotary_factor(cfg).value_or(0.5));
                    rope_dim = static_cast<uint64_t>(static_cast<double>(*geom.head_dim) * factor);
                }
                meta_u32(file, arch_key(arch, ".rope.dimension_count"), rope_dim);
            }
            if (auto v = cfg.u64({"first_k_dense_replace"})) {
                meta_u32(file, arch_key(arch, ".leading_dense_block_count"), *v);
            }
            if (auto v = cfg.u64({"vocab_size"})) meta_u32(file, arch_key(arch, ".vocab_size"), *v);
            const auto moe_ff = cfg.u64({"moe_intermediate_size"});
            if (moe_ff) meta_u32(file, arch_key(arch, ".expert_feed_forward_length"), *moe_ff);
            std::optional<uint64_t> shared_ff = cfg.u64({"moe_shared_expert_intermediate_size"});
            if (!shared_ff && moe_ff) {
                if (auto n_shared = cfg.u64({"num_shared_experts"})) shared_ff = *moe_ff * *n_shared;
            }
            if (shared_ff) meta_u32(file, arch_key(arch, ".expert_shared_feed_forward_length"), *shared_ff);
            if (auto v = cfg.f64({"routed_scaling_factor"})) {
                meta_f32(file, arch_key(arch, ".expert_weights_scale"), *v);
            }
            if (auto v = cfg.u64({"num_shared_experts"})) {
                meta_u32(file, arch_key(arch, ".expert_shared_count"), *v);
            }
            if (auto v = cfg.boolean("norm_topk_prob")) {
                meta_bool(file, arch_key(arch, ".expert_weights_norm"), *v);
            }
            if (cfg.find("num_nextn_predict_layers") != nullptr) {
                meta_u32(file, arch_key(arch, ".nextn_predict_layers"),
                         cfg.u64({"num_nextn_predict_layers"}).value_or(0));
            }
            break;
        }
        case SpecId::Spark2_5: {
            if (auto v = cfg.u64({"vocab_size"})) meta_u32(file, arch_key(arch, ".vocab_size"), *v);
            if (auto v = cfg.u64({"sliding_window"})) {
                meta_u32(file, arch_key(arch, ".attention.sliding_window"), *v);
            }
            if (auto pattern = cfg_bool_pattern(cfg, "layer_types", "sliding_attention")) {
                meta_bool_array(file, arch_key(arch, ".attention.sliding_window_pattern"), *pattern);
            }
            const uint64_t head_dim = geom.head_dim.value_or(0);
            if (head_dim != 0) {
                const double full_factor = cfg.rope_f64({"partial_rotary_factor"}).value_or(1.0);
                meta_u32(file, arch_key(arch, ".rope.dimension_count"),
                         static_cast<uint64_t>(static_cast<double>(head_dim) * full_factor));
                const Json* rope = cfg.rope_obj();
                if (rope != nullptr && rope->type == Json::Type::Object) {
                    if (const Json* swa = rope->find("sliding_attention");
                        swa != nullptr && swa->type == Json::Type::Object) {
                        const double swa_factor = json_f64(swa->find("partial_rotary_factor")).value_or(1.0);
                        meta_u32(file, arch_key(arch, ".rope.dimension_count_swa"),
                                 static_cast<uint64_t>(static_cast<double>(head_dim) * swa_factor));
                    }
                }
            }
            break;
        }
        case SpecId::Arctic: {
            if (auto v = cfg.u64({"vocab_size"})) meta_u32(file, arch_key(arch, ".vocab_size"), *v);
            if (geom.hidden && geom.heads && *geom.heads != 0) {
                meta_u32(file, arch_key(arch, ".rope.dimension_count"), *geom.hidden / *geom.heads);
            }
            break;
        }
        case SpecId::Ernie4_5_Moe: {
            if (auto v = cfg.u64({"moe_num_experts"})) meta_u32(file, arch_key(arch, ".expert_count"), *v);
            if (auto v = cfg.u64({"moe_k"})) meta_u32(file, arch_key(arch, ".expert_used_count"), *v);
            if (auto v = cfg.u64({"moe_layer_interval"})) {
                meta_u32(file, arch_key(arch, ".interleave_moe_layer_step"), *v);
            }
            if (auto v = cfg.u64({"moe_layer_start_index"})) {
                meta_u32(file, arch_key(arch, ".leading_dense_block_count"), *v);
            }
            if (auto v = cfg.u64({"moe_intermediate_size"})) {
                meta_u32(file, arch_key(arch, ".expert_feed_forward_length"), *v);
            }
            if (auto v = cfg.u64({"moe_num_shared_experts"})) {
                meta_u32(file, arch_key(arch, ".expert_shared_count"), *v);
                if (*v > 0) {
                    const auto inter = cfg.u64({"intermediate_size"});
                    const auto kv = cfg.u64({"num_key_value_heads"});
                    if (inter && kv && *kv != 0) {
                        meta_u32(file, arch_key(arch, ".expert_shared_feed_forward_length"), *inter / *kv);
                    }
                }
            }
            break;
        }
        case SpecId::Plm: {
            if (auto v = cfg.u64({"vocab_size"})) meta_u32(file, arch_key(arch, ".vocab_size"), *v);
            if (auto v = cfg.u64({"kv_lora_rank"})) {
                meta_u32(file, arch_key(arch, ".attention.kv_lora_rank"), *v);
            }
            const auto qk_nope = cfg.u64({"qk_nope_head_dim"});
            const auto qk_rope = cfg.u64({"qk_rope_head_dim"});
            if (qk_nope && qk_rope) {
                meta_u32(file, arch_key(arch, ".attention.key_length"), *qk_nope + *qk_rope);
            }
            if (auto v = cfg.u64({"v_head_dim"})) {
                meta_u32(file, arch_key(arch, ".attention.value_length"), *v);
            }
            if (qk_rope) meta_u32(file, arch_key(arch, ".rope.dimension_count"), *qk_rope);
            break;
        }
        case SpecId::Ricursive: {
            if (auto v = cfg.u64({"vocab_size"})) meta_u32(file, arch_key(arch, ".vocab_size"), *v);
            if (auto v = cfg.u64({"head_dim"})) {
                meta_u32(file, arch_key(arch, ".rope.dimension_count"), *v);
            }
            if (auto v = cfg.u64({"sliding_window"})) {
                meta_u32(file, arch_key(arch, ".attention.sliding_window"), *v);
            }
            std::vector<bool> pattern;
            const uint64_t layers = geom.layers.value_or(0);
            if (auto from_cfg = cfg_bool_pattern(cfg, "layer_types", "sliding_attention")) {
                pattern = *from_cfg;
            } else {
                for (uint64_t i = 0; i < layers; ++i) pattern.push_back(i % 5 != 4);
            }
            if (!pattern.empty()) {
                meta_bool_array(file, arch_key(arch, ".attention.sliding_window_pattern"), pattern);
                meta_bool_array(file, arch_key(arch, ".attention.rope_pattern"), pattern);
            }
            if (auto v = cfg.f64({"embed_scale"})) {
                meta_f32(file, arch_key(arch, ".embedding_scale"), *v);
            }
            if (auto clamp = cfg.f64({"ffn_clamp_threshold"})) {
                meta_f32_array(file, arch_key(arch, ".swiglu_clamp"),
                               std::vector<float>(static_cast<size_t>(layers), static_cast<float>(*clamp)));
            }
            break;
        }
        case SpecId::HrmText: {
            if (geom.head_dim) meta_u32(file, arch_key(arch, ".rope.dimension_count"), *geom.head_dim);
            if (auto v = cfg.f64({"embedding_scale"})) {
                meta_f32(file, arch_key(arch, ".embedding_scale"), *v);
            }
            const uint64_t layers_per_stack =
                cfg.u64({"num_layers_per_stack"}).value_or(geom.layers.value_or(0));
            const auto h_cycles = cfg.u64({"H_cycles"});
            const auto l_cycles = cfg.u64({"L_cycles"});
            if (layers_per_stack != 0) {
                meta_u32(file, arch_key(arch, ".hrm.layers_per_stack"), layers_per_stack);
            }
            if (h_cycles) meta_u32(file, arch_key(arch, ".hrm.h_cycles"), *h_cycles);
            if (l_cycles) meta_u32(file, arch_key(arch, ".hrm.l_cycles"), *l_cycles);
            meta_bool(file, arch_key(arch, ".hrm.prefix_lm"),
                      cfg.boolean("prefix_lm").value_or(false));
            if (h_cycles && l_cycles && layers_per_stack != 0) {
                meta_u32(file, arch_key(arch, ".block_count"),
                         layers_per_stack * *h_cycles * (*l_cycles + 1));
            }
            break;
        }
        case SpecId::Talkie: {
            // torch.finfo(torch.float32).eps (pinned rms eps override).
            meta_f32(file, arch_key(arch, ".attention.layer_norm_rms_epsilon"),
                     static_cast<double>(1.1920928955078125e-07));
            break;
        }
        case SpecId::Jais: {
            if (auto ctx = cfg.u64({"n_positions"})) meta_u32(file, arch_key(arch, ".context_length"), *ctx);
            if (geom.hidden) meta_u32(file, arch_key(arch, ".embedding_length"), *geom.hidden);
            if (auto v = cfg.u64({"n_inner", "intermediate_size"})) {
                meta_u32(file, arch_key(arch, ".feed_forward_length"), *v);
            }
            if (geom.layers) meta_u32(file, arch_key(arch, ".block_count"), *geom.layers);
            if (geom.heads) meta_u32(file, arch_key(arch, ".attention.head_count"), *geom.heads);
            if (auto v = cfg.f64({"layer_norm_epsilon"})) {
                meta_f32(file, arch_key(arch, ".attention.layer_norm_rms_epsilon"), *v);
            }
            break;
        }
        case SpecId::Jais2: {
            if (geom.head_dim) meta_u32(file, arch_key(arch, ".rope.dimension_count"), *geom.head_dim);
            break;
        }
        case SpecId::Exaone4:
        case SpecId::ExaoneMoe: {
            if (auto v = cfg.u64({"vocab_size"})) meta_u32(file, arch_key(arch, ".vocab_size"), *v);
            if (auto window = cfg.u64({"sliding_window"})) {
                meta_u32(file, arch_key(arch, ".attention.sliding_window"), *window);
                std::optional<std::vector<bool>> pattern;
                if (auto from_types = cfg_bool_pattern(cfg, "layer_types", "sliding_attention")) {
                    pattern = *from_types;
                } else if (const Json* pat = cfg.find("sliding_window_pattern")) {
                    const uint64_t layers = geom.layers.value_or(0);
                    if (pat->type == Json::Type::String && !pat->str.empty()) {
                        std::vector<bool> out;
                        for (uint64_t i = 0; i < layers; ++i) {
                            out.push_back(pat->str[static_cast<size_t>(i % pat->str.size())] == 'L');
                        }
                        pattern = out;
                    } else if (auto period = json_u64(pat); period && *period != 0) {
                        std::vector<bool> out;
                        for (uint64_t i = 0; i < layers; ++i) out.push_back(((i + 1) % *period) != 0);
                        pattern = out;
                    }
                }
                if (pattern) {
                    meta_bool_array(file, arch_key(arch, ".attention.sliding_window_pattern"), *pattern);
                }
            }
            if (spec.id == SpecId::ExaoneMoe) {
                const auto moe_ff = cfg.u64({"moe_intermediate_size"});
                const uint64_t n_shared = cfg.u64({"num_shared_experts"}).value_or(0);
                if (moe_ff) meta_u32(file, arch_key(arch, ".expert_feed_forward_length"), *moe_ff);
                meta_u32(file, arch_key(arch, ".expert_shared_count"), n_shared);
                if (moe_ff && n_shared != 0) {
                    meta_u32(file, arch_key(arch, ".expert_shared_feed_forward_length"), *moe_ff * n_shared);
                }
                if (auto v = cfg.f64({"routed_scaling_factor"})) {
                    meta_f32(file, arch_key(arch, ".expert_weights_scale"), *v);
                }
                if (auto v = cfg.boolean("norm_topk_prob")) {
                    meta_bool(file, arch_key(arch, ".expert_weights_norm"), *v);
                }
                meta_u32(file, arch_key(arch, ".leading_dense_block_count"),
                         cfg.u64({"first_k_dense_replace", "first_last_k_dense_replace"}).value_or(0));
                const uint64_t n_nextn = cfg.u64({"num_nextn_predict_layers"}).value_or(0);
                meta_u32(file, arch_key(arch, ".nextn_predict_layers"), n_nextn);
                if (geom.layers) {
                    meta_u32(file, arch_key(arch, ".block_count"), *geom.layers + n_nextn);
                }
                meta_str(file, arch_key(arch, ".rope.scaling.type"), "none");
            }
            break;
        }
        case SpecId::MiniCpm3: {
            // Full pinned set (MiniCPM3Model.set_gguf_parameters does not
            // call the TextModel base implementation).
            if (auto v = cfg.u64({"max_position_embeddings"})) {
                meta_u32(file, arch_key(arch, ".context_length"), *v);
            }
            if (geom.hidden) meta_u32(file, arch_key(arch, ".embedding_length"), *geom.hidden);
            if (geom.layers) meta_u32(file, arch_key(arch, ".block_count"), *geom.layers);
            if (auto v = cfg.u64({"intermediate_size"})) {
                meta_u32(file, arch_key(arch, ".feed_forward_length"), *v);
            }
            if (geom.heads) meta_u32(file, arch_key(arch, ".attention.head_count"), *geom.heads);
            if (geom.kv_heads) meta_u32(file, arch_key(arch, ".attention.head_count_kv"), *geom.kv_heads);
            if (auto v = cfg.f64({"rms_norm_eps"})) {
                meta_f32(file, arch_key(arch, ".attention.layer_norm_rms_epsilon"), *v);
            }
            if (auto v = cfg.u64({"vocab_size"})) meta_u32(file, arch_key(arch, ".vocab_size"), *v);
            if (auto v = cfg.u64({"q_lora_rank"})) {
                meta_u32(file, arch_key(arch, ".attention.q_lora_rank"), *v);
            }
            if (auto v = cfg.u64({"kv_lora_rank"})) {
                meta_u32(file, arch_key(arch, ".attention.kv_lora_rank"), *v);
            }
            const auto qk_nope = cfg.u64({"qk_nope_head_dim"});
            const auto qk_rope = cfg.u64({"qk_rope_head_dim"});
            if (qk_nope && qk_rope) {
                meta_u32(file, arch_key(arch, ".attention.key_length"), *qk_nope + *qk_rope);
            }
            if (qk_rope) meta_u32(file, arch_key(arch, ".rope.dimension_count"), *qk_rope);
            break;
        }
        case SpecId::MiniCpm5Moe: {
            if (auto v = cfg.u64({"vocab_size"})) meta_u32(file, arch_key(arch, ".vocab_size"), *v);
            if (geom.head_dim) meta_u32(file, arch_key(arch, ".rope.dimension_count"), *geom.head_dim);
            if (auto v = cfg.u64({"moe_intermediate_size"})) {
                meta_u32(file, arch_key(arch, ".expert_feed_forward_length"), *v);
            }
            if (auto v = cfg.u64({"n_shared_experts"})) {
                meta_u32(file, arch_key(arch, ".expert_shared_count"), *v);
            }
            if (auto v = cfg.u64({"first_k_dense_replace"})) {
                meta_u32(file, arch_key(arch, ".leading_dense_block_count"), *v);
            }
            meta_bool(file, arch_key(arch, ".expert_weights_norm"),
                      cfg.boolean("norm_topk_prob").value_or(true));
            if (auto v = cfg.f64({"routed_scaling_factor"})) {
                meta_f32(file, arch_key(arch, ".expert_weights_scale"), *v);
            }
            break;
        }
        case SpecId::Dbrx: {
            // Pinned DbrxModel.set_gguf_parameters (custom-only, no super).
            const Json* attn_config = cfg.find("attn_config");
            const Json* ffn_config = cfg.find("ffn_config");
            if (geom.layers) meta_u32(file, arch_key(arch, ".block_count"), *geom.layers);
            if (auto v = cfg.u64({"max_seq_len", "max_position_embeddings"})) {
                meta_u32(file, arch_key(arch, ".context_length"), *v);
            }
            if (geom.hidden) meta_u32(file, arch_key(arch, ".embedding_length"), *geom.hidden);
            if (auto v = obj_u64(ffn_config, {"ffn_hidden_size"})) {
                meta_u32(file, arch_key(arch, ".feed_forward_length"), *v);
            }
            if (geom.heads) meta_u32(file, arch_key(arch, ".attention.head_count"), *geom.heads);
            uint64_t kv_heads = geom.kv_heads.value_or(geom.heads.value_or(0));
            if (auto v = obj_u64(attn_config, {"kv_n_heads"})) kv_heads = *v;
            if (kv_heads != 0) meta_u32(file, arch_key(arch, ".attention.head_count_kv"), kv_heads);
            if (auto v = obj_f64(attn_config, {"rope_theta"})) meta_f32(file, arch_key(arch, ".rope.freq_base"), *v);
            if (auto v = obj_f64(attn_config, {"clip_qkv"})) {
                meta_f32(file, arch_key(arch, ".attention.clamp_kqv"), *v);
            }
            if (auto v = obj_u64(ffn_config, {"moe_num_experts"})) meta_u32(file, arch_key(arch, ".expert_count"), *v);
            if (auto v = obj_u64(ffn_config, {"moe_top_k"})) meta_u32(file, arch_key(arch, ".expert_used_count"), *v);
            meta_f32(file, arch_key(arch, ".attention.layer_norm_epsilon"), 1e-5);  // pinned hardcodes 1e-5
            break;
        }
        case SpecId::Chameleon: {
            // Pinned ChameleonModel.set_gguf_parameters adds swin_norm.
            meta_bool(file, arch_key(arch, ".swin_norm"), cfg.boolean("swin_norm").value_or(false));
            break;
        }
        case SpecId::Grok: {
            // Pinned GrokModel.set_gguf_parameters (on top of base).
            meta_f32(file, arch_key(arch, ".attn_logit_softcapping"),
                     cfg.f64({"attn_logit_softcapping"}).value_or(30.0));
            meta_f32(file, arch_key(arch, ".router_logit_softcapping"),
                     cfg.f64({"router_logit_softcapping"}).value_or(30.0));
            if (auto v = cfg.f64({"final_logit_softcapping"}); v && *v != 0.0) {
                meta_f32(file, arch_key(arch, ".final_logit_softcapping"), *v);
            }
            const uint64_t rope_dim = geom.head_dim.value_or(
                (geom.hidden && geom.heads && *geom.heads != 0) ? *geom.hidden / *geom.heads : 0);
            if (auto v = cfg.u64({"moe_intermediate_size"})) {
                meta_u32(file, arch_key(arch, ".expert_feed_forward_length"), *v);
            }
            const std::string rope_type = lower_ascii(cfg.str("rope_type").value_or(""));
            if (rope_type == "yarn" || rope_type == "original") {  // pinned treats "original" as "yarn"
                meta_str(file, arch_key(arch, ".rope.scaling.type"), "yarn");
                if (auto v = cfg.f64({"scaling_factor"})) meta_f32(file, arch_key(arch, ".rope.scaling.factor"), *v);
                if (auto v = cfg.u64({"original_max_position_embeddings"})) {
                    meta_u32(file, arch_key(arch, ".rope.scaling.original_context_length"), *v);
                }
                if (auto v = cfg.f64({"extrapolation_factor"})) {
                    meta_f32(file, arch_key(arch, ".rope.scaling.yarn_ext_factor"), *v);
                }
                if (auto v = cfg.f64({"attn_factor"})) {
                    meta_f32(file, arch_key(arch, ".rope.scaling.yarn_attn_factor"), *v);
                }
                if (auto v = cfg.f64({"beta_fast"})) meta_f32(file, arch_key(arch, ".rope.scaling.yarn_beta_fast"), *v);
                if (auto v = cfg.f64({"beta_slow"})) meta_f32(file, arch_key(arch, ".rope.scaling.yarn_beta_slow"), *v);
            }
            if (auto v = cfg.u64({"attn_temperature_len"})) {
                meta_u32(file, arch_key(arch, ".attention.temperature_length"), *v);
            }
            const double attn_output_scale = cfg.f64({"attn_output_multiplier"}).value_or(
                rope_dim != 0 ? 1.0 / std::sqrt(static_cast<double>(rope_dim)) : 0.0);
            meta_f32(file, arch_key(arch, ".attention.output_scale"), attn_output_scale);
            if (auto v = cfg.f64({"embedding_multiplier_scale"})) meta_f32(file, arch_key(arch, ".embedding_scale"), *v);
            if (auto v = cfg.f64({"output_multiplier_scale"})) meta_f32(file, arch_key(arch, ".logit_scale"), *v);
            break;
        }
        case SpecId::Nemotron: {
            // Pinned NemotronModel.set_gguf_parameters (on top of base).
            if (auto v = cfg.u64({"vocab_size"})) meta_u32(file, arch_key(arch, ".vocab_size"), *v);
            if (auto eps = cfg.f64({"layer_norm_eps", "layer_norm_epsilon", "norm_epsilon", "norm_eps"})) {
                meta_f32(file, arch_key(arch, ".attention.layer_norm_epsilon"), *eps);
            }
            // * Partial RoPE
            const double rot_pct = partial_rotary_factor(cfg).value_or(1.0);
            uint64_t head_dim = geom.head_dim.value_or(0);
            if (head_dim == 0 && geom.hidden && geom.heads && *geom.heads != 0) head_dim = *geom.hidden / *geom.heads;
            meta_u32(file, arch_key(arch, ".rope.dimension_count"),
                     static_cast<uint64_t>(rot_pct * static_cast<double>(head_dim)));
            // * RopeScaling for Nemotron
            std::optional<double> rope_factor = cfg.f64({"factor"});
            if (!rope_factor) rope_factor = cfg.rope_f64({"factor"});
            if (!rope_factor) {
                meta_str(file, arch_key(arch, ".rope.scaling.type"), "none");
            } else {
                meta_str(file, arch_key(arch, ".rope.scaling.type"), "linear");
                meta_f32(file, arch_key(arch, ".rope.scaling.factor"), *rope_factor);
            }
            break;
        }
        case SpecId::Deci: {
            // Pinned DeciModel.set_gguf_parameters (on top of base unless
            // block_configs, which replaces the scalar set with arrays).
            const uint64_t layers = geom.layers.value_or(0);
            const uint64_t hidden_size = geom.hidden.value_or(0);
            const uint64_t n_heads = geom.heads.value_or(0);
            if (cfg.find("block_configs") != nullptr) {
                if (auto theta = cfg.rope_f64({"rope_theta"})) {
                    meta_f32(file, arch_key(arch, ".rope.freq_base"), *theta);
                }
                std::vector<uint32_t> kv_arr;
                std::vector<uint32_t> heads_arr;
                for (uint64_t bid = 0; bid < layers; ++bid) {
                    const DeciLayerHeads lh = deci_layer_heads(cfg, bid);
                    kv_arr.push_back(static_cast<uint32_t>(lh.kv));
                    heads_arr.push_back(static_cast<uint32_t>(lh.heads));
                }
                if (!kv_arr.empty()) meta_u32_array(file, arch_key(arch, ".attention.head_count_kv"), kv_arr);
                if (!heads_arr.empty()) meta_u32_array(file, arch_key(arch, ".attention.head_count"), heads_arr);
                const std::vector<uint64_t> ffn_dims = deci_block_ffn_dims(cfg, hidden_size);
                if (ffn_dims.size() == layers) {
                    std::vector<uint32_t> ff_arr;
                    for (uint64_t d : ffn_dims) ff_arr.push_back(static_cast<uint32_t>(d));
                    meta_u32_array(file, arch_key(arch, ".feed_forward_length"), ff_arr);
                }
                if (auto v = cfg.u64({"max_position_embeddings"})) {
                    meta_u32(file, arch_key(arch, ".context_length"), *v);
                }
                if (auto v = cfg.f64({"rms_norm_eps"})) {
                    meta_f32(file, arch_key(arch, ".attention.layer_norm_rms_epsilon"), *v);
                }
                const uint64_t head_dim = n_heads != 0 ? hidden_size / n_heads : 0;
                if (head_dim != 0) {
                    meta_u32(file, arch_key(arch, ".attention.key_length"), head_dim);
                    meta_u32(file, arch_key(arch, ".attention.value_length"), head_dim);
                }
            } else if (cfg.find("num_key_value_heads_per_layer") != nullptr) {
                if (const Json* per_layer = cfg.find("num_key_value_heads_per_layer");
                    per_layer != nullptr && per_layer->type == Json::Type::Array) {
                    std::vector<uint32_t> kv_arr;
                    for (const Json& item : per_layer->array) {
                        auto n = json_u64(&item);
                        kv_arr.push_back(n ? static_cast<uint32_t>(*n) : 0);
                    }
                    if (!kv_arr.empty()) meta_u32_array(file, arch_key(arch, ".attention.head_count_kv"), kv_arr);
                }
            }
            if (auto v = cfg.u64({"vocab_size"})) meta_u32(file, arch_key(arch, ".vocab_size"), *v);
            const uint64_t rope_dim = cfg.u64({"head_dim"}).value_or(
                n_heads != 0 ? hidden_size / n_heads : 0);
            if (rope_dim != 0) meta_u32(file, arch_key(arch, ".rope.dimension_count"), rope_dim);
            break;
        }
        case SpecId::Jamba: {
            // Pinned JambaModel.set_gguf_parameters (custom-only, no super).
            const uint64_t layers = geom.layers.value_or(0);
            const uint64_t d_model = cfg.u64({"hidden_size", "mamba_d_model"}).value_or(geom.hidden.value_or(0));
            const uint64_t d_conv = cfg.u64({"mamba_d_conv"}).value_or(4);
            const double expand = cfg.f64({"mamba_expand"}).value_or(0.0);
            const uint64_t d_inner = static_cast<uint64_t>(expand * static_cast<double>(d_model));
            const uint64_t d_state = cfg.u64({"mamba_d_state"}).value_or(16);
            const uint64_t dt_rank = cfg.u64({"mamba_dt_rank"}).value_or(
                d_model != 0 ? (d_model + 15) / 16 : 0);
            const double rms_eps = cfg.f64({"layer_norm_epsilon", "rms_norm_eps"}).value_or(1e-6);
            if (layers != 0) meta_u32(file, arch_key(arch, ".block_count"), layers);
            if (auto v = cfg.u64({"max_position_embeddings", "n_ctx"})) {
                meta_u32(file, arch_key(arch, ".context_length"), *v);
            }
            if (d_model != 0) meta_u32(file, arch_key(arch, ".embedding_length"), d_model);
            if (auto v = cfg.u64({"intermediate_size"})) {
                meta_u32(file, arch_key(arch, ".feed_forward_length"), *v);
            }
            if (geom.heads) meta_u32(file, arch_key(arch, ".attention.head_count"), *geom.heads);
            const uint64_t attn_offset = cfg.u64({"attn_layer_offset"}).value_or(0);
            const uint64_t attn_period = cfg.u64({"attn_layer_period"}).value_or(0);
            const uint64_t n_kv_head = cfg.u64({"num_key_value_heads"}).value_or(0);
            if (attn_period != 0 && layers != 0) {
                std::vector<uint32_t> kv_vec;
                for (uint64_t i = 0; i < layers; ++i) {
                    const uint64_t v = i < attn_offset ? 0
                                       : ((i - attn_offset) % attn_period == 0 ? n_kv_head : 0);
                    kv_vec.push_back(static_cast<uint32_t>(v));
                }
                meta_u32_array(file, arch_key(arch, ".attention.head_count_kv"), kv_vec);
            }
            meta_u32(file, arch_key(arch, ".ssm.conv_kernel"), d_conv);
            meta_u32(file, arch_key(arch, ".ssm.inner_size"), d_inner);
            meta_u32(file, arch_key(arch, ".ssm.state_size"), d_state);
            meta_u32(file, arch_key(arch, ".ssm.time_step_rank"), dt_rank);
            meta_f32(file, arch_key(arch, ".attention.layer_norm_rms_epsilon"), rms_eps);
            if (auto v = cfg.u64({"num_local_experts", "num_experts"})) {
                meta_u32(file, arch_key(arch, ".expert_count"), *v);
            }
            if (auto v = cfg.u64({"num_experts_per_tok", "num_experts_per_token"})) {
                meta_u32(file, arch_key(arch, ".expert_used_count"), *v);
            }
            break;
        }
        case SpecId::Cohere2: {
            // Pinned Cohere2Model.set_gguf_parameters (on top of base).
            if (auto v = cfg.f64({"logit_scale"})) meta_f32(file, arch_key(arch, ".logit_scale"), *v);
            if (auto v = cfg.u64({"sliding_window"})) {
                meta_u32(file, arch_key(arch, ".attention.sliding_window"), *v);
            }
            if (auto v = cfg.u64({"vocab_size"})) meta_u32(file, arch_key(arch, ".vocab_size"), *v);
            const double rotary_pct = cfg.f64({"rotary_pct"}).value_or(1.0);
            const uint64_t head_dim = geom.head_dim.value_or(0);
            if (head_dim != 0) {
                meta_u32(file, arch_key(arch, ".rope.dimension_count"),
                         static_cast<uint64_t>(rotary_pct * static_cast<double>(head_dim)));
            }
            meta_str(file, arch_key(arch, ".rope.scaling.type"), "none");
            break;
        }
        case SpecId::Limite: {
            // Pinned LimiteModel.set_gguf_parameters (on top of base).
            const uint64_t head_dim = cfg.u64({"head_dim"}).value_or(geom.head_dim.value_or(0));
            if (head_dim != 0) {
                meta_u32(file, arch_key(arch, ".attention.key_length"), head_dim);
                meta_u32(file, arch_key(arch, ".attention.value_length"), head_dim);
            }
            // torch rms_norm eps=None uses the fp32 epsilon.
            meta_f32(file, arch_key(arch, ".attention.layer_norm_rms_epsilon"), 1.1920928955078125e-07);
            if (auto v = cfg.f64({"attention_softmax_scale"})) {
                meta_f32(file, arch_key(arch, ".attention.scale"), *v);
            }
            const bool xsa = cfg.boolean("xsa").value_or(false);
            meta_f32(file, arch_key(arch, ".attention.xsa_epsilon"),
                     xsa ? cfg.f64({"xsa_normalize_eps"}).value_or(0.0) : 0.0);
            const uint64_t n_pairs = cfg.u64({"rope_n_pairs"}).value_or(0);
            if (n_pairs != 0) meta_u32(file, arch_key(arch, ".rope.dimension_count"), 2 * n_pairs);
            if (n_pairs > 1) {
                if (auto base = cfg.f64({"rope_base_local"})) {
                    meta_f32(file, arch_key(arch, ".rope.freq_base"),
                             std::pow(*base, static_cast<double>(n_pairs) /
                                                 static_cast<double>(n_pairs - 1)));
                }
            }
            if (auto w = cfg.u64({"sliding_window"})) {
                meta_u32(file, arch_key(arch, ".attention.sliding_window"), *w + 1);
            }
            {
                std::set<uint64_t> global_layers;
                if (const Json* arr = cfg.find("global_layers");
                    arr != nullptr && arr->type == Json::Type::Array) {
                    for (const Json& item : arr->array) {
                        if (auto n = json_u64(&item)) global_layers.insert(*n);
                    }
                }
                std::vector<bool> pattern;
                for (uint64_t il = 0; il < geom.layers.value_or(0); ++il) {
                    pattern.push_back(global_layers.count(il) == 0);
                }
                if (!pattern.empty()) {
                    meta_bool_array(file, arch_key(arch, ".attention.sliding_window_pattern"), pattern);
                }
            }
            if (const Json* cap = cfg.find("softcap_logits"); cap != nullptr && cap->type == Json::Type::Object) {
                const double a = json_f64(cap->find("a")).value_or(0.0);
                const double b = json_f64(cap->find("b")).value_or(0.0);
                const double c = json_f64(cap->find("c")).value_or(0.0);
                meta_f32_array(file, arch_key(arch, ".final_logit_sigmoid_capping"),
                               {static_cast<float>(a), static_cast<float>(b), static_cast<float>(c)});
            }
            if (const Json* taps = cfg.find("mudd_tap_idx");
                taps != nullptr && taps->type == Json::Type::Object) {
                const uint64_t n_taps = cfg.u64({"mudd_taps"}).value_or(0);
                const uint64_t layers = geom.layers.value_or(0);
                if (n_taps != 0 && layers != 0) {
                    if (auto v = cfg.u64({"mudd_inter"})) {
                        meta_u32(file, arch_key(arch, ".mudd.feed_forward_length"), *v);
                    }
                    meta_u32(file, arch_key(arch, ".mudd.tap_count"), n_taps);
                    std::vector<uint32_t> indices(static_cast<size_t>(layers * n_taps), static_cast<uint32_t>(-1));
                    for (const auto& entry : taps->object_entries()) {
                        uint64_t ok = 0;
                        bool digits = !entry.first.empty();
                        for (char ch : entry.first) {
                            if (ch < '0' || ch > '9') { digits = false; break; }
                            ok = ok * 10 + static_cast<uint64_t>(ch - '0');
                        }
                        if (!digits || entry.second.type != Json::Type::Array) continue;
                        for (size_t t = 0; t < entry.second.array.size() && t < n_taps; ++t) {
                            if (auto n = json_u64(&entry.second.array[t])) {
                                indices[static_cast<size_t>(ok * n_taps + t)] = static_cast<uint32_t>(*n);
                            }
                        }
                    }
                    erase_meta_key(file, arch_key(arch, ".mudd.tap_indices"));
                    file.metadata.emplace_back(
                        arch_key(arch, ".mudd.tap_indices"),
                        ModelWireValue::make_int32_array(
                            [&indices] {
                                std::vector<int32_t> out;
                                out.reserve(indices.size());
                                for (uint32_t v : indices) out.push_back(static_cast<int32_t>(v));
                                return out;
                            }()));
                }
            }
            break;
        }
        case SpecId::GptOss: {
            // Pinned GptOssModel.set_gguf_parameters (on top of base).
            if (auto v = cfg.u64({"sliding_window"})) {
                meta_u32(file, arch_key(arch, ".attention.sliding_window"), *v);
            }
            if (auto v = cfg.u64({"intermediate_size"})) {
                meta_u32(file, arch_key(arch, ".expert_feed_forward_length"), *v);
            }
            break;
        }
        case SpecId::Cohere2Moe: {
            // Pinned Cohere2MoeModel.set_gguf_parameters (on top of base).
            if (auto v = cfg.f64({"logit_scale"})) meta_f32(file, arch_key(arch, ".logit_scale"), *v);
            if (auto v = cfg.u64({"sliding_window"})) {
                meta_u32(file, arch_key(arch, ".attention.sliding_window"), *v);
            }
            if (auto pattern = cfg_bool_pattern(cfg, "layer_types", "sliding_attention")) {
                meta_bool_array(file, arch_key(arch, ".attention.sliding_window_pattern"), *pattern);
            }
            if (auto v = cfg.u64({"vocab_size"})) meta_u32(file, arch_key(arch, ".vocab_size"), *v);
            const uint64_t expert_ff = cfg.u64({"intermediate_size"}).value_or(0);
            if (expert_ff != 0) meta_u32(file, arch_key(arch, ".expert_feed_forward_length"), expert_ff);
            uint64_t leading_dense = cfg.u64({"first_k_dense_replace"}).value_or(0);
            if (const Json* types = cfg.find("mlp_layer_types");
                types != nullptr && types->type == Json::Type::Array) {
                leading_dense = static_cast<uint64_t>(types->array.size());
                for (size_t i = 0; i < types->array.size(); ++i) {
                    if (types->array[i].type != Json::Type::String || types->array[i].str != "dense") {
                        leading_dense = i;
                        break;
                    }
                }
            }
            meta_u32(file, arch_key(arch, ".leading_dense_block_count"), leading_dense);
            meta_bool(file, arch_key(arch, ".expert_weights_norm"),
                      cfg.boolean("norm_topk_prob").value_or(false));
            const uint64_t n_shared = cfg.u64({"num_shared_experts"}).value_or(0);
            if (n_shared > 0 && expert_ff != 0) {
                meta_u32(file, arch_key(arch, ".expert_shared_count"), n_shared);
                meta_u32(file, arch_key(arch, ".expert_shared_feed_forward_length"), expert_ff * n_shared);
            }
            const uint64_t n_nextn = cfg.u64({"num_nextn_predict_layers"}).value_or(0);
            if (n_nextn > 0) {
                meta_u32(file, arch_key(arch, ".nextn_predict_layers"), n_nextn);
                if (geom.layers) meta_u32(file, arch_key(arch, ".block_count"), *geom.layers + n_nextn);
            }
            if (auto v = cfg.u64({"head_dim"})) {
                meta_u32(file, arch_key(arch, ".rope.dimension_count"), *v);
            }
            meta_str(file, arch_key(arch, ".rope.scaling.type"), "none");
            break;
        }
        case SpecId::Ergo: {
            // Pinned ErgoModel.set_gguf_parameters (on top of base).
            if (auto v = cfg.u64({"first_dense_intermediate_size"})) {
                meta_u32(file, arch_key(arch, ".feed_forward_length"), *v);
            }
            if (auto v = cfg.u64({"num_dense_blocks"})) {
                meta_u32(file, arch_key(arch, ".leading_dense_block_count"), *v);
            }
            if (auto v = cfg.u64({"moe_intermediate_size"})) {
                meta_u32(file, arch_key(arch, ".expert_feed_forward_length"), *v);
            }
            if (auto v = cfg.u64({"shared_intermediate_size"})) {
                meta_u32(file, arch_key(arch, ".expert_shared_feed_forward_length"), *v);
            }
            meta_u32(file, arch_key(arch, ".expert_shared_count"), 1);
            meta_u32(file, arch_key(arch, ".expert_gating_func"), 2); // SIGMOID
            meta_bool(file, arch_key(arch, ".expert_weights_norm"), true);
            if (auto v = cfg.f64({"moe_routed_scaling_factor"})) {
                meta_f32(file, arch_key(arch, ".expert_weights_scale"), *v);
            }
            if (auto v = cfg.u64({"sliding_window", "local_attention_window"})) {
                meta_u32(file, arch_key(arch, ".attention.sliding_window"), *v);
            }
            const uint64_t every_n = cfg.u64({"global_attention_every_n_layers"}).value_or(0);
            if (every_n != 0 && geom.layers) {
                std::vector<bool> pattern;
                for (uint64_t il = 0; il < *geom.layers; ++il) {
                    pattern.push_back((il + 1) % every_n != 0);
                }
                meta_bool_array(file, arch_key(arch, ".attention.sliding_window_pattern"), pattern);
            }
            // Pinned __init__ selects sliding_attention rope params as the
            // base rope params (full-attention layers are NoPE).
            if (const Json* rope = cfg.rope_obj();
                rope != nullptr && rope->type == Json::Type::Object) {
                if (const Json* swa = rope->find("sliding_attention");
                    swa != nullptr && swa->type == Json::Type::Object) {
                    if (auto theta = json_f64(swa->find("rope_theta"))) {
                        meta_f32(file, arch_key(arch, ".rope.freq_base"), *theta);
                    }
                }
            }
            break;
        }
        case SpecId::ChatGlm: {
            // Pinned ChatGLMModel.set_gguf_parameters (custom-only).
            const uint64_t n_embed = cfg.u64({"hidden_size", "n_embed"}).value_or(0);
            const uint64_t n_head = cfg.u64({"n_head", "num_attention_heads"}).value_or(0);
            uint64_t n_head_kv = cfg.u64({"multi_query_group_num", "num_key_value_heads"}).value_or(n_head);
            if (geom.layers) meta_u32(file, arch_key(arch, ".block_count"), *geom.layers);
            meta_u32(file, arch_key(arch, ".context_length"),
                     cfg.u64({"seq_length", "max_position_embeddings"}).value_or(n_embed));
            if (n_embed != 0) meta_u32(file, arch_key(arch, ".embedding_length"), n_embed);
            uint64_t ffn = cfg.u64({"ffn_hidden_size", "intermediate_size"}).value_or(4 * n_embed);
            meta_u32(file, arch_key(arch, ".feed_forward_length"), ffn);
            if (n_head != 0) meta_u32(file, arch_key(arch, ".attention.head_count"), n_head);
            if (n_head_kv != 0) meta_u32(file, arch_key(arch, ".attention.head_count_kv"), n_head_kv);
            meta_f32(file, arch_key(arch, ".attention.layer_norm_rms_epsilon"),
                     cfg.f64({"layernorm_epsilon", "rms_norm_eps"}).value_or(1e-5));
            const uint64_t rope_dim = cfg.u64({"attention_dim"}).value_or(
                n_head != 0 ? n_embed / n_head : 0);
            const double partial = cfg.rope_f64({"partial_rotary_factor"}).value_or(0.5);
            meta_u32(file, arch_key(arch, ".rope.dimension_count"),
                     static_cast<uint64_t>(static_cast<double>(rope_dim) * partial));
            double rope_freq = 10000.0;
            if (auto theta = cfg.rope_f64({"rope_theta"})) {
                rope_freq = *theta;
            } else if (auto ratio = cfg.f64({"rope_ratio"})) {
                rope_freq *= *ratio;
            }
            meta_f32(file, arch_key(arch, ".rope.freq_base"), rope_freq);
            break;
        }
        case SpecId::Mamba: {
            // Pinned MambaModel.set_gguf_parameters (custom-only).
            const uint64_t d_model = cfg.u64({"hidden_size", "d_model"}).value_or(0);
            const uint64_t d_conv = cfg.u64({"conv_kernel", "d_conv"}).value_or(4);
            const uint64_t d_inner = cfg.u64({"intermediate_size", "d_inner"}).value_or(2 * d_model);
            const uint64_t d_state = cfg.u64({"state_size", "d_state"}).value_or(16);
            meta_u32(file, arch_key(arch, ".context_length"), 1048576);
            meta_u32(file, arch_key(arch, ".embedding_length"), d_model);
            meta_u32(file, arch_key(arch, ".feed_forward_length"), 0);
            meta_u32(file, arch_key(arch, ".attention.head_count"), 0);
            if (geom.layers) meta_u32(file, arch_key(arch, ".block_count"), *geom.layers);
            meta_u32(file, arch_key(arch, ".ssm.conv_kernel"), d_conv);
            meta_u32(file, arch_key(arch, ".ssm.inner_size"), d_inner);
            meta_u32(file, arch_key(arch, ".ssm.state_size"), d_state);
            meta_u32(file, arch_key(arch, ".ssm.time_step_rank"),
                     cfg.u64({"time_step_rank", "dt_rank"}).value_or(d_model != 0 ? (d_model + 15) / 16 : 0));
            meta_f32(file, arch_key(arch, ".attention.layer_norm_rms_epsilon"),
                     cfg.f64({"layer_norm_epsilon", "rms_norm_eps"}).value_or(1e-5));
            const bool falcon = cfg.str("model_type").value_or("") == "falcon_mamba";
            meta_bool(file, arch_key(arch, ".ssm.dt_b_c_rms"), falcon);
            break;
        }
        case SpecId::Mamba2: {
            // Pinned Mamba2Model.set_gguf_parameters (custom-only).
            const uint64_t d_model = cfg.u64({"hidden_size", "d_model", "dim"}).value_or(0);
            const uint64_t expand = cfg.u64({"mamba_expand", "expand"}).value_or(2);
            const uint64_t d_inner = cfg.u64({"mamba_d_ssm", "intermediate_size", "d_inner"})
                                         .value_or(expand * d_model);
            const uint64_t head_dim = cfg.u64({"mamba_d_head", "head_dim"}).value_or(64);
            meta_u32(file, arch_key(arch, ".context_length"), 1048576);
            meta_u32(file, arch_key(arch, ".embedding_length"), d_model);
            meta_u32(file, arch_key(arch, ".feed_forward_length"), 0);
            meta_u32(file, arch_key(arch, ".attention.head_count"), 0);
            if (geom.layers) meta_u32(file, arch_key(arch, ".block_count"), *geom.layers);
            meta_u32(file, arch_key(arch, ".ssm.conv_kernel"),
                     cfg.u64({"conv_kernel", "d_conv"}).value_or(4));
            meta_u32(file, arch_key(arch, ".ssm.inner_size"), d_inner);
            meta_u32(file, arch_key(arch, ".ssm.state_size"),
                     cfg.u64({"state_size", "d_state"}).value_or(128));
            meta_u32(file, arch_key(arch, ".ssm.time_step_rank"), head_dim != 0 ? d_inner / head_dim : 0);
            meta_u32(file, arch_key(arch, ".ssm.group_count"),
                     cfg.u64({"n_groups"}).value_or(1));
            meta_f32(file, arch_key(arch, ".attention.layer_norm_rms_epsilon"),
                     cfg.f64({"layer_norm_epsilon", "rms_norm_eps"}).value_or(1e-5));
            break;
        }
        case SpecId::FalconH1: {
            // Pinned FalconH1Model.set_gguf_parameters (Mamba2 base + overrides).
            auto mh_u64 = [&cfg](const char* key) -> std::optional<uint64_t> {
                if (auto v = cfg.u64({key})) return v;
                const std::string pk = std::string("mamba_") + key;
                if (auto v = cfg.u64({pk.c_str()})) return v;
                if (const Json* sub = cfg.find("mamba")) return obj_u64(sub, {key});
                return std::nullopt;
            };
            const uint64_t d_model = cfg.u64({"hidden_size", "d_model", "dim"}).value_or(0);
            const uint64_t expand = cfg.u64({"mamba_expand", "expand"}).value_or(2);
            uint64_t d_inner = mh_u64("d_ssm").value_or(0);
            if (d_inner == 0) d_inner = mh_u64("mamba_d_ssm").value_or(expand * d_model);
            const uint64_t head_dim = cfg.u64({"mamba_d_head", "head_dim"}).value_or(64);
            if (geom.layers) meta_u32(file, arch_key(arch, ".block_count"), *geom.layers);
            meta_u32(file, arch_key(arch, ".context_length"),
                     cfg.u64({"max_position_embeddings"}).value_or(0));
            if (d_model != 0) meta_u32(file, arch_key(arch, ".embedding_length"), d_model);
            meta_u32(file, arch_key(arch, ".feed_forward_length"),
                     cfg.u64({"intermediate_size"}).value_or(0));
            if (auto v = cfg.u64({"num_attention_heads"})) meta_u32(file, arch_key(arch, ".attention.head_count"), *v);
            if (auto v = cfg.u64({"num_key_value_heads"})) meta_u32(file, arch_key(arch, ".attention.head_count_kv"), *v);
            if (auto v = cfg.u64({"head_dim"})) {
                meta_u32(file, arch_key(arch, ".attention.key_length"), *v);
                meta_u32(file, arch_key(arch, ".attention.value_length"), *v);
            }
            if (auto v = cfg.u64({"vocab_size"})) meta_u32(file, arch_key(arch, ".vocab_size"), *v);
            meta_u32(file, arch_key(arch, ".ssm.conv_kernel"),
                     mh_u64("d_conv").value_or(mh_u64("conv_kernel").value_or(4)));
            meta_u32(file, arch_key(arch, ".ssm.inner_size"), d_inner);
            meta_u32(file, arch_key(arch, ".ssm.state_size"),
                     mh_u64("d_state").value_or(mh_u64("state_size").value_or(128)));
            {
                const uint64_t d_head = mh_u64("d_head").value_or(head_dim);
                meta_u32(file, arch_key(arch, ".ssm.time_step_rank"), d_head != 0 ? d_inner / d_head : 0);
            }
            meta_u32(file, arch_key(arch, ".ssm.group_count"),
                     mh_u64("n_groups").value_or(cfg.u64({"n_groups"}).value_or(1)));
            meta_f32(file, arch_key(arch, ".attention.layer_norm_rms_epsilon"),
                     cfg.f64({"layer_norm_epsilon", "rms_norm_eps"}).value_or(1e-5));
            if (auto theta = cfg.rope_f64({"rope_theta"})) {
                meta_f32(file, arch_key(arch, ".rope.freq_base"), *theta);
            }
            break;
        }
        case SpecId::Step35: {
            // Pinned Step35Model.set_gguf_parameters extras (on top of base).
            const uint64_t n_nextn = cfg.u64({"num_nextn_predict_layers"}).value_or(0);
            const uint64_t total = geom.layers.value_or(0) + n_nextn;
            if (n_nextn > 0) {
                meta_u32(file, arch_key(arch, ".block_count"), total);
                meta_u32(file, arch_key(arch, ".nextn_predict_layers"), n_nextn);
            }
            const uint64_t n_head_base = cfg.u64({"num_attention_heads"}).value_or(0);
            const uint64_t n_kv_base = cfg.u64({"num_attention_groups"}).value_or(0);
            uint64_t n_head_swa = n_head_base;
            uint64_t n_kv_swa = n_kv_base;
            if (const Json* other = cfg.find("attention_other_setting");
                other != nullptr && other->type == Json::Type::Object) {
                n_head_swa = obj_u64(other, {"num_attention_heads"}).value_or(n_head_swa);
                n_kv_swa = obj_u64(other, {"num_attention_groups"}).value_or(n_kv_swa);
            }
            std::vector<std::string> layer_types;
            if (const Json* arr = cfg.find("layer_types");
                arr != nullptr && arr->type == Json::Type::Array) {
                for (const Json& item : arr->array) {
                    layer_types.push_back(item.type == Json::Type::String ? item.str : "");
                }
            }
            while (layer_types.size() < total) layer_types.push_back("full_attention");
            std::vector<uint32_t> head_arr;
            std::vector<uint32_t> kv_arr;
            std::vector<bool> swa_pat;
            for (uint64_t i = 0; i < total; ++i) {
                const bool swa = layer_types[static_cast<size_t>(i)] == "sliding_attention";
                head_arr.push_back(static_cast<uint32_t>(swa ? n_head_swa : n_head_base));
                kv_arr.push_back(static_cast<uint32_t>(swa ? n_kv_swa : n_kv_base));
                swa_pat.push_back(swa);
            }
            if (!head_arr.empty()) {
                meta_u32_array(file, arch_key(arch, ".attention.head_count"), head_arr);
                meta_u32_array(file, arch_key(arch, ".attention.head_count_kv"), kv_arr);
                meta_bool_array(file, arch_key(arch, ".attention.sliding_window_pattern"), swa_pat);
            }
            if (auto v = cfg.u64({"sliding_window"})) {
                meta_u32(file, arch_key(arch, ".attention.sliding_window"), *v);
            }
            if (auto v = cfg.u64({"head_dim"})) {
                meta_u32(file, arch_key(arch, ".attention.value_length"), *v);
            }
            if (auto v = cfg.u64({"moe_num_experts"})) meta_u32(file, arch_key(arch, ".expert_count"), *v);
            if (auto v = cfg.u64({"moe_top_k"})) meta_u32(file, arch_key(arch, ".expert_used_count"), *v);
            if (auto v = cfg.u64({"moe_intermediate_size"})) {
                meta_u32(file, arch_key(arch, ".expert_feed_forward_length"), *v);
            }
            if (auto v = cfg.u64({"share_expert_dim"})) {
                meta_u32(file, arch_key(arch, ".expert_shared_feed_forward_length"), *v);
            }
            if (auto v = cfg.f64({"moe_router_scaling_factor"})) {
                meta_f32(file, arch_key(arch, ".expert_weights_scale"), *v);
            }
            if (auto v = cfg.boolean("norm_expert_weight")) {
                meta_bool(file, arch_key(arch, ".expert_weights_norm"), *v);
            }
            uint64_t leading_dense = 0;
            if (const Json* enum_json = cfg.find("moe_layers_enum");
                enum_json != nullptr && enum_json->type == Json::Type::String && !enum_json->str.empty()) {
                std::string text = enum_json->str;
                std::istringstream iss(text);
                std::string token;
                bool first = true;
                while (std::getline(iss, token, ',')) {
                    while (!token.empty() && (token.front() == ' ' || token.front() == '\t')) token.erase(token.begin());
                    while (!token.empty() && (token.back() == ' ' || token.back() == '\t')) token.pop_back();
                    if (token.empty()) continue;
                    uint64_t idx = 0;
                    bool digits = true;
                    for (char ch : token) {
                        if (ch < '0' || ch > '9') { digits = false; break; }
                        idx = idx * 10 + static_cast<uint64_t>(ch - '0');
                    }
                    if (!digits) continue;
                    if (first) { leading_dense = idx; first = false; }
                    else leading_dense = std::min(leading_dense, idx);
                }
            }
            meta_u32(file, arch_key(arch, ".leading_dense_block_count"), leading_dense);
            meta_u32(file, arch_key(arch, ".moe_every_n_layers"),
                     cfg.u64({"moe_every_n_layer"}).value_or(1));
            meta_f32(file, arch_key(arch, ".attention.layer_norm_rms_epsilon"),
                     cfg.f64({"rms_norm_eps"}).value_or(1e-5));
            auto pad_f32_array = [&](const char* key, const char* suffix) {
                const Json* arr = cfg.find(key);
                if (arr == nullptr || arr->type != Json::Type::Array) return;
                std::vector<float> values;
                for (uint64_t i = 0; i < total; ++i) {
                    if (i < arr->array.size()) {
                        auto v = json_f64(&arr->array[static_cast<size_t>(i)]);
                        values.push_back(v ? static_cast<float>(*v) : 0.0f);
                    } else {
                        values.push_back(0.0f);
                    }
                }
                meta_f32_array(file, arch_key(arch, suffix), values);
            };
            pad_f32_array("swiglu_limits", ".swiglu_clamp_exp");
            pad_f32_array("swiglu_limits_shared", ".swiglu_clamp_shexp");
            // rope_theta may be [full, local] (pinned pre-pass).
            if (const Json* rt = cfg.find("rope_theta");
                rt != nullptr && rt->type == Json::Type::Array && rt->array.size() >= 2) {
                if (auto full = json_f64(&rt->array[0])) {
                    meta_f32(file, arch_key(arch, ".rope.freq_base"), *full);
                }
                if (auto local = json_f64(&rt->array[1])) {
                    meta_f32(file, arch_key(arch, ".rope.freq_base_swa"), *local);
                }
            }
            break;
        }
        case SpecId::Deepseek: {
            // Pinned DeepseekModel.set_gguf_parameters (on top of base).
            const uint64_t rope_dim = cfg.u64({"head_dim"}).value_or(
                (geom.hidden && geom.heads && *geom.heads != 0) ? *geom.hidden / *geom.heads : 0);
            if (rope_dim != 0) meta_u32(file, arch_key(arch, ".rope.dimension_count"), rope_dim);
            meta_str(file, arch_key(arch, ".rope.scaling.type"), "none");
            if (auto v = cfg.u64({"first_k_dense_replace"})) {
                meta_u32(file, arch_key(arch, ".leading_dense_block_count"), *v);
            }
            if (auto v = cfg.u64({"vocab_size"})) meta_u32(file, arch_key(arch, ".vocab_size"), *v);
            if (auto v = cfg.u64({"moe_intermediate_size"})) {
                meta_u32(file, arch_key(arch, ".expert_feed_forward_length"), *v);
            }
            meta_f32(file, arch_key(arch, ".expert_weights_scale"), 1.0);
            if (auto v = cfg.u64({"n_routed_experts"})) meta_u32(file, arch_key(arch, ".expert_count"), *v);
            if (auto v = cfg.u64({"n_shared_experts"})) meta_u32(file, arch_key(arch, ".expert_shared_count"), *v);
            break;
        }
        case SpecId::Deepseek2:
        case SpecId::Deepseek32: {
            // Pinned DeepseekV2Model.set_gguf_parameters (on top of base);
            // V32 adds nextn + indexer keys below.
            const bool is_ocr = false; // OCR archs vision-owned, not routed here
            (void)is_ocr;
            // MLA converts to MQA: kv head count is forced to 1.
            meta_u32(file, arch_key(arch, ".attention.head_count_kv"), 1);
            meta_f32(file, arch_key(arch, ".attention.layer_norm_rms_epsilon"),
                     cfg.f64({"rms_norm_eps"}).value_or(1e-6));
            const bool has_moe = cfg.find("n_routed_experts") != nullptr;
            uint64_t leading_dense = 0;
            if (auto v = cfg.u64({"first_k_dense_replace"})) {
                leading_dense = *v;
            } else if (!has_moe) {
                leading_dense = geom.layers.value_or(0);
            }
            meta_u32(file, arch_key(arch, ".leading_dense_block_count"), leading_dense);
            if (auto v = cfg.u64({"vocab_size"})) meta_u32(file, arch_key(arch, ".vocab_size"), *v);
            if (auto v = cfg.u64({"q_lora_rank"})) {
                meta_u32(file, arch_key(arch, ".attention.q_lora_rank"), *v);
            }
            const uint64_t kv_lora = cfg.u64({"kv_lora_rank"}).value_or(512);
            const uint64_t rope_dim = cfg.u64({"qk_rope_head_dim"}).value_or(0);
            const uint64_t nope_dim = cfg.u64({"qk_nope_head_dim"}).value_or(0);
            const uint64_t v_dim = cfg.u64({"v_head_dim"}).value_or(0);
            meta_u32(file, arch_key(arch, ".attention.kv_lora_rank"), kv_lora);
            meta_u32(file, arch_key(arch, ".attention.key_length"), kv_lora + rope_dim);
            meta_u32(file, arch_key(arch, ".attention.value_length"), kv_lora);
            meta_u32(file, arch_key(arch, ".attention.key_length_mla"), nope_dim + rope_dim);
            meta_u32(file, arch_key(arch, ".attention.value_length_mla"), v_dim);
            if (auto v = cfg.u64({"moe_intermediate_size", "intermediate_size"})) {
                meta_u32(file, arch_key(arch, ".expert_feed_forward_length"), *v);
            }
            if (auto v = cfg.u64({"n_routed_experts"})) meta_u32(file, arch_key(arch, ".expert_count"), *v);
            meta_u32(file, arch_key(arch, ".expert_shared_count"),
                     cfg.u64({"n_shared_experts"}).value_or(0));
            if (auto v = cfg.f64({"routed_scaling_factor"})) {
                meta_f32(file, arch_key(arch, ".expert_weights_scale"), *v);
            }
            if (cfg.boolean("norm_topk_prob").value_or(false)) {
                meta_bool(file, arch_key(arch, ".expert_weights_norm"), true);
            }
            if (rope_dim != 0) meta_u32(file, arch_key(arch, ".rope.dimension_count"), rope_dim);
            if (auto mscale = cfg.rope_f64({"mscale_all_dim"})) {
                meta_f32(file, arch_key(arch, ".rope.scaling.yarn_log_multiplier"), 0.1 * *mscale);
            }
            if (spec.id == SpecId::Deepseek32) {
                const uint64_t n_nextn = cfg.u64({"num_nextn_predict_layers"}).value_or(0);
                if (n_nextn > 0) {
                    meta_u32(file, arch_key(arch, ".nextn_predict_layers"), n_nextn);
                    if (geom.layers) meta_u32(file, arch_key(arch, ".block_count"), *geom.layers + n_nextn);
                }
                if (auto v = cfg.u64({"index_n_heads"})) {
                    meta_u32(file, arch_key(arch, ".attention.indexer.head_count"), *v);
                }
                if (auto v = cfg.u64({"index_head_dim"})) {
                    meta_u32(file, arch_key(arch, ".attention.indexer.key_length"), *v);
                }
                if (auto v = cfg.u64({"index_topk"})) {
                    meta_u32(file, arch_key(arch, ".attention.indexer.top_k"), *v);
                }
            }
            break;
        }
        case SpecId::Glm4: {
            // Pinned Glm4Model.set_gguf_parameters (on top of base).
            const uint64_t rope_dim = cfg.u64({"head_dim"}).value_or(
                (geom.hidden && geom.heads && *geom.heads != 0) ? *geom.hidden / *geom.heads : 0);
            const double partial = cfg.rope_f64({"partial_rotary_factor"}).value_or(0.5);
            if (rope_dim != 0) {
                meta_u32(file, arch_key(arch, ".rope.dimension_count"),
                         static_cast<uint64_t>(static_cast<double>(rope_dim) * partial));
            }
            const uint64_t n_nextn = cfg.u64({"num_nextn_predict_layers"}).value_or(0);
            if (n_nextn > 0) {
                meta_u32(file, arch_key(arch, ".nextn_predict_layers"), n_nextn);
                if (geom.layers) meta_u32(file, arch_key(arch, ".block_count"), *geom.layers + n_nextn);
            }
            break;
        }
        case SpecId::Glm4Moe: {
            // Pinned Glm4MoeModel.set_gguf_parameters (on top of base).
            const uint64_t rope_dim = cfg.u64({"head_dim"}).value_or(
                (geom.hidden && geom.heads && *geom.heads != 0) ? *geom.hidden / *geom.heads : 0);
            const double partial = cfg.rope_f64({"partial_rotary_factor"}).value_or(0.5);
            if (rope_dim != 0) {
                meta_u32(file, arch_key(arch, ".rope.dimension_count"),
                         static_cast<uint64_t>(static_cast<double>(rope_dim) * partial));
            }
            if (auto v = cfg.u64({"n_routed_experts"})) meta_u32(file, arch_key(arch, ".expert_count"), *v);
            if (auto v = cfg.u64({"moe_intermediate_size"})) {
                meta_u32(file, arch_key(arch, ".expert_feed_forward_length"), *v);
            }
            if (auto v = cfg.u64({"n_shared_experts"})) meta_u32(file, arch_key(arch, ".expert_shared_count"), *v);
            if (auto v = cfg.u64({"first_k_dense_replace"})) {
                meta_u32(file, arch_key(arch, ".leading_dense_block_count"), *v);
            }
            meta_u32(file, arch_key(arch, ".expert_gating_func"), 2); // SIGMOID
            if (auto v = cfg.f64({"routed_scaling_factor"})) {
                meta_f32(file, arch_key(arch, ".expert_weights_scale"), *v);
            }
            if (auto v = cfg.boolean("norm_topk_prob")) {
                meta_bool(file, arch_key(arch, ".expert_weights_norm"), *v);
            }
            const uint64_t n_nextn = cfg.u64({"num_nextn_predict_layers"}).value_or(0);
            if (n_nextn > 0) {
                meta_u32(file, arch_key(arch, ".nextn_predict_layers"), n_nextn);
                if (geom.layers) meta_u32(file, arch_key(arch, ".block_count"), *geom.layers + n_nextn);
            }
            break;
        }
        case SpecId::GlmDsa: {
            // Pinned GlmMoeDsaModel.set_gguf_parameters (DeepseekV2 base +
            // partial rope dim + nextn + DSA indexer). Reuse deepseek2
            // fields via the shared case logic replicated here.
            meta_u32(file, arch_key(arch, ".attention.head_count_kv"), 1);
            meta_f32(file, arch_key(arch, ".attention.layer_norm_rms_epsilon"),
                     cfg.f64({"rms_norm_eps"}).value_or(1e-6));
            const bool has_moe = cfg.find("n_routed_experts") != nullptr;
            uint64_t leading_dense = 0;
            if (auto v = cfg.u64({"first_k_dense_replace"})) leading_dense = *v;
            else if (!has_moe) leading_dense = geom.layers.value_or(0);
            meta_u32(file, arch_key(arch, ".leading_dense_block_count"), leading_dense);
            if (auto v = cfg.u64({"vocab_size"})) meta_u32(file, arch_key(arch, ".vocab_size"), *v);
            const uint64_t kv_lora = cfg.u64({"kv_lora_rank"}).value_or(512);
            const uint64_t rope_dim = cfg.u64({"qk_rope_head_dim"}).value_or(0);
            const uint64_t nope_dim = cfg.u64({"qk_nope_head_dim"}).value_or(0);
            const uint64_t v_dim = cfg.u64({"v_head_dim"}).value_or(0);
            meta_u32(file, arch_key(arch, ".attention.kv_lora_rank"), kv_lora);
            meta_u32(file, arch_key(arch, ".attention.key_length"), kv_lora + rope_dim);
            meta_u32(file, arch_key(arch, ".attention.value_length"), kv_lora);
            meta_u32(file, arch_key(arch, ".attention.key_length_mla"), nope_dim + rope_dim);
            meta_u32(file, arch_key(arch, ".attention.value_length_mla"), v_dim);
            if (auto v = cfg.u64({"moe_intermediate_size", "intermediate_size"})) {
                meta_u32(file, arch_key(arch, ".expert_feed_forward_length"), *v);
            }
            if (auto v = cfg.u64({"n_routed_experts"})) meta_u32(file, arch_key(arch, ".expert_count"), *v);
            meta_u32(file, arch_key(arch, ".expert_shared_count"),
                     cfg.u64({"n_shared_experts"}).value_or(0));
            if (auto v = cfg.f64({"routed_scaling_factor"})) {
                meta_f32(file, arch_key(arch, ".expert_weights_scale"), *v);
            }
            if (cfg.boolean("norm_topk_prob").value_or(false)) {
                meta_bool(file, arch_key(arch, ".expert_weights_norm"), true);
            }
            const double partial = cfg.rope_f64({"partial_rotary_factor"}).value_or(1.0);
            meta_u32(file, arch_key(arch, ".rope.dimension_count"),
                     static_cast<uint64_t>(static_cast<double>(rope_dim) * partial));
            const uint64_t n_nextn = cfg.u64({"num_nextn_predict_layers"}).value_or(0);
            if (n_nextn > 0) {
                meta_u32(file, arch_key(arch, ".nextn_predict_layers"), n_nextn);
                if (geom.layers) meta_u32(file, arch_key(arch, ".block_count"), *geom.layers + n_nextn);
            }
            if (auto v = cfg.u64({"index_n_heads"})) {
                meta_u32(file, arch_key(arch, ".attention.indexer.head_count"), *v);
            }
            if (auto v = cfg.u64({"index_head_dim"})) {
                meta_u32(file, arch_key(arch, ".attention.indexer.key_length"), *v);
            }
            if (auto v = cfg.u64({"index_topk"})) {
                meta_u32(file, arch_key(arch, ".attention.indexer.top_k"), *v);
            }
            if (const Json* types = cfg.find("indexer_types");
                types != nullptr && types->type == Json::Type::Array) {
                std::vector<bool> flags;
                for (const Json& item : types->array) {
                    flags.push_back(item.type == Json::Type::String && item.str == "full");
                }
                meta_bool_array(file, arch_key(arch, ".attention.indexer.types"), flags);
            }
            break;
        }
        case SpecId::Glm4MoeLite: {
            // DeepseekV2Model metadata with NextN kept (pinned
            // Glm4MoeLiteModel: skip_mtp=False when nextn present).
            meta_u32(file, arch_key(arch, ".attention.head_count_kv"), 1);
            meta_f32(file, arch_key(arch, ".attention.layer_norm_rms_epsilon"),
                     cfg.f64({"rms_norm_eps"}).value_or(1e-6));
            const bool has_moe = cfg.find("n_routed_experts") != nullptr;
            uint64_t leading_dense = 0;
            if (auto v = cfg.u64({"first_k_dense_replace"})) leading_dense = *v;
            else if (!has_moe) leading_dense = geom.layers.value_or(0);
            meta_u32(file, arch_key(arch, ".leading_dense_block_count"), leading_dense);
            if (auto v = cfg.u64({"vocab_size"})) meta_u32(file, arch_key(arch, ".vocab_size"), *v);
            const uint64_t kv_lora = cfg.u64({"kv_lora_rank"}).value_or(512);
            const uint64_t rope_dim = cfg.u64({"qk_rope_head_dim"}).value_or(0);
            const uint64_t nope_dim = cfg.u64({"qk_nope_head_dim"}).value_or(0);
            const uint64_t v_dim = cfg.u64({"v_head_dim"}).value_or(0);
            meta_u32(file, arch_key(arch, ".attention.kv_lora_rank"), kv_lora);
            meta_u32(file, arch_key(arch, ".attention.key_length"), kv_lora + rope_dim);
            meta_u32(file, arch_key(arch, ".attention.value_length"), kv_lora);
            meta_u32(file, arch_key(arch, ".attention.key_length_mla"), nope_dim + rope_dim);
            meta_u32(file, arch_key(arch, ".attention.value_length_mla"), v_dim);
            if (auto v = cfg.u64({"moe_intermediate_size", "intermediate_size"})) {
                meta_u32(file, arch_key(arch, ".expert_feed_forward_length"), *v);
            }
            if (auto v = cfg.u64({"n_routed_experts"})) meta_u32(file, arch_key(arch, ".expert_count"), *v);
            meta_u32(file, arch_key(arch, ".expert_shared_count"),
                     cfg.u64({"n_shared_experts"}).value_or(0));
            if (rope_dim != 0) meta_u32(file, arch_key(arch, ".rope.dimension_count"), rope_dim);
            const uint64_t n_nextn = cfg.u64({"num_nextn_predict_layers"}).value_or(0);
            if (n_nextn > 0) {
                meta_u32(file, arch_key(arch, ".nextn_predict_layers"), n_nextn);
                if (geom.layers) meta_u32(file, arch_key(arch, ".block_count"), *geom.layers + n_nextn);
            }
            break;
        }
        case SpecId::HunyuanDense:
        case SpecId::HunyuanMoe: {
            // Pinned dynamic/xdrope NTK-aware rope scaling (on top of base).
            const Json* rope = cfg.rope_obj();
            const std::string rope_type = rope != nullptr && rope->find("rope_type") != nullptr &&
                                                  rope->find("rope_type")->type == Json::Type::String
                                              ? rope->find("rope_type")->str
                                              : "";
            if (rope_type == "dynamic" || rope_type == "xdrope") {
                const uint64_t dim = geom.head_dim.value_or(0);
                const double alpha = cfg.rope_f64({"alpha"}).value_or(spec.id == SpecId::HunyuanDense ? 50.0 : 1000.0);
                const double base = cfg.rope_f64({"rope_theta"}).value_or(10000.0);
                if (dim > 2) {
                    const double scaled_base = base * std::pow(alpha, static_cast<double>(dim) /
                                                                          static_cast<double>(dim - 2));
                    meta_f32(file, arch_key(arch, ".rope.freq_base"), scaled_base);
                }
                meta_str(file, arch_key(arch, ".rope.scaling.type"), "none");
                meta_f32(file, arch_key(arch, ".rope.scaling.factor"), 1.0);
                if (rope_type == "dynamic") {
                    meta_u32(file, arch_key(arch, ".rope.scaling.original_context_length"), 262144);
                    meta_u32(file, arch_key(arch, ".context_length"), 262144);
                }
            }
            if (spec.id == SpecId::HunyuanMoe) {
                if (auto v = cfg.u64({"intermediate_size"})) {
                    meta_u32(file, arch_key(arch, ".expert_shared_feed_forward_length"), *v);
                }
                if (const Json* arr = cfg.find("moe_intermediate_size");
                    arr != nullptr && arr->type == Json::Type::Array && !arr->array.empty()) {
                    if (auto v = json_u64(&arr->array[0])) {
                        meta_u32(file, arch_key(arch, ".expert_feed_forward_length"), *v);
                    }
                }
                if (const Json* arr = cfg.find("moe_topk");
                    arr != nullptr && arr->type == Json::Type::Array && !arr->array.empty()) {
                    if (auto v = json_u64(&arr->array[0])) {
                        meta_u32(file, arch_key(arch, ".expert_used_count"), *v);
                    }
                }
                if (const Json* arr = cfg.find("num_shared_expert");
                    arr != nullptr && arr->type == Json::Type::Array && !arr->array.empty()) {
                    if (auto v = json_u64(&arr->array[0])) {
                        meta_u32(file, arch_key(arch, ".expert_shared_count"), *v);
                    }
                }
            } else {
                // Dense: pinned pops num_experts unless > 1 (generic base
                // already skipped it via pop semantics approximation).
                if (auto v = cfg.u64({"num_experts"}); v && *v > 1) {
                    meta_u32(file, arch_key(arch, ".expert_count"), *v);
                } else {
                    erase_meta_key(file, arch_key(arch, ".expert_count"));
                }
            }
            break;
        }
        case SpecId::Minimax01: {
            // Pinned MiniMaxText01Model.set_gguf_parameters (on top of base).
            meta_f32(file, arch_key(arch, ".residual_scale"),
                     cfg.f64({"layernorm_full_attention_alpha"}).value_or(0.0));
            if (auto v = cfg.u64({"rotary_dim"})) {
                meta_u32(file, arch_key(arch, ".rope.dimension_count"), *v);
            }
            break;
        }
        case SpecId::MinimaxM2: {
            // Pinned MiniMaxM2Model.set_gguf_parameters (on top of base).
            if (auto v = cfg.u64({"intermediate_size"})) {
                meta_u32(file, arch_key(arch, ".expert_feed_forward_length"), *v);
            }
            if (auto v = cfg.u64({"rotary_dim"})) {
                meta_u32(file, arch_key(arch, ".rope.dimension_count"), *v);
            }
            break;
        }
        case SpecId::Plamo: {
            // Pinned PlamoModel.set_gguf_parameters (custom-only; context
            // hardcoded 4096 in config-less metadata, kv heads hardcoded 5).
            meta_u32(file, arch_key(arch, ".context_length"), 4096);
            if (geom.hidden) meta_u32(file, arch_key(arch, ".embedding_length"), *geom.hidden);
            if (auto v = cfg.u64({"intermediate_size"})) meta_u32(file, arch_key(arch, ".feed_forward_length"), *v);
            if (geom.layers) meta_u32(file, arch_key(arch, ".block_count"), *geom.layers);
            if (auto v = cfg.u64({"num_attention_heads"})) meta_u32(file, arch_key(arch, ".attention.head_count"), *v);
            meta_u32(file, arch_key(arch, ".attention.head_count_kv"), 5);
            if (auto v = cfg.f64({"rms_norm_eps"})) {
                meta_f32(file, arch_key(arch, ".attention.layer_norm_rms_epsilon"), *v);
            }
            break;
        }
        case SpecId::Plamo2: {
            // Pinned Plamo2Model.set_gguf_parameters (custom-only).
            if (auto v = cfg.u64({"vocab_size"})) meta_u32(file, arch_key(arch, ".vocab_size"), *v);
            const uint64_t layers = geom.layers.value_or(0);
            const uint64_t mamba_step = cfg.u64({"mamba_step"}).value_or(2);
            const bool mamba_enabled = cfg.boolean("mamba_enabled").value_or(true);
            if (mamba_enabled && layers != 0 && mamba_step != 0) {
                std::vector<uint32_t> kv_arr;
                std::vector<uint32_t> head_arr;
                for (uint64_t i = 0; i < layers; ++i) {
                    bool is_mamba;
                    if (layers <= (mamba_step / 2)) is_mamba = (i != layers - 1);
                    else is_mamba = (i % mamba_step) != (mamba_step / 2);
                    if (is_mamba) {
                        kv_arr.push_back(0);
                        head_arr.push_back(0);
                    } else {
                        kv_arr.push_back(static_cast<uint32_t>(cfg.u64({"num_key_value_heads"}).value_or(4)));
                        head_arr.push_back(static_cast<uint32_t>(cfg.u64({"num_attention_heads"}).value_or(32)));
                    }
                }
                meta_u32_array(file, arch_key(arch, ".attention.head_count_kv"), kv_arr);
                meta_u32_array(file, arch_key(arch, ".attention.head_count"), head_arr);
            }
            meta_u32(file, arch_key(arch, ".context_length"),
                     cfg.u64({"max_position_embeddings"}).value_or(2048));
            meta_u32(file, arch_key(arch, ".embedding_length"),
                     cfg.u64({"hidden_size"}).value_or(4096));
            const uint64_t per_head = cfg.u64({"hidden_size_per_head"}).value_or(128);
            meta_u32(file, arch_key(arch, ".attention.key_length"), per_head);
            meta_u32(file, arch_key(arch, ".attention.value_length"), per_head);
            if (geom.layers) meta_u32(file, arch_key(arch, ".block_count"), *geom.layers);
            meta_f32(file, arch_key(arch, ".attention.layer_norm_rms_epsilon"),
                     cfg.f64({"rms_norm_eps"}).value_or(1e-6));
            meta_f32(file, arch_key(arch, ".rope.freq_base"),
                     cfg.rope_f64({"rope_theta"}).value_or(10000.0));
            meta_u32(file, arch_key(arch, ".ssm.state_size"),
                     cfg.u64({"mamba_d_state"}).value_or(64));
            meta_u32(file, arch_key(arch, ".ssm.conv_kernel"),
                     cfg.u64({"mamba_d_conv"}).value_or(4));
            const uint64_t mamba_heads = cfg.u64({"mamba_num_heads"}).value_or(64);
            meta_u32(file, arch_key(arch, ".ssm.time_step_rank"), mamba_heads);
            meta_u32(file, arch_key(arch, ".ssm.inner_size"), mamba_heads * per_head);
            meta_u32(file, arch_key(arch, ".ssm.group_count"), 0);
            meta_u32(file, arch_key(arch, ".feed_forward_length"),
                     cfg.u64({"intermediate_size"}).value_or(13312));
            break;
        }
        case SpecId::Plamo3: {
            // Pinned Plamo3Model.set_gguf_parameters (on top of base).
            if (auto v = cfg.u64({"vocab_size"})) meta_u32(file, arch_key(arch, ".vocab_size"), *v);
            if (auto v = cfg.u64({"window_size", "sliding_window"})) {
                meta_u32(file, arch_key(arch, ".attention.sliding_window"), *v);
            }
            if (const Json* arr = cfg.find("sliding_window_pattern");
                arr != nullptr && arr->type == Json::Type::Array) {
                std::vector<bool> pattern;
                for (const Json& item : arr->array) {
                    pattern.push_back(item.type == Json::Type::Bool ? item.boolean : false);
                }
                if (!pattern.empty()) {
                    meta_bool_array(file, arch_key(arch, ".attention.sliding_window_pattern"), pattern);
                }
            }
            // Pinned __init__ mirrors flat rope_scaling_factor into YaRN rope
            // params (beta_fast 32 / beta_slow 1 / truncate False).
            const double factor = cfg.f64({"rope_scaling_factor"}).value_or(1.0);
            if (factor != 1.0 && cfg.rope_obj() == nullptr) {
                meta_str(file, arch_key(arch, ".rope.scaling.type"), "yarn");
                meta_f32(file, arch_key(arch, ".rope.scaling.factor"), factor);
                if (auto orig = cfg.u64({"initial_context_length"})) {
                    meta_u32(file, arch_key(arch, ".rope.scaling.original_context_length"), *orig);
                }
                meta_f32(file, arch_key(arch, ".rope.scaling.yarn_beta_fast"), 32.0);
                meta_f32(file, arch_key(arch, ".rope.scaling.yarn_beta_slow"), 1.0);
                meta_bool(file, arch_key(arch, ".rope.scaling.yarn_truncate"), false);
            }
            break;
        }
        case SpecId::Mimo2: {
            // Pinned MimoV2Model.set_gguf_parameters (on top of base).
            const uint64_t layers = geom.layers.value_or(0);
            const uint64_t mimo_nextn = 3;  // pinned hardcoded _n_nextn (count in safetensors)
            const uint64_t total = layers + mimo_nextn;
            std::vector<uint32_t> kv_arr;
            std::vector<bool> pattern;
            const uint64_t n_kv = cfg.u64({"num_key_value_heads"}).value_or(0);
            const uint64_t n_kv_swa = cfg.u64({"swa_num_key_value_heads"}).value_or(0);
            for (uint64_t i = 0; i < total; ++i) {
                bool swa = false;
                if (const Json* arr = cfg.find("hybrid_layer_pattern");
                    arr != nullptr && arr->type == Json::Type::Array && i < arr->array.size()) {
                    swa = json_u64(&arr->array[static_cast<size_t>(i)]).value_or(0) == 1;
                } else if (i >= layers) {
                    swa = true; // MTP blocks are SWA (pinned extension)
                }
                kv_arr.push_back(static_cast<uint32_t>(swa ? n_kv_swa : n_kv));
                pattern.push_back(swa);
            }
            if (!kv_arr.empty()) {
                meta_u32_array(file, arch_key(arch, ".attention.head_count_kv"), kv_arr);
                meta_bool_array(file, arch_key(arch, ".attention.sliding_window_pattern"), pattern);
            }
            if (auto v = cfg.u64({"sliding_window"})) {
                meta_u32(file, arch_key(arch, ".attention.sliding_window"), *v);
            }
            if (auto v = cfg.u64({"v_head_dim"})) {
                meta_u32(file, arch_key(arch, ".attention.value_length"), *v);
            }
            if (auto v = cfg.u64({"n_routed_experts"})) meta_u32(file, arch_key(arch, ".expert_count"), *v);
            if (auto v = cfg.u64({"moe_intermediate_size"})) {
                meta_u32(file, arch_key(arch, ".expert_feed_forward_length"), *v);
            }
            const uint64_t head_dim = cfg.u64({"head_dim"}).value_or(0);
            const double partial = cfg.rope_f64({"partial_rotary_factor"})
                                       .value_or(cfg.f64({"partial_rotary_factor"}).value_or(1.0));
            if (head_dim != 0) {
                meta_u32(file, arch_key(arch, ".rope.dimension_count"),
                         static_cast<uint64_t>(static_cast<double>(head_dim) * partial));
            }
            meta_f32(file, arch_key(arch, ".attention.layer_norm_rms_epsilon"),
                     cfg.f64({"layernorm_epsilon"}).value_or(1e-5));
            if (auto v = cfg.f64({"attention_value_scale"})) {
                meta_f32(file, arch_key(arch, ".attention.value_scale"), *v);
            }
            if (mimo_nextn > 0) {
                meta_u32(file, arch_key(arch, ".nextn_predict_layers"), mimo_nextn);
                meta_u32(file, arch_key(arch, ".block_count"), total);
            }
            break;
        }
        case SpecId::Zaya1: {
            // Pinned ZayaModel.set_gguf_parameters (custom-only; base set
            // replicated here since generic_meta is false).
            if (geom.layers) meta_u32(file, arch_key(arch, ".block_count"), *geom.layers);
            if (auto v = cfg.u64({"max_position_embeddings", "n_ctx", "n_positions", "max_length",
                                   "max_sequence_length", "model_max_length"})) {
                meta_u32(file, arch_key(arch, ".context_length"), *v);
            }
            if (geom.hidden) meta_u32(file, arch_key(arch, ".embedding_length"), *geom.hidden);
            if (auto v = cfg.u64({"intermediate_size", "n_inner", "hidden_dim"})) {
                meta_u32(file, arch_key(arch, ".feed_forward_length"), *v);
            }
            if (geom.heads) meta_u32(file, arch_key(arch, ".attention.head_count"), *geom.heads);
            if (geom.kv_heads) meta_u32(file, arch_key(arch, ".attention.head_count_kv"), *geom.kv_heads);
            if (auto theta = cfg.rope_f64({"rope_theta"})) {
                meta_f32(file, arch_key(arch, ".rope.freq_base"), *theta);
            }
            if (auto eps = cfg.f64({"rms_norm_eps", "norm_eps"})) {
                meta_f32(file, arch_key(arch, ".attention.layer_norm_rms_epsilon"), *eps);
            }
            if (auto eps = cfg.f64({"layer_norm_eps", "layer_norm_epsilon", "norm_epsilon"})) {
                meta_f32(file, arch_key(arch, ".attention.layer_norm_epsilon"), *eps);
            }
            if (auto v = cfg.u64({"num_local_experts", "num_experts", "n_routed_experts"})) {
                meta_u32(file, arch_key(arch, ".expert_count"), *v);
            }
            if (geom.head_dim_cfg) {
                meta_u32(file, arch_key(arch, ".attention.key_length"), *geom.head_dim_cfg);
                meta_u32(file, arch_key(arch, ".attention.value_length"), *geom.head_dim_cfg);
            }
            // Pinned extras: partial rope from rope_parameters.hybrid.
            const Json* rope_obj = cfg.rope_obj();
            const Json* hybrid = rope_obj != nullptr ? rope_obj->find("hybrid") : nullptr;
            const double partial = obj_f64(hybrid, {"partial_rotary_factor"}).value_or(
                cfg.rope_f64({"partial_rotary_factor"}).value_or(1.0));
            const uint64_t head_dim = cfg.u64({"head_dim"}).value_or(geom.head_dim.value_or(0));
            if (head_dim != 0) {
                meta_u32(file, arch_key(arch, ".rope.dimension_count"),
                         static_cast<uint64_t>(partial * static_cast<double>(head_dim)));
            }
            if (auto v = cfg.u64({"moe_intermediate_size"})) {
                meta_u32(file, arch_key(arch, ".expert_feed_forward_length"), *v);
            }
            if (auto v = cfg.u64({"cca_time0"})) {
                meta_u32(file, arch_key(arch, ".ssm.conv_kernel"), *v);
            }
            if (auto v = cfg.u64({"router_hidden_size"})) {
                meta_u32(file, arch_key(arch, ".router_hidden_size"), *v);
            }
            break;
        }
        case SpecId::Xing40: {
            // DeepseekV2Model metadata (shared case logic) + mHC + nextn.
            meta_u32(file, arch_key(arch, ".attention.head_count_kv"), 1);
            meta_f32(file, arch_key(arch, ".attention.layer_norm_rms_epsilon"),
                     cfg.f64({"rms_norm_eps"}).value_or(1e-6));
            const bool has_moe = cfg.find("n_routed_experts") != nullptr;
            uint64_t leading_dense = 0;
            if (auto v = cfg.u64({"first_k_dense_replace"})) leading_dense = *v;
            else if (!has_moe) leading_dense = geom.layers.value_or(0);
            meta_u32(file, arch_key(arch, ".leading_dense_block_count"), leading_dense);
            if (auto v = cfg.u64({"vocab_size"})) meta_u32(file, arch_key(arch, ".vocab_size"), *v);
            const uint64_t kv_lora = cfg.u64({"kv_lora_rank"}).value_or(512);
            const uint64_t rope_dim = cfg.u64({"qk_rope_head_dim"}).value_or(0);
            const uint64_t nope_dim = cfg.u64({"qk_nope_head_dim"}).value_or(0);
            const uint64_t v_dim = cfg.u64({"v_head_dim"}).value_or(0);
            meta_u32(file, arch_key(arch, ".attention.kv_lora_rank"), kv_lora);
            meta_u32(file, arch_key(arch, ".attention.key_length"), kv_lora + rope_dim);
            meta_u32(file, arch_key(arch, ".attention.value_length"), kv_lora);
            meta_u32(file, arch_key(arch, ".attention.key_length_mla"), nope_dim + rope_dim);
            meta_u32(file, arch_key(arch, ".attention.value_length_mla"), v_dim);
            if (auto v = cfg.u64({"moe_intermediate_size", "intermediate_size"})) {
                meta_u32(file, arch_key(arch, ".expert_feed_forward_length"), *v);
            }
            if (auto v = cfg.u64({"n_routed_experts"})) meta_u32(file, arch_key(arch, ".expert_count"), *v);
            meta_u32(file, arch_key(arch, ".expert_shared_count"),
                     cfg.u64({"n_shared_experts"}).value_or(0));
            if (rope_dim != 0) meta_u32(file, arch_key(arch, ".rope.dimension_count"), rope_dim);
            const uint64_t n_nextn = cfg.u64({"num_nextn_predict_layers"}).value_or(0);
            if (n_nextn > 0) {
                meta_u32(file, arch_key(arch, ".nextn_predict_layers"), n_nextn);
                if (geom.layers) meta_u32(file, arch_key(arch, ".block_count"), *geom.layers + n_nextn);
            }
            meta_u32(file, arch_key(arch, ".hyper_connection.count"),
                     cfg.u64({"hc_mult"}).value_or(1));
            meta_u32(file, arch_key(arch, ".hyper_connection.sinkhorn_iterations"),
                     cfg.u64({"hc_sinkhorn_iters"}).value_or(20));
            meta_f32(file, arch_key(arch, ".hyper_connection.epsilon"),
                     cfg.f64({"hc_eps"}).value_or(1e-6));
            break;
        }
        case SpecId::Dots3Note: {
            // DeepseekV2Model metadata with per-kind SWA geometry.
            meta_u32(file, arch_key(arch, ".attention.head_count_kv"), 1);
            meta_f32(file, arch_key(arch, ".attention.layer_norm_rms_epsilon"),
                     cfg.f64({"rms_norm_eps"}).value_or(1e-6));
            const bool has_moe = cfg.find("n_routed_experts") != nullptr;
            uint64_t leading_dense = 0;
            if (auto v = cfg.u64({"first_k_dense_replace"})) leading_dense = *v;
            else if (!has_moe) leading_dense = geom.layers.value_or(0);
            meta_u32(file, arch_key(arch, ".leading_dense_block_count"), leading_dense);
            if (auto v = cfg.u64({"vocab_size"})) meta_u32(file, arch_key(arch, ".vocab_size"), *v);
            const uint64_t kv_lora = cfg.u64({"kv_lora_rank"}).value_or(512);
            const uint64_t rope_dim = cfg.u64({"qk_rope_head_dim"}).value_or(0);
            const uint64_t nope_dim = cfg.u64({"qk_nope_head_dim"}).value_or(0);
            const uint64_t v_dim = cfg.u64({"v_head_dim"}).value_or(0);
            meta_u32(file, arch_key(arch, ".attention.kv_lora_rank"), kv_lora);
            meta_u32(file, arch_key(arch, ".attention.key_length"), kv_lora + rope_dim);
            meta_u32(file, arch_key(arch, ".attention.value_length"), kv_lora);
            meta_u32(file, arch_key(arch, ".attention.key_length_mla"), nope_dim + rope_dim);
            meta_u32(file, arch_key(arch, ".attention.value_length_mla"), v_dim);
            if (auto v = cfg.u64({"moe_intermediate_size", "intermediate_size"})) {
                meta_u32(file, arch_key(arch, ".expert_feed_forward_length"), *v);
            }
            if (auto v = cfg.u64({"n_routed_experts"})) meta_u32(file, arch_key(arch, ".expert_count"), *v);
            meta_u32(file, arch_key(arch, ".expert_shared_count"),
                     cfg.u64({"n_shared_experts"}).value_or(0));
            if (auto v = cfg.f64({"routed_scaling_factor"})) {
                meta_f32(file, arch_key(arch, ".expert_weights_scale"), *v);
            }
            if (rope_dim != 0) meta_u32(file, arch_key(arch, ".rope.dimension_count"), rope_dim);
            // Per-layer head array (pinned transforms num_attention_heads).
            {
                const uint64_t layers = geom.layers.value_or(0);
                const uint64_t n_nextn = cfg.u64({"num_nextn_predict_layers"}).value_or(0);
                const uint64_t total = layers + n_nextn;
                std::vector<uint32_t> head_arr;
                std::vector<bool> pattern;
                for (uint64_t i = 0; i < total; ++i) {
                    bool swa = i >= layers;
                    if (!swa) {
                        if (const Json* arr = cfg.find("layer_types");
                            arr != nullptr && arr->type == Json::Type::Array && i < arr->array.size()) {
                            const Json& item = arr->array[static_cast<size_t>(i)];
                            swa = item.type == Json::Type::String && item.str == "sliding_attention";
                        }
                    }
                    head_arr.push_back(static_cast<uint32_t>(
                        swa ? cfg.u64({"swa_num_attention_heads"}).value_or(0)
                            : cfg.u64({"num_attention_heads"}).value_or(0)));
                    pattern.push_back(swa);
                }
                if (!head_arr.empty()) {
                    meta_u32_array(file, arch_key(arch, ".attention.head_count"), head_arr);
                    meta_bool_array(file, arch_key(arch, ".attention.sliding_window_pattern"), pattern);
                }
            }
            if (auto v = cfg.u64({"sliding_window_size", "sliding_window"})) {
                meta_u32(file, arch_key(arch, ".attention.sliding_window"), *v);
            }
            const uint64_t swa_kv_lora = cfg.u64({"swa_kv_lora_rank"}).value_or(0);
            meta_u32(file, arch_key(arch, ".attention.kv_lora_rank_swa"), swa_kv_lora);
            meta_u32(file, arch_key(arch, ".attention.key_length_swa"),
                     swa_kv_lora + cfg.u64({"swa_qk_rope_head_dim"}).value_or(0));
            meta_u32(file, arch_key(arch, ".attention.value_length_swa"), swa_kv_lora);
            meta_u32(file, arch_key(arch, ".attention.key_length_mla_swa"),
                     cfg.u64({"swa_qk_nope_head_dim"}).value_or(0) +
                         cfg.u64({"swa_qk_rope_head_dim"}).value_or(0));
            meta_u32(file, arch_key(arch, ".attention.value_length_mla_swa"),
                     cfg.u64({"swa_v_head_dim"}).value_or(0));
            const uint64_t n_nextn = cfg.u64({"num_nextn_predict_layers"}).value_or(0);
            if (n_nextn > 0) {
                meta_u32(file, arch_key(arch, ".nextn_predict_layers"), n_nextn);
                if (geom.layers) meta_u32(file, arch_key(arch, ".block_count"), *geom.layers + n_nextn);
            }
            if (auto v = cfg.u64({"index_n_heads"})) {
                meta_u32(file, arch_key(arch, ".attention.indexer.head_count"), *v);
            }
            if (auto v = cfg.u64({"index_head_dim"})) {
                meta_u32(file, arch_key(arch, ".attention.indexer.key_length"), *v);
            }
            if (auto v = cfg.u64({"index_topk"})) {
                meta_u32(file, arch_key(arch, ".attention.indexer.top_k"), *v);
            }
            break;
        }
        case SpecId::HyV4: {
            // DeepseekV2Model metadata with derived leading-dense count
            // (pinned pop of n_group/topk_group==1 keys is a no-op here:
            // generic emission only writes them when present in config —
            // suppress explicitly to mirror the pop).
            meta_u32(file, arch_key(arch, ".attention.head_count_kv"), 1);
            meta_f32(file, arch_key(arch, ".attention.layer_norm_rms_epsilon"),
                     cfg.f64({"rms_norm_eps"}).value_or(1e-6));
            uint64_t leading_dense = cfg.u64({"first_k_dense_replace"}).value_or(0);
            if (const Json* types = cfg.find("mlp_layer_types");
                types != nullptr && types->type == Json::Type::Array && !types->array.empty()) {
                uint64_t lead = 0;
                for (const Json& item : types->array) {
                    if (item.type == Json::Type::String && item.str == "dense") ++lead;
                    else break;
                }
                leading_dense = lead;
            }
            meta_u32(file, arch_key(arch, ".leading_dense_block_count"), leading_dense);
            erase_meta_key(file, arch_key(arch, ".expert_group_count"));
            erase_meta_key(file, arch_key(arch, ".expert_group_used_count"));
            if (auto v = cfg.u64({"vocab_size"})) meta_u32(file, arch_key(arch, ".vocab_size"), *v);
            const uint64_t kv_lora = cfg.u64({"kv_lora_rank"}).value_or(512);
            const uint64_t rope_dim = cfg.u64({"qk_rope_head_dim"}).value_or(0);
            const uint64_t nope_dim = cfg.u64({"qk_nope_head_dim"}).value_or(0);
            const uint64_t v_dim = cfg.u64({"v_head_dim"}).value_or(0);
            meta_u32(file, arch_key(arch, ".attention.kv_lora_rank"), kv_lora);
            meta_u32(file, arch_key(arch, ".attention.key_length"), kv_lora + rope_dim);
            meta_u32(file, arch_key(arch, ".attention.value_length"), kv_lora);
            meta_u32(file, arch_key(arch, ".attention.key_length_mla"), nope_dim + rope_dim);
            meta_u32(file, arch_key(arch, ".attention.value_length_mla"), v_dim);
            if (auto v = cfg.u64({"moe_intermediate_size", "intermediate_size"})) {
                meta_u32(file, arch_key(arch, ".expert_feed_forward_length"), *v);
            }
            if (auto v = cfg.u64({"n_routed_experts"})) meta_u32(file, arch_key(arch, ".expert_count"), *v);
            meta_u32(file, arch_key(arch, ".expert_shared_count"),
                     cfg.u64({"n_shared_experts"}).value_or(0));
            if (auto v = cfg.f64({"routed_scaling_factor"})) {
                meta_f32(file, arch_key(arch, ".expert_weights_scale"), *v);
            }
            if (rope_dim != 0) meta_u32(file, arch_key(arch, ".rope.dimension_count"), rope_dim);
            // DSA indexer (full layers only; metadata mirrors deepseek32).
            if (auto v = cfg.u64({"index_n_heads"})) {
                meta_u32(file, arch_key(arch, ".attention.indexer.head_count"), *v);
            }
            if (auto v = cfg.u64({"index_head_dim"})) {
                meta_u32(file, arch_key(arch, ".attention.indexer.key_length"), *v);
            }
            if (auto v = cfg.u64({"index_topk"})) {
                meta_u32(file, arch_key(arch, ".attention.indexer.top_k"), *v);
            }
            if (const Json* types = cfg.find("indexer_types");
                types != nullptr && types->type == Json::Type::Array) {
                std::vector<bool> flags;
                for (const Json& item : types->array) {
                    flags.push_back(item.type == Json::Type::String && item.str == "full");
                }
                meta_bool_array(file, arch_key(arch, ".attention.indexer.types"), flags);
            }
            break;
        }
        case SpecId::BailingMoe3: {
            // Pinned BailingMoeV3Model.set_gguf_parameters (on top of base
            // with num_key_value_heads forced to 1 first).
            meta_u32(file, arch_key(arch, ".attention.head_count_kv"), 1);
            // Per-layer kv array overrides the scalar (pinned writes array).
            {
                const uint64_t layers = geom.layers.value_or(0);
                const uint64_t n_nextn = cfg.u64({"num_nextn_predict_layers"}).value_or(0);
                const uint64_t total = layers + n_nextn;
                const uint64_t group = cfg.u64({"layer_group_size"}).value_or(0);
                if (group != 0 && total != 0) {
                    std::vector<uint32_t> kv_arr;
                    for (uint64_t i = 0; i < total; ++i) {
                        const bool full_attn = i >= layers || (i + 1) % group == 0 ||
                                               i >= (layers / group) * group;
                        kv_arr.push_back(full_attn ? 1 : 0);
                    }
                    meta_u32_array(file, arch_key(arch, ".attention.head_count_kv"), kv_arr);
                }
            }
            if (auto v = cfg.u64({"vocab_size"})) meta_u32(file, arch_key(arch, ".vocab_size"), *v);
            meta_u32(file, arch_key(arch, ".ssm.conv_kernel"),
                     cfg.u64({"short_conv_kernel_size"}).value_or(0));
            if (auto v = cfg.u64({"head_dim"})) meta_u32(file, arch_key(arch, ".kda.head_dim"), *v);
            meta_bool(file, arch_key(arch, ".kda.safe_gate"),
                      cfg.boolean("kda_safe_gate").value_or(false));
            if (auto v = cfg.f64({"kda_lower_bound"})) {
                meta_f32(file, arch_key(arch, ".kda.gate_lower_bound"), *v);
            }
            const uint64_t kv_lora = cfg.u64({"kv_lora_rank"}).value_or(0);
            const uint64_t rope_dim = cfg.u64({"qk_rope_head_dim"}).value_or(0);
            const uint64_t nope_dim = cfg.u64({"qk_nope_head_dim"}).value_or(0);
            const uint64_t v_dim = cfg.u64({"v_head_dim"}).value_or(0);
            if (auto v = cfg.u64({"q_lora_rank"})) {
                meta_u32(file, arch_key(arch, ".attention.q_lora_rank"), *v);
            }
            meta_u32(file, arch_key(arch, ".attention.kv_lora_rank"), kv_lora);
            meta_u32(file, arch_key(arch, ".rope.dimension_count"), rope_dim);
            meta_u32(file, arch_key(arch, ".attention.key_length"), kv_lora + rope_dim);
            meta_u32(file, arch_key(arch, ".attention.key_length_mla"), nope_dim + rope_dim);
            meta_u32(file, arch_key(arch, ".attention.value_length_mla"), v_dim);
            if (auto v = cfg.u64({"moe_intermediate_size"})) {
                meta_u32(file, arch_key(arch, ".expert_feed_forward_length"), *v);
            }
            if (auto v = cfg.u64({"moe_shared_expert_intermediate_size"})) {
                meta_u32(file, arch_key(arch, ".expert_shared_feed_forward_length"), *v);
            }
            meta_u32(file, arch_key(arch, ".expert_shared_count"),
                     cfg.u64({"num_shared_experts"}).value_or(1));
            if (auto v = cfg.u64({"first_k_dense_replace"})) {
                meta_u32(file, arch_key(arch, ".leading_dense_block_count"), *v);
            }
            if (auto v = cfg.f64({"routed_scaling_factor"})) {
                meta_f32(file, arch_key(arch, ".expert_weights_scale"), *v);
            }
            if (auto v = cfg.boolean("norm_topk_prob")) {
                meta_bool(file, arch_key(arch, ".expert_weights_norm"), *v);
            }
            auto pad_clamp = [&](const char* key, const char* suffix) {
                const Json* arr = cfg.find(key);
                if (arr == nullptr || arr->type != Json::Type::Array) return;
                const uint64_t total = geom.layers.value_or(0) +
                                       cfg.u64({"num_nextn_predict_layers"}).value_or(0);
                std::vector<float> values;
                for (uint64_t i = 0; i < total; ++i) {
                    if (i < arr->array.size()) {
                        auto v = json_f64(&arr->array[static_cast<size_t>(i)]);
                        values.push_back(v ? static_cast<float>(*v) : 0.0f);
                    } else {
                        values.push_back(0.0f);
                    }
                }
                meta_f32_array(file, arch_key(arch, suffix), values);
            };
            pad_clamp("expert_swiglu_limit_list", ".swiglu_clamp_exp");
            pad_clamp("share_expert_swiglu_limit_list", ".swiglu_clamp_shexp");
            const uint64_t n_nextn = cfg.u64({"num_nextn_predict_layers"}).value_or(0);
            if (n_nextn > 0) {
                meta_u32(file, arch_key(arch, ".nextn_predict_layers"), n_nextn);
                if (geom.layers) meta_u32(file, arch_key(arch, ".block_count"), *geom.layers + n_nextn);
            }
            break;
        }
        case SpecId::Beam: {
            // Pinned BeamModel.set_gguf_parameters (on top of base).
            if (auto v = cfg.u64({"head_dim"})) {
                meta_u32(file, arch_key(arch, ".rope.dimension_count"), *v);
            }
            if (auto v = cfg.u64({"sliding_window"})) {
                meta_u32(file, arch_key(arch, ".attention.sliding_window"), *v);
            }
            if (auto pattern = cfg_bool_pattern(cfg, "layer_types", "sliding_attention")) {
                meta_bool_array(file, arch_key(arch, ".attention.sliding_window_pattern"), *pattern);
            }
            meta_f32(file, arch_key(arch, ".attention.temperature_scale"), 0.1);
            meta_u32(file, arch_key(arch, ".attention.temperature_length"), 2048);
            uint64_t n_dense = 0;
            if (const Json* mt = cfg.find("mlp_layer_types");
                mt != nullptr && mt->type == Json::Type::Array) {
                while (n_dense < mt->array.size() && mt->array[static_cast<size_t>(n_dense)].type == Json::Type::String &&
                       mt->array[static_cast<size_t>(n_dense)].str == "dense") {
                    ++n_dense;
                }
            }
            meta_u32(file, arch_key(arch, ".leading_dense_block_count"), n_dense);
            if (auto v = cfg.u64({"moe_intermediate_size"})) {
                meta_u32(file, arch_key(arch, ".expert_feed_forward_length"), *v);
            }
            meta_u32(file, arch_key(arch, ".expert_gating_func"), 2); // SIGMOID
            meta_bool(file, arch_key(arch, ".expert_weights_norm"),
                      cfg.boolean("norm_topk_prob").value_or(true));
            if (auto v = cfg.f64({"routed_scaling_factor"})) {
                meta_f32(file, arch_key(arch, ".expert_weights_scale"), *v);
            }
            if (auto v = cfg.f64({"final_logit_softcapping"})) {
                meta_f32(file, arch_key(arch, ".final_logit_softcapping"), *v);
            }
            break;
        }
        case SpecId::Llama4: {
            // Pinned Llama4Model.set_gguf_parameters (on top of LlamaModel).
            if (auto v = cfg.u64({"interleave_moe_layer_step"})) {
                meta_u32(file, arch_key(arch, ".interleave_moe_layer_step"), *v);
            }
            if (auto v = cfg.u64({"intermediate_size"})) {
                meta_u32(file, arch_key(arch, ".expert_feed_forward_length"), *v);
            }
            // Correct generic ff length: pinned renames intermediate_size_mlp.
            erase_meta_key(file, arch_key(arch, ".feed_forward_length"));
            if (auto v = cfg.u64({"intermediate_size_mlp", "intermediate_size"})) {
                meta_u32(file, arch_key(arch, ".feed_forward_length"), *v);
            }
            if (const Json* types = cfg.find("layer_types");
                types != nullptr && types->type == Json::Type::Array && !types->array.empty()) {
                bool all_full = true;
                for (const Json& item : types->array) {
                    if (item.type != Json::Type::String || item.str != "full_attention") all_full = false;
                }
                if (all_full) meta_u32(file, arch_key(arch, ".attention.sliding_window"), 0);
            }
            break;
        }
        case SpecId::Qwen3Next:
        case SpecId::CloverMoe:
        case SpecId::Qwen35:
        case SpecId::Qwen35Moe: {
            // Pinned Qwen3NextModel.set_gguf_parameters (on top of base).
            meta_u32(file, arch_key(arch, ".ssm.conv_kernel"),
                     cfg.u64({"linear_conv_kernel_dim"}).value_or(0));
            meta_u32(file, arch_key(arch, ".ssm.state_size"),
                     cfg.u64({"linear_key_head_dim"}).value_or(0));
            meta_u32(file, arch_key(arch, ".ssm.group_count"),
                     cfg.u64({"linear_num_key_heads"}).value_or(0));
            meta_u32(file, arch_key(arch, ".ssm.time_step_rank"),
                     cfg.u64({"linear_num_value_heads"}).value_or(0));
            meta_u32(file, arch_key(arch, ".ssm.inner_size"),
                     cfg.u64({"linear_value_head_dim"}).value_or(0) *
                         cfg.u64({"linear_num_value_heads"}).value_or(0));
            if (spec.id == SpecId::Qwen3Next || spec.id == SpecId::Qwen35 ||
                spec.id == SpecId::Qwen35Moe) {
                const uint64_t n_mtp = cfg.u64({"mtp_num_hidden_layers"}).value_or(0);
                if (const Json* types = cfg.find("layer_types");
                    types != nullptr && types->type == Json::Type::Array) {
                    std::vector<bool> recurrent;
                    for (const Json& item : types->array) {
                        recurrent.push_back(item.type == Json::Type::String && item.str == "linear_attention");
                    }
                    const uint64_t total = geom.layers.value_or(0) +
                                           cfg.u64({"num_nextn_predict_layers"}).value_or(0) + n_mtp;
                    while (recurrent.size() < total) recurrent.push_back(false);
                    meta_bool_array(file, arch_key(arch, ".attention.recurrent_layers"), recurrent);
                }
                meta_u32(file, arch_key(arch, ".full_attention_interval"),
                         cfg.u64({"full_attention_interval"}).value_or(4));
                if (n_mtp > 0) {
                    meta_u32(file, arch_key(arch, ".nextn_predict_layers"), n_mtp);
                }
            }
            if (spec.id == SpecId::Qwen35 || spec.id == SpecId::Qwen35Moe) {
                // Pinned _Qwen35MRopeMixin: dimension sections always
                // written (config mrope_section or upstream default).
                std::vector<uint32_t> sections = {11, 11, 10, 0};
                if (const Json* rope = cfg.rope_obj();
                    rope != nullptr) {
                    if (const Json* sec = rope->find("mrope_section");
                        sec != nullptr && sec->type == Json::Type::Array && !sec->array.empty()) {
                        sections.clear();
                        for (const Json& item : sec->array) {
                            sections.push_back(static_cast<uint32_t>(json_u64(&item).value_or(0)));
                        }
                    }
                }
                meta_u32_array(file, arch_key(arch, ".rope.dimension_sections"), sections);
            }
            const uint64_t rope_dim = cfg.u64({"head_dim"}).value_or(
                (geom.hidden && geom.heads && *geom.heads != 0) ? *geom.hidden / *geom.heads : 0);
            const double partial = cfg.rope_f64({"partial_rotary_factor"}).value_or(0.25);
            if (rope_dim != 0) {
                meta_u32(file, arch_key(arch, ".rope.dimension_count"),
                         static_cast<uint64_t>(static_cast<double>(rope_dim) * partial));
            }
            if (spec.id == SpecId::CloverMoe) {
                meta_u32(file, arch_key(arch, ".expert_shared_count"),
                         cfg.u64({"num_shared_experts"}).value_or(1));
            }
            break;
        }
        case SpecId::Metis16: {
            // Pinned Metis16Model.set_gguf_parameters extras (on top of base
            // with expanded block_count = passes * physical layers).
            const uint64_t n_pass = cfg.u64({"num_passes"}).value_or(0);
            const uint64_t n_layer = geom.layers.value_or(0);
            const uint64_t total = n_pass * n_layer;
            if (total != 0) meta_u32(file, arch_key(arch, ".block_count"), total);
            {
                std::set<uint64_t> attn_layers;
                if (const Json* arr = cfg.find("attention_layer_indices");
                    arr != nullptr && arr->type == Json::Type::Array) {
                    for (const Json& item : arr->array) {
                        if (auto n = json_u64(&item)) attn_layers.insert(*n);
                    }
                }
                std::vector<uint32_t> kv_arr;
                for (uint64_t i = 0; i < total; ++i) {
                    const uint64_t phys = n_layer != 0 ? i % n_layer : i;
                    kv_arr.push_back(attn_layers.count(phys) != 0
                                         ? static_cast<uint32_t>(cfg.u64({"num_key_value_heads"}).value_or(0))
                                         : 0);
                }
                if (!kv_arr.empty()) {
                    meta_u32_array(file, arch_key(arch, ".attention.head_count_kv"), kv_arr);
                }
                // Generic head_count stays scalar (pinned only overrides kv).
            }
            if (auto v = cfg.u64({"expert_intermediate_size"})) {
                meta_u32(file, arch_key(arch, ".expert_feed_forward_length"), *v);
            }
            if (auto v = cfg.u64({"shared_expert_intermediate_size"})) {
                meta_u32(file, arch_key(arch, ".expert_shared_feed_forward_length"), *v);
            }
            meta_u32(file, arch_key(arch, ".expert_shared_count"), 1);
            if (auto v = cfg.u64({"latent_dim"})) {
                meta_u32(file, arch_key(arch, ".moe_latent_size"), *v);
            }
            const uint64_t d_inner = cfg.u64({"mamba_expand"}).value_or(0) * geom.hidden.value_or(0);
            meta_u32(file, arch_key(arch, ".ssm.conv_kernel"),
                     cfg.u64({"mamba_d_conv"}).value_or(0));
            meta_u32(file, arch_key(arch, ".ssm.inner_size"), d_inner);
            meta_u32(file, arch_key(arch, ".ssm.state_size"),
                     cfg.u64({"mamba_d_state"}).value_or(0));
            meta_u32(file, arch_key(arch, ".ssm.time_step_rank"),
                     cfg.u64({"mamba_head_dim"}).value_or(0) != 0
                         ? d_inner / *cfg.u64({"mamba_head_dim"})
                         : 0);
            meta_u32(file, arch_key(arch, ".ssm.group_count"),
                     cfg.u64({"mamba_n_groups"}).value_or(0));
            if (auto v = cfg.f64({"mamba_norm_eps"})) {
                meta_f32(file, arch_key(arch, ".ssm.norm_epsilon"), *v);
            }
            meta_u32(file, arch_key(arch, ".hyper_connection.count"),
                     cfg.u64({"n_streams"}).value_or(0));
            meta_u32(file, arch_key(arch, ".metis.pass_count"), n_pass);
            if (auto v = cfg.u64({"memory_dim"})) meta_u32(file, arch_key(arch, ".metis.memory_length"), *v);
            if (auto v = cfg.u64({"route_feature_dim"})) meta_u32(file, arch_key(arch, ".metis.route_length"), *v);
            if (auto v = cfg.f64({"continuation_logit_limit"})) {
                meta_f32(file, arch_key(arch, ".metis.continuation_logit_limit"), *v);
            }
            if (auto v = cfg.u64({"attention_pass_lora_rank"})) {
                meta_u32(file, arch_key(arch, ".attention.pass_lora_rank"), *v);
            }
            break;
        }
        case SpecId::Raon1Mini: {
            // Pinned Raon1MiniModel.set_gguf_parameters (on top of base).
            const Json* rda_cfg = cfg.find("rda_config") != nullptr ? cfg.find("rda_config")
                                                                   : cfg.find("linear_attn_config");
            auto renamed_u64 = [&](const Json* obj, const char* nw, const char* old,
                                   uint64_t fallback) -> uint64_t {
                if (obj == nullptr) return fallback;
                const Json* a = obj->find(nw);
                if (a != nullptr && a->type != Json::Type::Null) {
                    if (auto v = json_u64(a)) return *v;
                }
                const Json* b = obj->find(old);
                if (b != nullptr && b->type != Json::Type::Null) {
                    if (auto v = json_u64(b)) return *v;
                }
                return fallback;
            };
            auto layer_set = [&](const char* nw, const char* old) -> std::set<uint64_t> {
                std::set<uint64_t> out;
                if (rda_cfg == nullptr) return out;
                const Json* arr = rda_cfg->find(nw);
                if (arr == nullptr || arr->type == Json::Type::Null) arr = rda_cfg->find(old);
                if (arr != nullptr && arr->type == Json::Type::Array) {
                    for (const Json& item : arr->array) {
                        if (auto n = json_u64(&item)) out.insert(*n);
                    }
                }
                return out;
            };
            const std::set<uint64_t> rda_layers = layer_set("rda_layers", "kda_layers");
            const uint64_t n_layer = geom.layers.value_or(0);
            if (auto v = cfg.u64({"vocab_size"})) meta_u32(file, arch_key(arch, ".vocab_size"), *v);
            {
                std::vector<uint32_t> kv_arr;
                for (uint64_t i = 0; i < n_layer; ++i) {
                    kv_arr.push_back(rda_layers.count(i + 1) != 0 ? 0 : 1);
                }
                if (!kv_arr.empty()) {
                    meta_u32_array(file, arch_key(arch, ".attention.head_count_kv"), kv_arr);
                }
            }
            meta_u32(file, arch_key(arch, ".ssm.conv_kernel"),
                     renamed_u64(rda_cfg, "conv_kernel_size", "short_conv_kernel_size", 0));
            meta_u32(file, arch_key(arch, ".ssm.time_step_rank"),
                     renamed_u64(cfg.root, "rda_decay_rank", "kda_decay_rank", 128));
            if (auto v = obj_u64(rda_cfg, {"head_dim"})) {
                meta_u32(file, arch_key(arch, ".kda.head_dim"), *v);
            }
            {
                const Json* bound = rda_cfg != nullptr ? rda_cfg->find("gate_lower_bound") : nullptr;
                if (bound == nullptr) {
                    meta_f32(file, arch_key(arch, ".kda.gate_lower_bound"), -5.0);
                } else if (bound->type != Json::Type::Null) {
                    if (auto v = json_f64(bound)) meta_f32(file, arch_key(arch, ".kda.gate_lower_bound"), *v);
                }
            }
            if (auto v = cfg.u64({"q_lora_rank"})) meta_u32(file, arch_key(arch, ".attention.q_lora_rank"), *v);
            if (auto v = cfg.u64({"kv_lora_rank"})) meta_u32(file, arch_key(arch, ".attention.kv_lora_rank"), *v);
            const uint64_t rope_dim = cfg.u64({"qk_rope_head_dim"}).value_or(0);
            const uint64_t nope_dim = cfg.u64({"qk_nope_head_dim"}).value_or(0);
            const uint64_t v_dim = cfg.u64({"v_head_dim"}).value_or(0);
            const uint64_t kv_lora = cfg.u64({"kv_lora_rank"}).value_or(0);
            meta_u32(file, arch_key(arch, ".rope.dimension_count"), rope_dim);
            meta_u32(file, arch_key(arch, ".attention.key_length"), kv_lora + rope_dim);
            meta_u32(file, arch_key(arch, ".attention.value_length"), kv_lora);
            meta_u32(file, arch_key(arch, ".attention.key_length_mla"), nope_dim + rope_dim);
            meta_u32(file, arch_key(arch, ".attention.value_length_mla"), v_dim);
            meta_f32(file, arch_key(arch, ".attention.latent_norm_rms_epsilon"),
                     cfg.f64({"mla_latent_norm_eps"}).value_or(1e-6));
            if (auto v = cfg.u64({"moe_intermediate_size"})) {
                meta_u32(file, arch_key(arch, ".expert_feed_forward_length"), *v);
            }
            if (auto v = cfg.u64({"num_shared_experts"})) {
                meta_u32(file, arch_key(arch, ".expert_shared_count"), *v);
            }
            if (auto v = cfg.u64({"first_k_dense_replace"})) {
                meta_u32(file, arch_key(arch, ".leading_dense_block_count"), *v);
            }
            if (auto v = cfg.f64({"routed_scaling_factor"})) {
                meta_f32(file, arch_key(arch, ".expert_weights_scale"), *v);
            }
            if (auto v = cfg.boolean("moe_renormalize")) {
                meta_bool(file, arch_key(arch, ".expert_weights_norm"), *v);
            }
            if (auto v = cfg.f64({"activation_situ_beta"})) {
                meta_f32(file, arch_key(arch, ".activation.situ_beta"), *v);
            }
            if (auto v = cfg.f64({"activation_situ_linear_beta"})) {
                meta_f32(file, arch_key(arch, ".activation.situ_linear_beta"), *v);
            }
            meta_u32(file, arch_key(arch, ".hyper_connection.count"),
                     renamed_u64(cfg.root, "raon_mhc_streams", "mhc_streams", 4));
            meta_f32(file, arch_key(arch, ".hyper_connection.epsilon"),
                     [&] {
                         if (auto v = cfg.f64({"raon_mhc_selector_eps"})) return *v;
                         if (auto v = cfg.f64({"mhc_selector_eps"})) return *v;
                         return 1e-5;
                     }());
            meta_f32(file, arch_key(arch, ".hyper_connection.magnitude"),
                     [&] {
                         if (auto v = cfg.f64({"raon_mhc_post_factor"})) return *v;
                         if (auto v = cfg.f64({"mhc_post_factor"})) return *v;
                         return 2.0;
                     }());
            break;
        }
        case SpecId::KimiLinear: {
            // Pinned KimiLinearModel.set_gguf_parameters (on top of base
            // with num_key_value_heads forced to 1 for MQA conversion).
            meta_u32(file, arch_key(arch, ".attention.head_count_kv"), 1);
            if (auto v = cfg.u64({"vocab_size"})) meta_u32(file, arch_key(arch, ".vocab_size"), *v);
            const Json* lin = cfg.find("linear_attn_config");
            if (lin != nullptr && lin->type == Json::Type::Object) {
                const uint64_t n_layer = geom.layers.value_or(0);
                std::set<uint64_t> full_layers;
                if (const Json* arr = lin->find("full_attn_layers");
                    arr != nullptr && arr->type == Json::Type::Array) {
                    for (const Json& item : arr->array) {
                        if (auto n = json_u64(&item)) full_layers.insert(*n);
                    }
                }
                std::vector<uint32_t> kv_arr;
                for (uint64_t i = 0; i < n_layer; ++i) {
                    kv_arr.push_back(full_layers.count(i + 1) != 0
                                         ? static_cast<uint32_t>(cfg.u64({"num_key_value_heads"}).value_or(1))
                                         : 0);
                }
                if (!kv_arr.empty()) {
                    meta_u32_array(file, arch_key(arch, ".attention.head_count_kv"), kv_arr);
                }
                if (auto v = obj_u64(lin, {"short_conv_kernel_size"})) {
                    meta_u32(file, arch_key(arch, ".ssm.conv_kernel"), *v);
                }
                if (auto v = obj_u64(lin, {"head_dim"})) {
                    meta_u32(file, arch_key(arch, ".kda.head_dim"), *v);
                }
            }
            if (auto v = cfg.u64({"q_lora_rank", "n_lora_q"})) {
                meta_u32(file, arch_key(arch, ".attention.q_lora_rank"), *v);
            }
            const uint64_t kv_lora = cfg.u64({"kv_lora_rank", "n_lora_kv"}).value_or(0);
            const uint64_t rope_dim = cfg.u64({"qk_rope_head_dim", "n_rot"}).value_or(0);
            const uint64_t nope_dim = cfg.u64({"qk_nope_head_dim"}).value_or(0);
            const uint64_t v_dim = cfg.u64({"n_embd_head_v_mla", "v_head_dim"}).value_or(0);
            if (kv_lora != 0) meta_u32(file, arch_key(arch, ".attention.kv_lora_rank"), kv_lora);
            if (rope_dim != 0) meta_u32(file, arch_key(arch, ".rope.dimension_count"), rope_dim);
            meta_u32(file, arch_key(arch, ".attention.key_length"), kv_lora + rope_dim);
            if (auto v = cfg.u64({"n_embd_head_k_mla"})) {
                meta_u32(file, arch_key(arch, ".attention.key_length_mla"), *v);
            } else if (nope_dim != 0) {
                meta_u32(file, arch_key(arch, ".attention.key_length_mla"), nope_dim + rope_dim);
            }
            if (v_dim != 0) meta_u32(file, arch_key(arch, ".attention.value_length_mla"), v_dim);
            if (auto v = cfg.u64({"moe_intermediate_size"})) {
                meta_u32(file, arch_key(arch, ".expert_feed_forward_length"), *v);
            }
            if (auto v = cfg.u64({"num_shared_experts"})) {
                meta_u32(file, arch_key(arch, ".expert_shared_count"), *v);
            }
            if (auto v = cfg.u64({"first_k_dense_replace"})) {
                meta_u32(file, arch_key(arch, ".leading_dense_block_count"), *v);
            }
            if (auto v = cfg.f64({"routed_scaling_factor"})) {
                meta_f32(file, arch_key(arch, ".expert_weights_scale"), *v);
            }
            break;
        }
        case SpecId::Lfm2:
        case SpecId::Lfm2Moe: {
            // Pinned LFM2Model.set_gguf_parameters (on top of base with
            // per-layer kv array; ff length via lfm2_feed_forward_length).
            {
                std::vector<uint32_t> kv_arr;
                if (const Json* types = cfg.find("layer_types");
                    types != nullptr && types->type == Json::Type::Array) {
                    for (const Json& item : types->array) {
                        const bool is_conv = item.type == Json::Type::String && item.str == "conv";
                        kv_arr.push_back(is_conv ? 0 : static_cast<uint32_t>(
                            cfg.u64({"num_key_value_heads"}).value_or(0)));
                    }
                }
                if (!kv_arr.empty()) {
                    meta_u32_array(file, arch_key(arch, ".attention.head_count_kv"), kv_arr);
                }
            }
            if (auto v = cfg.u64({"vocab_size"})) meta_u32(file, arch_key(arch, ".vocab_size"), *v);
            if (auto v = cfg.u64({"conv_L_cache"})) {
                meta_u32(file, arch_key(arch, ".shortconv.l_cache"), *v);
            }
            if (auto v = cfg.f64({"norm_eps"})) {
                meta_f32(file, arch_key(arch, ".attention.layer_norm_rms_epsilon"), *v);
            }
            // lfm2_feed_forward_length (pinned helper).
            {
                uint64_t ff_dim = cfg.u64({"block_ff_dim", "intermediate_size"}).value_or(0);
                const bool adjust = cfg.boolean("block_auto_adjust_ff_dim").value_or(false);
                if (adjust) {
                    ff_dim = static_cast<uint64_t>(2.0 * static_cast<double>(ff_dim) / 3.0);
                    if (auto mult = cfg.f64({"block_ffn_dim_multiplier"})) {
                        ff_dim = static_cast<uint64_t>(*mult * static_cast<double>(ff_dim));
                    }
                    const uint64_t multiple = cfg.u64({"block_multiple_of"}).value_or(1);
                    if (multiple != 0 && ff_dim % multiple != 0) {
                        ff_dim += multiple - (ff_dim % multiple);
                    }
                }
                if (ff_dim != 0) meta_u32(file, arch_key(arch, ".feed_forward_length"), ff_dim);
            }
            if (spec.id == SpecId::Lfm2) {
                bool is_d1 = false;
                if (const Json* a = cfg.find("architectures");
                    a != nullptr && a->type == Json::Type::Array && !a->array.empty() &&
                    a->array[0].type == Json::Type::String && a->array[0].str == "D1Model") {
                    is_d1 = true;
                }
                if (is_d1) {
                    meta_str(file, arch_key(arch, ".decision.type"), "lfm2-d1");
                    // Pinned D1Model adds a systemone chat template; Fusion's
                    // converter does not emit chat templates for any arch.
                }
            }
            break;
        }
        case SpecId::Lfm3: {
            // Pinned LFM3Model.set_gguf_parameters (on top of base).
            {
                std::vector<uint32_t> kv_arr;
                std::vector<bool> pattern;
                if (const Json* types = cfg.find("layer_types");
                    types != nullptr && types->type == Json::Type::Array) {
                    for (const Json& item : types->array) {
                        const std::string t = item.type == Json::Type::String ? item.str : "";
                        kv_arr.push_back(t == "conv" ? 0 : static_cast<uint32_t>(
                            cfg.u64({"num_key_value_heads"}).value_or(0)));
                        pattern.push_back(t == "sliding_attention");
                    }
                }
                if (!kv_arr.empty()) {
                    meta_u32_array(file, arch_key(arch, ".attention.head_count_kv"), kv_arr);
                    meta_bool_array(file, arch_key(arch, ".attention.sliding_window_pattern"), pattern);
                }
            }
            if (auto v = cfg.u64({"head_dim"})) {
                meta_u32(file, arch_key(arch, ".rope.dimension_count"), *v);
            }
            if (auto v = cfg.u64({"sliding_window"})) {
                meta_u32(file, arch_key(arch, ".attention.sliding_window"), *v);
            }
            if (auto v = cfg.u64({"conv_L_cache"})) {
                meta_u32(file, arch_key(arch, ".shortconv.l_cache"), *v);
            }
            break;
        }
        case SpecId::GraniteSwitch: {
            // Pinned GraniteSwitchModel.set_gguf_parameters extras.
            if (!cfg.u64({"num_local_experts"})) {
                meta_u32(file, arch_key(arch, ".expert_used_count"), 0);
            }
            meta_u32(file, arch_key(arch, ".adapters.count"),
                     cfg.u64({"num_adapters"}).value_or(0));
            meta_u32(file, arch_key(arch, ".adapters.lora_rank"),
                     cfg.u64({"max_lora_rank"}).value_or(0));
            auto id_array = [&](const char* key, const char* suffix) {
                const Json* arr = cfg.find(key);
                if (arr == nullptr || arr->type != Json::Type::Array) return;
                std::vector<uint32_t> ids;
                for (const Json& item : arr->array) {
                    auto n = json_u64(&item);
                    ids.push_back(n ? static_cast<uint32_t>(*n) : 0);
                }
                meta_u32_array(file, arch_key(arch, suffix), ids);
            };
            id_array("adapter_token_ids", ".adapters.token_ids_activate");
            id_array("adapter_substitute_token_ids", ".adapters.token_ids_substitute");
            bool has_decision = false;
            if (const Json* names = cfg.find("adapter_names");
                names != nullptr && names->type == Json::Type::Array) {
                for (const Json& item : names->array) {
                    if (item.type == Json::Type::String && item.str == "decision") has_decision = true;
                }
            }
            if (has_decision) {
                meta_str(file, arch_key(arch, ".decision.type"), "granite-switch");
                // Pinned also writes a systemone chat template; Fusion's
                // converter does not emit chat templates for any arch.
            }
            meta_f32(file, arch_key(arch, ".adapters.router_gain"),
                     cfg.f64({"control_token_gain"}).value_or(15.0));
            break;
        }
        case SpecId::NemotronH: {
            // Pinned NemotronHModel.set_gguf_parameters extras (on top of
            // GraniteHybrid/Mamba2 base).
            const uint64_t head_dim = cfg.u64({"head_dim", "attention_head_dim"}).value_or(0);
            if (head_dim == 0) break;
            meta_u32(file, arch_key(arch, ".attention.key_length"), head_dim);
            meta_u32(file, arch_key(arch, ".attention.value_length"), head_dim);
            {
                const uint64_t d_model = cfg.u64({"hidden_size", "d_model"}).value_or(0);
                uint64_t num_heads = cfg.u64({"mamba_num_heads", "num_heads"}).value_or(0);
                if (const Json* sub = cfg.find("mamba")) {
                    if (num_heads == 0) num_heads = obj_u64(sub, {"num_heads"}).value_or(0);
                }
                meta_u32(file, arch_key(arch, ".ssm.inner_size"), num_heads * d_model);
                meta_u32(file, arch_key(arch, ".ssm.conv_kernel"),
                         cfg.u64({"mamba_d_conv"}).value_or([&] {
                             if (const Json* sub = cfg.find("mamba")) return obj_u64(sub, {"d_conv"}).value_or(0);
                             return uint64_t{0};
                         }()));
                meta_u32(file, arch_key(arch, ".ssm.state_size"),
                         cfg.u64({"mamba_d_state"}).value_or([&] {
                             if (const Json* sub = cfg.find("mamba")) return obj_u64(sub, {"d_state"}).value_or(0);
                             return uint64_t{0};
                         }()));
            }
            const bool is_moe = cfg.find("num_experts_per_tok") != nullptr;
            const uint64_t n_layer = geom.layers.value_or(0);
            const uint64_t n_nextn = cfg.u64({"num_nextn_predict_layers"}).value_or(0);
            const uint64_t total = n_layer + ((is_moe && n_nextn == 1) ? 1 : 0);
            if (is_moe) {
                const uint64_t moe_inter = cfg.u64({"moe_intermediate_size"}).value_or(0);
                std::vector<uint32_t> ff_arr;
                for (uint64_t i = 0; i < total; ++i) {
                    ff_arr.push_back(moe_inter != 0 ? static_cast<uint32_t>(moe_inter) : 0);
                }
                if (!ff_arr.empty()) {
                    meta_u32_array(file, arch_key(arch, ".feed_forward_length"), ff_arr);
                }
                if (auto v = cfg.u64({"num_experts_per_tok"})) {
                    meta_u32(file, arch_key(arch, ".expert_used_count"), *v);
                }
                if (moe_inter != 0) meta_u32(file, arch_key(arch, ".expert_feed_forward_length"), moe_inter);
                if (auto v = cfg.u64({"moe_shared_expert_intermediate_size"})) {
                    meta_u32(file, arch_key(arch, ".expert_shared_feed_forward_length"), *v);
                }
                if (auto v = cfg.u64({"n_routed_experts"})) meta_u32(file, arch_key(arch, ".expert_count"), *v);
                if (auto v = cfg.u64({"n_shared_experts"})) meta_u32(file, arch_key(arch, ".expert_shared_count"), *v);
                if (auto v = cfg.boolean("norm_topk_prob")) {
                    meta_bool(file, arch_key(arch, ".expert_weights_norm"), *v);
                }
                if (auto v = cfg.f64({"routed_scaling_factor"})) {
                    meta_f32(file, arch_key(arch, ".expert_weights_scale"), *v);
                }
                if (auto v = cfg.u64({"n_group"})) meta_u32(file, arch_key(arch, ".expert_group_count"), *v);
                if (auto v = cfg.u64({"moe_latent_size"})) {
                    meta_u32(file, arch_key(arch, ".moe_latent_size"), *v);
                }
                if (n_nextn == 1 && total > n_layer) {
                    meta_u32(file, arch_key(arch, ".nextn_predict_layers"), n_nextn);
                    meta_u32(file, arch_key(arch, ".block_count"), total);
                }
            } else {
                const uint64_t n_ff = cfg.u64({"intermediate_size", "n_inner", "hidden_dim"}).value_or(0);
                std::vector<uint32_t> ff_arr;
                for (uint64_t i = 0; i < n_layer; ++i) {
                    ff_arr.push_back(static_cast<uint32_t>(n_ff));
                }
                if (!ff_arr.empty()) {
                    meta_u32_array(file, arch_key(arch, ".feed_forward_length"), ff_arr);
                }
            }
            break;
        }
        case SpecId::MinimaxM3: {
            // Pinned MiniMaxM3Model extras (on top of MiniMaxM2 base).
            if (auto v = cfg.u64({"n_shared_experts"})) {
                meta_u32(file, arch_key(arch, ".expert_shared_count"), *v);
            }
            if (auto v = cfg.f64({"routed_scaling_factor"})) {
                meta_f32(file, arch_key(arch, ".expert_weights_scale"), *v);
            }
            meta_bool(file, arch_key(arch, ".expert_weights_norm"), true);
            if (const Json* sac = cfg.find("sparse_attention_config");
                sac != nullptr && sac->type == Json::Type::Object) {
                if (auto v = obj_u64(sac, {"sparse_num_index_heads"})) {
                    meta_u32(file, arch_key(arch, ".attention.indexer.head_count"), *v);
                }
                if (auto v = obj_u64(sac, {"sparse_index_dim"})) {
                    meta_u32(file, arch_key(arch, ".attention.indexer.key_length"), *v);
                }
                if (auto v = obj_u64(sac, {"sparse_topk_blocks"})) {
                    meta_u32(file, arch_key(arch, ".attention.indexer.top_k"), *v);
                }
                if (auto v = obj_u64(sac, {"sparse_block_size"})) {
                    meta_u32(file, arch_key(arch, ".attention.indexer.block_size"), *v);
                }
                if (auto v = obj_u64(sac, {"sparse_local_block"})) {
                    meta_u32(file, arch_key(arch, ".attention.indexer.local_blocks"), *v);
                }
                if (const Json* freq = sac->find("sparse_attention_freq");
                    freq != nullptr && freq->type == Json::Type::Array) {
                    std::vector<bool> flags;
                    for (const Json& item : freq->array) {
                        flags.push_back(item.type == Json::Type::Bool ? item.boolean : false);
                    }
                    meta_bool_array(file, arch_key(arch, ".attention.indexer.types"), flags);
                }
            }
            uint64_t n_dense = 0;
            if (const Json* freq = cfg.find("moe_layer_freq");
                freq != nullptr && freq->type == Json::Type::Array) {
                for (const Json& item : freq->array) {
                    if (json_u64(&item).value_or(1) == 0) ++n_dense;
                    else break;
                }
            }
            meta_u32(file, arch_key(arch, ".leading_dense_block_count"), n_dense);
            break;
        }
        case SpecId::MistralMoe: {
            // DeepseekV2Model metadata (mistral-format keys remapped in
            // validation) + mistral yarn/temp extras.
            meta_u32(file, arch_key(arch, ".attention.head_count_kv"), 1);
            meta_f32(file, arch_key(arch, ".attention.layer_norm_rms_epsilon"),
                     cfg.f64({"rms_norm_eps", "norm_eps"}).value_or(1e-6));
            uint64_t leading_dense = 0;
            if (const Json* moe = cfg.find("moe");
                moe != nullptr && moe->type == Json::Type::Object) {
                if (auto v = obj_u64(moe, {"first_k_dense_replace"})) leading_dense = *v;
            } else if (auto v = cfg.u64({"first_k_dense_replace"})) {
                leading_dense = *v;
            }
            meta_u32(file, arch_key(arch, ".leading_dense_block_count"), leading_dense);
            if (auto v = cfg.u64({"vocab_size"})) meta_u32(file, arch_key(arch, ".vocab_size"), *v);
            const uint64_t kv_lora = cfg.u64({"kv_lora_rank"}).value_or(512);
            const uint64_t rope_dim = cfg.u64({"qk_rope_head_dim"}).value_or(0);
            const uint64_t nope_dim = cfg.u64({"qk_nope_head_dim"}).value_or(0);
            const uint64_t v_dim = cfg.u64({"v_head_dim"}).value_or(0);
            meta_u32(file, arch_key(arch, ".attention.kv_lora_rank"), kv_lora);
            meta_u32(file, arch_key(arch, ".attention.key_length"), kv_lora + rope_dim);
            meta_u32(file, arch_key(arch, ".attention.value_length"), kv_lora);
            meta_u32(file, arch_key(arch, ".attention.key_length_mla"), nope_dim + rope_dim);
            meta_u32(file, arch_key(arch, ".attention.value_length_mla"), v_dim);
            uint64_t moe_inter = cfg.u64({"moe_intermediate_size"}).value_or(0);
            if (moe_inter == 0) {
                if (const Json* moe = cfg.find("moe")) {
                    moe_inter = obj_u64(moe, {"expert_hidden_dim"}).value_or(0);
                }
            }
            if (moe_inter != 0) meta_u32(file, arch_key(arch, ".expert_feed_forward_length"), moe_inter);
            uint64_t n_routed = cfg.u64({"n_routed_experts"}).value_or(0);
            if (n_routed == 0) {
                if (const Json* moe = cfg.find("moe")) {
                    n_routed = obj_u64(moe, {"num_experts"}).value_or(0);
                }
            }
            if (n_routed != 0) meta_u32(file, arch_key(arch, ".expert_count"), n_routed);
            meta_u32(file, arch_key(arch, ".expert_shared_count"),
                     cfg.u64({"n_shared_experts"}).value_or(0));
            double scale = cfg.f64({"routed_scaling_factor"}).value_or(0.0);
            if (scale == 0.0) {
                if (const Json* moe = cfg.find("moe")) {
                    scale = obj_f64(moe, {"routed_scale"}).value_or(0.0);
                }
            }
            if (scale != 0.0) meta_f32(file, arch_key(arch, ".expert_weights_scale"), scale);
            if (rope_dim != 0) meta_u32(file, arch_key(arch, ".rope.dimension_count"), rope_dim);
            if (const Json* yarn = cfg.find("yarn");
                yarn != nullptr && yarn->type == Json::Type::Object) {
                meta_str(file, arch_key(arch, ".rope.scaling.type"), "yarn");
                if (auto v = obj_f64(yarn, {"factor"})) {
                    meta_f32(file, arch_key(arch, ".rope.scaling.factor"), *v);
                }
                if (auto v = obj_f64(yarn, {"beta"})) {
                    meta_f32(file, arch_key(arch, ".rope.scaling.yarn_beta_fast"), *v);
                }
                if (auto v = obj_f64(yarn, {"alpha"})) {
                    meta_f32(file, arch_key(arch, ".rope.scaling.yarn_beta_slow"), *v);
                }
                const bool apply_scale = [&yarn] {
                    const Json* v = yarn->find("apply_scale");
                    return v != nullptr && v->type == Json::Type::Bool && v->boolean;
                }();
                meta_f32(file, arch_key(arch, ".rope.scaling.yarn_log_multiplier"),
                         apply_scale ? 0.0 : 1.0);
                if (auto v = obj_u64(yarn, {"original_max_position_embeddings"})) {
                    meta_u32(file, arch_key(arch, ".rope.scaling.original_context_length"), *v);
                    meta_u32(file, arch_key(arch, ".attention.temperature_length"), *v);
                }
                // Pinned MistralMoe also writes yarn_log_mul(0.1) after the
                // mistral-config 1.0/0.0 value (writer overwrite semantics).
                meta_f32(file, arch_key(arch, ".rope.scaling.yarn_log_multiplier"), 0.1);
            }
            if (const Json* l4 = cfg.find("llama_4_scaling");
                l4 != nullptr && l4->type == Json::Type::Object) {
                if (auto v = obj_f64(l4, {"beta"})) {
                    meta_f32(file, arch_key(arch, ".attention.temperature_scale"), *v);
                }
            }
            break;
        }
        case SpecId::Eagle3: {
            // Pinned LlamaModel eagle3 extras (target facts resolved by
            // the caller from --target-model-dir); vocab_size overwritten
            // with the target tokenizer vocab (writer overwrite semantics).
            if (eagle_target != nullptr) {
                meta_u32_array(file, arch_key(arch, ".target_layers"), eagle_target->layers);
                meta_u32(file, arch_key(arch, ".target_hidden_size"), eagle_target->hidden);
                meta_bool(file, arch_key(arch, ".norm_before_residual"),
                          eagle_target->norm_before_residual);
                meta_bool(file, arch_key(arch, ".norm_before_fc"), eagle_target->norm_before_fc);
                meta_u32(file, arch_key(arch, ".vocab_size"), eagle_target->vocab);
            }
            break;
        }
        default:
            break;
    }
}

// Legacy L8 llama/qwen2 emission, preserved byte-for-byte in key set/order.
void emit_legacy_metadata(const ArchSpec& spec, const HfConfigView& cfg, uint64_t hidden_size, uint64_t intermediate_size,
                          uint64_t block_count, uint64_t head_count, uint64_t head_count_kv, uint64_t head_dim,
                          bool has_attention_bias, ModelWireFile& file) {
    const std::string arch = spec.wire_arch;
    auto add_u32 = [&file, &arch](const char* suffix, uint64_t value) {
        file.metadata.emplace_back(arch + suffix, ModelWireValue::make_uint32(static_cast<uint32_t>(value)));
    };
    add_u32(".context_length", cfg.u64({"max_position_embeddings"}).value_or(0));
    add_u32(".embedding_length", hidden_size);
    add_u32(".block_count", block_count);
    add_u32(".feed_forward_length", intermediate_size);
    add_u32(".attention.head_count", head_count);
    add_u32(".attention.head_count_kv", head_count_kv);
    add_u32(".rope.dimension_count", head_dim);
    if (auto eps = cfg.f64({"rms_norm_eps"}); eps && cfg.find("rms_norm_eps") != nullptr &&
        cfg.find("rms_norm_eps")->type == Json::Type::Number) {
        file.metadata.emplace_back(arch + ".attention.layer_norm_rms_epsilon",
                                   ModelWireValue::make_float32(static_cast<float>(*eps)));
    }
    if (auto theta = cfg.f64({"rope_theta"}); theta && cfg.find("rope_theta") != nullptr &&
        cfg.find("rope_theta")->type == Json::Type::Number) {
        file.metadata.emplace_back(arch + ".rope.freq_base", ModelWireValue::make_float32(static_cast<float>(*theta)));
    }
    if (has_attention_bias) {
        file.metadata.emplace_back(arch + ".attention.bias", ModelWireValue::make_bool(true));
    }
}

} // namespace

std::vector<std::string> hf_supported_wire_architectures() {
    std::vector<std::string> out;
    std::set<std::string> seen;
    for (const ArchSpec& spec : specs()) {
        if (seen.insert(spec.wire_arch).second) out.emplace_back(spec.wire_arch);
    }
    return out;
}

bool map_hf_tensor_name(const std::string& hf_name, const std::string& architecture, std::string& wire_name) {
    const ArchSpec* spec = find_spec_by_wire(architecture);
    if (spec == nullptr) return false;
    return map_with_rules(hf_name, spec->rules, wire_name);
}

void convert_hf_dir_to_model_wire(const std::string& input_dir, const std::string& output_path,
                                  const HfConversionOptions& options, HfConversionReport& report) {
    report = HfConversionReport{};
    auto fail = [&report](std::string message) { report.errors.push_back(std::move(message)); };

    auto config_text = read_text_file(input_dir + "/config.json");
    bool params_style = false;
    if (!config_text) {
        // Mistral consolidated format: params.json replaces config.json
        // (pinned load_hparams with is_mistral_format=True).
        config_text = read_text_file(input_dir + "/params.json");
        params_style = config_text.has_value();
    }
    if (!config_text) { fail("missing config.json in input directory: " + input_dir); return; }
    auto config = parse_json_text(*config_text);
    if (!config || config->type != Json::Type::Object) { fail("config.json is not a valid JSON object"); return; }

    // Mistral params remap (pinned MistralMoeModel.__init__): mistral
    // native keys promoted to the HF names the converter specs read.
    // rope_parameters is synthesized from the native yarn object
    // (beta/alpha -> beta_fast/beta_slow, apply_scale -> log multiplier)
    // plus llama_4_scaling_beta, for the mistral3 metadata path.
    if (config->find("dim") != nullptr && config->find("hidden_size") == nullptr) {
        params_style = true;
        auto set_key = [](Json& obj, const std::string& key, const Json& value) {
            for (auto& entry : obj.object_entries()) {
                if (entry.first == key) { entry.second = value; return; }
            }
            obj.object_emplace(key, value);
        };
        auto copy_key = [&](const char* from, const char* to) {
            if (const Json* v = config->find(from)) set_key(*config, to, *v);
        };
        copy_key("dim", "hidden_size");
        copy_key("norm_eps", "rms_norm_eps");
        copy_key("n_kv_heads", "num_key_value_heads");
        copy_key("n_layers", "num_hidden_layers");
        copy_key("n_heads", "num_attention_heads");
        copy_key("hidden_dim", "intermediate_size");
        if (config->find("model_type") == nullptr) {
            Json v; v.type = Json::Type::String; v.str = "transformer";
            set_key(*config, "model_type", v);
        }
        if (config->find("tie_word_embeddings") == nullptr) {
            Json v; v.type = Json::Type::Bool;
            const Json* tied = config->find("tied_embeddings");
            v.boolean = tied != nullptr && tied->type == Json::Type::Bool && tied->boolean;
            set_key(*config, "tie_word_embeddings", v);
        }
        if (config->find("max_position_embeddings") == nullptr) {
            Json v; v.type = Json::Type::Number; v.number = 128000.0;
            set_key(*config, "max_position_embeddings", v);
        }
        if (const Json* moe = config->find("moe");
            moe != nullptr && moe->type == Json::Type::Object) {
            auto copy_moe = [&](const char* from, const char* to) {
                if (const Json* v = moe->find(from)) set_key(*config, to, *v);
            };
            copy_moe("route_every_n", "moe_layer_freq");
            copy_moe("first_k_dense_replace", "first_k_dense_replace");
            copy_moe("num_experts_per_tok", "num_experts_per_tok");
            copy_moe("num_experts", "n_routed_experts");
            copy_moe("expert_hidden_dim", "moe_intermediate_size");
            copy_moe("routed_scale", "routed_scaling_factor");
            copy_moe("num_shared_experts", "n_shared_experts");
            copy_moe("num_expert_groups", "n_group");
            copy_moe("num_expert_groups_per_tok", "topk_group");
            Json ntp; ntp.type = Json::Type::Bool; ntp.boolean = true;
            set_key(*config, "norm_topk_prob", ntp);
            Json sf; sf.type = Json::Type::String; sf.str = "softmax";
            set_key(*config, "scoring_func", sf);
        }
        Json rope_params;
        rope_params.type = Json::Type::Object;
        bool have_rope_params = false;
        if (const Json* yarn = config->find("yarn");
            yarn != nullptr && yarn->type == Json::Type::Object) {
            have_rope_params = true;
            set_key(rope_params, "rope_type", [&] {
                Json v; v.type = Json::Type::String; v.str = "yarn"; return v;
            }());
            auto copy_yarn = [&](const char* from, const char* to) {
                if (const Json* v = yarn->find(from)) set_key(rope_params, to, *v);
            };
            copy_yarn("factor", "factor");
            copy_yarn("beta", "beta_fast");
            copy_yarn("alpha", "beta_slow");
            copy_yarn("original_max_position_embeddings", "original_max_position_embeddings");
            const Json* apply = yarn->find("apply_scale");
            Json lm; lm.type = Json::Type::Number;
            lm.number = (apply != nullptr && apply->type == Json::Type::Bool && apply->boolean)
                            ? 0.0
                            : 1.0;
            set_key(rope_params, "yarn_log_multiplier", lm);
        }
        if (const Json* l4 = config->find("llama_4_scaling");
            l4 != nullptr && l4->type == Json::Type::Object) {
            if (const Json* beta = l4->find("beta")) {
                have_rope_params = true;
                set_key(rope_params, "llama_4_scaling_beta", *beta);
            }
        }
        if (have_rope_params) set_key(*config, "rope_parameters", rope_params);
    }

    HfConfigView cfg;
    cfg.root = &*config;
    cfg.text = config->find("text_config");
    if (cfg.text == nullptr) {
        // Mamba2 checkpoints nest the LLM config under llm_config (pinned
        // Mamba2Model.__init__ maps it onto text_config).
        cfg.text = config->find("llm_config");
    }
    // Eagle3Speculator checkpoints nest the layer config (pinned
    // index_tensors merges transformer_layer_config over hparams).
    if (const Json* archs0 = config->find("architectures");
        archs0 != nullptr && archs0->type == Json::Type::Array && !archs0->array.empty() &&
        archs0->array[0].type == Json::Type::String && archs0->array[0].str == "Eagle3Speculator") {
        if (const Json* tlc = config->find("transformer_layer_config");
            tlc != nullptr && tlc->type == Json::Type::Object) {
            cfg.text = tlc;
        }
    }

    const ArchSpec* spec = nullptr;
    if (!options.architecture.empty()) {
        spec = find_spec_by_wire(options.architecture);
        if (spec == nullptr) {
            fail("unsupported architecture override: " + options.architecture +
                 " (see hf_supported_wire_architectures())");
            return;
        }
    } else {
        std::string hf_arch;
        if (const Json* archs = cfg.find("architectures")) {
            if (archs->type == Json::Type::Array && !archs->array.empty() &&
                archs->array[0].type == Json::Type::String) {
                hf_arch = archs->array[0].str;
            }
        }
        std::string model_type;
        if (const Json* mt = cfg.find("model_type")) {
            if (mt->type == Json::Type::String) model_type = mt->str;
        }
        spec = find_spec_by_hf(hf_arch, model_type);
        if (spec == nullptr && params_style) {
            // Mistral consolidated checkpoints carry no architectures list:
            // route by shape (moe object -> MistralMoe, else dense mistral).
            const bool has_moe = config->find("moe") != nullptr &&
                                 config->find("moe")->type == Json::Type::Object;
            spec = find_spec_by_hf(has_moe ? "MistralMoeForCausalLM"
                                           : "MistralConsolidatedDense", "");
        }
        if (spec == nullptr) {
            fail("unsupported or missing architectures[0] in config.json: '" + hf_arch +
                 "' (model_type '" + model_type + "'; other architectures are tracked follow-ups)");
            return;
        }
    }
    report.architecture = spec->wire_arch;

    // Eagle3 detection (pinned LlamaModel.__init__): draft_vocab_size in
    // hparams and exactly one hidden layer switches the wire arch to
    // eagle3 and requires the target model directory; without those
    // fields an eagle-named checkpoint converts as plain llama.
    bool is_eagle = false;
    EagleTargetInfo eagle_target;
    {
        const bool eagle_fields = cfg.find("draft_vocab_size") != nullptr &&
                                  cfg.u64({"num_hidden_layers"}).value_or(0) == 1;
        if (eagle_fields && (spec->id == SpecId::Eagle3 || spec->id == SpecId::Llama)) {
            is_eagle = true;
        } else if (spec->id == SpecId::Eagle3) {
            spec = find_spec_by_wire("llama");
        }
        if (is_eagle) {
            spec = find_spec_by_wire("eagle3");
            report.architecture = spec->wire_arch;
            if (options.target_model_dir.empty()) {
                fail("eagle3: EAGLE-3 model requires a target model directory "
                     "(HfConversionOptions.target_model_dir) to read the target config");
                return;
            }
            auto target_text = read_text_file(options.target_model_dir + "/config.json");
            if (!target_text) {
                fail("eagle3: missing config.json in target model directory: " +
                     options.target_model_dir);
                return;
            }
            auto target_config = parse_json_text(*target_text);
            if (!target_config || target_config->type != Json::Type::Object) {
                fail("eagle3: target config.json is not a valid JSON object");
                return;
            }
            HfConfigView tcfg;
            tcfg.root = &*target_config;
            tcfg.text = target_config->find("text_config");
            const auto target_vocab = tcfg.u64({"vocab_size"});
            const auto target_layers_n = tcfg.u64({"num_hidden_layers"});
            if (!target_vocab || !target_layers_n) {
                fail("eagle3: target config.json missing vocab_size/num_hidden_layers");
                return;
            }
            auto target_hidden = cfg.u64({"target_hidden_size"});
            if (!target_hidden) target_hidden = tcfg.u64({"hidden_size"});
            if (!target_hidden) {
                fail("eagle3: no target_hidden_size in draft config and no hidden_size in target config");
                return;
            }
            eagle_target.vocab = *target_vocab;
            eagle_target.hidden = *target_hidden;
            if (const Json* aux = cfg.find("eagle_aux_hidden_state_layer_ids");
                aux != nullptr && aux->type == Json::Type::Array) {
                for (const Json& item : aux->array) {
                    eagle_target.layers.push_back(
                        static_cast<uint32_t>(json_u64(&item).value_or(0)));
                }
            } else {
                const int64_t n = static_cast<int64_t>(*target_layers_n);
                eagle_target.layers = {2, static_cast<uint32_t>(n / 2),
                                       static_cast<uint32_t>(n - 3)};
            }
            const Json* nbr = cfg.find("norm_before_residual");
            eagle_target.norm_before_residual =
                nbr != nullptr && nbr->type == Json::Type::Bool && nbr->boolean;
            const Json* nbf = cfg.find("norm_before_fc");
            eagle_target.norm_before_fc =
                nbf != nullptr && nbf->type == Json::Type::Bool && nbf->boolean;
        }
    }

    // Pinned Qwen3_5TextModel._try_set_pooling_type reads a
    // sentence-transformers modules.json Pooling module; this converter
    // has no pooling metadata machinery, so fail loudly by name.
    if (spec->id == SpecId::Qwen35) {
        if (auto modules_text = read_text_file(input_dir + "/modules.json")) {
            auto modules = parse_json_text(*modules_text);
            if (modules && modules->type == Json::Type::Array) {
                for (const Json& mod : modules->array) {
                    const Json* type = mod.find("type");
                    if (type != nullptr && type->type == Json::Type::String &&
                        ends_with(type->str, "Pooling")) {
                        fail("qwen35: sentence-transformers Pooling modules.json checkpoints are a "
                             "named deferred sub-path (pinned _try_set_pooling_type has no Fusion "
                             "pooling metadata machinery)");
                        return;
                    }
                }
            }
        }
    }

    Geometry geom = read_geometry(cfg);
    uint64_t head_count_kv = geom.kv_heads.value_or(geom.heads.value_or(0));
    if (spec->id == SpecId::Dbrx) {
        // DBRX nests kv head count under attn_config.kv_n_heads.
        if (const Json* attn_config = cfg.find("attn_config")) {
            if (auto kv_n = obj_u64(attn_config, {"kv_n_heads"})) head_count_kv = *kv_n;
        }
    }
    if (spec->legacy_meta) {
        // Preserve the L8 required-field checks for llama/qwen2.
        auto required_u64 = [&cfg, &fail](const char* key) -> std::optional<uint64_t> {
            auto v = json_u64(cfg.find(key));
            if (!v) fail(std::string("config.json missing or invalid integer field: ") + key);
            return v;
        };
        auto hidden_size = required_u64("hidden_size");
        auto intermediate_size = required_u64("intermediate_size");
        auto block_count = required_u64("num_hidden_layers");
        auto head_count = required_u64("num_attention_heads");
        if (!hidden_size || !intermediate_size || !block_count || !head_count) return;
        if (head_count_kv == 0 || *head_count == 0 || *hidden_size % *head_count != 0) {
            fail("config attention geometry is invalid (num_attention_heads must divide hidden_size and be non-zero)");
            return;
        }
    } else {
        if (!geom.layers) {
            fail("config.json missing block count (num_hidden_layers/n_layers/n_layer/num_layers)");
            return;
        }
        if (spec->permute_qk && (!geom.heads || *geom.heads == 0)) {
            fail("config.json missing or invalid attention head count for permuting architecture: " +
                 std::string(spec->wire_arch));
            return;
        }
    }

    // Per-architecture config validation the pinned writers perform in
    // set_gguf_parameters (they raise there; metadata emission cannot fail).
    if (spec->id == SpecId::Apertus1p5) {
        const auto vocab = cfg.u64({"vocab_size"});
        const auto vocab_out = cfg.u64({"output_vocab_size"});
        if (!vocab || (vocab_out && (*vocab_out == 0 || *vocab_out > *vocab))) {
            fail("apertus1p5 output_vocab_size must satisfy 0 < output_vocab_size <= vocab_size");
            return;
        }
    }
    if (spec->id == SpecId::Deci) {
        // Pinned __init__/set_gguf_parameters asserts + KeyErrors.
        if (!cfg.u64({"vocab_size"})) { fail("deci: config.json missing vocab_size"); return; }
        const uint64_t layers = geom.layers.value_or(0);
        if (const Json* blocks = cfg.find("block_configs");
            blocks != nullptr && blocks->type == Json::Type::Array) {
            if (blocks->array.size() != layers) {
                fail("deci: block_configs length disagrees with num_hidden_layers");
                return;
            }
            for (const Json& block : blocks->array) {
                const Json* attn = block.find("attention");
                const Json* ffn = block.find("ffn");
                if (attn == nullptr || attn->type != Json::Type::Object || ffn == nullptr ||
                    ffn->type != Json::Type::Object || attn->find("n_heads_in_group") == nullptr) {
                    fail("deci: block_configs entry lacks attention.n_heads_in_group / ffn");
                    return;
                }
            }
        }
        if (const Json* per_layer = cfg.find("num_key_value_heads_per_layer");
            per_layer != nullptr && per_layer->type == Json::Type::Array &&
            per_layer->array.size() != layers) {
            fail("deci: num_key_value_heads_per_layer length disagrees with num_hidden_layers");
            return;
        }
    }
    if (spec->id == SpecId::Jamba) {
        // Pinned set_gguf_parameters reads these unconditionally (KeyError).
        if (!cfg.u64({"attn_layer_offset"}) || !cfg.u64({"attn_layer_period"}) ||
            !cfg.u64({"expert_layer_offset"}) || !cfg.u64({"expert_layer_period"}) ||
            !cfg.f64({"mamba_expand"}) || !cfg.u64({"num_attention_heads"}) ||
            !cfg.u64({"num_key_value_heads"}) || !cfg.u64({"intermediate_size"})) {
            fail("jamba: config.json missing required mamba/attention layer geometry fields");
            return;
        }
    }
    if (spec->id == SpecId::Cohere2) {
        if (!cfg.f64({"logit_scale"}) || !cfg.u64({"sliding_window"}) || !cfg.u64({"vocab_size"}) ||
            !cfg.f64({"rotary_pct"})) {
            fail("cohere2: config.json missing logit_scale/sliding_window/vocab_size/rotary_pct");
            return;
        }
    }
    if (spec->id == SpecId::Limite) {
        // Pinned LimiteModel.__init__ expected-config gate (loud).
        const std::pair<const char*, const char*> expected[] = {
            {"pos_mode", "rope"}, {"qk_norm", "rms_pre_rope"},
            {"rope_style", "interleaved_pairs_odd_lane_sign_flip"},
            {"mlp_type", "swiglu"}, {"attn_gate_applied", "per_head_before_o_proj"},
            {"ve_head_slice", "first_num_key_value_heads"}, {"mudd_r_site", "resid"},
        };
        for (const auto& entry : expected) {
            const Json* v = cfg.find(entry.first);
            if (v == nullptr || v->type != Json::Type::String || v->str != entry.second) {
                fail(std::string("Limite: unsupported ") + entry.first + "=" +
                     (v != nullptr && v->type == Json::Type::String ? "'" + v->str + "'" : std::string("None")) +
                     ", expected '" + entry.second + "'");
                return;
            }
        }
        auto expect_bool = [&cfg, &fail](const char* key, bool want) -> bool {
            const Json* v = cfg.find(key);
            const bool got = v != nullptr && v->type == Json::Type::Bool && v->boolean;
            if (got != want) {
                fail(std::string("Limite: unsupported ") + key + "=" + (got ? "True" : "False") +
                     ", expected " + (want ? "True" : "False"));
                return false;
            }
            return true;
        };
        if (!expect_bool("rope_per_layer", false) || !expect_bool("rms_norm_has_weight", false) ||
            !expect_bool("ve_applied_before_qk_norm", true) || !expect_bool("global_nope", true) ||
            !expect_bool("tie_word_embeddings", true)) return;
        if (auto w = cfg.u64({"global_window"}); !w || *w != static_cast<uint64_t>(-1LL)) {
            // global_window == -1 in pinned config (signed); accept -1 numeric.
            const Json* gv = cfg.find("global_window");
            const bool neg_one = gv != nullptr && gv->type == Json::Type::Number && json_f64(gv).value_or(0.0) == -1.0;
            if (!neg_one) { fail("Limite: unsupported global_window, expected -1"); return; }
        }
        if (auto eps_mode = json_str(cfg.find("rms_norm_eps_mode")); !eps_mode || *eps_mode != "torch_finfo_default") {
            fail("Limite: unsupported rms_norm_eps_mode, expected 'torch_finfo_default'");
            return;
        }
        if (auto fsc = cfg.f64({"final_softcap"}); !fsc || *fsc != 0.0) {
            fail("Limite: unsupported final_softcap, expected 0.0");
            return;
        }
        const Json* softcap = cfg.find("softcap_logits");
        const Json* kind = softcap != nullptr ? softcap->find("kind") : nullptr;
        if (kind == nullptr || kind->type != Json::Type::String || kind->str != "sigmoid") {
            fail("Limite: unsupported softcap_logits kind, expected 'sigmoid'");
            return;
        }
        if (!cfg.u64({"num_attention_heads"}) || !cfg.u64({"num_key_value_heads"}) ||
            !cfg.u64({"head_dim"}) || !cfg.u64({"rope_n_pairs"}) || !cfg.f64({"rope_base_local"}) ||
            !cfg.f64({"attention_softmax_scale"}) || !cfg.u64({"sliding_window"})) {
            fail("Limite: config.json missing required geometry/scale fields");
            return;
        }
        const Json* mudd = cfg.find("mudd");
        const bool has_mudd = mudd != nullptr && mudd->type == Json::Type::Bool && mudd->boolean;
        if (has_mudd) {
            const Json* mudd_mlp = cfg.find("mudd_mlp");
            if (mudd_mlp == nullptr || mudd_mlp->type != Json::Type::Bool || !mudd_mlp->boolean) {
                fail("Limite: mudd without mudd_mlp is not supported");
                return;
            }
            const Json* taps = cfg.find("mudd_tap_idx");
            const auto n_taps = cfg.u64({"mudd_taps"});
            if (taps == nullptr || taps->type != Json::Type::Object || !n_taps) {
                fail("Limite: mudd config missing mudd_tap_idx/mudd_taps");
                return;
            }
            for (const auto& entry : taps->object_entries()) {
                if (entry.second.type != Json::Type::Array || entry.second.array.size() != *n_taps) {
                    fail("Limite: mudd tap list length disagrees with mudd_taps");
                    return;
                }
            }
        }
    }
    if (spec->id == SpecId::Ergo) {
        // Pinned ErgoModel.__init__ / set_gguf_parameters (loud).
        if (cfg.find("global_attention_scale") != nullptr) {
            fail("Ergo: global_attention_scale is not supported yet");
            return;
        }
        if (!cfg.u64({"first_dense_intermediate_size"}) || !cfg.u64({"num_dense_blocks"}) ||
            !cfg.u64({"moe_intermediate_size"}) || !cfg.u64({"shared_intermediate_size"}) ||
            !cfg.f64({"moe_routed_scaling_factor"}) || !cfg.u64({"global_attention_every_n_layers"}) ||
            !cfg.u64({"sliding_window", "local_attention_window"})) {
            fail("ergo: config.json missing required dense/MoE/sliding-window fields");
            return;
        }
    }
    if (spec->id == SpecId::GptOss) {
        if (!cfg.u64({"sliding_window"}) || !cfg.u64({"intermediate_size"})) {
            fail("gpt-oss: config.json missing sliding_window/intermediate_size");
            return;
        }
    }
    if (spec->id == SpecId::Cohere2Moe) {
        // Pinned Cohere2MoeModel.set_gguf_parameters required fields.
        if (!cfg.f64({"logit_scale"}) || !cfg.u64({"sliding_window"}) || !cfg.u64({"vocab_size"}) ||
            !cfg.u64({"intermediate_size"}) || !cfg.u64({"head_dim"}) || !cfg.u64({"num_experts"}) ||
            cfg.find("layer_types") == nullptr) {
            fail("cohere2moe: config.json missing required logit_scale/sliding_window/vocab_size/"
                 "intermediate_size/head_dim/num_experts/layer_types");
            return;
        }
        const uint64_t n_shared = cfg.u64({"num_shared_experts"}).value_or(0);
        if (n_shared > 0) {
            const std::string strategy = cfg.str("shared_expert_combination_strategy").value_or("average");
            if (strategy != "average") {
                fail("Cohere2 MoE only supports average shared expert combination");
                return;
            }
        }
    }
    if (spec->id == SpecId::ChatGlm) {
        // Pinned ChatGLMModel.set_gguf_parameters asserts.
        if (!cfg.u64({"hidden_size", "n_embed"}) || !cfg.u64({"n_head", "num_attention_heads"})) {
            fail("chatglm: config.json missing hidden_size/n_embed or n_head/num_attention_heads");
            return;
        }
    }
    if (spec->id == SpecId::MuseSpark) {
        // Pinned MuseSparkModel.set_gguf_parameters asserts: rope only
        // on sliding layers, every MLP layer sparse (latent MoE).
        const Json* mlp_types = cfg.find("mlp_layer_types");
        if (mlp_types != nullptr && mlp_types->type == Json::Type::Array) {
            for (const Json& item : mlp_types->array) {
                if (!(item.type == Json::Type::String && item.str == "sparse")) {
                    fail("muse-spark: mlp_layer_types must be all sparse");
                    return;
                }
            }
        }
    }
    if (spec->id == SpecId::Mamba) {
        // Pinned MambaModel.set_gguf_parameters asserts expand==2.
        const uint64_t d_model = cfg.u64({"hidden_size", "d_model"}).value_or(0);
        const uint64_t d_inner = cfg.u64({"intermediate_size", "d_inner"}).value_or(2 * d_model);
        if (d_model == 0 || d_inner != 2 * d_model) {
            fail("mamba: config requires d_inner == 2 * d_model");
            return;
        }
    }
    if (spec->id == SpecId::Mamba2) {
        const uint64_t d_model = cfg.u64({"hidden_size", "d_model", "dim"}).value_or(0);
        const uint64_t expand = cfg.u64({"mamba_expand", "expand"}).value_or(2);
        const uint64_t d_inner = cfg.u64({"mamba_d_ssm", "intermediate_size", "d_inner"}).value_or(expand * d_model);
        const uint64_t head_dim = cfg.u64({"mamba_d_head", "head_dim"}).value_or(64);
        if (d_model == 0 || d_inner != expand * d_model || head_dim == 0 || d_inner % head_dim != 0) {
            fail("mamba2: config requires d_inner == expand * d_model and head_dim dividing d_inner");
            return;
        }
    }
    if (spec->id == SpecId::FalconH1) {
        // Pinned FalconH1Model.set_gguf_parameters validation.
        const Json* act = cfg.find("hidden_act");
        if (act != nullptr && !(act->type == Json::Type::String && act->str == "silu")) {
            fail("falcon-h1: only SILU activation supported");
            return;
        }
        auto mh_u64 = [&cfg](std::initializer_list<const char*> keys) -> std::optional<uint64_t> {
            if (auto v = cfg.u64v({keys.begin(), keys.end()})) return v;
            std::vector<const char*> prefixed;
            for (const char* k : keys) prefixed.push_back((std::string("mamba_") + k).c_str());
            (void)prefixed;
            for (const char* k : keys) {
                const std::string pk = std::string("mamba_") + k;
                if (auto v = cfg.u64({pk.c_str()})) return v;
            }
            if (const Json* sub = cfg.find("mamba")) {
                if (auto v = obj_u64(sub, keys)) return v;
            }
            return std::nullopt;
        };
        const uint64_t d_head = mh_u64({"d_head"}).value_or(0);
        const uint64_t d_inner = mh_u64({"mamba_d_ssm", "d_ssm", "intermediate_size", "d_inner"}).value_or(0);
        if (d_head == 0 || d_inner == 0 || d_inner % d_head != 0) {
            fail("falcon-h1: SSM inner size must be a multiple of d_head");
            return;
        }
        if (!cfg.u64({"num_attention_heads"}) || !cfg.u64({"num_key_value_heads"}) || !cfg.u64({"head_dim"}) ||
            !cfg.u64({"intermediate_size"}) || !cfg.u64({"vocab_size"})) {
            fail("falcon-h1: config.json missing required attention/head/intermediate/vocab fields");
            return;
        }
    }
    if (spec->id == SpecId::Step35) {
        // Pinned Step35Model.set_gguf_parameters asserts.
        if (!cfg.u64({"num_attention_heads"}) || !cfg.u64({"num_attention_groups"}) ||
            !cfg.u64({"sliding_window"}) || !cfg.u64({"head_dim"}) || !cfg.u64({"moe_num_experts"}) ||
            !cfg.u64({"moe_top_k"}) || !cfg.u64({"moe_intermediate_size"}) || !cfg.u64({"share_expert_dim"})) {
            fail("step35: config.json missing required head/MoE geometry fields");
            return;
        }
        const Json* types = cfg.find("layer_types");
        const Json* factors = cfg.find("partial_rotary_factors");
        if (types != nullptr && types->type == Json::Type::Array &&
            factors != nullptr && factors->type == Json::Type::Array) {
            const uint64_t total = geom.layers.value_or(0) + cfg.u64({"num_nextn_predict_layers"}).value_or(0);
            for (uint64_t i = 0; i < total && i < types->array.size() && i < factors->array.size(); ++i) {
                const Json& lt = types->array[static_cast<size_t>(i)];
                const double want = (lt.type == Json::Type::String && lt.str == "sliding_attention") ? 1.0 : 0.5;
                auto got = json_f64(&factors->array[static_cast<size_t>(i)]);
                if (!got || *got != want) {
                    fail("step35: partial_rotary_factors disagree with layer_types");
                    return;
                }
            }
        }
    }
    if (spec->id == SpecId::Deepseek) {
        if (!cfg.u64({"first_k_dense_replace"}) || !cfg.u64({"vocab_size"}) ||
            !cfg.u64({"moe_intermediate_size"}) || !cfg.u64({"n_routed_experts"}) ||
            !cfg.u64({"n_shared_experts"})) {
            fail("deepseek: config.json missing required MoE fields");
            return;
        }
    }
    if (spec->id == SpecId::Deepseek2 || spec->id == SpecId::Deepseek32) {
        // Pinned DeepseekV2Model.set_gguf_parameters reads these unconditionally.
        if (!cfg.u64({"vocab_size"}) || !cfg.u64({"n_routed_experts"}) ||
            !cfg.u64({"kv_lora_rank"}) || !cfg.u64({"qk_rope_head_dim"}) ||
            !cfg.u64({"qk_nope_head_dim"}) || !cfg.u64({"v_head_dim"})) {
            fail("deepseek2: config.json missing required MLA/MoE fields");
            return;
        }
    }
    if (spec->id == SpecId::Deepseek32) {
        if (!cfg.u64({"index_n_heads"}) || !cfg.u64({"index_head_dim"}) || !cfg.u64({"index_topk"})) {
            fail("deepseek32: config.json missing indexer fields (index_n_heads/index_head_dim/index_topk)");
            return;
        }
    }
    if (spec->id == SpecId::Glm4 || spec->id == SpecId::Glm4Moe) {
        // Pinned Glm4/Glm4Moe set_gguf_parameters read head geometry.
        if (!cfg.u64({"hidden_size"}) || !cfg.u64({"num_attention_heads"})) {
            fail("glm: config.json missing hidden_size/num_attention_heads");
            return;
        }
    }
    if (spec->id == SpecId::GlmDsa) {
        if (!cfg.u64({"index_n_heads"}) || !cfg.u64({"index_head_dim"}) || !cfg.u64({"index_topk"}) ||
            !cfg.u64({"kv_lora_rank"}) || !cfg.u64({"qk_rope_head_dim"}) ||
            !cfg.u64({"qk_nope_head_dim"}) || !cfg.u64({"v_head_dim"}) || !cfg.u64({"vocab_size"})) {
            fail("glm-dsa: config.json missing required MLA/indexer fields");
            return;
        }
    }
    if (spec->id == SpecId::HunyuanDense || spec->id == SpecId::HunyuanMoe) {
        const Json* rope_type = cfg.rope_obj() != nullptr ? cfg.rope_obj()->find("rope_type") : nullptr;
        const bool dynamic_rope = rope_type != nullptr && rope_type->type == Json::Type::String &&
                                  (rope_type->str == "dynamic" || rope_type->str == "xdrope");
        if (dynamic_rope && spec->id == SpecId::HunyuanDense) {
            // Pinned assert on dynamic-rope assumptions.
            const double base = cfg.rope_f64({"rope_theta"}).value_or(10000.0);
            const auto max_pos = cfg.u64({"max_position_embeddings"});
            if (base != 10000.0 || !max_pos || (*max_pos != 32768 && *max_pos != 262144)) {
                fail("HunYuan dynamic RoPE scaling assumptions changed, please update the logic or context length manually");
                return;
            }
        }
        if (dynamic_rope && spec->id == SpecId::HunyuanMoe) {
            const double alpha = cfg.rope_f64({"alpha"}).value_or(1000.0);
            const double base = cfg.rope_f64({"rope_theta"}).value_or(10000.0);
            const uint64_t dim = (geom.hidden && geom.heads && *geom.heads != 0) ? *geom.hidden / *geom.heads : 0;
            const auto max_pos = cfg.u64({"max_position_embeddings"});
            if (alpha != 1000.0 || base != 10000.0 || dim != 128 ||
                !max_pos || (*max_pos != 32768 && *max_pos != 262144)) {
                fail("HunYuan dynamic RoPE scaling assumptions changed, please update the logic or context length manually");
                return;
            }
        }
        if (spec->id == SpecId::HunyuanMoe) {
            // Pinned set_gguf_parameters uniform-array asserts.
            auto uniform_first = [&cfg](const char* key, uint64_t& out) -> bool {
                const Json* arr = cfg.find(key);
                if (arr == nullptr || arr->type != Json::Type::Array || arr->array.empty()) return false;
                auto first = json_u64(&arr->array[0]);
                if (!first) return false;
                out = *first;
                for (const Json& item : arr->array) {
                    if (json_u64(&item).value_or(UINT64_MAX) != out) return false;
                }
                return true;
            };
            uint64_t tmp = 0;
            if (!uniform_first("moe_intermediate_size", tmp) || !uniform_first("moe_topk", tmp) ||
                !uniform_first("num_shared_expert", tmp)) {
                fail("hunyuan-moe: per-layer moe arrays must be uniform");
                return;
            }
        }
    }
    if (spec->id == SpecId::Minimax01) {
        // Pinned layernorm alpha/beta asserts.
        const double a_full = cfg.f64({"layernorm_full_attention_alpha"}).value_or(0.0);
        const double a_lin = cfg.f64({"layernorm_linear_attention_alpha"}).value_or(0.0);
        const double a_mlp = cfg.f64({"layernorm_mlp_alpha"}).value_or(0.0);
        const double b_full = cfg.f64({"layernorm_full_attention_beta"}).value_or(1.0);
        const double b_lin = cfg.f64({"layernorm_linear_attention_beta"}).value_or(1.0);
        const double b_mlp = cfg.f64({"layernorm_mlp_beta"}).value_or(1.0);
        if (a_full != a_lin || a_full != a_mlp || b_full != 1.0 || b_lin != 1.0 || b_mlp != 1.0) {
            fail("minimax-01: layernorm alpha/beta assumptions changed");
            return;
        }
        if (!cfg.u64({"rotary_dim"})) {
            fail("minimax-01: config.json missing rotary_dim");
            return;
        }
    }
    if (spec->id == SpecId::Mimo2) {
        // Pinned MimoV2Model.set_gguf_parameters asserts.
        auto need64 = [&cfg](const char* k) { return cfg.u64({k}).has_value(); };
        if (!need64("swa_head_dim") || !need64("swa_num_attention_heads") || !need64("swa_v_head_dim") ||
            !need64("head_dim") || !need64("v_head_dim") || !need64("num_attention_heads") ||
            !need64("num_key_value_heads") || !need64("swa_num_key_value_heads") ||
            !need64("sliding_window") || !need64("n_routed_experts") || !need64("moe_intermediate_size")) {
            fail("mimo2: config.json missing required SWA/MoE geometry fields");
            return;
        }
        if (cfg.u64({"swa_head_dim"}) != cfg.u64({"head_dim"}) ||
            cfg.u64({"swa_num_attention_heads"}) != cfg.u64({"num_attention_heads"}) ||
            cfg.u64({"swa_v_head_dim"}) != cfg.u64({"v_head_dim"}) ||
            cfg.str("topk_method").value_or("") != "noaux_tc") {
            fail("mimo2: SWA geometry/topk_method assumptions changed");
            return;
        }
        if (const Json* qc = cfg.find("quantization_config");
            qc != nullptr && qc->type == Json::Type::Object) {
            const Json* store = qc->find("store_dtype");
            if (store != nullptr && store->type == Json::Type::String && store->str == "mxfp4") {
                const uint64_t block_size = json_u64(qc->find("mxfp4_block_size")).value_or(32);
                if (block_size != 32) {
                    fail("MXFP4 block size is not ggml's QK_MXFP4 (32)");
                    return;
                }
            }
        }
    }
    if (spec->id == SpecId::Dots3Note) {
        // Pinned Dots3NoteModel.__init__ validation (loud ValueErrors).
        const Json* layer_types = cfg.find("layer_types");
        if (layer_types == nullptr || layer_types->type != Json::Type::Array ||
            layer_types->array.size() < geom.layers.value_or(0)) {
            fail("dots3note: layer_types is shorter than num_hidden_layers");
            return;
        }
        if (cfg.boolean("use_dsa").value_or(true) != true) { fail("dots3-note conversion requires use_dsa=true"); return; }
        if (cfg.str("normalization").value_or("RMSNorm") != "RMSNorm" ||
            cfg.str("final_norm").value_or("RMSNorm") != "RMSNorm") {
            fail("dots3-note conversion only supports RMSNorm");
            return;
        }
        if (cfg.boolean("k_rope_only_layernorm").value_or(true) != true) {
            fail("dots3-note conversion requires k_rope_only_layernorm=true");
            return;
        }
        if (cfg.str("topk_method").value_or("noaux_tc") != "noaux_tc" ||
            cfg.str("scoring_func").value_or("") != "sigmoid") {
            fail("dots3-note conversion only supports noaux_tc/sigmoid expert gating");
            return;
        }
        if (cfg.u64({"n_group"}).value_or(1) != 1 || cfg.u64({"topk_group"}).value_or(1) != 1) {
            fail("dots3-note conversion does not support grouped expert routing");
            return;
        }
        if (cfg.boolean("use_dynamic_rsf").value_or(false) || cfg.boolean("moe_gating_fp32").value_or(false)) {
            fail("dots3-note conversion does not support use_dynamic_rsf/moe_gating_fp32");
            return;
        }
        for (const char* key : {"attention_gate_type", "swa_attention_gate_type"}) {
            if (cfg.str(key).value_or("headwise") != "headwise") {
                fail(std::string("dots3-note conversion only supports headwise attention gate, got ") + key);
                return;
            }
        }
        const uint64_t swa_nope = cfg.u64({"swa_qk_nope_head_dim"}).value_or(0);
        const uint64_t swa_rope = cfg.u64({"swa_qk_rope_head_dim"}).value_or(0);
        if (swa_nope + swa_rope != cfg.u64({"swa_head_dim"}).value_or(256)) {
            fail("dots3-note: swa_head_dim must equal swa_qk_nope_head_dim + swa_qk_rope_head_dim");
            return;
        }
        if (swa_rope != cfg.u64({"qk_rope_head_dim"}).value_or(0)) {
            fail("dots3-note: swa_qk_rope_head_dim must match qk_rope_head_dim");
            return;
        }
        if (!cfg.u64({"swa_kv_lora_rank"}) || !cfg.u64({"swa_q_lora_rank"}) || !cfg.u64({"index_n_heads"}) ||
            !cfg.u64({"index_head_dim"}) || !cfg.u64({"index_topk"})) {
            fail("dots3note: config.json missing required SWA/indexer fields");
            return;
        }
    }
    if (spec->id == SpecId::HyV4) {
        // Pinned HY_V4 leading-dense derivation + agreement assert.
        const Json* mlp_types = cfg.find("mlp_layer_types");
        const auto explicit_k = cfg.u64({"first_k_dense_replace"});
        if (mlp_types != nullptr && mlp_types->type == Json::Type::Array) {
            uint64_t lead = 0;
            for (const Json& item : mlp_types->array) {
                if (item.type == Json::Type::String && item.str == "dense") ++lead;
                else break;
            }
            bool noncontiguous = false;
            for (size_t i = static_cast<size_t>(lead); i < mlp_types->array.size(); ++i) {
                if (mlp_types->array[i].type == Json::Type::String && mlp_types->array[i].str == "dense") {
                    noncontiguous = true;
                }
            }
            if (noncontiguous) {
                fail("HY_V4 converter expects a contiguous leading dense block");
                return;
            }
            if (explicit_k && *explicit_k != lead) {
                fail("HY_V4 first_k_dense_replace (" + std::to_string(*explicit_k) +
                     ") disagrees with mlp_layer_types leading-dense count (" + std::to_string(lead) + ")");
                return;
            }
        }
        if (!cfg.u64({"moe_intermediate_size"}) || !cfg.u64({"vocab_size"}) ||
            !cfg.u64({"kv_lora_rank"}) || !cfg.u64({"qk_rope_head_dim"}) ||
            !cfg.u64({"qk_nope_head_dim"}) || !cfg.u64({"v_head_dim"})) {
            fail("hy_v4: config.json missing required MLA/MoE fields");
            return;
        }
    }
    if (spec->id == SpecId::BailingMoe3) {
        // Pinned BailingMoeV3Model.set_gguf_parameters validation.
        if (cfg.boolean("no_kda_lora").value_or(false)) {
            fail("BailingMoeV3 KDA LoRA projections are not supported");
            return;
        }
        if (!cfg.boolean("kda_safe_gate").value_or(false)) {
            fail("BailingMoeV3 non-safe KDA gates are not supported");
            return;
        }
        if (cfg.str("gated_attention_proj_granularity_type").value_or("") != "head_wise") {
            fail("BailingMoeV3 requires head-wise attention gates");
            return;
        }
        if (!cfg.u64({"layer_group_size"}) || !cfg.u64({"short_conv_kernel_size"}) ||
            !cfg.u64({"head_dim"}) || !cfg.u64({"kv_lora_rank"}) || !cfg.u64({"qk_nope_head_dim"}) ||
            !cfg.u64({"qk_rope_head_dim"}) || !cfg.u64({"v_head_dim"}) || !cfg.u64({"vocab_size"}) ||
            !cfg.u64({"moe_intermediate_size"}) || !cfg.u64({"moe_shared_expert_intermediate_size"}) ||
            !cfg.u64({"first_k_dense_replace"}) || !cfg.f64({"routed_scaling_factor"}) ||
            !cfg.boolean("norm_topk_prob") || !cfg.f64({"kda_lower_bound"})) {
            fail("bailingmoe3: config.json missing required KDA/MLA/MoE fields");
            return;
        }
    }
    if (spec->id == SpecId::Ministral3) {
        // Pinned Ministral3Model.set_gguf_parameters asserts yarn rope.
        const Json* rp = cfg.rope_params();
        std::string rope_type;
        if (rp != nullptr && rp->type == Json::Type::Object) {
            if (const Json* rt = rp->find("rope_type")) {
                if (rt->type == Json::Type::String) rope_type = lower_ascii(rt->str);
            }
            if (rope_type.empty()) {
                if (const Json* rt = rp->find("type")) {
                    if (rt->type == Json::Type::String) rope_type = lower_ascii(rt->str);
                }
            }
        }
        if (rope_type != "yarn") {
            fail("ministral3: rope_parameters.rope_type must be yarn (got '" + rope_type + "')");
            return;
        }
    }
    if (spec->id == SpecId::Beam) {
        // Pinned BeamModel.__init__ validation (loud ValueErrors).
        const Json* rope = cfg.find("rope_parameters");
        if (rope != nullptr && rope->type == Json::Type::Object) {
            const Json* full = rope->find("full_attention");
            if (full != nullptr && full->type != Json::Type::Null) {
                fail("Beam: expected NoPE full-attention layers (rope_parameters.full_attention = null)");
                return;
            }
        }
        const Json* layer_types = cfg.find("layer_types");
        const Json* mlp_types = cfg.find("mlp_layer_types");
        const uint64_t n_layer = geom.layers.value_or(0);
        if (layer_types == nullptr || layer_types->type != Json::Type::Array ||
            mlp_types == nullptr || mlp_types->type != Json::Type::Array ||
            layer_types->array.size() != n_layer || mlp_types->array.size() != n_layer) {
            fail("Beam: layer_types / mlp_layer_types must have num_hidden_layers entries");
            return;
        }
        bool any_swa = false;
        for (const Json& item : layer_types->array) {
            if (item.type != Json::Type::String ||
                (item.str != "sliding_attention" && item.str != "full_attention")) {
                fail("Beam: unknown layer type in layer_types");
                return;
            }
            any_swa = any_swa || item.str == "sliding_attention";
        }
        if (!any_swa) {
            fail("Beam: expected at least one sliding_attention layer");
            return;
        }
        uint64_t n_dense = 0;
        while (n_dense < n_layer && mlp_types->array[static_cast<size_t>(n_dense)].type == Json::Type::String &&
               mlp_types->array[static_cast<size_t>(n_dense)].str == "dense") {
            ++n_dense;
        }
        for (uint64_t i = n_dense; i < n_layer; ++i) {
            const Json& item = mlp_types->array[static_cast<size_t>(i)];
            if (item.type != Json::Type::String || item.str != "sparse") {
                fail("Beam: llama.cpp supports dense MLP layers only as a leading block");
                return;
            }
        }
        if (cfg.boolean("attention_bias").value_or(false)) {
            fail("Beam: attention_bias=True is not supported");
            return;
        }
        if (!cfg.u64({"head_dim"}) || !cfg.u64({"sliding_window"}) || !cfg.u64({"moe_intermediate_size"}) ||
            !cfg.f64({"routed_scaling_factor"}) || !cfg.u64({"num_attention_heads"}) ||
            !cfg.u64({"num_experts"}) || !cfg.u64({"hidden_size"})) {
            fail("beam: config.json missing required geometry/MoE fields");
            return;
        }
    }
    if (spec->id == SpecId::Eagle3) {
        if (geom.layers.value_or(0) != 1) {
            fail("eagle3: exactly one decoder layer required (num_hidden_layers == 1)");
            return;
        }
    }
    if (spec->id == SpecId::Qwen3Next || spec->id == SpecId::CloverMoe ||
        spec->id == SpecId::Qwen35 || spec->id == SpecId::Qwen35Moe) {
        if (!cfg.u64({"linear_conv_kernel_dim"}) || !cfg.u64({"linear_key_head_dim"}) ||
            !cfg.u64({"linear_value_head_dim"}) || !cfg.u64({"linear_num_key_heads"}) ||
            !cfg.u64({"linear_num_value_heads"})) {
            fail("qwen linear-attention family: config.json missing required linear-attention fields");
            return;
        }
        if (spec->id == SpecId::Qwen3Next || spec->id == SpecId::Qwen35 ||
            spec->id == SpecId::Qwen35Moe) {
            if (const Json* types = cfg.find("layer_types");
                types != nullptr && types->type == Json::Type::Array &&
                types->array.size() != geom.layers.value_or(0)) {
                fail(std::string(spec->wire_arch) + ": layer_types has " +
                     std::to_string(types->array.size()) +
                     " entries, expected num_hidden_layers (" +
                     std::to_string(geom.layers.value_or(0)) + ")");
                return;
            }
        }
    }
    if (spec->id == SpecId::Llama4) {
        if (!cfg.u64({"interleave_moe_layer_step"}) || !cfg.u64({"intermediate_size"}) ||
            !cfg.u64({"intermediate_size_mlp"})) {
            fail("llama4: config.json missing interleave_moe_layer_step/intermediate_size fields");
            return;
        }
    }
    if (spec->id == SpecId::Metis16) {
        if (!cfg.u64({"num_passes"}) || !cfg.u64({"n_streams"}) || !cfg.u64({"hidden_size"}) ||
            !cfg.u64({"expert_intermediate_size"}) || !cfg.u64({"shared_expert_intermediate_size"}) ||
            !cfg.u64({"latent_dim"}) || !cfg.u64({"mamba_expand"}) || !cfg.u64({"mamba_d_conv"}) ||
            !cfg.u64({"mamba_d_state"}) || !cfg.u64({"mamba_head_dim"}) || !cfg.u64({"mamba_n_groups"}) ||
            !cfg.u64({"memory_dim"}) || !cfg.u64({"route_feature_dim"}) ||
            !cfg.u64({"attention_pass_lora_rank"}) || !cfg.u64({"mhc_sinkhorn_iterations"}) ||
            cfg.find("attention_layer_indices") == nullptr) {
            fail("metis16: config.json missing required pass/stream/SSM fields");
            return;
        }
    }
    if (spec->id == SpecId::Raon1Mini) {
        // Pinned Raon1Mini validation (loud ValueErrors/KeyErrors).
        auto rda_obj = [&cfg]() -> const Json* {
            if (const Json* r = cfg.find("rda_config")) return r;
            return cfg.find("linear_attn_config");
        };
        const Json* rda_cfg = rda_obj();
        auto renamed_u64 = [&](const Json* obj, const char* nw, const char* old) -> std::optional<uint64_t> {
            if (obj == nullptr) return std::nullopt;
            const Json* a = obj->find(nw);
            const Json* b = obj->find(old);
            const bool ha = a != nullptr && a->type != Json::Type::Null;
            const bool hb = b != nullptr && b->type != Json::Type::Null;
            if (ha && hb) {
                auto va = json_u64(a);
                auto vb = json_u64(b);
                if (va && vb && *va != *vb) return std::nullopt;
            }
            if (ha) return json_u64(a);
            if (hb) return json_u64(b);
            return std::nullopt;
        };
        if (cfg.find("rda_config") != nullptr && cfg.find("linear_attn_config") != nullptr) {
            fail("Raon-1 mini config has both rda_config and the older linear_attn_config");
            return;
        }
        auto layer_set = [&](const char* nw, const char* old) -> std::set<uint64_t> {
            std::set<uint64_t> out;
            if (rda_cfg == nullptr) return out;
            const Json* arr = rda_cfg->find(nw);
            if (arr == nullptr || arr->type == Json::Type::Null) arr = rda_cfg->find(old);
            if (arr != nullptr && arr->type == Json::Type::Array) {
                for (const Json& item : arr->array) {
                    if (auto n = json_u64(&item)) out.insert(*n);
                }
            }
            return out;
        };
        const std::set<uint64_t> rda_layers = layer_set("rda_layers", "kda_layers");
        const std::set<uint64_t> mla_layers = layer_set("mla_layers", "full_attn_layers");
        const uint64_t n_layer = geom.layers.value_or(0);
        bool partition = true;
        for (uint64_t i = 1; i <= n_layer; ++i) {
            if ((rda_layers.count(i) != 0) == (mla_layers.count(i) != 0)) partition = false;
        }
        if (!partition || rda_layers.empty() || mla_layers.empty()) {
            fail("Raon-1 mini attention layer lists must partition all layers");
            return;
        }
        if (cfg.boolean("tie_word_embeddings").value_or(false)) {
            fail("Raon-1 mini with tie_word_embeddings is not supported (the released model has a separate lm_head)");
            return;
        }
        const bool full_rank = [&] {
            const Json* v = rda_cfg != nullptr ? rda_cfg->find("full_rank_gate") : nullptr;
            if (v == nullptr || v->type == Json::Type::Null) v = rda_cfg != nullptr ? rda_cfg->find("use_full_rank_gate") : nullptr;
            return v != nullptr && v->type == Json::Type::Bool && v->boolean;
        }();
        if (!cfg.boolean("mla_use_nope").value_or(false) || !cfg.boolean("mla_use_output_gate").value_or(false) ||
            !full_rank || cfg.str("hidden_act").value_or("") != "situ" ||
            cfg.str("moe_router_activation_func").value_or("") != "sigmoid" ||
            cfg.boolean("use_grouped_topk").value_or(false) ||
            cfg.find("routed_expert_hidden_size") != nullptr ||
            cfg.find("attn_res_block_size") != nullptr ||
            cfg.u64({"moe_layer_freq"}).value_or(0) != 1) {
            fail("Unsupported Raon-1 mini architecture variant");
            return;
        }
        if (cfg.u64({"num_attention_heads"}).value_or(UINT64_MAX) !=
            (rda_cfg != nullptr ? obj_u64(rda_cfg, {"num_heads"}).value_or(UINT64_MAX) : UINT64_MAX)) {
            fail("Raon-1 mini RDA and MLA head counts must match");
            return;
        }
        if (!cfg.u64({"vocab_size"}) || !cfg.u64({"q_lora_rank"}) || !cfg.u64({"kv_lora_rank"}) ||
            !cfg.u64({"qk_rope_head_dim"}) || !cfg.u64({"qk_nope_head_dim"}) || !cfg.u64({"v_head_dim"}) ||
            !cfg.u64({"moe_intermediate_size"}) || !cfg.u64({"num_shared_experts"}) ||
            !cfg.u64({"first_k_dense_replace"}) || !cfg.f64({"routed_scaling_factor"}) ||
            !cfg.boolean("moe_renormalize") || !cfg.f64({"activation_situ_beta"}) ||
            !cfg.f64({"activation_situ_linear_beta"}) || !cfg.u64({"num_experts"})) {
            fail("raon1: config.json missing required MLA/MoE fields");
            return;
        }
    }
    if (spec->id == SpecId::KimiLinear) {
        const Json* lin = cfg.find("linear_attn_config");
        if (lin == nullptr || lin->type != Json::Type::Object ||
            lin->find("full_attn_layers") == nullptr || !cfg.u64({"kv_lora_rank", "n_lora_kv"}) ||
            !cfg.u64({"qk_rope_head_dim", "n_rot"}) || !cfg.u64({"vocab_size"}) ||
            !cfg.u64({"moe_intermediate_size"}) || !cfg.u64({"num_shared_experts"}) ||
            !cfg.u64({"first_k_dense_replace"}) || !cfg.f64({"routed_scaling_factor"})) {
            fail("kimi-linear: config.json missing required linear_attn_config fields");
            return;
        }
    }
    if (spec->id == SpecId::Lfm2 || spec->id == SpecId::Lfm2Moe) {
        // Pinned lfm2_feed_forward_length asserts + layer_types presence.
        if (cfg.find("layer_types") == nullptr || !cfg.u64({"conv_L_cache"}) || !cfg.f64({"norm_eps"}) ||
            (cfg.find("block_ff_dim") == nullptr && cfg.find("intermediate_size") == nullptr)) {
            fail("lfm2: config.json missing layer_types/conv_L_cache/norm_eps/ff fields");
            return;
        }
    }
    if (spec->id == SpecId::Lfm3) {
        if (cfg.find("layer_types") == nullptr || !cfg.u64({"head_dim"}) || !cfg.u64({"conv_L_cache"}) ||
            !cfg.u64({"sliding_window"})) {
            fail("lfm3: config.json missing layer_types/head_dim/conv_L_cache/sliding_window");
            return;
        }
    }
    if (spec->id == SpecId::GraniteHybrid) {
        // Pinned GraniteHybridModel validation + layer-kind derivation.
        const Json* act = cfg.find("hidden_act");
        if (act != nullptr && !(act->type == Json::Type::String && act->str == "silu")) {
            fail("granitehybrid: Only SILU activation supported");
            return;
        }
        auto mh_u64 = [&cfg](const char* key) -> std::optional<uint64_t> {
            if (auto v = cfg.u64({key})) return v;
            const std::string pk = std::string("mamba_") + key;
            if (auto v = cfg.u64({pk.c_str()})) return v;
            if (const Json* sub = cfg.find("mamba")) return obj_u64(sub, {key});
            return std::nullopt;
        };
        const uint64_t d_model = cfg.u64({"hidden_size", "d_model"}).value_or(mh_u64("head_dim").value_or(0));
        uint64_t expand_or_heads = mh_u64("expand").value_or(0);
        if (expand_or_heads == 0) {
            if (auto v = cfg.f64({"mamba_expand", "expand"})) {
                expand_or_heads = static_cast<uint64_t>(std::llround(*v));
            } else if (auto v = cfg.u64({"mamba_n_heads", "n_heads", "num_heads"})) {
                expand_or_heads = *v;
            }
        }
        if (expand_or_heads == 0) expand_or_heads = mh_u64("num_heads").value_or(0);
        const uint64_t d_inner = expand_or_heads * d_model;
        const auto d_head_opt = mh_u64("d_head");
        const uint64_t d_head = d_head_opt.value_or(64);
        if (d_model == 0 || expand_or_heads == 0) {
            fail("granitehybrid: config.json missing required mamba geometry fields");
            return;
        }
        if (d_head_opt.has_value() && d_head != 0 && d_inner % d_head != 0) {
            fail("granitehybrid: SSM inner size must be a multiple of head dim (d_inner=" +
                 std::to_string(d_inner) + " d_head=" + std::to_string(d_head) + ")");
            return;
        }
        // attn layer derivation (loud when inputs missing).
        const uint64_t n_layer = geom.layers.value_or(0);
        std::set<uint64_t> attn_layers;
        const Json* types_json = cfg.find("layer_types");
        if (types_json == nullptr) types_json = cfg.find("layers_block_type");
        if (types_json != nullptr && types_json->type == Json::Type::Array) {
            for (size_t i = 0; i < types_json->array.size() && i < n_layer; ++i) {
                const Json& item = types_json->array[i];
                if (item.type == Json::Type::String &&
                    (item.str == "attention" || item.str == "full_attention")) {
                    attn_layers.insert(i);
                }
            }
        } else if (const Json* idx = cfg.find("attn_layer_indices");
                   idx != nullptr && idx->type == Json::Type::Array && !idx->array.empty()) {
            for (const Json& item : idx->array) {
                if (auto n = json_u64(&item)) attn_layers.insert(*n);
            }
        } else {
            const auto period = cfg.u64({"attn_layer_period"});
            const auto offset = cfg.u64({"attn_layer_offset"});
            if (!period || *period == 0 || !offset) {
                fail("granitehybrid: Didn't find attn_layer_indices or attn_layer_period");
                return;
            }
            for (uint64_t i = 0; i < n_layer; ++i) {
                if (i % *period == *offset) attn_layers.insert(i);
            }
        }
        if (attn_layers.size() == n_layer) {
            fail("granitehybrid: no SSM layers (non-hybrid checkpoints convert as granite/granitemoe)");
            return;
        }
    }
    if (spec->id == SpecId::GraniteSwitch) {
        if (!cfg.u64({"num_adapters"}) || !cfg.u64({"max_lora_rank"}) ||
            cfg.find("adapter_token_ids") == nullptr || cfg.find("adapter_substitute_token_ids") == nullptr ||
            !cfg.u64({"num_attention_heads"}) || !cfg.u64({"num_key_value_heads"})) {
            fail("graniteswitch: config.json missing required adapter/head fields");
            return;
        }
    }
    if (spec->id == SpecId::NemotronH) {
        // Pinned NemotronHModel.__init__ validation.
        if (!cfg.u64({"head_dim", "attention_head_dim"})) {
            fail("nemotron_h: Could not find the attention head dim in config");
            return;
        }
        const uint64_t n_layer = geom.layers.value_or(0);
        const Json* pattern_json = cfg.find("hybrid_override_pattern");
        if (pattern_json == nullptr) pattern_json = cfg.find("layers_block_type");
        if (pattern_json != nullptr) {
            uint64_t plen = 0;
            if (pattern_json->type == Json::Type::String) plen = pattern_json->str.size();
            else if (pattern_json->type == Json::Type::Array) plen = pattern_json->array.size();
            if (plen != n_layer) {
                fail("nemotron_h: Mismatch between pattern (" + std::to_string(plen) +
                     ") and block_count (" + std::to_string(n_layer) + ")!");
                return;
            }
        }
        if (cfg.find("num_experts_per_tok") != nullptr) {
            const uint64_t n_nextn = cfg.u64({"num_nextn_predict_layers"}).value_or(0);
            if (n_nextn > 1) {
                fail("NemotronH MTP conversion currently supports num_nextn_predict_layers == 1");
                return;
            }
        }
        if (!cfg.u64({"num_attention_heads"}) || !cfg.u64({"mamba_num_heads", "num_heads"}) ||
            !cfg.u64({"num_key_value_heads"})) {
            fail("nemotron_h: config.json missing required head geometry fields");
            return;
        }
    }
    if (spec->id == SpecId::MinimaxM3) {
        // Pinned MiniMaxM3 sparse-attention + shared-expert fields.
        const Json* sac = cfg.find("sparse_attention_config");
        if (sac == nullptr || sac->type != Json::Type::Object ||
            obj_u64(sac, {"sparse_num_index_heads"}) == std::nullopt ||
            obj_u64(sac, {"sparse_index_dim"}) == std::nullopt ||
            obj_u64(sac, {"sparse_topk_blocks"}) == std::nullopt ||
            obj_u64(sac, {"sparse_block_size"}) == std::nullopt ||
            obj_u64(sac, {"sparse_local_block"}) == std::nullopt ||
            sac->find("sparse_attention_freq") == nullptr ||
            !cfg.u64({"n_shared_experts"}) || !cfg.f64({"routed_scaling_factor"}) ||
            !cfg.u64({"moe_layer_freq"}) && cfg.find("moe_layer_freq") == nullptr) {
            fail("minimax-m3: config.json missing required sparse-attention/shared-expert fields");
            return;
        }
    }
    if (spec->id == SpecId::MistralMoe) {
        // Pinned MistralMoeModel DeepseekV2 metadata requirements.
        const Json* moe = cfg.find("moe");
        const bool has_moe_keys = moe != nullptr && moe->type == Json::Type::Object &&
                                  obj_u64(moe, {"num_experts"}).has_value();
        if (!cfg.u64({"vocab_size"}) || !cfg.u64({"kv_lora_rank"}) || !cfg.u64({"qk_rope_head_dim"}) ||
            !cfg.u64({"qk_nope_head_dim"}) || !cfg.u64({"v_head_dim"}) ||
            (!cfg.u64({"n_routed_experts"}) && !has_moe_keys)) {
            fail("mistralmoe: config.json missing required MLA/MoE fields");
            return;
        }
    }
    if (spec->id == SpecId::Flint) {
        const Json* dense = cfg.find("mlp_only_layers");
        bool ok = dense != nullptr && dense->type == Json::Type::Array;
        if (ok) {
            for (size_t i = 0; i < dense->array.size(); ++i) {
                const auto idx = json_u64(&dense->array[i]);
                if (!idx || *idx != i) { ok = false; break; }
            }
        }
        const auto shared_ff = cfg.u64({"shared_expert_intermediate_size"});
        const auto moe_ff = cfg.u64({"moe_intermediate_size"});
        if (!ok || !shared_ff || !moe_ff || *moe_ff == 0) {
            fail("flint config requires mlp_only_layers as a leading dense prefix and "
                 "non-zero shared/moe intermediate sizes");
            return;
        }
    }
    if (spec->id == SpecId::DomynEdge) {
        const Json* position_layers = cfg.find("position_layers");
        const Json* head_sizes = cfg.find("head_sizes");
        std::set<uint64_t> full_dims;
        std::set<uint64_t> swa_dims;
        bool ok = position_layers != nullptr && position_layers->type == Json::Type::Array &&
                  head_sizes != nullptr && head_sizes->type == Json::Type::Array &&
                  !position_layers->array.empty() &&
                  position_layers->array.size() == head_sizes->array.size();
        if (ok) {
            for (size_t i = 0; i < position_layers->array.size(); ++i) {
                const Json& layer = position_layers->array[i];
                const auto dim = json_u64(&head_sizes->array[i]);
                if (!dim || layer.type != Json::Type::String) { ok = false; break; }
                if (layer.str == "nope") full_dims.insert(*dim);
                else if (layer.str == "rope") swa_dims.insert(*dim);
                else { ok = false; break; }
            }
        }
        bool have_window = cfg.u64({"sliding_window"}).has_value();
        if (!have_window && ok) {
            const Json* sizes = cfg.find("window_sizes");
            if (sizes != nullptr && sizes->type == Json::Type::Array) {
                const size_t count = std::min(sizes->array.size(), position_layers->array.size());
                for (size_t i = 0; i < count && !have_window; ++i) {
                    if (position_layers->array[i].str == "rope" &&
                        sizes->array[i].type == Json::Type::Array && !sizes->array[i].array.empty()) {
                        const auto left = json_u64(&sizes->array[i].array[0]);
                        have_window = left && *left > 0;
                    }
                }
            }
        }
        if (!ok || full_dims.size() != 1 || swa_dims.size() != 1 || !have_window) {
            fail("domynedge config requires one full-attention and one sliding-window head dim "
                 "and a derivable sliding window");
            return;
        }
    }

    // Per-class config validation that the pinned __init__ performs eagerly.
    if (spec->id == SpecId::K2Horizon) {
        const Json* gate_func = cfg.find("attention_gate_func");
        if (gate_func != nullptr &&
            !(gate_func->type == Json::Type::String && gate_func->str == "softplus")) {
            fail("k2-horizon: unsupported attention_gate_func (only 'softplus' is supported)");
            return;
        }
    }
    if (spec->id == SpecId::Mellum) {
        const uint64_t n_nextn = cfg.u64({"num_nextn_predict_layers", "num_mtp_layers"}).value_or(0);
        if (n_nextn > 0) {
            if (const Json* types = cfg.find("mtp_mlp_layer_types");
                types != nullptr && types->type == Json::Type::Array) {
                for (const Json& item : types->array) {
                    if (item.type != Json::Type::String || item.str != "sparse") {
                        fail("mellum: MTP layers with dense MLP are not supported");
                        return;
                    }
                }
            }
        }
    }
    if (spec->id == SpecId::Spark2_5) {
        const Json* layer_types = cfg.find("layer_types");
        const uint64_t layers = geom.layers.value_or(0);
        bool types_ok = layer_types != nullptr && layer_types->type == Json::Type::Array &&
                        layer_types->array.size() == layers;
        if (types_ok) {
            for (const Json& item : layer_types->array) {
                if (item.type != Json::Type::String ||
                    (item.str != "sliding_attention" && item.str != "full_attention")) {
                    types_ok = false;
                    break;
                }
            }
        }
        if (!types_ok) { fail("spark2_5: layer_types length/values disagree with num_hidden_layers"); return; }
        const Json* act_mode = cfg.find("gate_attn_act_mode");
        if (act_mode == nullptr || act_mode->type != Json::Type::String || act_mode->str != "sigmoid" ||
            !cfg.boolean("headwise_attn_output_gate").value_or(false)) {
            fail("spark2_5: conversion requires head-wise sigmoid attention gates");
            return;
        }
        const Json* hidden_act = cfg.find("hidden_act");
        if (hidden_act == nullptr || hidden_act->type != Json::Type::String || hidden_act->str != "gelu") {
            fail("spark2_5: conversion requires GELU hidden activation");
            return;
        }
    }
    if (spec->id == SpecId::Ricursive) {
        const Json* act = cfg.find("hidden_act");
        if (act != nullptr && act->type == Json::Type::String && act->str != "silu") {
            fail("ricursive: unsupported hidden_act '" + act->str + "' (only 'silu')");
            return;
        }
        const uint64_t layers = geom.layers.value_or(0);
        std::vector<bool> pattern;
        if (auto from_cfg = cfg_bool_pattern(cfg, "layer_types", "sliding_attention")) {
            pattern = *from_cfg;
        } else {
            for (uint64_t i = 0; i < layers; ++i) pattern.push_back(i % 5 != 4);
        }
        const Json* layer_types = cfg.find("layer_types");
        if (layer_types != nullptr && layer_types->type == Json::Type::Array &&
            layer_types->array.size() != layers) {
            fail("ricursive: layer_types length != num_hidden_layers");
            return;
        }
        bool any_swa = false;
        for (bool b : pattern) any_swa = any_swa || b;
        if (!any_swa) { fail("ricursive: layer_types has no sliding_attention layer"); return; }
        if (auto embed_scale = cfg.f64({"embed_scale"}); embed_scale && *embed_scale == 0.0) {
            fail("ricursive: unsupported embed_scale 0");
            return;
        }
        if (auto clamp = cfg.f64({"ffn_clamp_threshold"}); clamp && (*clamp < 0 || !std::isfinite(*clamp))) {
            fail("ricursive: unsupported ffn_clamp_threshold");
            return;
        }
    }
    if (spec->id == SpecId::MiniCpm5Moe &&
        !cfg.boolean("use_gated_attention").value_or(false)) {
        fail("minicpm5_moe: gated attention is required (use_gated_attention must be true)");
        return;
    }
    if (spec->id == SpecId::Jais) {
        const Json* act = cfg.find("activation_function");
        if (act != nullptr && (act->type != Json::Type::String || act->str != "swiglu")) {
            fail("jais: activation_function must be 'swiglu'");
            return;
        }
        const Json* pos = cfg.find("position_embedding_type");
        if (pos != nullptr && (pos->type != Json::Type::String || pos->str != "alibi")) {
            fail("jais: position_embedding_type must be 'alibi'");
            return;
        }
    }
    // tokenizer.json spec (shared loader, hf_tokenizer_spec.h): vocab
    // by id, merges as strings, added-token ids. Error strings for the
    // Eagle3 takes its vocab from the target model (pinned set_vocab
    // switches dir_model to the target directory).
    const std::string tokenizer_dir =
        (is_eagle && !options.target_model_dir.empty()) ? options.target_model_dir : input_dir;
    auto tokenizer_text = read_text_file(tokenizer_dir + "/tokenizer.json");
    // Mistral consolidated dirs ship the sentencepiece model as
    // tokenizer.model.v3 / .v7 instead of tokenizer.model.
    std::string spm_path = tokenizer_dir + "/tokenizer.model";
    if (!file_exists(spm_path)) {
        for (const char* cand : {"tokenizer.model.v3", "tokenizer.model.v7"}) {
            const std::string probe = tokenizer_dir + "/" + cand;
            if (file_exists(probe)) { spm_path = probe; break; }
        }
    }
    const bool have_spm_file = file_exists(spm_path);
    const bool plamo_jsonl_vocab_early = (spec->id == SpecId::Plamo2 || spec->id == SpecId::Plamo3) &&
                                         file_exists(tokenizer_dir + "/tokenizer.jsonl");
    const bool use_spm = plamo_jsonl_vocab_early ||
                         (have_spm_file &&
                          (spec->spm_tokenizer || spec->id == SpecId::Gemma3 || !tokenizer_text));
    if (!use_spm && !tokenizer_text && !have_spm_file &&
        file_exists(tokenizer_dir + "/tekken.json")) {
        fail("mistral tekken.json tokenizer import is a named deferred sub-path "
             "(pinned _set_vocab_mistral needs mistral-common; spm tokenizer.model.v3/v7 "
             "and tokenizer.json checkpoints are supported)");
        return;
    }
    // tokenizer.json spec (shared loader, hf_tokenizer_spec.h): vocab
    // by id, merges as strings, added-token ids. Error strings for the
    // object-vocab form are unchanged from the previous inline parser.
    HfTokenizerSpec tok_spec;
    std::string tok_error;
    if (!use_spm && tokenizer_text &&
        !parse_hf_tokenizer_spec(*tokenizer_text, tok_spec, tok_error)) { fail(tok_error); return; }
    std::vector<std::string> tokens = tok_spec.tokens_by_id;
    std::map<std::string, uint32_t> token_ids;
    for (size_t token_i = 0; token_i < tokens.size(); ++token_i) {
        token_ids[tokens[token_i]] = static_cast<uint32_t>(token_i);
    }
    const auto vocab_size_config = cfg.u64({"vocab_size"});
    const bool mamba_vocab_pad = spec->id == SpecId::Mamba || spec->id == SpecId::Mamba2 ||
                                 spec->id == SpecId::Zaya1;
    if (!use_spm && !mamba_vocab_pad && spec->id != SpecId::Zaya1 &&
        spec->id != SpecId::Eagle3 && vocab_size_config &&
        *vocab_size_config != tokens.size()) {
        fail("config vocab_size disagrees with tokenizer.json vocab size");
        return;
    }
    if (!use_spm && mamba_vocab_pad && vocab_size_config && spec->id != SpecId::Zaya1) {
        const uint64_t multiple = cfg.u64({"pad_vocab_size_multiple"})
                                      .value_or(spec->id == SpecId::Mamba ? 8 : 16);
        uint64_t padded = *vocab_size_config;
        if (multiple != 0 && padded % multiple != 0) padded += multiple - (padded % multiple);
        if (padded < tokens.size()) {
            fail("mamba: padded vocab size is smaller than tokenizer.json vocab size");
            return;
        }
        for (uint64_t i = tokens.size(); i < padded; ++i) {
            tokens.push_back("[PAD" + std::to_string(i) + "]");
        }
    }
    std::vector<std::string> merges = tok_spec.merges_strings;

    // tokenizer.json added_tokens (apertus1p5 eot/eom lookup; ids may exceed vocab).
    std::map<std::string, uint64_t> added_token_ids;
    for (const HfAddedToken& added : tok_spec.added_tokens) {
        added_token_ids[added.content] = added.id;
    }

    // Tokenizer first: vocab determines token count and special ids.
    // Two pinned vocab paths: tokenizer.json (BPE export) and sentencepiece
    // tokenizer.model (pinned _set_vocab_sentencepiece). The sentencepiece
    // path is taken when tokenizer.model is present and the architecture's
    // pinned vocab is sentencepiece (or gemma3, which picks sentencepiece
    // whenever the file exists), or when no tokenizer.json is present at all.
    std::vector<float> spm_scores;
    std::vector<int32_t> spm_types;
    std::optional<bool> spm_add_dummy_prefix;  // normalizer_spec.add_dummy_prefix (ergo vocab)
    const bool plamo_jsonl_vocab = plamo_jsonl_vocab_early;
    const bool chatglm3 = spec->id == SpecId::ChatGlm &&
                          cfg.str("_name_or_path").value_or("").find("THUDM/chatglm3-6b") != std::string::npos;
    if (use_spm && plamo_jsonl_vocab) {
        // Pinned _set_vocab_plamo: tokenizer.jsonl rows [token, score, type],
        // padded to vocab_size with [PADi]/-1000/UNUSED.
        auto jsonl_bytes = read_text_file(tokenizer_dir + "/tokenizer.jsonl");
        if (!jsonl_bytes) { fail("cannot read tokenizer.jsonl in input directory"); return; }
        std::string tc_class;
        if (auto tc_text = read_text_file(tokenizer_dir + "/tokenizer_config.json")) {
            if (auto tc = parse_json_text(*tc_text); tc && tc->type == Json::Type::Object) {
                tc_class = json_str(tc->find("tokenizer_class")).value_or("");
            }
        }
        std::string want_model;
        if (spec->id == SpecId::Plamo2) {
            if (tc_class != "Plamo2Tokenizer" && !tc_class.empty()) {
                fail("Unsupported PLaMo tokenizer class: " + tc_class);
                return;
            }
            want_model = "plamo2";
        } else {
            if (tc_class != "Plamo3Tokenizer" && !tc_class.empty()) {
                fail("Unsupported PLaMo tokenizer class: " + tc_class);
                return;
            }
            want_model = "plamo3";
        }
        std::vector<std::string> normal_tokens;
        if (spec->id == SpecId::Plamo3) {
            normal_tokens = {"<|plamo:begin_", "<|plamo:end_", ":plamo|>"};
        }
        std::istringstream lines(*jsonl_bytes);
        std::string line;
        std::vector<std::string> raw_tokens;
        while (std::getline(lines, line)) {
            if (line.empty()) continue;
            auto row = parse_json_text(line);
            if (!row || row->type != Json::Type::Array || row->array.size() < 2 ||
                row->array[0].type != Json::Type::String) {
                fail("tokenizer.jsonl: malformed token row");
                return;
            }
            const std::string& tok = row->array[0].str;
            auto score = json_f64(&row->array[1]);
            if (!score) { fail("tokenizer.jsonl: malformed token score"); return; }
            const std::string type_str = row->array.size() > 2 && row->array[2].type == Json::Type::String
                                             ? row->array[2].str
                                             : "NORMAL";
            int32_t tok_type = 1; // NORMAL
            bool is_normal_token = false;
            for (const std::string& nt : normal_tokens) {
                if (tok.find(nt) != std::string::npos) is_normal_token = true;
            }
            if (is_normal_token) tok_type = 1;
            else if (type_str == "UNKNOWN") tok_type = 2;
            else if (type_str == "CONTROL") tok_type = 3;
            else if (type_str == "BYTE") tok_type = 6;
            else if (starts_with(tok, "<|plamo:") && ends_with(tok, "|>")) tok_type = 3;
            else tok_type = 1;
            tokens.push_back(tok);
            spm_scores.push_back(static_cast<float>(*score));
            spm_types.push_back(tok_type);
            raw_tokens.push_back(tok);
        }
        const uint64_t want_vocab = cfg.u64({"vocab_size"}).value_or(tokens.size());
        for (uint64_t i = tokens.size(); i < want_vocab; ++i) {
            tokens.push_back("[PAD" + std::to_string(i - tokens.size() + 1) + "]");
            spm_scores.push_back(-1000.0f);
            spm_types.push_back(5); // UNUSED
        }
        for (size_t i = 0; i < tokens.size(); ++i) {
            token_ids.emplace(tokens[i], static_cast<uint32_t>(i));
        }
        (void)want_model;
    } else if (use_spm) {
        auto spm_bytes = read_text_file(spm_path);
        if (!spm_bytes) { fail("cannot read tokenizer.model in input directory"); return; }
        std::vector<SpmPiece> pieces;
        std::string spm_error;
        if (!parse_spm_model(*spm_bytes, pieces, spm_error, &spm_add_dummy_prefix)) { fail("tokenizer.model: " + spm_error); return; }
        uint64_t vocab_size = cfg.u64({"vocab_size_per_layer_input"})
                                  .value_or(cfg.u64({"vocab_size"}).value_or(pieces.size()));
        if (spec->id == SpecId::Mamba || spec->id == SpecId::Mamba2) {
            // Pinned mamba set_vocab rounds vocab_size up to a multiple
            // (pad_vocab_size_multiple; 8 for mamba, 16 for mamba2) and pads.
            const uint64_t multiple = cfg.u64({"pad_vocab_size_multiple"})
                                          .value_or(spec->id == SpecId::Mamba ? 8 : 16);
            if (multiple != 0 && vocab_size % multiple != 0) {
                vocab_size += multiple - (vocab_size % multiple);
            }
        }
        tokens.resize(static_cast<size_t>(vocab_size));
        spm_scores.assign(static_cast<size_t>(vocab_size), -10000.0f);
        spm_types.assign(static_cast<size_t>(vocab_size), 5); // UNUSED
        for (uint64_t i = 0; i < vocab_size; ++i) {
            tokens[static_cast<size_t>(i)] = "[PAD" + std::to_string(i) + "]";
        }
        for (size_t id = 0; id < pieces.size() && id < vocab_size; ++id) {
            tokens[id] = pieces[id].piece;
            spm_scores[id] = pieces[id].score;
            // Pinned elif chain: UNKNOWN/CONTROL/UNUSED/BYTE keep their type,
            // everything else (incl. USER_DEFINED pieces) becomes NORMAL.
            spm_types[id] = pieces[id].type == 2 ? 2
                            : pieces[id].type == 3 ? 3
                            : pieces[id].type == 5 ? 5
                            : pieces[id].type == 6 ? 6
                                                   : 1;
        }
        if (chatglm3) {
            // Pinned set_vocab_chatglm3: ids 0/1/2 renamed; scores beyond the
            // SPM vocab are 0.0 (special/added pieces handled below).
            if (tokens.size() > 2) { tokens[0] = "<unk>"; tokens[1] = "<bos>"; tokens[2] = "<eos>"; }
            for (size_t gi = pieces.size(); gi < vocab_size; ++gi) spm_scores[gi] = 0.0f;
        }
        // added_tokens.json: text -> id overrides (pinned base sentencepiece).
        if (auto added_text = read_text_file(tokenizer_dir + "/added_tokens.json")) {
            auto added = parse_json_text(*added_text);
            if (!added || added->type != Json::Type::Object) { fail("added_tokens.json is not a valid JSON object"); return; }
            for (const auto& entry : added->object_entries()) {
                auto id = json_u64(&entry.second);
                if (!id) { fail("added_tokens.json entry id is not an integer: " + entry.first); return; }
                added_token_ids[entry.first] = *id;
                if (*id < vocab_size) {
                    tokens[static_cast<size_t>(*id)] = entry.first;
                    spm_scores[static_cast<size_t>(*id)] = -1000.0f;
                    spm_types[static_cast<size_t>(*id)] = 4; // USER_DEFINED
                }
            }
        }
        // tokenizer_config.json added_tokens_decoder overrides (pinned base).
        std::string tc_unk_token;
        bool have_tc_unk = false;
        if (auto tc_text2 = read_text_file(tokenizer_dir + "/tokenizer_config.json")) {
            auto tc2 = parse_json_text(*tc_text2);
            if (tc2 && tc2->type == Json::Type::Object) {
                if (const Json* unk = tc2->find("unk_token");
                    unk != nullptr && unk->type == Json::Type::String) {
                    tc_unk_token = unk->str;
                    have_tc_unk = true;
                }
                if (const Json* dec = tc2->find("added_tokens_decoder")) {
                    if (dec->type != Json::Type::Object) { fail("tokenizer_config.json added_tokens_decoder is not an object"); return; }
                    for (const auto& entry : dec->object_entries()) {
                        uint64_t id = 0;
                        bool digits = !entry.first.empty();
                        for (char c : entry.first) {
                            if (c < '0' || c > '9') { digits = false; break; }
                            id = id * 10 + static_cast<uint64_t>(c - '0');
                        }
                        if (!digits) { fail("added_tokens_decoder key is not a decimal id: " + entry.first); return; }
                        if (entry.second.type != Json::Type::Object) { fail("added_tokens_decoder entry is not an object for id: " + entry.first); return; }
                        const Json* content = entry.second.find("content");
                        if (content == nullptr || content->type != Json::Type::String) {
                            fail("added_tokens_decoder entry lacks string content for id: " + entry.first);
                            return;
                        }
                        added_token_ids[content->str] = id;
                        if (id >= vocab_size) continue;
                        bool special = false;
                        if (const Json* sp = entry.second.find("special");
                            sp != nullptr && sp->type == Json::Type::Bool) {
                            special = sp->boolean;
                        }
                        if (spec->id == SpecId::Arctic) {
                            // Pinned ArcticModel.set_vocab decoder semantics:
                            // non-special added tokens are USER_DEFINED with
                            // score -10000; special ones are CONTROL (or
                            // UNKNOWN for the unk token) with score 0.0.
                            int32_t tok_type = 4;
                            float tok_score = -10000.0f;
                            if (special) {
                                tok_type = (have_tc_unk && content->str == tc_unk_token) ? 2 : 3;
                                tok_score = 0.0f;
                            }
                            tokens[static_cast<size_t>(id)] = content->str;
                            spm_types[static_cast<size_t>(id)] = tok_type;
                            spm_scores[static_cast<size_t>(id)] = tok_score;
                        } else if (special || spm_token_looks_special(content->str)) {
                            tokens[static_cast<size_t>(id)] = content->str;
                            spm_types[static_cast<size_t>(id)] = 3; // CONTROL
                            spm_scores[static_cast<size_t>(id)] = -1000.0f;
                        } else {
                            // Pre-normalize user-defined spaces (U+2581 -> space).
                            tokens[static_cast<size_t>(id)] = replace_all_bytes(content->str, "\xe2\x96\x81", " ");
                            spm_types[static_cast<size_t>(id)] = 4; // USER_DEFINED
                            spm_scores[static_cast<size_t>(id)] = -1000.0f;
                        }
                    }
                }
            }
        }
        for (size_t i = 0; i < tokens.size(); ++i) {
            token_ids.emplace(tokens[i], static_cast<uint32_t>(i));
        }
        if (chatglm3) {
            // Pinned chatglm3 scores for ids past the SPM vocab are 0.0
            // (added-token entries above temporarily set -1000).
            for (size_t gi = pieces.size(); gi < vocab_size && gi < spm_scores.size(); ++gi) {
                spm_scores[gi] = 0.0f;
            }
        }
    } else {
        if (!tokenizer_text) {
            std::string message = "missing tokenizer.json in input directory";
            if (spec->spm_tokenizer) {
                message += std::string(" (architecture '") + spec->wire_arch +
                           "' normally ships tokenizer.model, which is also absent)";
            }
            fail(message);
            return;
        }
        auto tokenizer = parse_json_text(*tokenizer_text);
        if (!tokenizer || tokenizer->type != Json::Type::Object) { fail("tokenizer.json is not a valid JSON object"); return; }
        const Json* model_obj = tokenizer->find("model");
        const Json* vocab_obj = model_obj != nullptr ? model_obj->find("vocab") : nullptr;
        if (vocab_obj == nullptr || vocab_obj->type != Json::Type::Object) {
            fail("tokenizer.json model.vocab is missing or not an object");
            return;
        }
        tokens.assign(vocab_obj->object_entries().size(), "");
        for (const auto& entry : vocab_obj->object_entries()) {
            auto id = json_u64(&entry.second);
            if (!id || *id >= tokens.size()) { fail("tokenizer.json vocab id out of range for token: " + entry.first); return; }
            if (!tokens[static_cast<size_t>(*id)].empty()) { fail("tokenizer.json vocab has duplicate id for token: " + entry.first); return; }
            tokens[static_cast<size_t>(*id)] = entry.first;
            token_ids[entry.first] = static_cast<uint32_t>(*id);
        }
        for (size_t i = 0; i < tokens.size(); ++i) {
            if (tokens[i].empty()) { fail("tokenizer.json vocab ids are not contiguous from 0"); return; }
        }
        const auto vocab_size_config = cfg.u64({"vocab_size"});
        if (spec->id == SpecId::Mamba || spec->id == SpecId::Mamba2) {
            // Pinned mamba set_vocab rounds vocab up and pads the token list;
            // tokens beyond the tokenizer vocab become [PADi].
            if (vocab_size_config) {
                const uint64_t multiple = cfg.u64({"pad_vocab_size_multiple"})
                                              .value_or(spec->id == SpecId::Mamba ? 8 : 16);
                uint64_t padded = *vocab_size_config;
                if (multiple != 0 && padded % multiple != 0) padded += multiple - (padded % multiple);
                if (padded < tokens.size()) {
                    fail("mamba: padded vocab size is smaller than tokenizer.json vocab size");
                    return;
                }
                for (uint64_t i = tokens.size(); i < padded; ++i) {
                    tokens.push_back("[PAD" + std::to_string(i) + "]");
                }
            }
        } else if (vocab_size_config && *vocab_size_config != tokens.size() &&
                   spec->id != SpecId::Zaya1 && spec->id != SpecId::Eagle3) {
            fail("config vocab_size disagrees with tokenizer.json vocab size");
            return;
        }

        if (model_obj != nullptr) {
            if (const Json* merges_obj = model_obj->find("merges")) {
                if (merges_obj->type != Json::Type::Array) { fail("tokenizer.json model.merges is not an array"); return; }
                // merges already populated from the shared tok_spec parse
                // above; only re-parse entries the shared loader did not
                // capture (keeps the union from duplicating merge rules).
                if (merges.empty()) {
                    for (const Json& m : merges_obj->array) {
                        if (m.type == Json::Type::String) {
                            merges.push_back(m.str);
                        } else if (m.type == Json::Type::Array && m.array.size() == 2 &&
                                   m.array[0].type == Json::Type::String && m.array[1].type == Json::Type::String) {
                            merges.push_back(m.array[0].str + " " + m.array[1].str);
                        } else {
                            fail("tokenizer.json model.merges entry is neither a string nor a pair");
                            return;
                        }
                    }
                }
            }
        }

        // tokenizer.json added_tokens (apertus1p5 eot/eom lookup; ids may exceed vocab).
        if (const Json* added_obj = tokenizer->find("added_tokens")) {
            if (added_obj->type != Json::Type::Array) { fail("tokenizer.json added_tokens is not an array"); return; }
            for (const Json& entry : added_obj->array) {
                if (entry.type != Json::Type::Object) { fail("tokenizer.json added_tokens entry is not an object"); return; }
                const Json* content = entry.find("content");
                const auto id = json_u64(entry.find("id"));
                if (content == nullptr || content->type != Json::Type::String || !id) {
                    fail("tokenizer.json added_tokens entry lacks string content or integer id");
                    return;
                }
                added_token_ids[content->str] = *id;
            }
        }
    }

    std::optional<uint32_t> bos_id, eos_id, unknown_id, sep_id, pad_id, mask_id;
    if (auto tc_text = read_text_file(tokenizer_dir + "/tokenizer_config.json")) {
        auto tc = parse_json_text(*tc_text);
        if (tc && tc->type == Json::Type::Object) {
            // Pinned SpecialVocab resolves tokenizer_config strings through
            // tokenizer.json added_tokens only; on the sentencepiece path
            // without tokenizer.json those lookups miss and the numeric
            // config.json ids below are used instead (never a hard failure).
            const bool lookup_strings = !use_spm || tokenizer_text.has_value();
            auto special_id = [&token_ids, &fail, lookup_strings](const Json* obj, const char* key) -> std::optional<uint32_t> {
                const Json* v = obj->find(key);
                if (v == nullptr) return std::nullopt;
                if (v->type == Json::Type::String) {
                    if (!lookup_strings) return std::nullopt;
                    auto it = token_ids.find(v->str);
                    if (it == token_ids.end()) { fail(std::string("tokenizer_config.json special token not in vocab: ") + key); return std::nullopt; }
                    return it->second;
                }
                if (auto n = json_u64(v)) return static_cast<uint32_t>(*n);
                fail(std::string("tokenizer_config.json special token is neither string nor integer: ") + key);
                return std::nullopt;
            };
            bos_id = special_id(&*tc, "bos_token");
            if (!report.errors.empty()) return;
            eos_id = special_id(&*tc, "eos_token");
            if (!report.errors.empty()) return;
            unknown_id = special_id(&*tc, "unk_token");
            if (!report.errors.empty()) return;
            sep_id = special_id(&*tc, "sep_token");
            if (!report.errors.empty()) return;
            pad_id = special_id(&*tc, "pad_token");
            if (!report.errors.empty()) return;
            mask_id = special_id(&*tc, "mask_token");
            if (!report.errors.empty()) return;
        }
    }
    // Fallback to numeric ids in config.json (pinned SpecialVocab also reads
    // config.json; tokenizer_config.json above wins when it provides a value).
    if (!bos_id) {
        if (auto v = cfg.u64({"bos_token_id"})) bos_id = static_cast<uint32_t>(*v);
    }
    if (!eos_id) {
        const Json* e = cfg.find("eos_token_id");
        if (e != nullptr && e->type == Json::Type::Array && !e->array.empty()) e = &e->array[0];
        if (auto v = json_u64(e)) eos_id = static_cast<uint32_t>(*v);
    }
    if (!unknown_id) {
        if (auto v = cfg.u64({"unk_token_id"})) unknown_id = static_cast<uint32_t>(*v);
    }
    if (spec->id == SpecId::Nemotron && use_spm) {
        // Pinned NemotronModel.set_vocab adds pad id 0 / unk id 1 on the
        // sentencepiece path (wins over config values).
        pad_id = 0;
        unknown_id = 1;
    }

    // Phi3: GPT2Tokenizer checkpoints use the gpt2 vocab export instead of SPM.
    // Gemma3: sentencepiece when tokenizer.model is present, gpt2 otherwise.
    std::string tokenizer_model = spec->tokenizer_model;
    if (spec->id == SpecId::Gemma3 && !file_exists(tokenizer_dir + "/tokenizer.model")) {
        tokenizer_model = "gpt2";
    }
    if (chatglm3) {
        // Pinned set_vocab_chatglm3 registers tokenizer model "llama".
        tokenizer_model = "llama";
    }
    if ((spec->id == SpecId::Grok || spec->id == SpecId::Nemotron) && !use_spm) {
        // Pinned GrokModel/NemotronModel: sentencepiece when tokenizer.model
        // is present; GPT2-style vocab otherwise.
        tokenizer_model = "gpt2";
    }
    if (spec->id == SpecId::Deci && cfg.u64({"vocab_size"}).value_or(128256) == 128256) {
        // Pinned DeciModel.set_vocab: 128256-vocab checkpoints take the GPT2
        // tokenizer export; DeciLM-7B takes the llama SPM export.
        tokenizer_model = "gpt2";
    }
    if (spec->id == SpecId::Phi3 || spec->id == SpecId::PhiMoe) {
        if (auto tc_text = read_text_file(tokenizer_dir + "/tokenizer_config.json")) {
            if (auto tc = parse_json_text(*tc_text)) {
                if (const Json* tc_class = tc->find("tokenizer_class")) {
                    if (!use_spm && tc_class->type == Json::Type::String && tc_class->str == "GPT2Tokenizer") {
                        tokenizer_model = "gpt2";
                    }
                }
            }
        }
    }

    std::vector<SourceTensor> raw_tensors;
    std::string st_error;
    {
        const bool read_ok = spec->id == SpecId::Grok
                                 ? read_safetensors_dir_grok(input_dir, raw_tensors, st_error)
                                 : read_safetensors_dir(input_dir, raw_tensors, st_error);
        if (!read_ok) { fail(st_error); return; }
    }
    std::vector<SourceTensor> source_tensors;
    if (spec->id == SpecId::Mimo2) {
        // Pinned TP-aware FP8 qkv dequant: TP>1 sharded checkpoints need
        // per-rank regrouping the generic FP8 adapter cannot express.
        const uint64_t n_q = cfg.u64({"num_attention_heads"}).value_or(0);
        const uint64_t n_kv = cfg.u64({"num_key_value_heads"}).value_or(0);
        const uint64_t hd = cfg.u64({"head_dim"}).value_or(0);
        const uint64_t vhd = cfg.u64({"v_head_dim"}).value_or(0);
        const uint64_t total_rows = n_q * hd + n_kv * hd + n_kv * vhd;
        for (const SourceTensor& t : raw_tensors) {
            if (ends_with(t.name, ".qkv_proj.weight_scale_inv") && !t.shape.empty()) {
                bool tp_detected = false;
                for (uint64_t cand : {8ULL, 4ULL}) {
                    if (total_rows == 0 || total_rows % cand != 0) continue;
                    const uint64_t rpr = total_rows / cand;
                    const uint64_t bpr = (rpr + 127) / 128;
                    if (t.shape[0] == cand * bpr) { tp_detected = cand > 1; break; }
                }
                if (tp_detected) {
                    fail("mimo2: TP-sharded FP8 qkv_proj dequant is not supported by the generic FP8 adapter");
                    return;
                }
            }
        }
    }
    std::vector<std::string> adapter_dropped;
    std::string adapter_error;
    if (!apply_quant_adapters(std::move(raw_tensors), cfg, source_tensors, adapter_dropped,
                              report.quant_adapter, adapter_error,
                              spec->id == SpecId::GptOss || spec->id == SpecId::Ergo ||
                              spec->id == SpecId::Mimo2,
                              spec->id == SpecId::Eagle3, spec->permute_qk,
                              spec->id == SpecId::Qwen35 || spec->id == SpecId::Qwen35Moe)) {
        fail(adapter_error);
        return;
    }
    for (const std::string& dropped_name : adapter_dropped) {
        report.skipped_tensors.push_back(dropped_name);
    }

    // Phi3 long/short rope factors are generated from rope_parameters.
    std::optional<double> rope_attn_factor;
    ModelWireFile out_file;
    out_file.version = 3;
    out_file.alignment = 32;
    auto extra_error = [&fail](const std::string& message) { fail(message); };
    if (spec->rope_factors_extra) {
        auto long_factors = cfg.rope_f64_array("long_factor");
        auto short_factors = cfg.rope_f64_array("short_factor");
        if (long_factors || short_factors) {
            uint64_t rope_dims = geom.head_dim.value_or(0);
            if (spec->id == SpecId::Phi3 || spec->id == SpecId::PhiMoe) {
                rope_dims = (geom.hidden && geom.heads && *geom.heads != 0
                                 ? static_cast<uint64_t>(cfg.rope_f64({"partial_rotary_factor"}).value_or(partial_rotary_factor(cfg).value_or(1.0)) *
                                                         static_cast<double>(*geom.hidden)) / *geom.heads
                                 : 0);
            } else if (spec->id == SpecId::MiniCpm3) {
                rope_dims = cfg.u64({"qk_rope_head_dim"}).value_or(0);
            }
            if (!long_factors || !short_factors || long_factors->size() != short_factors->size() ||
                rope_dims == 0 || long_factors->size() * 2 != rope_dims) {
                extra_error("rope_scaling long_factor/short_factor are missing or have the wrong length");
                return;
            }
            if (spec->id == SpecId::Phi3 || spec->id == SpecId::PhiMoe) {
                auto orig_ctx = cfg.rope_u64({"original_max_position_embeddings"});
                auto max_pos = cfg.u64({"n_positions", "max_position_embeddings"});
                if (!orig_ctx || !max_pos || *orig_ctx == 0) {
                    extra_error("phi3 rope factors require original_max_position_embeddings and max position embeddings");
                    return;
                }
                const std::string rope_type = cfg.rope_str("rope_type").value_or(cfg.rope_str("type").value_or(""));
                const double scale = static_cast<double>(*max_pos) / static_cast<double>(*orig_ctx);
                if (lower_ascii(rope_type) == "su" || lower_ascii(rope_type) == "longrope") {
                    rope_attn_factor = scale > 1.0
                        ? std::sqrt(1.0 + std::log(scale) / std::log(static_cast<double>(*orig_ctx)))
                        : 1.0;
                } else if (lower_ascii(rope_type) == "yarn") {
                    rope_attn_factor = scale > 1.0 ? 0.1 * std::log(scale) + 1.0 : 1.0;
                } else {
                    extra_error("phi3 rope scaling type '" + rope_type + "' is not supported for rope factors");
                    return;
                }
            }
            auto make_factor_tensor = [](const std::string& name, const std::vector<double>& values) {
                ModelWireTensor tensor;
                tensor.name = name;
                tensor.data_type = 0;
                tensor.dimensions = {static_cast<uint64_t>(values.size())};
                tensor.bytes.resize(values.size() * sizeof(float));
                for (size_t i = 0; i < values.size(); ++i) {
                    const float value = static_cast<float>(values[i]);
                    std::memcpy(tensor.bytes.data() + i * sizeof(float), &value, sizeof(float));
                }
                return tensor;
            };
            out_file.tensors.push_back(make_factor_tensor("rope_factors_long", *long_factors));
            out_file.tensors.push_back(make_factor_tensor("rope_factors_short", *short_factors));
        }
    }

    // Apertus xIELU scalars are collected here and emitted as xielu.* arrays.
    std::map<uint64_t, float> xielu_alpha_n, xielu_alpha_p, xielu_beta, xielu_eps;

    // Ernie: checkpoint tensors use an "ernie." prefix segment where the
    // pinned filter rewrites every occurrence to "model.".
    if (spec->id == SpecId::Ernie4_5 || spec->id == SpecId::Ernie4_5_Moe) {
        for (SourceTensor& tensor : source_tensors) {
            tensor.name = replace_all_bytes(tensor.name, "ernie.", "model.");
        }
    }

    // HRM: rename dual-stack block tensors onto flat block indices
    // (pinned HrmTextModel.modify_tensors): L stack blocks [0, per_stack),
    // H stack follows; "attn." sub-names become "self_attn.".
    if (spec->id == SpecId::HrmText) {
        const uint64_t layers_per_stack =
            cfg.u64({"num_layers_per_stack"}).value_or(geom.layers.value_or(0));
        for (SourceTensor& tensor : source_tensors) {
            const std::string& name = tensor.name;
            if (name == "model.embed_tokens.weight" || name == "lm_head.weight" ||
                name == "model.z_L_init") {
                continue;
            }
            const bool is_l = starts_with(name, "model.L_module.layers.");
            const bool is_h = starts_with(name, "model.H_module.layers.");
            if (!is_l && !is_h) {
                fail("hrm_text: cannot map tensor: " + name);
                return;
            }
            std::string rest = name.substr(is_l ? std::string("model.L_module.layers.").size()
                                                : std::string("model.H_module.layers.").size());
            const size_t dot = rest.find('.');
            if (dot == std::string::npos ||
                !std::all_of(rest.begin(), rest.begin() + static_cast<std::ptrdiff_t>(dot),
                             [](char c) { return c >= '0' && c <= '9'; })) {
                fail("hrm_text: cannot map tensor: " + name);
                return;
            }
            const uint64_t layer_idx =
                std::stoull(rest.substr(0, dot)) + (is_h ? layers_per_stack : 0);
            std::string tail = rest.substr(dot + 1);
            if (starts_with(tail, "attn.")) tail = "self_attn." + tail.substr(5);
            tensor.name = "model.layers." + std::to_string(layer_idx) + "." + tail;
        }
    }

    // Talkie: lm_head_gain.w_g is a scalar consumed into logit_scale metadata.
    std::optional<float> talkie_logit_scale;
    if (spec->id == SpecId::Talkie) {
        for (const SourceTensor& tensor : source_tensors) {
            if (ends_with(tensor.name, "lm_head_gain.w_g") && tensor.f32_bytes.size() >= sizeof(float)) {
                std::memcpy(&talkie_logit_scale.emplace(), tensor.f32_bytes.data(), sizeof(float));
                break;
            }
        }
    }

    // Jais: relative_pe.slopes is consumed into max_alibi_bias metadata;
    // embed/output scales come from config (pinned JaisModel.__init__).
    std::optional<double> jais_max_alibi_bias;
    double jais_embed_scale = 1.0;
    double jais_output_scale = 1.0;
    if (spec->id == SpecId::Jais) {
        if (auto v = cfg.f64({"mup_embeddings_scale"})) jais_embed_scale = *v;
        else if (auto v = cfg.f64({"embeddings_scale"})) jais_embed_scale = *v;
        if (auto alpha = cfg.f64({"mup_output_alpha"}); alpha) {
            if (auto w = cfg.f64({"mup_width_scale"})) jais_output_scale = *alpha * *w;
        } else if (auto v = cfg.f64({"width_scale"})) {
            jais_output_scale = *v;
        }
        for (const SourceTensor& tensor : source_tensors) {
            if (ends_with(tensor.name, "relative_pe.slopes") && !tensor.f32_bytes.empty()) {
                float first = 0.0f;
                std::memcpy(&first, tensor.f32_bytes.data(), sizeof(first));
                const uint64_t n_head = geom.heads.value_or(0);
                if (first > 0 && n_head != 0) {
                    const double closest = std::pow(2.0, std::floor(std::log2(static_cast<double>(n_head))));
                    jais_max_alibi_bias = -std::round(std::log2(static_cast<double>(first)) * closest);
                }
                break;
            }
        }
    }

    // Mellum MTP: remap mtp.* checkpoint tensors onto trunk block indices
    // (pinned MellumModel.filter_tensors): mtp.layers.{i}.* becomes
    // model.layers.{n_main+i}.*, mtp.{fc,norm,...} becomes the first MTP
    // block's nextn tensors.
    if (spec->id == SpecId::Mellum) {
        const uint64_t n_main = geom.layers.value_or(0);
        const std::map<std::string, std::string> remapper = {
            {"fc", "eh_proj"},
            {"pre_fc_norm_embedding", "enorm"},
            {"pre_fc_norm_hidden", "hnorm"},
            {"norm", "shared_head.norm"},
        };
        for (SourceTensor& tensor : source_tensors) {
            if (!starts_with(tensor.name, "mtp.")) continue;
            std::vector<std::string> parts;
            size_t begin = 0;
            while (parts.size() < 3) {
                const size_t dot = tensor.name.find('.', begin);
                if (dot == std::string::npos) break;
                parts.push_back(tensor.name.substr(begin, dot - begin));
                begin = dot + 1;
            }
            parts.push_back(tensor.name.substr(begin));
            bool digits = parts.size() == 4 && parts[1] == "layers" && !parts[2].empty() &&
                          std::all_of(parts[2].begin(), parts[2].end(),
                                      [](char c) { return c >= '0' && c <= '9'; });
            if (digits) {
                const uint64_t idx = std::stoull(parts[2]);
                tensor.name = "model.layers." + std::to_string(n_main + idx) + "." + parts[3];
            } else if (parts.size() == 3) {
                auto it = remapper.find(parts[1]);
                if (it != remapper.end()) {
                    tensor.name = "model.layers." + std::to_string(n_main) + "." + it->second + "." + parts[2];
                }
            }
        }
    }

    // ExaoneMoE MTP: remap mtp.* tensors like Mellum, except the shared
    // fc/norm tensors are emitted once per MTP block (pinned loop over
    // nextn bids), so they are duplicated here.
    if (spec->id == SpecId::ExaoneMoe) {
        const uint64_t n_main = geom.layers.value_or(0);
        const uint64_t n_nextn = cfg.u64({"num_nextn_predict_layers"}).value_or(0);
        const std::map<std::string, std::string> remapper = {
            {"fc", "eh_proj"},
            {"pre_fc_norm_embedding", "enorm"},
            {"pre_fc_norm_hidden", "hnorm"},
            {"norm", "shared_head.norm"},
        };
        std::vector<SourceTensor> appended;
        for (SourceTensor& tensor : source_tensors) {
            if (!starts_with(tensor.name, "mtp.")) continue;
            if (starts_with(tensor.name, "mtp.layers.")) {
                const std::string rest = tensor.name.substr(std::string("mtp.layers.").size());
                const size_t dot = rest.find('.');
                if (dot != std::string::npos &&
                    std::all_of(rest.begin(), rest.begin() + static_cast<std::ptrdiff_t>(dot),
                                [](char c) { return c >= '0' && c <= '9'; })) {
                    const uint64_t idx = std::stoull(rest.substr(0, dot));
                    tensor.name = "model.layers." + std::to_string(n_main + idx) + "." + rest.substr(dot + 1);
                }
                continue;
            }
            const std::string tail = tensor.name.substr(4); // after "mtp."
            const size_t dot = tail.find('.');
            if (dot == std::string::npos) continue;
            auto it = remapper.find(tail.substr(0, dot));
            if (it == remapper.end() || n_nextn == 0) continue;
            const std::string suffix = tail.substr(dot + 1);
            tensor.name = "model.layers." + std::to_string(n_main) + "." + it->second + "." + suffix;
            for (uint64_t i = 1; i < n_nextn; ++i) {
                SourceTensor copy = tensor;
                copy.name = "model.layers." + std::to_string(n_main + i) + "." + it->second + "." + suffix;
                appended.push_back(std::move(copy));
            }
        }
        for (SourceTensor& tensor : appended) source_tensors.push_back(std::move(tensor));
    }

    // Jamba (pinned modify_tensors renames): mini-jamba ".moe." ->
    // ".feed_forward."; on non-MoE layers ".feed_forward.experts.0." ->
    // ".feed_forward." (dense). Applied before expert stacking.
    if (spec->id == SpecId::Jamba) {
        const uint64_t moe_offset = cfg.u64({"expert_layer_offset"}).value_or(0);
        const uint64_t moe_period = cfg.u64({"expert_layer_period"}).value_or(0);
        for (SourceTensor& tensor : source_tensors) {
            tensor.name = replace_all_bytes(tensor.name, ".moe.", ".feed_forward.");
            const auto bid = extract_block_id(tensor.name);
            if (!bid) continue;
            const bool is_moe = moe_period != 0 && *bid >= moe_offset && (*bid - moe_offset) % moe_period == 0;
            if (!is_moe) {
                tensor.name = replace_all_bytes(tensor.name, ".feed_forward.experts.0.", ".feed_forward.");
            }
        }
    }

    // ChatGLM filter (pinned): drop rotary_pos_emb.inv_freq; strip the
    // leading "transformer." segment from every tensor name.
    if (spec->id == SpecId::ChatGlm) {
        for (SourceTensor& tensor : source_tensors) {
            if (starts_with(tensor.name, "transformer.")) {
                tensor.name = tensor.name.substr(std::string("transformer.").size());
            }
        }
    }

    // GptOss filter normalization (pinned filter_tensors): erroneous
    // *_blocks_blocks / *_blocks_scales names normalized; sinks gains .weight.
    if (spec->id == SpecId::GptOss) {
        for (SourceTensor& tensor : source_tensors) {
            if (tensor.name.find("mlp.experts.") != std::string::npos) {
                for (const char* proj : {"down_proj", "gate_up_proj"}) {
                    tensor.name = replace_all_bytes(
                        tensor.name, std::string(proj) + "_blocks_blocks", std::string(proj) + "_blocks");
                    tensor.name = replace_all_bytes(
                        tensor.name, std::string(proj) + "_blocks_scales", std::string(proj) + "_scales");
                }
            }
            if (tensor.name.find("sinks") != std::string::npos && !ends_with(tensor.name, ".weight")) {
                tensor.name += ".weight";
            }
            if (tensor.name.find("down_proj_bias") != std::string::npos) {
                tensor.name = replace_all_bytes(tensor.name, "down_proj_bias", "down_proj.bias");
            }
        }
    }

    // Ergo filter normalization (pinned filter_tensors): .scale -> .weight;
    // suffix-less names gain .bias (when ending _bias) or .weight, except
    // MXFP4 *_proj_scale names which are kept as-is.
    if (spec->id == SpecId::Ergo) {
        for (SourceTensor& tensor : source_tensors) {
            if (ends_with(tensor.name, ".scale")) {
                tensor.name = tensor.name.substr(0, tensor.name.size() - 6) + ".weight";
            } else if (!ends_with(tensor.name, ".weight") && !ends_with(tensor.name, ".bias") &&
                       !ends_with(tensor.name, "_proj_scale")) {
                tensor.name += ends_with(tensor.name, "_bias") ? ".bias" : ".weight";
            }
        }
    }

    // Mamba2 filter (pinned): Codestral model.backbone/model.lm_head names
    // lose the model. prefix; .dt_bias becomes .dt_proj.bias.
    if (spec->id == SpecId::Mamba2 || spec->id == SpecId::FalconH1) {
        for (SourceTensor& tensor : source_tensors) {
            if (starts_with(tensor.name, "model.backbone") || starts_with(tensor.name, "model.lm_head")) {
                tensor.name = tensor.name.substr(6);
            }
            if (ends_with(tensor.name, ".dt_bias")) {
                tensor.name = tensor.name.substr(0, tensor.name.size() - 8) + ".dt_proj.bias";
            }
        }
    }

    // Mimo2 MTP remap (pinned modify_tensors): model.mtp.layers.{i}.* ->
    // model.layers.{n_main+i}.*; attention_sink gains .weight (filter).
    if (spec->id == SpecId::Mimo2) {
        const uint64_t n_main = geom.layers.value_or(0);
        uint64_t max_mtp = 0;
        bool any_mtp = false;
        for (SourceTensor& tensor : source_tensors) {
            if (starts_with(tensor.name, "model.mtp.layers.")) {
                const std::string rest = tensor.name.substr(std::string("model.mtp.layers.").size());
                const size_t dot = rest.find('.');
                bool digits = dot != std::string::npos && dot > 0;
                for (size_t i = 0; i < dot && digits; ++i) digits = rest[i] >= '0' && rest[i] <= '9';
                if (!digits) continue;
                const uint64_t idx = std::stoull(rest.substr(0, dot));
                if (idx >= 3) {
                    fail("MTP layer index " + std::to_string(idx) + " >= _n_nextn (3)");
                    return;
                }
                any_mtp = true;
                max_mtp = std::max(max_mtp, idx + 1);
                tensor.name = "model.layers." + std::to_string(n_main + idx) + rest.substr(dot);
            }
            if (tensor.name.find("attention_sink") != std::string::npos && !ends_with(tensor.name, ".weight")) {
                tensor.name += ".weight";
            }
        }
        (void)any_mtp;
        (void)max_mtp;
    }

    // Zaya1 pre-pass (pinned modify_tensors parts): delayed-v concat onto
    // v_proj_current; residual-scale folding into hs/resid tensors;
    // suffix renames applied before mapping.
    std::set<size_t> zaya_consumed;
    if (spec->id == SpecId::Zaya1) {
        struct ZayaParts { std::optional<size_t> cur; std::optional<size_t> del; };
        std::map<uint64_t, ZayaParts> v_parts;
        std::vector<SourceTensor> appended;
        for (size_t i = 0; i < source_tensors.size(); ++i) {
            SourceTensor& t = source_tensors[i];
            if (t.name == "model.input_hidden_states_scale") t.name = "model.input_hidden_states.weight";
            else if (t.name == "model.input_hidden_states_bias") t.name = "model.input_hidden_states.bias";
            if (ends_with(t.name, "balancing_biases")) t.name += ".bias";
            else if (!ends_with(t.name, ".weight") && !ends_with(t.name, ".bias") &&
                     !ends_with(t.name, ".temp") && !ends_with(t.name, ".bias")) {
                t.name += ".weight";
            }
            const auto bid = extract_block_id(t.name);
            if (!bid) continue;
            const std::string prefix = "model.layers." + std::to_string(*bid) + ".";
            const std::string local = starts_with(t.name, prefix) ? t.name.substr(prefix.size()) : t.name;
            const char* v_cur = "self_attn.qkv_proj.v_proj_current.weight";
            const char* v_del = "self_attn.qkv_proj.v_proj_delayed.weight";
            if (local == v_cur) { v_parts[*bid].cur = i; zaya_consumed.insert(i); }
            else if (local == v_del) { v_parts[*bid].del = i; zaya_consumed.insert(i); }
        }
        for (const auto& entry : v_parts) {
            const uint64_t bid = entry.first;
            if (!entry.second.cur || !entry.second.del) {
                fail("zaya1: unpaired v projection parts for layer " + std::to_string(bid));
                return;
            }
            const SourceTensor& a = source_tensors[*entry.second.cur];
            const SourceTensor& b = source_tensors[*entry.second.del];
            if (a.shape.size() != 2 || b.shape.size() != 2 || a.shape[1] != b.shape[1]) {
                fail("zaya1: v projection part shapes disagree for layer " + std::to_string(bid));
                return;
            }
            SourceTensor merged;
            merged.name = a.name;
            merged.shape = {a.shape[0] + b.shape[0], a.shape[1]};
            merged.f32_bytes = a.f32_bytes;
            merged.f32_bytes.insert(merged.f32_bytes.end(), b.f32_bytes.begin(), b.f32_bytes.end());
            appended.push_back(std::move(merged));
        }
        for (SourceTensor& t : appended) source_tensors.push_back(std::move(t));
    }
    // Zaya1 residual-scale parts collected for post-loop emission.
    struct ZayaResParts {
        std::optional<size_t> hs_scale, hs_bias, res_scale, res_bias;
    };
    std::map<std::pair<uint64_t, int>, ZayaResParts> zaya_res;
    if (spec->id == SpecId::Zaya1) {
        for (size_t i = 0; i < source_tensors.size(); ++i) {
            const std::string& n = source_tensors[i].name;
            const auto bid = extract_block_id(n);
            if (!bid) continue;
            const std::string prefix = "model.layers." + std::to_string(*bid) + ".";
            if (!starts_with(n, prefix)) continue;
            const std::string local = n.substr(prefix.size());
            int branch = -1;
            std::string part;
            if (starts_with(local, "post_attention_residual_scale.")) {
                branch = 0;
                part = local.substr(std::string("post_attention_residual_scale.").size());
            } else if (starts_with(local, "post_mlp_residual_scale.")) {
                branch = 1;
                part = local.substr(std::string("post_mlp_residual_scale.").size());
            }
            if (branch < 0) continue;
            ZayaResParts& parts = zaya_res[{*bid, branch}];
            if (part == "hidden_states_scale.weight" || part == "hidden_states_scale") parts.hs_scale = i;
            else if (part == "hidden_states_bias.weight" || part == "hidden_states_bias") parts.hs_bias = i;
            else if (part == "residual_scale.weight" || part == "residual_scale") parts.res_scale = i;
            else if (part == "residual_bias.weight" || part == "residual_bias") parts.res_bias = i;
            zaya_consumed.insert(i);
        }
        for (const auto& entry : zaya_res) {
            const ZayaResParts& parts = entry.second;
            if (!parts.hs_scale || !parts.hs_bias || !parts.res_scale || !parts.res_bias) {
                fail("zaya1: unpaired residual scale parts for layer " + std::to_string(entry.first.first));
                return;
            }
        }
    }

    // Sarashina2 filter (pinned): llm. prefix stripped once; norm.*
    // tensors dropped (recorded after consumed exists via zaya_consumed set reuse).
    if (spec->id == SpecId::Sarashina2) {
        for (size_t i = 0; i < source_tensors.size(); ++i) {
            SourceTensor& t = source_tensors[i];
            if (starts_with(t.name, "norm.")) {
                zaya_consumed.insert(i);
                report.skipped_tensors.push_back(t.name);
                continue;
            }
            if (starts_with(t.name, "llm.")) t.name = t.name.substr(4);
        }
    }
    // Dots3Note MTP embed remap (pinned modify_tensors).
    if (spec->id == SpecId::Dots3Note) {
        const uint64_t n_main = geom.layers.value_or(0);
        for (SourceTensor& t : source_tensors) {
            if (t.name == "model.mtp.embed_tokens.weight") {
                t.name = "model.layers." + std::to_string(n_main) + ".embed_tokens.weight";
            }
        }
    }

    // HY_V4 suffix appends (pinned modify_tensors): experts.down_proj,
    // learnable_sink_param, and hc_head/hc_layer hc_* gains .weight.
    if (spec->id == SpecId::HyV4) {
        for (SourceTensor& tensor : source_tensors) {
            const std::string& n = tensor.name;
            const bool hc_tail = ends_with(n, ".hc_head_fn") || ends_with(n, ".hc_head_base") ||
                                 ends_with(n, ".hc_head_scale") || ends_with(n, ".hc_fn") ||
                                 ends_with(n, ".hc_base") || ends_with(n, ".hc_scale");
            if (!ends_with(n, ".weight") && !ends_with(n, ".bias") &&
                (ends_with(n, "mlp.experts.down_proj") || ends_with(n, ".self_attn.learnable_sink_param") ||
                 n.find(".hc_head.") != std::string::npos ||
                 (hc_tail && n.find(".hc_pre.") != std::string::npos))) {
                tensor.name += ".weight";
            }
        }
    }

    // BailingMoe3 renames (pinned): expert_bias gains .bias; dt_bias ->
    // dt_proj.bias (all applied before name mapping).
    if (spec->id == SpecId::BailingMoe3) {
        for (SourceTensor& tensor : source_tensors) {
            if (ends_with(tensor.name, ".expert_bias")) tensor.name += ".bias";
            if (ends_with(tensor.name, ".dt_bias")) {
                tensor.name = tensor.name.substr(0, tensor.name.size() - 8) + ".dt_proj.bias";
            }
        }
    }

    // Beam/Qwen3Next/Clover/Qwen35 renames (pinned): gate_bias ->
    // gate_proj.bias; dt_bias -> dt_proj.bias (all before name mapping).
    if (spec->id == SpecId::Beam || spec->id == SpecId::Qwen3Next || spec->id == SpecId::CloverMoe ||
        spec->id == SpecId::Qwen35 || spec->id == SpecId::Qwen35Moe) {
        for (SourceTensor& tensor : source_tensors) {
            if (spec->id == SpecId::Beam && ends_with(tensor.name, ".self_attn.gate_bias")) {
                tensor.name = replace_all_bytes(tensor.name, ".self_attn.gate_bias", ".self_attn.gate_proj.bias");
            }
            if (ends_with(tensor.name, ".dt_bias")) {
                tensor.name = tensor.name.substr(0, tensor.name.size() - 8) + ".dt_proj.bias";
            }
        }
    }
    // Eagle3 index renames (pinned LlamaModel.index_tensors): midlayer.*
    // and Eagle3Speculator layers.0.* land on model.layers.0.*; t2d dropped.
    if (spec->id == SpecId::Eagle3) {
        for (size_t i = 0; i < source_tensors.size(); ++i) {
            std::string& n = source_tensors[i].name;
            if (n == "t2d") {
                zaya_consumed.insert(i);
                report.skipped_tensors.push_back(n);
            } else if (starts_with(n, "midlayer.")) {
                n = "model.layers.0." + n.substr(9);
            } else if (starts_with(n, "layers.0.")) {
                n = "model." + n;
            }
        }
    }

    // Qwen MTP remap (pinned _QwenMtpMixin.filter_tensors): model.mtp.*
    // loses the model. prefix; mtp.layers.{i}.* lands on trunk block
    // n_main+i; shared fc/norm tensors land on the first MTP block.
    // Inner Qwen3_5TextModel checkpoints carry no_mtp: mtp.* dropped.
    if (spec->id == SpecId::Qwen3Next || spec->id == SpecId::Qwen35 ||
        spec->id == SpecId::Qwen35Moe) {
        const uint64_t n_main = geom.layers.value_or(0);
        bool no_mtp = false;
        if (const Json* archs = cfg.find("architectures");
            archs != nullptr && archs->type == Json::Type::Array &&
            !archs->array.empty() && archs->array[0].type == Json::Type::String &&
            archs->array[0].str == "Qwen3_5TextModel") {
            no_mtp = true;
        }
        const std::map<std::string, std::string> remapper = {
            {"fc", "eh_proj"},
            {"pre_fc_norm_embedding", "enorm"},
            {"pre_fc_norm_hidden", "hnorm"},
            {"norm", "shared_head.norm"},
        };
        for (size_t i = 0; i < source_tensors.size(); ++i) {
            SourceTensor& tensor = source_tensors[i];
            std::string n = tensor.name;
            if (starts_with(n, "model.mtp.")) n = n.substr(6);
            if (!starts_with(n, "mtp.")) {
                tensor.name = n;
                continue;
            }
            if (no_mtp) {
                zaya_consumed.insert(i);
                report.skipped_tensors.push_back(tensor.name);
                tensor.name = n;
                continue;
            }
            std::vector<std::string> parts;
            size_t begin = 0;
            while (parts.size() < 3) {
                const size_t dot = n.find('.', begin);
                if (dot == std::string::npos) break;
                parts.push_back(n.substr(begin, dot - begin));
                begin = dot + 1;
            }
            parts.push_back(n.substr(begin));
            bool digits = parts.size() == 4 && parts[1] == "layers" && !parts[2].empty() &&
                          std::all_of(parts[2].begin(), parts[2].end(),
                                      [](char c) { return c >= '0' && c <= '9'; });
            if (digits) {
                const uint64_t idx = std::stoull(parts[2]);
                tensor.name = "model.layers." + std::to_string(n_main + idx) + "." + parts[3];
            } else if (parts.size() == 3) {
                auto it = remapper.find(parts[1]);
                if (it != remapper.end()) {
                    tensor.name = "model.layers." + std::to_string(n_main) + "." + it->second + "." + parts[2];
                } else {
                    tensor.name = n;
                }
            } else {
                tensor.name = n;
            }
        }
    }

    // Qwen35 shared-input merges (pinned _LinearAttentionVReorderBase
    // ._merge_shared_input): on linear layers in_proj_qkv + in_proj_z
    // merge into attn_qkv_gate and in_proj_b + in_proj_a into
    // ssm_beta_alpha, after V-head tiled reorder. Skipped when the
    // checkpoint carries a quantization_config (pinned guard);
    // a lone half fails loudly.
    if (spec->id == SpecId::Qwen35 && cfg.find("quantization_config") == nullptr) {
        const uint64_t n_layers = geom.layers.value_or(0);
        const uint64_t interval = cfg.u64({"full_attention_interval"}).value_or(4);
        const Json* layer_types = cfg.find("layer_types");
        auto is_linear = [&](uint64_t bid) {
            if (bid >= n_layers) return false;
            if (layer_types != nullptr && layer_types->type == Json::Type::Array) {
                return bid < layer_types->array.size() &&
                       layer_types->array[bid].type == Json::Type::String &&
                       layer_types->array[bid].str == "linear_attention";
            }
            return interval != 0 && (bid + 1) % interval != 0;
        };
        const uint64_t n_k_heads = cfg.u64({"linear_num_key_heads"}).value_or(0);
        const uint64_t n_v_heads = cfg.u64({"linear_num_value_heads"}).value_or(0);
        const uint64_t head_k_dim = cfg.u64({"linear_key_head_dim"}).value_or(0);
        const uint64_t head_v_dim = cfg.u64({"linear_value_head_dim"}).value_or(0);
        const bool do_reorder = n_k_heads != 0 && n_v_heads != 0 && n_k_heads != n_v_heads &&
                                n_v_heads % n_k_heads == 0;
        const uint64_t v_per_k = n_k_heads != 0 ? n_v_heads / n_k_heads : 0;
        auto reorder_rows = [&](std::vector<float>& data, uint64_t rows, uint64_t cols,
                                uint64_t head_dim) -> bool {
            if (head_dim == 0 || rows != n_k_heads * v_per_k * head_dim) return false;
            std::vector<float> out(data.size());
            for (uint64_t k = 0; k < n_k_heads; ++k) {
                for (uint64_t v = 0; v < v_per_k; ++v) {
                    for (uint64_t r = 0; r < head_dim; ++r) {
                        const uint64_t src_row = (k * v_per_k + v) * head_dim + r;
                        const uint64_t dst_row = (v * n_k_heads + k) * head_dim + r;
                        std::copy(data.begin() + static_cast<std::ptrdiff_t>(src_row * cols),
                                  data.begin() + static_cast<std::ptrdiff_t>((src_row + 1) * cols),
                                  out.begin() + static_cast<std::ptrdiff_t>(dst_row * cols));
                    }
                }
            }
            data = std::move(out);
            return true;
        };
        auto find_by_suffix = [&](const std::string& suffix) {
            std::map<uint64_t, size_t> found;
            for (size_t i = 0; i < source_tensors.size(); ++i) {
                if (zaya_consumed.count(i) != 0) continue;
                if (!ends_with(source_tensors[i].name, suffix)) continue;
                auto bid = extract_block_id(source_tensors[i].name);
                if (bid) found[*bid] = i;
            }
            return found;
        };
        auto merge_pair = [&](const char* suffix_a, const char* suffix_b,
                              const char* merged_suffix, bool qkvzgate) -> bool {
            auto a_map = find_by_suffix(suffix_a);
            auto b_map = find_by_suffix(suffix_b);
            std::set<uint64_t> bids;
            for (const auto& kv : a_map) bids.insert(kv.first);
            for (const auto& kv : b_map) bids.insert(kv.first);
            for (uint64_t bid : bids) {
                if (!is_linear(bid)) continue;
                auto ia = a_map.find(bid);
                auto ib = b_map.find(bid);
                if (ia == a_map.end() || ib == b_map.end()) {
                    fail(std::string("qwen35: merged weights missing a half at layer ") +
                         std::to_string(bid) + " (" + suffix_a + " / " + suffix_b + ")");
                    return false;
                }
                SourceTensor& ta = source_tensors[ia->second];
                SourceTensor& tb = source_tensors[ib->second];
                if (ta.shape.size() != 2 || tb.shape.size() != 2 || ta.shape[1] != tb.shape[1]) {
                    fail("qwen35: shared-input merge tensor geometry malformed: " + ta.name);
                    return false;
                }
                const uint64_t cols = ta.shape[1];
                std::vector<float> fa = to_floats(ta);
                std::vector<float> fb = to_floats(tb);
                bool ok = true;
                if (do_reorder) {
                    if (qkvzgate) {
                        const uint64_t q_dim = head_k_dim * n_k_heads;
                        if (ta.shape[0] < 2 * q_dim) ok = false;
                        else {
                            std::vector<float> vpart(fa.begin() + static_cast<std::ptrdiff_t>(2 * q_dim * cols), fa.end());
                            ok = reorder_rows(vpart, ta.shape[0] - 2 * q_dim, cols, head_v_dim);
                            if (ok) std::copy(vpart.begin(), vpart.end(), fa.begin() + static_cast<std::ptrdiff_t>(2 * q_dim * cols));
                        }
                        ok = ok && reorder_rows(fb, tb.shape[0], cols, head_v_dim);
                    } else {
                        ok = reorder_rows(fa, ta.shape[0], cols, 1) && reorder_rows(fb, tb.shape[0], cols, 1);
                    }
                }
                if (!ok) {
                    fail("qwen35: V-head reorder failed for tensor: " + ta.name);
                    return false;
                }
                std::vector<float> merged = fa;
                merged.insert(merged.end(), fb.begin(), fb.end());
                ta.shape = {ta.shape[0] + tb.shape[0], cols};
                ta.name = ta.name.substr(0, ta.name.size() - std::string(suffix_a).size()) + merged_suffix;
                store_floats(ta, merged);
                zaya_consumed.insert(ib->second);
            }
            return true;
        };
        if (!merge_pair(".linear_attn.in_proj_qkv.weight", ".linear_attn.in_proj_z.weight",
                        ".linear_attn.in_proj_qkv_gate.weight", true)) {
            return;
        }
        if (!merge_pair(".linear_attn.in_proj_b.weight", ".linear_attn.in_proj_a.weight",
                        ".linear_attn.in_proj_ba.weight", false)) {
            return;
        }
    }

    // Clover bd_* tensors dropped (pinned filter).
    if (spec->id == SpecId::CloverMoe) {
        for (size_t i = 0; i < source_tensors.size(); ++i) {
            const std::string& n = source_tensors[i].name;
            if (ends_with(n, ".conv_right_weight") || ends_with(n, ".bd_softmax_logit_scale") ||
                ends_with(n, ".bd_softmax_history_bias") || ends_with(n, ".bd_softmax_history_c")) {
                zaya_consumed.insert(i);
                report.skipped_tensors.push_back(n);
            }
        }
    }

    // Llama4 down_proj gains .weight (pinned modify_tensors rename).
    if (spec->id == SpecId::Llama4) {
        for (SourceTensor& tensor : source_tensors) {
            if (ends_with(tensor.name, "down_proj")) tensor.name += ".weight";
        }
    }

    // Llama4 per-expert gate_up split (pinned modify_tensors math):
    // transpose(-1,-2) then split dim0 into halves of shape[-1]/2.
    if (spec->id == SpecId::Llama4) {
        std::vector<SourceTensor> appended;
        for (size_t i = 0; i < source_tensors.size(); ++i) {
            SourceTensor& t = source_tensors[i];
            if (t.name.find(".mlp.experts.") == std::string::npos || !ends_with(t.name, "gate_up_proj")) continue;
            if (t.shape.size() != 2) { fail("llama4 gate_up_proj tensor is malformed: " + t.name); return; }
            const uint64_t rows = t.shape[0];
            const uint64_t cols = t.shape[1];
            if (cols % 2 != 0) { fail("llama4 gate_up_proj last dim is odd: " + t.name); return; }
            const uint64_t half = cols / 2;
            if (half > cols) { fail("llama4 gate_up_proj split out of range: " + t.name); return; }
            const std::vector<float> in = to_floats(t);
            for (int part = 0; part < 2; ++part) {
                SourceTensor split;
                split.name = replace_all_bytes(t.name, "gate_up_proj", part == 0 ? "gate_proj.weight" : "up_proj.weight");
                split.shape = {half, rows};
                std::vector<float> vals;
                vals.reserve(static_cast<size_t>(half * rows));
                for (uint64_t r = part * half; r < part * half + half; ++r) {
                    for (uint64_t c = 0; c < rows; ++c) {
                        vals.push_back(in[static_cast<size_t>(c * cols + r)]);
                    }
                }
                store_floats(split, vals);
                appended.push_back(std::move(split));
            }
            zaya_consumed.insert(i);
        }
        for (SourceTensor& t : appended) source_tensors.push_back(std::move(t));
    }

    // Metis16 filter renames + folded drops (pinned filter/modify).
    std::map<std::string, size_t> metis_by_name;
    if (spec->id == SpecId::Metis16) {
        static const std::set<std::string> folded_global = {
            "pass_embeddings", "lm_head.weight", "depth_budget.multiplier",
            "depth_memory.pass_embeddings", "depth_memory.anchor_embeddings",
            "depth_memory.state_write.bias", "depth_memory.metadata_write.bias",
        };
        static const std::set<std::string> folded_layer = {
            "mixer_connection.controller.weight", "mixer_connection.controller.bias",
            "mixer_connection.mix_logits", "mixer_connection.read_logits", "mixer_connection.write_logits",
            "moe_connection.controller.weight", "moe_connection.controller.bias", "moe_connection.mix_logits",
            "moe_connection.read_logits", "moe_connection.write_logits",
            "moe.k_router.weight", "moe.k_router.bias", "moe.k_budget.multiplier",
        };
        for (size_t i = 0; i < source_tensors.size(); ++i) {
            SourceTensor& t = source_tensors[i];
            if (ends_with(t.name, ".mixer.impl.mixer.dt_bias") || ends_with(t.name, ".moe.selection_bias")) {
                t.name += ".bias";
            } else if (ends_with(t.name, ".moe.expert_embeddings") || ends_with(t.name, ".mixer.pass_gates") ||
                       t.name == "depth_memory.stream_gate" || t.name == "stream_embeddings") {
                t.name += ".weight";
            } else if (t.name == "depth_memory.stream_gate_bias") {
                t.name = "depth_memory.stream_gate.bias";
            }
            metis_by_name[t.name] = i;
            bool folded = folded_global.count(t.name) != 0;
            if (!folded) {
                const auto bid = extract_block_id(t.name);
                if (bid) {
                    const std::string prefix = "layers." + std::to_string(*bid) + ".";
                    if (starts_with(t.name, prefix) && folded_layer.count(t.name.substr(prefix.size())) != 0) {
                        folded = true;
                    }
                }
            }
            if (folded) {
                zaya_consumed.insert(i);
                report.skipped_tensors.push_back(t.name);
            }
        }
    }

    std::vector<std::pair<std::string, std::vector<float>>> raon_mhc_pending;
    std::vector<std::pair<std::string, std::vector<uint64_t>>> raon_mhc_shapes;
    // Raon1Mini pre-pass (pinned): MTP layers past num_hidden_layers
    // dropped; dt_bias renamed; mHC part concatenation (10 parts/site).
    if (spec->id == SpecId::Raon1Mini) {
        const uint64_t n_main = geom.layers.value_or(0);
        for (size_t i = 0; i < source_tensors.size(); ++i) {
            SourceTensor& t = source_tensors[i];
            if (ends_with(t.name, ".dt_bias")) {
                t.name = t.name.substr(0, t.name.size() - 8) + ".dt_proj.bias";
            }
            if (starts_with(t.name, "model.layers.")) {
                const auto bid = extract_block_id(t.name);
                if (bid && *bid >= n_main) {
                    zaya_consumed.insert(i);
                    report.skipped_tensors.push_back(t.name);
                }
            }
        }
        struct MhcParts {
            std::optional<size_t> phi_pre, phi_post, res_phi_z, b_pre, b_post, res_b_z;
            std::optional<size_t> alpha_pre, alpha_post, res_alpha_z, res_eta;
        };
        std::map<std::pair<uint64_t, std::string>, MhcParts> mhc;
        for (size_t i = 0; i < source_tensors.size(); ++i) {
            if (zaya_consumed.count(i) != 0) continue;
            const std::string& n = source_tensors[i].name;
            for (const auto& site : {std::pair<const char*, const char*>{"self_attn_raon_mhc", "hc_attn"},
                                     {"mlp_raon_mhc", "hc_ffn"}}) {
                const std::string marker = std::string(".") + site.first + ".";
                const size_t pos = n.find(marker);
                if (pos == std::string::npos) continue;
                const auto bid = extract_block_id(n);
                if (!bid) { fail("raon1: mHC tensor has an unparseable block id: " + n); return; }
                const std::string suffix = n.substr(pos + marker.size());
                MhcParts& parts = mhc[{*bid, site.second}];
                auto set_part = [&](std::optional<size_t>& slot, const char* want) {
                    if (suffix == want) slot = i;
                };
                set_part(parts.phi_pre, "phi_pre.weight");
                set_part(parts.phi_post, "phi_post.weight");
                set_part(parts.res_phi_z, "res.phi_z.weight");
                set_part(parts.b_pre, "b_pre.weight");
                set_part(parts.b_post, "b_post.weight");
                set_part(parts.res_b_z, "res.b_z.weight");
                set_part(parts.alpha_pre, "alpha_pre.weight");
                set_part(parts.alpha_post, "alpha_post.weight");
                set_part(parts.res_alpha_z, "res.alpha_z.weight");
                set_part(parts.res_eta, "res.eta.weight");
                // bare variants (no .weight)
                set_part(parts.phi_pre, "phi_pre");
                set_part(parts.phi_post, "phi_post");
                set_part(parts.res_phi_z, "res.phi_z");
                set_part(parts.b_pre, "b_pre");
                set_part(parts.b_post, "b_post");
                set_part(parts.res_b_z, "res.b_z");
                set_part(parts.alpha_pre, "alpha_pre");
                set_part(parts.alpha_post, "alpha_post");
                set_part(parts.res_alpha_z, "res.alpha_z");
                set_part(parts.res_eta, "res.eta");
                zaya_consumed.insert(i);
                break;
            }
        }
        std::vector<std::pair<std::string, std::vector<float>>> mhc_emitted;
        std::vector<std::pair<std::string, std::vector<uint64_t>>> mhc_shapes;
        for (const auto& entry : mhc) {
            const MhcParts& parts = entry.second;
            const uint64_t bid = entry.first.first;
            const std::string& prefix = entry.first.second;
            if (!parts.phi_pre || !parts.phi_post || !parts.res_phi_z || !parts.b_pre || !parts.b_post ||
                !parts.res_b_z || !parts.alpha_pre || !parts.alpha_post || !parts.res_alpha_z || !parts.res_eta) {
                fail("raon1: incomplete mHC tensor group for layer " + std::to_string(bid));
                return;
            }
            auto cat_rows = [&](std::initializer_list<std::optional<size_t>> idxs) {
                std::vector<float> out;
                std::vector<uint64_t> shape;
                for (auto idx : idxs) {
                    const SourceTensor& t = source_tensors[*idx];
                    if (shape.empty()) shape = t.shape;
                    out.insert(out.end(), t.f32_bytes.begin(), t.f32_bytes.end());
                }
                if (!idxs.begin()->has_value()) return std::pair<std::vector<float>, std::vector<uint64_t>>{};
                const SourceTensor& first = source_tensors[**idxs.begin()];
                shape = first.shape;
                if (shape.size() >= 1) shape[0] = 0;
                for (auto idx : idxs) shape[0] += source_tensors[*idx].shape[0];
                return std::pair<std::vector<float>, std::vector<uint64_t>>{std::move(out), shape};
            };
            auto fn = cat_rows({parts.phi_pre, parts.phi_post, parts.res_phi_z});
            auto base = cat_rows({parts.b_pre, parts.b_post, parts.res_b_z});
            std::vector<float> scale;
            for (auto idx : {parts.alpha_pre, parts.alpha_post, parts.res_alpha_z, parts.res_eta}) {
                const SourceTensor& t = source_tensors[*idx];
                if (t.f32_bytes.size() != sizeof(float)) {
                    fail("raon1: mHC alpha tensors must be scalars");
                    return;
                }
                float v = 0.0f;
                std::memcpy(&v, t.f32_bytes.data(), sizeof(v));
                scale.push_back(v);
            }
            const std::string blk = "blk." + std::to_string(bid) + "." + prefix;
            mhc_emitted.emplace_back(blk + "_fn.weight", fn.first);
            mhc_shapes.emplace_back(blk + "_fn.weight", fn.second);
            mhc_emitted.emplace_back(blk + "_base.weight", base.first);
            mhc_shapes.emplace_back(blk + "_base.weight", base.second);
            mhc_emitted.emplace_back(blk + "_scale.weight", scale);
            mhc_shapes.emplace_back(blk + "_scale.weight", std::vector<uint64_t>{4});
        }
        // stash for post-loop emission via static thread_local? No: emit after
        // the main loop using a captured vector declared in outer scope below.
        (void)mhc_emitted;
        (void)mhc_shapes;
        // Store into file-scope vectors declared just above loop is not possible
        // here; instead emit directly after loop reconstruction in the
        // post-loop section by recomputing from consumed parts is complex.
        // Simplest correct path: emit now is impossible (emit_wire not yet
        // defined), so we stash into zaya_res-like globals:
        // (handled by raon_mhc_pending declared in outer scope)
        for (size_t k = 0; k < mhc_emitted.size(); ++k) {
            raon_mhc_pending.emplace_back(mhc_emitted[k].first, mhc_emitted[k].second);
            raon_mhc_shapes.emplace_back(mhc_shapes[k].first, mhc_shapes[k].second);
        }
    }

    // KimiLinear dt_bias rename (pinned modify_tensors).
    if (spec->id == SpecId::KimiLinear) {
        for (SourceTensor& tensor : source_tensors) {
            if (ends_with(tensor.name, ".dt_bias")) {
                tensor.name = tensor.name.substr(0, tensor.name.size() - 8) + ".dt_proj.bias";
            }
        }
    }

    // GraniteSwitch: derive weighted layer count from tensor names
    // (pinned __init__: weightless switch layers carry no tensors);
    // switch/control buffers dropped and recorded.
    if (spec->id == SpecId::GraniteSwitch) {
        uint64_t max_bid = 0;
        bool any = false;
        for (size_t i = 0; i < source_tensors.size(); ++i) {
            SourceTensor& t = source_tensors[i];
            const std::string bare = t.name.substr(t.name.rfind('.') + 1);
            if (starts_with(t.name, "model.switch.") || starts_with(t.name, "switch.") ||
                bare == "adapter_token_ids" || bare == "control_to_substitute_lut") {
                zaya_consumed.insert(i);
                report.skipped_tensors.push_back(t.name);
                continue;
            }
            if (t.name == "lm_head.weight") {
                zaya_consumed.insert(i);
                report.skipped_tensors.push_back(t.name);
                continue;
            }
            const auto bid = extract_block_id(t.name);
            if (bid) {
                any = true;
                max_bid = std::max(max_bid, *bid);
            }
        }
        if (!any) {
            fail("graniteswitch: no 'model.layers.N' tensors found in checkpoint");
            return;
        }
        geom.layers = max_bid + 1;
    }

    // NemotronH pre-pass (pinned): language_model. strip; model.layers.*
    // mixer tensors renamed to backbone.layers.*; MTP blocks remapped to
    // the appended block id with special renames.
    uint64_t nemotron_mtp_bid = 0;
    bool nemotron_has_mtp = false;
    if (spec->id == SpecId::NemotronH) {
        const uint64_t n_main = geom.layers.value_or(0);
        const uint64_t n_nextn = cfg.u64({"num_nextn_predict_layers"}).value_or(0);
        const bool has_moe = cfg.find("num_experts_per_tok") != nullptr || cfg.find("n_routed_experts") != nullptr;
        nemotron_has_mtp = has_moe && n_nextn == 1;
        nemotron_mtp_bid = n_main;
        for (SourceTensor& tensor : source_tensors) {
            std::string name = tensor.name;
            if (starts_with(name, "language_model.")) name = name.substr(std::string("language_model.").size());
            if (starts_with(name, "model.layers.") && name.find(".mixer.") != std::string::npos) {
                name = "backbone.layers." + name.substr(std::string("model.layers.").size());
            }
            if (nemotron_has_mtp &&
                (starts_with(name, "mtp.layers.0.") || starts_with(name, "mtp.layers.1."))) {
                // "mtp.layers.{i}." prefix is 13 chars; remainder is the suffix.
                const std::string suffix = name.substr(13);
                std::string renamed;
                if (name == "mtp.layers.0.enorm.weight") renamed = "enorm.weight";
                else if (name == "mtp.layers.0.hnorm.weight") renamed = "hnorm.weight";
                else if (name == "mtp.layers.0.eh_proj.weight") renamed = "eh_proj.weight";
                else if (name == "mtp.layers.1.norm.weight") renamed = "post_attention_layernorm.weight";
                else if (name == "mtp.layers.1.final_layernorm.weight") renamed = "shared_head.norm.weight";
                else renamed = suffix;
                tensor.name = "backbone.layers." + std::to_string(nemotron_mtp_bid) + "." + renamed;
            } else {
                tensor.name = name;
            }
        }
        if (has_moe) {
            // Wire arch selection happens via config.architectures override
            // in find_spec_by_hf (nemotron_h_moe has no spec; the nemotron_h
            // spec's experts/rules cover both — metadata distinguishes).
        }
    }

    // MistralMoe renames (pinned filter_tensors): qscale/wkv_b/experts names
    // rewritten to deepseek2 shapes before mapping.
    if (spec->id == SpecId::MistralMoe) {
        for (SourceTensor& tensor : source_tensors) {
            std::string& n = tensor.name;
            if (ends_with(n, ".qscale_act")) {
                n = n.substr(0, n.size() - 11) + ".input_scale";
            } else if (ends_with(n, ".qscale_weight")) {
                n = n.substr(0, n.size() - 14) + ".weight_scale";
            }
            if (n.find(".wkv_b.") != std::string::npos) {
                n = replace_all_bytes(n, ".wkv_b.", ".kv_b_proj.");
            }
            if (n.find(".experts.") != std::string::npos) {
                if (n.find(".mlp.experts.") == std::string::npos) {
                    n = replace_all_bytes(n, ".experts.", ".mlp.experts.");
                }
                n = replace_all_bytes(n, ".w1.", ".gate_proj.");
                n = replace_all_bytes(n, ".w2.", ".down_proj.");
                n = replace_all_bytes(n, ".w3.", ".up_proj.");
                if (!starts_with(n, "model.")) n = "model." + n;
            }
        }
    }

    // Minimax01 suppress tokens (pinned): token ids past the tokenizer
    // vocab whose embedding rows are all zero (captured pre-loop).
    std::vector<uint32_t> minimax_suppress;
    if (spec->id == SpecId::Minimax01) {
        const uint64_t tok_vocab = tokens.size();
        for (const SourceTensor& t : source_tensors) {
            if (t.name == "model.embed_tokens.weight" && t.shape.size() == 2 && t.shape[0] > tok_vocab) {
                const uint64_t cols = t.shape[1];
                const std::vector<float> floats = to_floats(t);
                for (uint64_t r = tok_vocab; r < t.shape[0]; ++r) {
                    bool all_zero = true;
                    for (uint64_t c = 0; c < cols; ++c) {
                        if (floats[static_cast<size_t>(r * cols + c)] != 0.0f) { all_zero = false; break; }
                    }
                    if (all_zero) minimax_suppress.push_back(static_cast<uint32_t>(r));
                }
                break;
            }
        }
    }

    // HunYuan vocab specials (pinned): bos override by hidden_size,
    // eos/eot from generation_config.json eos list.
    std::optional<uint32_t> hunyuan_bos_override;
    std::optional<uint32_t> hunyuan_eot_override;
    if (spec->id == SpecId::HunyuanDense || spec->id == SpecId::HunyuanMoe) {
        if (spec->id == SpecId::HunyuanDense && geom.hidden.value_or(0) == 4096) {
            hunyuan_bos_override = 127958;
        }
        if (spec->id == SpecId::HunyuanMoe) hunyuan_bos_override = 127959;
        if (auto gen_text = read_text_file(input_dir + "/generation_config.json")) {
            if (auto gen = parse_json_text(*gen_text); gen && gen->type == Json::Type::Object) {
                if (const Json* eos_list = gen->find("eos_token_id");
                    eos_list != nullptr && eos_list->type == Json::Type::Array && eos_list->array.size() >= 2) {
                    if (auto first = json_u64(&eos_list->array[0])) {
                        hunyuan_eot_override = static_cast<uint32_t>(*first);
                    }
                }
            }
        }
    }

    // Mamba tied output (pinned modify_tensors): when lm_head equals the
    // embedding tensor, the output tensor is omitted (recorded skipped).
    std::set<size_t> mamba_tied_dropped;
    if (spec->id == SpecId::Mamba) {
        const SourceTensor* embd = nullptr;
        const SourceTensor* head = nullptr;
        for (const SourceTensor& t : source_tensors) {
            if (t.name.find("embedding") != std::string::npos && ends_with(t.name, ".weight")) embd = &t;
            if (t.name == "lm_head.weight") head = &t;
        }
        if (embd != nullptr && head != nullptr && embd->shape == head->shape &&
            embd->f32_bytes == head->f32_bytes) {
            for (size_t i = 0; i < source_tensors.size(); ++i) {
                if (source_tensors[i].name == "lm_head.weight") mamba_tied_dropped.insert(i);
            }
        }
    }

    // Plamo2 renames (pinned modify_tensors): dt_bias/dt_norm/B_norm/C_norm
    // and q/k legacy suffixes rewritten before name mapping.
    if (spec->id == SpecId::Plamo2) {
        for (SourceTensor& tensor : source_tensors) {
            if (ends_with(tensor.name, ".dt_bias")) {
                tensor.name = tensor.name.substr(0, tensor.name.size() - 8) + ".dt_proj.bias";
            } else if (ends_with(tensor.name, ".dt_norm_weight")) {
                tensor.name = tensor.name.substr(0, tensor.name.size() - 15) + ".dt_norm.weight";
            } else if (ends_with(tensor.name, ".B_norm_weight")) {
                tensor.name = tensor.name.substr(0, tensor.name.size() - 14) + ".B_norm.weight";
            } else if (ends_with(tensor.name, ".C_norm_weight")) {
                tensor.name = tensor.name.substr(0, tensor.name.size() - 14) + ".C_norm.weight";
            } else if (ends_with(tensor.name, ".k_weight")) {
                tensor.name = tensor.name.substr(0, tensor.name.size() - 9) + ".k.weight";
            } else if (ends_with(tensor.name, ".q_weight")) {
                tensor.name = tensor.name.substr(0, tensor.name.size() - 9) + ".q.weight";
            }
        }
    }

    // Step35 filter renames (pinned): router_bias gains .bias; MTP blocks
    // past num_hidden_layers lose .transformer. and shared_head.output ->
    // shared_head.head.
    if (spec->id == SpecId::Step35) {
        const uint64_t n_main = geom.layers.value_or(0);
        for (SourceTensor& tensor : source_tensors) {
            if (ends_with(tensor.name, ".moe.router_bias")) tensor.name += ".bias";
            const auto bid = extract_block_id(tensor.name);
            if (bid && *bid >= n_main) {
                tensor.name = replace_all_bytes(tensor.name, ".transformer.", ".");
                tensor.name = replace_all_bytes(tensor.name, "shared_head.output", "shared_head.head");
            }
        }
    }

    // DBRX: expert tensor names carry no .weight suffix in checkpoints; the
    // pinned modify_tensors appends it before name mapping.
    if (spec->id == SpecId::Dbrx) {
        for (SourceTensor& tensor : source_tensors) {
            const bool expert_mlp = tensor.name.find("ffn.experts.mlp.v1") != std::string::npos ||
                                    tensor.name.find("ffn.experts.mlp.w1") != std::string::npos ||
                                    tensor.name.find("ffn.experts.mlp.w2") != std::string::npos;
            if (expert_mlp && !ends_with(tensor.name, ".weight") && !ends_with(tensor.name, ".bias")) {
                tensor.name += ".weight";
            }
        }
    }

    // StableLM: stack per-head q/k layernorms before the main mapping pass.
    std::set<size_t> consumed;
    for (size_t idx : zaya_consumed) consumed.insert(idx);
    for (size_t idx : mamba_tied_dropped) {
        consumed.insert(idx);
        report.skipped_tensors.push_back(source_tensors[idx].name);
    }
    if (spec->id == SpecId::StableLm) {
        std::map<std::tuple<int, uint64_t, uint64_t>, size_t> norm_index; // (0=q,1=k), bid, head -> tensor idx
        for (size_t i = 0; i < source_tensors.size(); ++i) {
            const std::string& name = source_tensors[i].name;
            int kind = -1;
            std::string marker;
            if (name.find(".self_attn.q_layernorm.norms.") != std::string::npos) { kind = 0; marker = ".self_attn.q_layernorm.norms."; }
            else if (name.find(".self_attn.k_layernorm.norms.") != std::string::npos) { kind = 1; marker = ".self_attn.k_layernorm.norms."; }
            if (kind < 0) continue;
            auto bid = extract_block_id(name);
            const size_t pos = name.find(marker);
            const size_t head_begin = pos + marker.size();
            size_t head_end = head_begin;
            while (head_end < name.size() && name[head_end] >= '0' && name[head_end] <= '9') ++head_end;
            if (!bid || head_end == head_begin) {
                fail("stablelm per-head norm tensor has an unparseable name: " + name);
                return;
            }
            uint64_t head_index = 0;
            for (size_t j = head_begin; j < head_end; ++j) head_index = head_index * 10 + static_cast<uint64_t>(name[j] - '0');
            norm_index[{kind, *bid, head_index}] = i;
            consumed.insert(i);
        }
        std::map<std::pair<int, uint64_t>, std::vector<size_t>> groups;
        for (const auto& entry : norm_index) groups[{std::get<0>(entry.first), std::get<1>(entry.first)}].push_back(entry.second);
        // norm_index is ordered by (kind,bid,head), so group members arrive in head order.
        for (const auto& group : groups) {
            const int kind = group.first.first;
            const uint64_t bid = group.first.second;
            const uint64_t expected = kind == 0 ? geom.heads.value_or(0) : head_count_kv;
            if (expected == 0 || group.second.size() != expected) {
                fail("stablelm per-head norms are incomplete for layer " + std::to_string(bid));
                return;
            }
            SourceTensor merged;
            merged.name = "model.layers." + std::to_string(bid) + (kind == 0 ? ".self_attn.q_layernorm.weight"
                                                                             : ".self_attn.k_layernorm.weight");
            uint64_t per_head_elems = 0;
            for (size_t idx : group.second) {
                if (per_head_elems == 0) per_head_elems = source_tensors[idx].f32_bytes.size() / sizeof(float);
                merged.f32_bytes.insert(merged.f32_bytes.end(),
                                        source_tensors[idx].f32_bytes.begin(), source_tensors[idx].f32_bytes.end());
            }
            // Pinned stack is [n_head, head_dim]; wire dims reverse to [head_dim, n_head].
            merged.shape = {static_cast<uint64_t>(group.second.size()), per_head_elems};
            source_tensors.push_back(std::move(merged));
        }
    }

    // Apertus: collect per-layer xIELU activation scalars (pinned modify_tensors
    // consumes them and emits xielu.* metadata arrays once every layer is seen).
    if (spec->xielu_scalars) {
        for (size_t i = 0; i < source_tensors.size(); ++i) {
            const std::string& name = source_tensors[i].name;
            std::string stem = name;
            if (ends_with(stem, ".weight")) stem.resize(stem.size() - 7);
            std::map<uint64_t, float>* target = nullptr;
            if (ends_with(stem, ".act_fn.alpha_n")) target = &xielu_alpha_n;
            else if (ends_with(stem, ".act_fn.alpha_p")) target = &xielu_alpha_p;
            else if (ends_with(stem, ".act_fn.beta")) target = &xielu_beta;
            else if (ends_with(stem, ".act_fn.eps")) target = &xielu_eps;
            if (target == nullptr) continue;
            const auto bid = extract_block_id(stem);
            if (!bid || source_tensors[i].f32_bytes.size() != sizeof(float)) {
                fail("apertus xIELU scalar tensor is malformed: " + name);
                return;
            }
            float value = 0.0f;
            std::memcpy(&value, source_tensors[i].f32_bytes.data(), sizeof(float));
            (*target)[*bid] = value;
            consumed.insert(i);
        }
    }

    // RuGPT3XL: fuse separate q/k/v projections (weight and bias) per layer,
    // in q,k,v order along dim 0 (pinned RuGPT3XLModel.modify_tensors).
    if (spec->fuse_separate_qkv) {
        struct QkvGroup {
            std::map<int, size_t> parts; // 0=q, 1=k, 2=v -> tensor index
            std::string suffix;          // ".weight" or ".bias"
        };
        std::map<std::pair<uint64_t, std::string>, QkvGroup> groups;
        for (size_t i = 0; i < source_tensors.size(); ++i) {
            if (consumed.count(i) != 0) continue;
            const std::string& name = source_tensors[i].name;
            int part = -1;
            if (name.find(".self_attn.q_proj.") != std::string::npos) part = 0;
            else if (name.find(".self_attn.k_proj.") != std::string::npos) part = 1;
            else if (name.find(".self_attn.v_proj.") != std::string::npos) part = 2;
            if (part < 0) continue;
            const auto bid = extract_block_id(name);
            const std::string suffix = ends_with(name, ".weight") ? ".weight"
                                       : ends_with(name, ".bias")   ? ".bias"
                                                                     : "";
            if (!bid || suffix.empty()) {
                fail("rugpt3xl qkv projection tensor is malformed: " + name);
                return;
            }
            QkvGroup& group = groups[{*bid, suffix}];
            group.suffix = suffix;
            group.parts[part] = i;
            consumed.insert(i);
        }
        std::vector<SourceTensor> appended;
        for (auto& entry : groups) {
            QkvGroup& group = entry.second;
            if (group.parts.size() != 3) {
                fail("rugpt3xl qkv projections for layer " + std::to_string(entry.first.first) +
                     " are incomplete (need q, k and v" + group.suffix + " tensors)");
                return;
            }
            SourceTensor merged;
            merged.name = "model.layers." + std::to_string(entry.first.first) +
                          ".self_attn.qkv_proj" + group.suffix;
            const std::vector<uint64_t>& q_shape = source_tensors[group.parts[0]].shape;
            uint64_t rows = 0;
            bool shapes_ok = true;
            for (int part = 0; part < 3; ++part) {
                const std::vector<uint64_t>& shape = source_tensors[group.parts[part]].shape;
                if (shape.empty()) shapes_ok = false;
                if (part > 0 && shape.size() == q_shape.size()) {
                    for (size_t d = 1; d < shape.size(); ++d) {
                        if (shape[d] != q_shape[d]) shapes_ok = false;
                    }
                }
                rows += shape.empty() ? 0 : shape[0];
            }
            if (!shapes_ok) {
                fail("rugpt3xl qkv projection shapes disagree for layer " +
                     std::to_string(entry.first.first) + group.suffix);
                return;
            }
            merged.shape = q_shape;
            merged.shape[0] = rows;
            for (int part = 0; part < 3; ++part) {
                const SourceTensor& src = source_tensors[group.parts[part]];
                merged.f32_bytes.insert(merged.f32_bytes.end(), src.f32_bytes.begin(), src.f32_bytes.end());
            }
            appended.push_back(std::move(merged));
        }
        for (SourceTensor& tensor : appended) source_tensors.push_back(std::move(tensor));
    }

    // MoE: stack per-expert tensors into single 3D wire tensors (pinned
    // _experts merge), plus the qwen aggregated gate_up_proj split.
    if (!spec->experts.empty() || spec->moe_gate_up_split) {
        auto parse_digits = [](const std::string& digits) -> uint64_t {
            uint64_t value = 0;
            for (char c : digits) value = value * 10 + static_cast<uint64_t>(c - '0');
            return value;
        };
        if (spec->moe_gate_up_split) {
            std::vector<SourceTensor> appended;
            for (size_t i = 0; i < source_tensors.size(); ++i) {
                const SourceTensor& tensor = source_tensors[i];
                if (tensor.name.find(".mlp.experts.gate_up_proj") == std::string::npos ||
                    !ends_with(tensor.name, ".weight")) {
                    continue;
                }
                auto bid = extract_block_id(tensor.name);
                if (!bid || tensor.shape.size() != 3 || tensor.shape[1] % 2 != 0) {
                    fail("aggregated gate_up_proj tensor is malformed: " + tensor.name);
                    return;
                }
                const uint64_t n_exp = tensor.shape[0];
                const uint64_t ff_half = tensor.shape[1] / 2;
                const uint64_t cols = tensor.shape[2];
                std::vector<float> floats = to_floats(tensor);
                std::vector<float> gate_values;
                std::vector<float> up_values;
                for (uint64_t e = 0; e < n_exp; ++e) {
                    const uint64_t base = e * 2 * ff_half;
                    gate_values.insert(gate_values.end(),
                                       floats.begin() + static_cast<std::ptrdiff_t>(base * cols),
                                       floats.begin() + static_cast<std::ptrdiff_t>((base + ff_half) * cols));
                    up_values.insert(up_values.end(),
                                     floats.begin() + static_cast<std::ptrdiff_t>((base + ff_half) * cols),
                                     floats.begin() + static_cast<std::ptrdiff_t>((base + 2 * ff_half) * cols));
                }
                auto make_merged = [&](const char* proj, const std::vector<float>& values) {
                    SourceTensor merged;
                    merged.name = "model.layers." + std::to_string(*bid) + ".mlp.experts." + proj + ".weight";
                    merged.shape = {n_exp, ff_half, cols};
                    store_floats(merged, values);
                    return merged;
                };
                appended.push_back(make_merged("gate_proj", gate_values));
                appended.push_back(make_merged("up_proj", up_values));
                consumed.insert(i);
            }
            for (SourceTensor& tensor : appended) source_tensors.push_back(std::move(tensor));
        }
        if (!spec->experts.empty()) {
            struct ExpertGroup {
                std::vector<std::pair<uint64_t, size_t>> members; // (eid, tensor index)
                const ExpertRule* rule = nullptr;
                std::string bid_text;
            };
            const auto expected_experts = cfg.u64({"num_local_experts", "num_experts", "n_routed_experts"});
            std::map<std::pair<uint64_t, std::string>, ExpertGroup> groups;
            for (size_t i = 0; i < source_tensors.size(); ++i) {
                if (consumed.count(i) != 0) continue;
                const std::string& name = source_tensors[i].name;
                if (!ends_with(name, ".weight")) continue;
                const std::string stem = name.substr(0, name.size() - 7);
                for (const ExpertRule& rule : spec->experts) {
                    std::string bid_text;
                    std::string eid_text;
                    if (!match_expert_pattern(stem, rule.hf, bid_text, eid_text)) continue;
                    const uint64_t bid = parse_digits(bid_text);
                    const std::string wire = substitute_bid(rule.wire, bid_text);
                    ExpertGroup& group = groups[{bid, wire}];
                    group.rule = &rule;
                    group.bid_text = bid_text;
                    group.members.emplace_back(parse_digits(eid_text), i);
                    consumed.insert(i);
                    break;
                }
            }
            std::vector<SourceTensor> appended;
            for (auto& entry : groups) {
                ExpertGroup& group = entry.second;
                std::sort(group.members.begin(), group.members.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
                bool contiguous = true;
                for (size_t e = 0; e < group.members.size(); ++e) {
                    if (group.members[e].first != e) contiguous = false;
                }
                if (!contiguous || group.members.empty()) {
                    fail("expert tensors for layer " + std::to_string(entry.first.first) +
                         " are not a contiguous 0..n-1 set: " + entry.first.second);
                    return;
                }
                std::optional<uint64_t> group_expected = expected_experts;
                if (group.rule != nullptr && !group.rule->count_keys.empty()) {
                    group_expected = cfg.u64v(group.rule->count_keys);
                }
                if (group_expected && group.rule != nullptr && group.rule->count_halved) {
                    *group_expected /= 2;
                }
                if (group_expected && group.members.size() != *group_expected) {
                    fail("expert count for layer " + std::to_string(entry.first.first) + " (" +
                         std::to_string(group.members.size()) + ") disagrees with config (" +
                         std::to_string(*group_expected) + "): " + entry.first.second);
                    return;
                }
                const std::vector<uint64_t>& first_shape = source_tensors[group.members.front().second].shape;
                for (const auto& member : group.members) {
                    if (source_tensors[member.second].shape != first_shape) {
                        fail("expert tensors for " + entry.first.second + " have mismatched shapes");
                        return;
                    }
                }
                // Merged HF name: expert pattern with the {eid} segment removed.
                std::string merged_name(group.rule->hf);
                const size_t eid_pos = merged_name.find(".{eid}");
                if (eid_pos != std::string::npos) merged_name.erase(eid_pos, 6);
                const size_t bid_pos = merged_name.find("{bid}");
                if (bid_pos != std::string::npos) merged_name.replace(bid_pos, 5, group.bid_text);
                merged_name += ".weight";
                SourceTensor merged;
                merged.name = merged_name;
                merged.shape = {static_cast<uint64_t>(group.members.size())};
                merged.shape.insert(merged.shape.end(), first_shape.begin(), first_shape.end());
                for (const auto& member : group.members) {
                    const SourceTensor& part = source_tensors[member.second];
                    merged.f32_bytes.insert(merged.f32_bytes.end(), part.f32_bytes.begin(), part.f32_bytes.end());
                }
                appended.push_back(std::move(merged));
            }
            for (SourceTensor& tensor : appended) source_tensors.push_back(std::move(tensor));
        }
    }

    // Limite: collect per-layer folding scalars + mudd source tensors by
    // name (pinned load() cross-tensor reads in modify_tensors).
    std::map<std::string, size_t> limite_by_name;
    if (spec->id == SpecId::Limite) {
        for (size_t i = 0; i < source_tensors.size(); ++i) {
            limite_by_name[source_tensors[i].name] = i;
        }
    }
    auto limite_scalar = [&source_tensors, &limite_by_name](const std::string& name) -> std::optional<double> {
        const auto it = limite_by_name.find(name);
        if (it == limite_by_name.end()) return std::nullopt;
        const SourceTensor& t = source_tensors[it->second];
        if (t.f32_bytes.size() < sizeof(float)) return std::nullopt;
        float v = 0.0f;
        std::memcpy(&v, t.f32_bytes.data(), sizeof(float));
        return static_cast<double>(v);
    };

    const uint64_t heads = geom.heads.value_or(0);
    const uint64_t kv = head_count_kv;
    const uint64_t hidden = geom.hidden.value_or(0);
    bool has_attention_bias = false;

    auto emit_wire = [&](SourceTensor& tensor, const std::string& wire_name,
                         const std::vector<uint64_t>& hf_shape, uint64_t& emitted) {
        ModelWireTensor wire_tensor;
        wire_tensor.name = wire_name;
        wire_tensor.data_type = 0; // F32
        wire_tensor.dimensions.assign(hf_shape.rbegin(), hf_shape.rend());
        wire_tensor.bytes = std::move(tensor.f32_bytes);
        out_file.tensors.push_back(std::move(wire_tensor));
        report.mapped.push_back({tensor.name, wire_name});
        if (ends_with(wire_name, ".bias")) has_attention_bias = true;
        ++emitted;
    };

    // --- MXFP4 repack + generated-tensor emissions (pinned generate_extra_tensors) ---
    auto emit_mxfp4_raw = [&](const std::string& src_name, const std::string& wire_name,
                              std::vector<uint8_t> bytes, const std::vector<uint64_t>& hf_shape) {
        ModelWireTensor wire_tensor;
        wire_tensor.name = wire_name;
        wire_tensor.data_type = 39; // MXFP4 (block_mxfp4: 32 elems / 17 bytes)
        wire_tensor.dimensions.assign(hf_shape.rbegin(), hf_shape.rend());
        wire_tensor.bytes = std::move(bytes);
        out_file.tensors.push_back(std::move(wire_tensor));
        report.mapped.push_back({src_name, wire_name});
    };
    if (spec->id == SpecId::Metis16) {
        // Pinned generate_extra_tensors: Sinkhorn HC mixes + entry bias.
        auto metis_get = [&](const std::string& name) -> const SourceTensor* {
            const auto it = metis_by_name.find(name);
            return it == metis_by_name.end() ? nullptr : &source_tensors[it->second];
        };
        const SourceTensor* pass_t = metis_get("pass_embeddings");
        const uint64_t n_pass = cfg.u64({"num_passes"}).value_or(0);
        const uint64_t n_stream = cfg.u64({"n_streams"}).value_or(0);
        const uint64_t n_layer_phys = geom.layers.value_or(0);
        if (pass_t == nullptr || n_pass == 0 || n_stream == 0) {
            fail("metis16: missing pass_embeddings or pass/stream config");
            return;
        }
        const std::vector<float> pass_data = to_floats(*pass_t);
        const uint64_t pass_dim = pass_t->shape.size() == 2 ? pass_t->shape[1] : 0;
        auto emit_gen = [&](const std::string& wire_name, const std::vector<float>& values,
                            const std::vector<uint64_t>& hf_shape, const std::string& src_name) {
            SourceTensor gen;
            gen.name = src_name;
            store_floats(gen, values);
            uint64_t dummy = 0;
            emit_wire(gen, wire_name, hf_shape, dummy);
            (void)dummy;
        };
        for (uint64_t il = 0; il < n_layer_phys; ++il) {
            for (int conn = 0; conn < 2; ++conn) {
                const char* src = conn == 0 ? "mixer_connection" : "moe_connection";
                const std::string prefix = "layers." + std::to_string(il) + "." + src + ".";
                const SourceTensor* ctrl_w_t = metis_get(prefix + "controller.weight");
                const SourceTensor* ctrl_b_t = metis_get(prefix + "controller.bias");
                const SourceTensor* mix_t = metis_get(prefix + "mix_logits");
                const SourceTensor* read_t = metis_get(prefix + "read_logits");
                const SourceTensor* write_t = metis_get(prefix + "write_logits");
                if (!ctrl_w_t || !ctrl_b_t || !mix_t || !read_t || !write_t) {
                    fail(std::string("metis16: missing HC controller tensors for ") + prefix);
                    return;
                }
                const std::vector<float> ctrl_w = to_floats(*ctrl_w_t);
                const std::vector<float> ctrl_b = to_floats(*ctrl_b_t);
                const std::vector<float> mix_logits = to_floats(*mix_t);
                const std::vector<float> read_logits = to_floats(*read_t);
                const std::vector<float> write_logits = to_floats(*write_t);
                const uint64_t out_dim = ctrl_w_t->shape.empty() ? 0 : ctrl_w_t->shape[0];
                if (out_dim != n_stream * n_stream + 2 * n_stream || ctrl_w_t->shape.size() != 2 ||
                    ctrl_w_t->shape[1] != pass_dim) {
                    fail("metis16: HC controller shape disagrees with config for " + prefix);
                    return;
                }
                std::vector<float> mixes;
                std::vector<float> reads;
                std::vector<float> writes;
                const uint64_t sink_iters = cfg.u64({"mhc_sinkhorn_iterations"}).value_or(20);
                for (uint64_t p = 0; p < n_pass; ++p) {
                    std::vector<float> delta(out_dim);
                    for (uint64_t o = 0; o < out_dim; ++o) {
                        double acc = ctrl_b[o];
                        for (uint64_t i2 = 0; i2 < pass_dim; ++i2) {
                            acc += static_cast<double>(ctrl_w[o * pass_dim + i2]) *
                                   static_cast<double>(pass_data[static_cast<size_t>(p * pass_dim + i2)]);
                        }
                        delta[o] = static_cast<float>(acc);
                    }
                    std::vector<float> log_m(static_cast<size_t>(n_stream * n_stream));
                    for (uint64_t k = 0; k < n_stream * n_stream; ++k) {
                        log_m[static_cast<size_t>(k)] = mix_logits[static_cast<size_t>(k)] + delta[k];
                    }
                    for (uint64_t it = 0; it < sink_iters; ++it) {
                        for (uint64_t r = 0; r < n_stream; ++r) {
                            double mx = -1e300;
                            for (uint64_t c = 0; c < n_stream; ++c) mx = std::max(mx, static_cast<double>(log_m[static_cast<size_t>(r * n_stream + c)]));
                            double sum = 0.0;
                            for (uint64_t c = 0; c < n_stream; ++c) sum += std::exp(static_cast<double>(log_m[static_cast<size_t>(r * n_stream + c)]) - mx);
                            const double lse = mx + std::log(sum);
                            for (uint64_t c = 0; c < n_stream; ++c) log_m[static_cast<size_t>(r * n_stream + c)] -= static_cast<float>(lse);
                        }
                        for (uint64_t c = 0; c < n_stream; ++c) {
                            double mx = -1e300;
                            for (uint64_t r = 0; r < n_stream; ++r) mx = std::max(mx, static_cast<double>(log_m[static_cast<size_t>(r * n_stream + c)]));
                            double sum = 0.0;
                            for (uint64_t r = 0; r < n_stream; ++r) sum += std::exp(static_cast<double>(log_m[static_cast<size_t>(r * n_stream + c)]) - mx);
                            const double lse = mx + std::log(sum);
                            for (uint64_t r = 0; r < n_stream; ++r) log_m[static_cast<size_t>(r * n_stream + c)] -= static_cast<float>(lse);
                        }
                    }
                    for (float v : log_m) mixes.push_back(std::exp(static_cast<double>(v)));
                    const uint64_t base = n_stream * n_stream;
                    for (uint64_t k = 0; k < n_stream; ++k) {
                        double mx = -1e300;
                        for (uint64_t j = 0; j < n_stream; ++j) mx = std::max(mx, static_cast<double>(read_logits[static_cast<size_t>(k * n_stream + j)] + delta[static_cast<size_t>(base + k)]));
                        double sum = 0.0;
                        for (uint64_t j = 0; j < n_stream; ++j) sum += std::exp(static_cast<double>(read_logits[static_cast<size_t>(k * n_stream + j)] + delta[static_cast<size_t>(base + k)]) - mx);
                        for (uint64_t j = 0; j < n_stream; ++j) {
                            reads.push_back(static_cast<float>(std::exp(static_cast<double>(read_logits[static_cast<size_t>(k * n_stream + j)] + delta[static_cast<size_t>(base + k)]) - mx) / sum));
                        }
                    }
                    for (uint64_t k = 0; k < n_stream; ++k) {
                        double mx = -1e300;
                        for (uint64_t j = 0; j < n_stream; ++j) mx = std::max(mx, static_cast<double>(write_logits[static_cast<size_t>(k * n_stream + j)] + delta[static_cast<size_t>(base + n_stream + k)]));
                        double sum = 0.0;
                        for (uint64_t j = 0; j < n_stream; ++j) sum += std::exp(static_cast<double>(write_logits[static_cast<size_t>(k * n_stream + j)] + delta[static_cast<size_t>(base + n_stream + k)]) - mx);
                        for (uint64_t j = 0; j < n_stream; ++j) {
                            writes.push_back(static_cast<float>(std::exp(static_cast<double>(write_logits[static_cast<size_t>(k * n_stream + j)] + delta[static_cast<size_t>(base + n_stream + k)]) - mx) / sum));
                        }
                    }
                }
                const std::string blk = "blk." + std::to_string(il);
                emit_gen(blk + (conn == 0 ? ".hc_attn_mix.weight" : ".hc_ffn_mix.weight"), mixes,
                         {n_pass, n_stream, n_stream}, prefix + "mix_logits");
                emit_gen(blk + (conn == 0 ? ".hc_attn_read.weight" : ".hc_ffn_read.weight"), reads,
                         {n_pass, n_stream}, prefix + "read_logits");
                emit_gen(blk + (conn == 0 ? ".hc_attn_write.weight" : ".hc_ffn_write.weight"), writes,
                         {n_pass, n_stream}, prefix + "write_logits");
            }
        }
        // depth_mem entry bias
        {
            const SourceTensor* meta_w_t = metis_get("depth_memory.metadata_write.weight");
            const SourceTensor* sw_b_t = metis_get("depth_memory.state_write.bias");
            const SourceTensor* mw_b_t = metis_get("depth_memory.metadata_write.bias");
            const SourceTensor* pass_e_t = metis_get("depth_memory.pass_embeddings");
            const SourceTensor* anchor_t = metis_get("depth_memory.anchor_embeddings");
            const uint64_t r_dim = cfg.u64({"route_feature_dim"}).value_or(0);
            if (!meta_w_t || !sw_b_t || !mw_b_t || !pass_e_t || !anchor_t) {
                fail("metis16: missing depth-memory entry-bias source tensors");
                return;
            }
            const std::vector<float> meta_w = to_floats(*meta_w_t);
            const std::vector<float> sw_b = to_floats(*sw_b_t);
            const std::vector<float> mw_b = to_floats(*mw_b_t);
            const std::vector<float> pass_e = to_floats(*pass_e_t);
            const std::vector<float> anchor_e = to_floats(*anchor_t);
            const uint64_t out_dim = sw_b.size();
            const uint64_t meta_cols = meta_w_t->shape.size() == 2 ? meta_w_t->shape[1] : 0;
            const double mean_k = static_cast<double>(cfg.u64({"num_experts_per_tok"}).value_or(0)) /
                                  static_cast<double>(cfg.u64({"max_routed_k"}).value_or(1));
            std::vector<uint64_t> attn_layers;
            if (const Json* arr = cfg.find("attention_layer_indices");
                arr != nullptr && arr->type == Json::Type::Array) {
                for (const Json& item : arr->array) {
                    if (auto n = json_u64(&item)) attn_layers.push_back(*n);
                }
            }
            const uint64_t n_anchor = attn_layers.size() + 1;
            if (meta_cols <= r_dim || pass_e_t->shape.size() != 2 || pass_e_t->shape[1] != out_dim ||
                anchor_t->shape.size() != 2 || anchor_t->shape[0] != n_anchor || anchor_t->shape[1] != out_dim ||
                pass_e_t->shape[0] < n_pass) {
                fail("metis16: depth-memory entry-bias shapes disagree with config");
                return;
            }
            std::vector<float> entry;
            for (uint64_t p = 0; p < n_pass; ++p) {
                for (uint64_t a = 0; a < n_anchor; ++a) {
                    for (uint64_t o = 0; o < out_dim; ++o) {
                        const double v = static_cast<double>(sw_b[static_cast<size_t>(o)]) +
                                         static_cast<double>(mw_b[static_cast<size_t>(o)]) +
                                         mean_k * static_cast<double>(meta_w[static_cast<size_t>(o * meta_cols + r_dim)]) +
                                         static_cast<double>(pass_e[static_cast<size_t>(p * out_dim + o)]) +
                                         static_cast<double>(anchor_e[static_cast<size_t>(a * out_dim + o)]);
                        entry.push_back(static_cast<float>(v));
                    }
                }
            }
            emit_gen("depth_mem_entry_bias", entry, {n_pass * n_anchor, out_dim},
                     "depth_memory.state_write.bias");
        }
    }
    if (spec->id == SpecId::GptOss) {
        std::map<std::string, size_t> by_name;
        for (size_t i = 0; i < source_tensors.size(); ++i) by_name[source_tensors[i].name] = i;
        auto swap_nibbles = [](uint8_t b) -> uint8_t {
            return static_cast<uint8_t>(((b & 0x0F) << 4) | ((b >> 4) & 0x0F));
        };
        // Pinned GptOssModel.transform_nibble_layout on one 16-byte block row.
        auto transform16 = [&](const uint8_t* in, uint8_t* out16) {
            uint8_t t[16];
            for (int i = 0; i < 16; ++i) t[i] = swap_nibbles(in[i]);
            for (int i = 0; i < 8; ++i) {
                const uint8_t a0 = static_cast<uint8_t>(t[i] & 0xF0);
                const uint8_t a1 = static_cast<uint8_t>(t[i] << 4);
                const uint8_t b0 = static_cast<uint8_t>(t[8 + i] >> 4);
                const uint8_t b1 = static_cast<uint8_t>(t[8 + i] & 0x0F);
                out16[2 * i] = swap_nibbles(static_cast<uint8_t>(a0 | b0));
                out16[2 * i + 1] = swap_nibbles(static_cast<uint8_t>(a1 | b1));
            }
        };
        for (size_t si = 0; si < source_tensors.size(); ++si) {
            const SourceTensor& scales_t = source_tensors[si];
            const bool is_down = ends_with(scales_t.name, "mlp.experts.down_proj_scales");
            const bool is_gate_up = ends_with(scales_t.name, "mlp.experts.gate_up_proj_scales");
            if (!is_down && !is_gate_up) continue;
            const std::string proj = scales_t.name.substr(0, scales_t.name.size() - 7); // remove "_scales"
            const auto bit = by_name.find(proj + "_blocks");
            if (bit == by_name.end()) { fail("gpt-oss: missing MXFP4 blocks tensor for: " + scales_t.name); return; }
            const SourceTensor& blocks_t = source_tensors[bit->second];
            if (blocks_t.dtype != "U8" || scales_t.dtype != "U8" || blocks_t.shape.size() != 4 ||
                scales_t.shape.size() != 3 || blocks_t.shape[3] != 16 ||
                scales_t.shape[0] != blocks_t.shape[0] || scales_t.shape[1] != blocks_t.shape[1] ||
                scales_t.shape[2] != blocks_t.shape[2]) {
                fail("gpt-oss: malformed MXFP4 blocks/scales tensors for: " + scales_t.name);
                return;
            }
            const uint64_t d0 = blocks_t.shape[0];
            uint64_t d1 = blocks_t.shape[1];
            const uint64_t d2 = blocks_t.shape[2];
            auto repack = [&](int parity, std::vector<uint8_t>& out_bytes, uint64_t& out_d1) -> bool {
                out_d1 = parity < 0 ? d1 : (d1 + 1) / 2;
                out_bytes.clear();
                out_bytes.reserve(static_cast<size_t>(d0 * out_d1 * d2 * 17));
                uint8_t transformed[16];
                for (uint64_t e = 0; e < d0; ++e) {
                    for (uint64_t x = 0; x < d1; ++x) {
                        if (parity >= 0 && static_cast<int>(x % 2) != parity) continue;
                        for (uint64_t y = 0; y < d2; ++y) {
                            const uint64_t sidx = (e * d1 + x) * d2 + y;
                            out_bytes.push_back(scales_t.raw_bytes[static_cast<size_t>(sidx)]);
                            const uint64_t bbase = sidx * 16;
                            transform16(blocks_t.raw_bytes.data() + bbase, transformed);
                            out_bytes.insert(out_bytes.end(), transformed, transformed + 16);
                        }
                    }
                }
                return true;
            };
            auto emit_proj = [&](const std::string& hf_name, int parity, const std::string& src_name) -> bool {
                std::vector<uint8_t> bytes;
                uint64_t out_d1 = 0;
                if (!repack(parity, bytes, out_d1)) return false;
                std::string wire_name;
                if (!map_with_rules(hf_name, spec->rules, wire_name)) {
                    fail("gpt-oss: unmapped MXFP4 projection: " + hf_name);
                    return false;
                }
                emit_mxfp4_raw(src_name, wire_name, std::move(bytes), {d0, out_d1, d2 * 32});
                return true;
            };
            if (is_down) {
                if (!emit_proj(proj + ".weight", -1, blocks_t.name)) return;
            } else {
                const std::string gate_name = [&proj] {
                    std::string n = proj;
                    const size_t pos = n.rfind("gate_up_proj");
                    if (pos != std::string::npos) n.replace(pos, 12, "gate_proj");
                    return n + ".weight";
                }();
                const std::string up_name = [&proj] {
                    std::string n = proj;
                    const size_t pos = n.rfind("gate_up_proj");
                    if (pos != std::string::npos) n.replace(pos, 12, "up_proj");
                    return n + ".weight";
                }();
                if (!emit_proj(gate_name, 0, blocks_t.name)) return;
                if (!emit_proj(up_name, 1, blocks_t.name)) return;
            }
            consumed.insert(si);
            consumed.insert(bit->second);
        }
    }
    if (spec->id == SpecId::Ergo) {
        std::map<std::string, size_t> by_name;
        for (size_t i = 0; i < source_tensors.size(); ++i) by_name[source_tensors[i].name] = i;
        // MXFP4 experts: *_proj_scale companions (pinned generate_extra_tensors).
        for (size_t si = 0; si < source_tensors.size(); ++si) {
            const SourceTensor& scales_t = source_tensors[si];
            if (!ends_with(scales_t.name, "_proj_scale")) continue;
            const std::string proj = scales_t.name.substr(0, scales_t.name.size() - 6); // remove "_scale"
            const std::string weight_name = proj + ".weight";
            const auto wit = by_name.find(weight_name);
            if (wit == by_name.end()) { fail("ergo: missing MXFP4 packed tensor for: " + scales_t.name); return; }
            const SourceTensor& packed_t = source_tensors[wit->second];
            if (packed_t.dtype != "U8" || scales_t.dtype != "U8" || packed_t.shape.size() != 3 ||
                scales_t.shape.size() != 3 || packed_t.shape[0] != scales_t.shape[0] ||
                packed_t.shape[1] != scales_t.shape[1]) {
                fail("ergo: malformed MXFP4 packed/scale tensors for: " + scales_t.name);
                return;
            }
            const uint64_t n_expert = packed_t.shape[0];
            const uint64_t rows = packed_t.shape[1];
            const uint64_t packed_cols = packed_t.shape[2];
            const uint64_t cols = packed_cols * 2;
            if (cols % 32 != 0 || scales_t.shape[2] != cols / 32) {
                fail("ergo: MXFP4 scale shape disagrees with packed cols for: " + scales_t.name);
                return;
            }
            const uint64_t n_blocks = cols / 32;
            std::vector<uint8_t> bytes;
            bytes.reserve(static_cast<size_t>(n_expert * rows * n_blocks * 17));
            for (uint64_t r = 0; r < n_expert * rows; ++r) {
                const uint8_t* prow = packed_t.raw_bytes.data() + r * packed_cols;
                for (uint64_t b = 0; b < n_blocks; ++b) {
                    bytes.push_back(scales_t.raw_bytes[static_cast<size_t>(r * n_blocks + b)]);
                    uint8_t vals[32];
                    for (uint64_t j = 0; j < 16; ++j) {
                        const uint8_t src = prow[b * 16 + j];
                        vals[2 * j] = static_cast<uint8_t>(src & 0x0F);
                        vals[2 * j + 1] = static_cast<uint8_t>(src >> 4);
                    }
                    for (uint64_t j = 0; j < 16; ++j) {
                        bytes.push_back(static_cast<uint8_t>(vals[j] | (vals[j + 16] << 4)));
                    }
                }
            }
            std::string wire_name;
            if (!map_with_rules(weight_name, spec->rules, wire_name)) {
                fail("ergo: unmapped MXFP4 projection: " + weight_name);
                return;
            }
            emit_mxfp4_raw(packed_t.name, wire_name, std::move(bytes), {n_expert, rows, cols});
            consumed.insert(si);
            consumed.insert(wit->second);
        }
        // Residual-gate merge (pinned modify_tensors regex pairs).
        struct GateParts { std::optional<size_t> norm; std::optional<size_t> residual; };
        std::map<std::pair<uint64_t, int>, GateParts> gate_parts; // (bid, 0=attention 1=ffn)
        for (size_t i = 0; i < source_tensors.size(); ++i) {
            const std::string& n = source_tensors[i].name;
            int branch = -1;
            bool is_norm = false;
            if (n.find(".post_attention_norm.weight") != std::string::npos) { branch = 0; is_norm = true; }
            else if (n.find(".post_attention_residual.weight") != std::string::npos) { branch = 0; }
            else if (n.find(".post_ffn_norm.weight") != std::string::npos) { branch = 1; is_norm = true; }
            else if (n.find(".post_ffn_residual.weight") != std::string::npos) { branch = 1; }
            if (branch < 0) continue;
            const auto bid = extract_block_id(n);
            if (!bid) { fail("ergo: residual gate tensor has an unparseable block id: " + n); return; }
            GateParts& parts = gate_parts[{*bid, branch}];
            if (is_norm) parts.norm = i; else parts.residual = i;
            consumed.insert(i);
        }
        for (const auto& entry : gate_parts) {
            const GateParts& parts = entry.second;
            if (!parts.norm || !parts.residual) {
                fail("Ergo: unpaired residual gate tensors for layer " + std::to_string(entry.first.first));
                return;
            }
            const uint64_t bid = entry.first.first;
            const bool is_attn = entry.first.second == 0;
            std::vector<float> w = to_floats(source_tensors[*parts.residual]);
            std::vector<float> norm = to_floats(source_tensors[*parts.norm]);
            if (w.size() != norm.size()) { fail("ergo: residual gate shape mismatch for layer " + std::to_string(bid)); return; }
            std::vector<float> resid(w.size());
            for (size_t k = 0; k < w.size(); ++k) {
                const double x = static_cast<double>(w[k]);
                const double branch_scale = 1.0 / (1.0 + std::exp(-x));
                const double softplus = std::log1p(std::exp(-std::abs(x))) + std::max(x, 0.0);
                norm[k] = static_cast<float>(static_cast<double>(norm[k]) * branch_scale);
                resid[k] = static_cast<float>(std::sqrt(1.0 + branch_scale) * std::exp(-0.5 * softplus));
            }
            SourceTensor norm_t;
            norm_t.name = source_tensors[*parts.norm].name;
            store_floats(norm_t, norm);
            uint64_t dummy = 0;
            emit_wire(norm_t,
                      "blk." + std::to_string(bid) + (is_attn ? ".post_attention_norm.weight" : ".post_ffw_norm.weight"),
                      source_tensors[*parts.norm].shape, dummy);
            SourceTensor resid_t;
            resid_t.name = source_tensors[*parts.residual].name;
            store_floats(resid_t, resid);
            emit_wire(resid_t,
                      "blk." + std::to_string(bid) + (is_attn ? ".attn_resid_scale.weight" : ".ffn_resid_scale.weight"),
                      source_tensors[*parts.residual].shape, dummy);
        }
    }

    if (spec->id == SpecId::Mimo2) {
        // MXFP4 routed experts (pinned _write_mxfp4_experts): per-expert
        // U8 packed+scale pairs stacked and repacked to wire type 39.
        const Json* qc = cfg.find("quantization_config");
        const bool is_mxfp4 = qc != nullptr && qc->type == Json::Type::Object &&
                              json_str(qc->find("store_dtype")).value_or("") == "mxfp4";
        if (is_mxfp4) {
            const uint64_t n_experts = cfg.u64({"n_routed_experts"}).value_or(0);
            struct MxGroup { const SourceTensor* packed = nullptr; const SourceTensor* scale = nullptr; };
            std::map<std::pair<uint64_t, std::string>, std::map<uint64_t, MxGroup>> groups;
            std::map<std::string, size_t> by_name;
            for (size_t i = 0; i < source_tensors.size(); ++i) by_name[source_tensors[i].name] = i;
            for (const SourceTensor& t : source_tensors) {
                if (ends_with(t.name, ".weight_scale")) {
                    const std::string base = t.name.substr(0, t.name.size() - 6);
                    if (base.find("mlp.experts.") == std::string::npos) {
                        fail("mimo2: MXFP4 tensor outside the routed experts: " + t.name);
                        return;
                    }
                }
            }
            for (size_t i = 0; i < source_tensors.size(); ++i) {
                const SourceTensor& t = source_tensors[i];
                if (t.dtype != "U8" || !ends_with(t.name, ".weight")) continue;
                const auto bid = extract_block_id(t.name);
                if (!bid || t.name.find(".mlp.experts.") == std::string::npos) continue;
                std::string proj;
                if (ends_with(t.name, ".gate_proj.weight")) proj = "gate";
                else if (ends_with(t.name, ".up_proj.weight")) proj = "up";
                else if (ends_with(t.name, ".down_proj.weight")) proj = "down";
                else continue;
                const size_t ebegin = t.name.find(".experts.") + 9;
                const size_t eend = t.name.find('.', ebegin);
                if (eend == std::string::npos) continue;
                uint64_t eid = 0;
                bool digits = true;
                for (size_t k = ebegin; k < eend; ++k) {
                    if (t.name[k] < '0' || t.name[k] > '9') { digits = false; break; }
                    eid = eid * 10 + static_cast<uint64_t>(t.name[k] - '0');
                }
                if (!digits) continue;
                const auto sit = by_name.find(t.name + "_scale");
                if (sit == by_name.end()) { fail("missing " + t.name + "_scale for " + t.name); return; }
                groups[{*bid, proj}][eid] = MxGroup{&t, &source_tensors[sit->second]};
                consumed.insert(i);
                consumed.insert(sit->second);
            }
            for (auto& gentry : groups) {
                const uint64_t bid = gentry.first.first;
                const std::string& proj = gentry.first.second;
                auto& experts = gentry.second;
                if (experts.size() != n_experts) {
                    fail("mimo2: layer " + std::to_string(bid) + " " + proj + "_proj: " +
                         std::to_string(experts.size()) + " of " + std::to_string(n_experts) +
                         " experts present");
                    return;
                }
                const char* wire_suffix = proj == "gate" ? ".ffn_gate_exps.weight"
                                        : proj == "up"   ? ".ffn_up_exps.weight"
                                                       : ".ffn_down_exps.weight";
                std::vector<uint8_t> bytes;
                uint64_t rows = 0, cols = 0;
                for (const auto& eentry : experts) {
                    const SourceTensor* p = eentry.second.packed;
                    const SourceTensor* s = eentry.second.scale;
                    if (p == nullptr || s == nullptr || p->shape.size() != 2 || s->shape.size() != 2) {
                        fail("mimo2: malformed MXFP4 expert tensors for layer " + std::to_string(bid));
                        return;
                    }
                    rows = p->shape[0];
                    const uint64_t packed_cols = p->shape[1];
                    cols = packed_cols * 2;
                    if (cols % 32 != 0 || s->shape[0] != rows || s->shape[1] != cols / 32) {
                        fail("mimo2: MXFP4 scale shape disagrees for layer " + std::to_string(bid));
                        return;
                    }
                    const uint64_t n_blocks = cols / 32;
                    for (uint64_t r = 0; r < rows; ++r) {
                        const uint8_t* prow = p->raw_bytes.data() + r * packed_cols;
                        for (uint64_t b = 0; b < n_blocks; ++b) {
                            bytes.push_back(s->raw_bytes[static_cast<size_t>(r * n_blocks + b)]);
                            uint8_t vals[32];
                            for (uint64_t j = 0; j < 16; ++j) {
                                const uint8_t src = prow[b * 16 + j];
                                vals[2 * j] = static_cast<uint8_t>(src & 0x0F);
                                vals[2 * j + 1] = static_cast<uint8_t>(src >> 4);
                            }
                            for (uint64_t j = 0; j < 16; ++j) {
                                bytes.push_back(static_cast<uint8_t>(vals[j] | (vals[j + 16] << 4)));
                            }
                        }
                    }
                }
                emit_mxfp4_raw("model.layers." + std::to_string(bid) + ".mlp.experts." + proj + "_proj.weight",
                               "blk." + std::to_string(bid) + wire_suffix, std::move(bytes),
                               {n_experts, rows, cols});
            }
        }
    }
    if (spec->id == SpecId::GptOss || spec->id == SpecId::Ergo || spec->id == SpecId::Mimo2) {
        for (size_t i = 0; i < source_tensors.size(); ++i) {
            if (source_tensors[i].dtype == "U8" && consumed.count(i) == 0) {
                fail("unhandled MXFP4 packed tensor: " + source_tensors[i].name);
                return;
            }
        }
    }

    // NVFP4 W4A16 precision tags (pinned _tag_prec_a4): wire names of
    // repacked tensors when quant_algo is W4A16_NVFP4.
    bool nvfp4_w4a16 = false;
    if (const Json* qc0 = cfg.find("quantization_config");
        qc0 != nullptr && qc0->type == Json::Type::Object) {
        const Json* algo0 = qc0->find("quant_algo");
        nvfp4_w4a16 = algo0 != nullptr && algo0->type == Json::Type::String &&
                      algo0->str == "W4A16_NVFP4";
    }
    std::vector<std::string> nvfp4_prec_names;

    for (size_t tensor_index = 0; tensor_index < source_tensors.size(); ++tensor_index) {
        if (consumed.count(tensor_index) != 0) continue;
        SourceTensor& tensor = source_tensors[tensor_index];
        const std::string& name = tensor.name;
        uint64_t emitted = 0;

        // --- pinned-class filters (recorded, never silent) ---
        if (spec->skip_lm_head && name == "lm_head.weight") {
            report.skipped_tensors.push_back(name);
            continue;
        }
        if (spec->skip_buffers && (ends_with(name, ".attn.bias") || ends_with(name, ".attn.masked_bias"))) {
            report.skipped_tensors.push_back(name);
            continue;
        }
        if (spec->multimodal_skip && is_multimodal_skipped(name)) {
            report.skipped_tensors.push_back(name);
            continue;
        }
        if (spec->id == SpecId::Lfm3) {
            // Pinned LFM3Model.filter_tensors media-prefix drops.
            static const char* media_prefixes[] = {
                "encoder.", "mlp.", "codebook_embedding.", "depth_embeddings.", "depth_linear.",
                "depthformer.", "mask_embedding", "model.codebook_embedding.", "model.depth_decoder."};
            bool media = false;
            for (const char* p : media_prefixes) {
                if (starts_with(name, p)) media = true;
            }
            if (media) {
                report.skipped_tensors.push_back(name);
                continue;
            }
        }
        if ((spec->id == SpecId::Lfm2 || spec->id == SpecId::Lfm2Moe) &&
            (name.find("conformer.") != std::string::npos || starts_with(name, "audio_embedding.") ||
             starts_with(name, "audio_adapter."))) {
            // Pinned LFM2Model.filter_tensors drops audio tensors.
            report.skipped_tensors.push_back(name);
            continue;
        }
        if (spec->id == SpecId::Chameleon && starts_with(name, "model.vqmodel")) {
            // Pinned ChameleonModel.filter_tensors drops the image tokenizer.
            report.skipped_tensors.push_back(name);
            continue;
        }
        // Pinned TextModel.prepare_tensors drops these buffers for every arch.
        if (ends_with(name, ".rotary_emb.inv_freq") || ends_with(name, ".rotary_pos_emb.inv_freq") ||
            ends_with(name, ".attention.masked_bias") ||
            ends_with(name, ".attention.bias")) {
            report.skipped_tensors.push_back(name);
            continue;
        }
        if (spec->tie_skip_lm_head && name == "lm_head.weight" &&
            cfg.boolean("tie_word_embeddings").value_or(false)) {
            report.skipped_tensors.push_back(name);
            continue;
        }
        if (spec->id == SpecId::Flint && ends_with(name, ".gate.expert_bias")) {
            const auto router_bias = cfg.boolean("router_expert_bias");
            if (router_bias && !*router_bias) {
                report.skipped_tensors.push_back(name);
                continue;
            }
        }
        if (spec->id == SpecId::GroveMoe && ends_with(name, ".expert_bias")) {
            // Pinned GroveMoeModel.modify_tensors drops expert_bias unused.
            report.skipped_tensors.push_back(name);
            continue;
        }
        if (spec->id == SpecId::Ernie4_5_Moe &&
            (starts_with(name, "model.mtp_block.") || starts_with(name, "model.mtp_emb_norm.") ||
             starts_with(name, "model.mtp_hidden_norm.") || starts_with(name, "model.mtp_linear_proj."))) {
            // Pinned Ernie4_5MoeModel.filter_tensors skips MTP tensors.
            report.skipped_tensors.push_back(name);
            continue;
        }
        if ((spec->id == SpecId::Cohere2 || spec->id == SpecId::Cohere2Moe) && ends_with(name, ".bias")) {
            // Pinned Cohere2Model.modify_tensors: biases must be all-zero,
            // then dropped; nonzero biases are a loud error.
            const std::vector<float> floats = to_floats(tensor);
            for (float v : floats) {
                if (v != 0.0f) { fail("Bias tensor '" + name + "' is not zero."); return; }
            }
            report.skipped_tensors.push_back(name);
            continue;
        }
        if (spec->id == SpecId::Jais && ends_with(name, ".attn.bias")) {
            report.skipped_tensors.push_back(name);
            continue;
        }
        if (spec->id == SpecId::Ricursive && ends_with(name, "bias")) {
            fail("ricursive: bias tensors are not supported: " + name);
            return;
        }

        // Limite pinned modify_tensors: generated value-embedding / mudd
        // tensors, per-tensor scale folding, rope-pair swap, gate padding.
        if (spec->id == SpecId::Limite) {
            const uint64_t n_head = cfg.u64({"num_attention_heads"}).value_or(0);
            const uint64_t n_kv = cfg.u64({"num_key_value_heads"}).value_or(0);
            const uint64_t head_dim = cfg.u64({"head_dim"}).value_or(0);
            const uint64_t n_pairs = cfg.u64({"rope_n_pairs"}).value_or(0);
            if (name == "model.value_embeds.weight") {
                const uint64_t ve_dim = cfg.u64({"ve_dim"}).value_or(0);
                const auto ve_scale = cfg.f64({"ve_gate_scale"});
                if (tensor.shape.size() != 2 || ve_dim == 0 || head_dim == 0 || ve_dim > head_dim ||
                    !ve_scale || tensor.shape[1] % ve_dim != 0) {
                    fail("limite: value_embeds tensor/config is malformed: " + name);
                    return;
                }
                const uint64_t rows = tensor.shape[0];
                const uint64_t cols = tensor.shape[1];
                const std::vector<float> in = to_floats(tensor);
                std::vector<float> out(static_cast<size_t>(rows * n_kv * head_dim), 0.0f);
                for (uint64_t r = 0; r < rows; ++r) {
                    for (uint64_t h = 0; h < n_kv; ++h) {
                        const uint64_t dst = (r * n_kv + h) * head_dim;
                        const uint64_t src = r * cols + h * ve_dim;
                        for (uint64_t i = 0; i < ve_dim; ++i) {
                            out[static_cast<size_t>(dst + i)] =
                                static_cast<float>(in[static_cast<size_t>(src + i)] * *ve_scale);
                        }
                    }
                }
                SourceTensor part;
                part.name = name;
                store_floats(part, out);
                emit_wire(part, "value_embd.weight", {rows, n_kv * head_dim}, emitted);
                continue;
            }
            if (starts_with(name, "model.mudd.")) {
                std::map<uint64_t, std::vector<uint64_t>> taps;
                if (const Json* arr = cfg.find("mudd_tap_idx");
                    arr != nullptr && arr->type == Json::Type::Object) {
                    for (const auto& entry : arr->object_entries()) {
                        uint64_t il = 0;
                        bool digits = !entry.first.empty();
                        for (char ch : entry.first) {
                            if (ch < '0' || ch > '9') { digits = false; break; }
                            il = il * 10 + static_cast<uint64_t>(ch - '0');
                        }
                        if (!digits || entry.second.type != Json::Type::Array) continue;
                        for (const Json& item : entry.second.array) {
                            if (auto n = json_u64(&item)) taps[il].push_back(*n);
                        }
                    }
                }
                if (name == "model.mudd.dense1") {
                    const std::vector<float> in = to_floats(tensor);
                    for (const auto& entry : taps) {
                        SourceTensor part;
                        part.name = name;
                        store_floats(part, in);
                        emit_wire(part, "blk." + std::to_string(entry.first) + ".mudd_down.weight",
                                  tensor.shape, emitted);
                    }
                } else if (name == "model.mudd.dense2") {
                    const auto mlp_it = limite_by_name.find("model.mudd.dense2_mlp");
                    const auto bias_it = limite_by_name.find("model.mudd.bias");
                    const auto bias_mlp_it = limite_by_name.find("model.mudd.bias_mlp");
                    if (mlp_it == limite_by_name.end() || bias_it == limite_by_name.end() ||
                        bias_mlp_it == limite_by_name.end() || tensor.shape.size() != 3) {
                        fail("limite: mudd dense2 companion tensors are missing or malformed");
                        return;
                    }
                    const SourceTensor& mlp_t = source_tensors[mlp_it->second];
                    const SourceTensor& bias_t = source_tensors[bias_it->second];
                    const SourceTensor& bias_mlp_t = source_tensors[bias_mlp_it->second];
                    const uint64_t cols = tensor.shape[2];
                    const uint64_t slice = tensor.shape[1] * cols;
                    const std::vector<float> in = to_floats(tensor);
                    const std::vector<float> in_mlp = to_floats(mlp_t);
                    const std::vector<float> in_bias = to_floats(bias_t);
                    const std::vector<float> in_bias_mlp = to_floats(bias_mlp_t);
                    for (const auto& entry : taps) {
                        const uint64_t il = entry.first;
                        const uint64_t n = entry.second.size();
                        if (il * slice + n * cols > in.size() || il * slice + n * cols > in_mlp.size()) {
                            fail("limite: mudd dense2 rows out of range for layer " + std::to_string(il));
                            return;
                        }
                        std::vector<float> w;
                        w.insert(w.end(), in.begin() + static_cast<std::ptrdiff_t>(il * slice),
                                 in.begin() + static_cast<std::ptrdiff_t>(il * slice + n * cols));
                        w.insert(w.end(), in_mlp.begin() + static_cast<std::ptrdiff_t>(il * slice),
                                 in_mlp.begin() + static_cast<std::ptrdiff_t>(il * slice + n * cols));
                        SourceTensor part;
                        part.name = name;
                        store_floats(part, w);
                        emit_wire(part, "blk." + std::to_string(il) + ".mudd_up.weight", {2 * n, cols}, emitted);
                        std::vector<float> b;
                        const uint64_t bias_stride = bias_t.shape.size() > 1 ? bias_t.shape[1] : 1;
                        b.insert(b.end(), in_bias.begin() + static_cast<std::ptrdiff_t>(il * bias_stride),
                                 in_bias.begin() + static_cast<std::ptrdiff_t>(il * bias_stride + n));
                        b.insert(b.end(), in_bias_mlp.begin() + static_cast<std::ptrdiff_t>(il * bias_stride),
                                 in_bias_mlp.begin() + static_cast<std::ptrdiff_t>(il * bias_stride + n));
                        SourceTensor bpart;
                        bpart.name = name;
                        store_floats(bpart, b);
                        emit_wire(bpart, "blk." + std::to_string(il) + ".mudd_up.bias", {2 * n}, emitted);
                    }
                } else {
                    report.skipped_tensors.push_back(name);
                }
                continue;
            }
            if (const auto bid = extract_block_id(name); bid) {
                const std::string prefix = "model.layers." + std::to_string(*bid) + ".";
                std::string tail = starts_with(name, prefix) ? name.substr(prefix.size()) : name;
                std::string stem = tail;
                if (ends_with(stem, ".weight")) stem.resize(stem.size() - 7);
                auto need_scalar = [&](const char* kind) -> std::optional<double> {
                    return limite_scalar(prefix + kind);
                };
                if (stem == "self_attn.qkv_scale" || stem == "self_attn.o_scale" ||
                    stem == "post_lambda_attn" || stem == "post_lambda_mlp") {
                    report.skipped_tensors.push_back(name);
                    continue;
                }
                if (stem == "resid_lambda_attn" || stem == "resid_lambda_mlp") {
                    const std::vector<float> in = to_floats(tensor);
                    if (in.size() != 1) { fail("limite: resid lambda tensor is not a scalar: " + name); return; }
                    SourceTensor part;
                    part.name = name;
                    store_floats(part, in);
                    emit_wire(part,
                              "blk." + std::to_string(*bid) +
                                  (stem == "resid_lambda_attn" ? ".attn_resid_scale.weight"
                                                               : ".ffn_resid_scale.weight"),
                              {1}, emitted);
                    continue;
                }
                if (stem == "self_attn.attn_gate" || stem == "self_attn.ve_gate") {
                    if (tensor.shape.empty()) { fail("limite: gate tensor is malformed: " + name); return; }
                    const uint64_t rows = stem == "self_attn.ve_gate" ? n_kv : tensor.shape[0];
                    const uint64_t cols = tensor.shape.size() > 1 ? tensor.shape[1] : 1;
                    if (cols > hidden || rows > tensor.shape[0]) {
                        fail("limite: gate tensor columns exceed hidden size: " + name);
                        return;
                    }
                    const std::vector<float> in = to_floats(tensor);
                    std::vector<float> out(static_cast<size_t>(rows * hidden), 0.0f);
                    for (uint64_t r = 0; r < rows; ++r) {
                        std::copy(in.begin() + static_cast<std::ptrdiff_t>(r * cols),
                                  in.begin() + static_cast<std::ptrdiff_t>(r * cols + cols),
                                  out.begin() + static_cast<std::ptrdiff_t>(r * hidden));
                    }
                    SourceTensor part;
                    part.name = name;
                    store_floats(part, out);
                    emit_wire(part,
                              "blk." + std::to_string(*bid) +
                                  (stem == "self_attn.attn_gate" ? ".attn_gate.weight" : ".attn_ve_gate.weight"),
                              {rows, hidden}, emitted);
                    continue;
                }
                if (stem == "self_attn.xsa_alpha") {
                    bool enabled = false;
                    if (cfg.boolean("xsa").value_or(false)) {
                        if (const Json* arr = cfg.find("xsa_layers");
                            arr != nullptr && arr->type == Json::Type::Array) {
                            for (const Json& item : arr->array) {
                                if (auto n = json_u64(&item); n && *n == *bid) enabled = true;
                            }
                        }
                    }
                    if (!enabled) { report.skipped_tensors.push_back(name); continue; }
                    std::vector<float> in = to_floats(tensor);
                    for (float& v : in) v = std::tanh(v);
                    SourceTensor part;
                    part.name = name;
                    store_floats(part, in);
                    emit_wire(part, "blk." + std::to_string(*bid) + ".attn_xsa_alpha.weight",
                              tensor.shape, emitted);
                    continue;
                }
                const bool is_qkv = ends_with(name, "q_proj.weight") || ends_with(name, "k_proj.weight") ||
                                    ends_with(name, "v_proj.weight");
                const bool is_o = ends_with(name, "o_proj.weight");
                const bool is_down = ends_with(name, "mlp.down_proj.weight");
                if ((is_qkv || is_o || is_down) && tensor.shape.size() >= 1) {
                    double scale = 1.0;
                    if (is_qkv) {
                        auto s = need_scalar("self_attn.qkv_scale");
                        if (!s) { fail("limite: missing qkv_scale tensor for: " + name); return; }
                        scale = *s;
                    } else if (is_o) {
                        auto s1 = need_scalar("self_attn.o_scale");
                        auto s2 = need_scalar("post_lambda_attn");
                        auto s3 = cfg.f64({"attn_gate_scale"});
                        if (!s1 || !s2 || !s3) { fail("limite: missing o_proj scale tensors for: " + name); return; }
                        scale = *s1 * *s2 * *s3;
                    } else {
                        auto s = need_scalar("post_lambda_mlp");
                        if (!s) { fail("limite: missing post_lambda_mlp tensor for: " + name); return; }
                        scale = *s;
                    }
                    std::vector<float> in = to_floats(tensor);
                    for (float& v : in) v = static_cast<float>(static_cast<double>(v) * scale);
                    if (ends_with(name, "q_proj.weight") || ends_with(name, "k_proj.weight")) {
                        const uint64_t eff_heads = ends_with(name, "q_proj.weight") ? n_head : n_kv;
                        const uint64_t rows = tensor.shape[0];
                        const uint64_t cols = tensor.shape.size() > 1 ? tensor.shape[1] : 1;
                        if (eff_heads == 0 || head_dim == 0 || rows != eff_heads * head_dim) {
                            fail("limite: q/k tensor geometry disagrees with config: " + name);
                            return;
                        }
                        std::vector<float> swapped(in.size());
                        for (uint64_t h = 0; h < eff_heads; ++h) {
                            for (uint64_t i = 0; i < head_dim; ++i) {
                                uint64_t src_i = i;
                                if (i < 2 * n_pairs) src_i = (i % 2 == 0) ? i + 1 : i - 1;
                                const uint64_t src_row = h * head_dim + src_i;
                                const uint64_t dst_row = h * head_dim + i;
                                std::copy(in.begin() + static_cast<std::ptrdiff_t>(src_row * cols),
                                          in.begin() + static_cast<std::ptrdiff_t>((src_row + 1) * cols),
                                          swapped.begin() + static_cast<std::ptrdiff_t>(dst_row * cols));
                            }
                        }
                        in = std::move(swapped);
                    }
                    store_floats(tensor, in);
                    // fall through to normal mapping/emission below
                }
            }
        }

        // DeepSeek2/HY_V4: skip appended MTP layers (pinned skip_mtp=True).
        if (spec->id == SpecId::Deepseek2 || spec->id == SpecId::HyV4) {
            if (const auto lbid = extract_block_id(name); lbid && *lbid >= geom.layers.value_or(0)) {
                report.skipped_tensors.push_back(name);
                continue;
            }
        }
        // DeepSeek2: sam_model/qwen2_model (OCR vision tower) dropped.
        if (spec->id == SpecId::Deepseek2 &&
            (name.find("sam_model") != std::string::npos || name.find("qwen2_model") != std::string::npos)) {
            report.skipped_tensors.push_back(name);
            continue;
        }

        // --- per-class fused splits (pinned modify_tensors) ---
        bool split_handled = false;
        if (spec->id == SpecId::Eagle3 && name == "d2t") {
            // Pinned prepare_tensors: d2t stored as I64 absolute target ids
            // (source offsets + arange), range-checked and deduplicated.
            split_handled = true;
            std::vector<int64_t> ids;
            if (tensor.dtype == "I64" && !tensor.raw_bytes.empty()) {
                ids.resize(tensor.raw_bytes.size() / sizeof(int64_t));
                if (!ids.empty()) {
                    std::memcpy(ids.data(), tensor.raw_bytes.data(),
                                ids.size() * sizeof(int64_t));
                }
            } else if (tensor.dtype == "I32" && !tensor.raw_bytes.empty()) {
                const size_t n = tensor.raw_bytes.size() / sizeof(int32_t);
                ids.resize(n);
                for (size_t i = 0; i < n; ++i) {
                    int32_t v = 0;
                    std::memcpy(&v, tensor.raw_bytes.data() + i * sizeof(int32_t), sizeof(v));
                    ids[i] = v;
                }
            } else {
                const std::vector<float> floats = to_floats(tensor);
                ids.resize(floats.size());
                for (size_t i = 0; i < floats.size(); ++i) {
                    ids[i] = static_cast<int64_t>(floats[i]);
                }
            }
            for (size_t i = 0; i < ids.size(); ++i) {
                ids[i] += static_cast<int64_t>(i);
                if (ids[i] < 0 ||
                    static_cast<uint64_t>(ids[i]) >= eagle_target.vocab) {
                    fail("eagle3: d2t target ids out of range for target vocab size " +
                         std::to_string(eagle_target.vocab));
                    return;
                }
            }
            {
                std::vector<int64_t> sorted = ids;
                std::sort(sorted.begin(), sorted.end());
                if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
                    fail("eagle3: d2t contains duplicate target ids");
                    return;
                }
            }
            ModelWireTensor wire_tensor;
            wire_tensor.name = "d2t";
            wire_tensor.data_type = 27; // I64
            wire_tensor.dimensions = {static_cast<uint64_t>(ids.size())};
            wire_tensor.bytes.resize(ids.size() * sizeof(int64_t));
            if (!ids.empty()) {
                std::memcpy(wire_tensor.bytes.data(), ids.data(),
                            ids.size() * sizeof(int64_t));
            }
            out_file.tensors.push_back(std::move(wire_tensor));
            report.mapped.push_back({name, "d2t"});
        }
        if (tensor.dtype == "NVFP4") {
            // NVFP4 repack staged by the checkpoint adapter: emit verbatim
            // as wire type 40 under the mapped name (logical dims reversed).
            split_handled = true;
            std::string wire_name;
            if (!map_with_rules(name, spec->rules, wire_name)) {
                fail("nvfp4: unmapped packed tensor: " + name);
                return;
            }
            ModelWireTensor wire_tensor;
            wire_tensor.name = wire_name;
            wire_tensor.data_type = 40; // NVFP4 (36 bytes / 64 elements)
            wire_tensor.dimensions.assign(tensor.shape.rbegin(), tensor.shape.rend());
            wire_tensor.bytes = std::move(tensor.raw_bytes);
            out_file.tensors.push_back(std::move(wire_tensor));
            report.mapped.push_back({name, wire_name});
            if (nvfp4_w4a16) nvfp4_prec_names.push_back(wire_name);
            ++emitted;
        }
        if (ends_with(name, ".nvfp4_scale") || ends_with(name, ".nvfp4_input_scale")) {
            // Staged .scale/.input_scale sidecar: wire name mirrors the
            // pinned replace(".weight", ".scale"/".input_scale") rule.
            split_handled = true;
            const bool is_input = ends_with(name, ".nvfp4_input_scale");
            const std::string base = name.substr(0, name.size() -
                                                  (is_input ? 18 : 12));
            std::string wire_weight;
            if (!map_with_rules(base + ".weight", spec->rules, wire_weight) ||
                !ends_with(wire_weight, ".weight")) {
                fail("nvfp4: unmapped sidecar tensor: " + name);
                return;
            }
            const std::string wire_name = wire_weight.substr(0, wire_weight.size() - 7) +
                                          (is_input ? ".input_scale" : ".scale");
            emit_wire(tensor, wire_name, tensor.shape, emitted);
        }
        if (spec->id == SpecId::InternLm2 && name.find(".attention.wqkv") != std::string::npos) {
            split_handled = true;
            auto bid = extract_block_id(name);
            if (!bid || tensor.shape.size() != 2 || heads == 0 || kv == 0 || heads % kv != 0 || hidden == 0) {
                fail("internlm2 wqkv tensor is malformed: " + name);
                return;
            }
            const uint64_t head_dim = hidden / heads;
            const uint64_t q_per_kv = heads / kv;
            const uint64_t rows = tensor.shape[0];
            const uint64_t cols = tensor.shape[1];
            if (rows != kv * (q_per_kv + 2) * head_dim) {
                fail("internlm2 wqkv row count disagrees with config geometry: " + name);
                return;
            }
            std::vector<float> floats = to_floats(tensor);
            std::vector<float> q_all;
            std::vector<float> k_all;
            std::vector<float> v_all;
            for (uint64_t g = 0; g < kv; ++g) {
                const uint64_t base = g * (q_per_kv + 2) * head_dim;
                auto append_rows = [](std::vector<float>& dst, const std::vector<float>& src, uint64_t begin, uint64_t count, uint64_t cols) {
                    dst.insert(dst.end(), src.begin() + static_cast<std::ptrdiff_t>(begin * cols),
                               src.begin() + static_cast<std::ptrdiff_t>((begin + count) * cols));
                };
                append_rows(q_all, floats, base, q_per_kv * head_dim, cols);
                append_rows(k_all, floats, base + q_per_kv * head_dim, head_dim, cols);
                append_rows(v_all, floats, base + (q_per_kv + 1) * head_dim, head_dim, cols);
            }
            if (!permute_attention_rows(q_all, heads * head_dim, cols, heads) ||
                !permute_attention_rows(k_all, kv * head_dim, cols, kv)) {
                fail("internlm2 wqkv permutation failed for tensor: " + name);
                return;
            }
            auto emit_part = [&](const std::vector<float>& part, const char* wire_suffix) {
                SourceTensor part_tensor;
                part_tensor.name = name;
                store_floats(part_tensor, part);
                const uint64_t part_rows = static_cast<uint64_t>(part.size() / cols);
                emit_wire(part_tensor, "blk." + std::to_string(*bid) + wire_suffix, {part_rows, cols}, emitted);
            };
            emit_part(q_all, ".attn_q.weight");
            emit_part(k_all, ".attn_k.weight");
            emit_part(v_all, ".attn_v.weight");
        } else if (spec->id == SpecId::Baichuan && name.find(".self_attn.W_pack.weight") != std::string::npos) {
            split_handled = true;
            auto bid = extract_block_id(name);
            if (!bid || tensor.shape.size() != 2 || tensor.shape[0] % 3 != 0 || heads == 0 || kv == 0) {
                fail("baichuan W_pack tensor is malformed: " + name);
                return;
            }
            const uint64_t rows = tensor.shape[0];
            const uint64_t cols = tensor.shape[1];
            const uint64_t third = rows / 3;
            std::vector<float> floats = to_floats(tensor);
            std::vector<float> q_part(floats.begin(), floats.begin() + static_cast<std::ptrdiff_t>(third * cols));
            std::vector<float> k_part(floats.begin() + static_cast<std::ptrdiff_t>(third * cols),
                                      floats.begin() + static_cast<std::ptrdiff_t>(2 * third * cols));
            std::vector<float> v_part(floats.begin() + static_cast<std::ptrdiff_t>(2 * third * cols), floats.end());
            const uint64_t k_eff = (kv != heads) ? heads / kv : heads;
            if (k_eff == 0 || !permute_attention_rows(q_part, third, cols, heads) ||
                !permute_attention_rows(k_part, third, cols, k_eff)) {
                fail("baichuan W_pack permutation failed for tensor: " + name);
                return;
            }
            auto emit_part = [&](const std::vector<float>& part, const char* wire_suffix) {
                SourceTensor part_tensor;
                part_tensor.name = name;
                store_floats(part_tensor, part);
                emit_wire(part_tensor, "blk." + std::to_string(*bid) + wire_suffix, {third, cols}, emitted);
            };
            emit_part(q_part, ".attn_q.weight");
            emit_part(k_part, ".attn_k.weight");
            emit_part(v_part, ".attn_v.weight");
        } else if (spec->id == SpecId::Refact &&
                   (name.find(".attn.q.weight") != std::string::npos ||
                    name.find(".attn.kv.weight") != std::string::npos ||
                    name.find(".mlp.gate_up_proj.weight") != std::string::npos)) {
            split_handled = true;
            auto bid = extract_block_id(name);
            if (!bid || tensor.shape.size() != 2 || heads == 0 || hidden == 0) {
                fail("refact split tensor is malformed: " + name);
                return;
            }
            const uint64_t rows = tensor.shape[0];
            const uint64_t cols = tensor.shape[1];
            const uint64_t head_dim = hidden / heads;
            std::vector<float> floats = to_floats(tensor);
            auto emit_range = [&](uint64_t begin_row, uint64_t count, const char* wire_suffix) {
                SourceTensor part_tensor;
                part_tensor.name = name;
                std::vector<float> part(floats.begin() + static_cast<std::ptrdiff_t>(begin_row * cols),
                                        floats.begin() + static_cast<std::ptrdiff_t>((begin_row + count) * cols));
                store_floats(part_tensor, part);
                emit_wire(part_tensor, "blk." + std::to_string(*bid) + wire_suffix, {count, cols}, emitted);
            };
            if (name.find(".attn.q.weight") != std::string::npos) {
                emit_range(0, rows, ".attn_q.weight");
            } else if (name.find(".attn.kv.weight") != std::string::npos) {
                if (rows < 2 * head_dim) {
                    fail("refact kv tensor has fewer rows than one k+v head pair: " + name);
                    return;
                }
                emit_range(0, head_dim, ".attn_k.weight");
                emit_range(head_dim, rows - head_dim, ".attn_v.weight");
            } else {
                const uint64_t ff_dim = refact_ff_dim(hidden);
                if (rows != 2 * ff_dim) {
                    fail("refact gate_up_proj row count disagrees with computed ff_dim: " + name);
                    return;
                }
                emit_range(0, ff_dim, ".ffn_gate.weight");
                emit_range(ff_dim, ff_dim, ".ffn_up.weight");
            }
        } else if (spec->id == SpecId::OpenElm && name.find(".ffn.proj_1.weight") != std::string::npos) {
            split_handled = true;
            auto bid = extract_block_id(name);
            const std::vector<uint64_t> ff_dims = openelm_ffn_dims(cfg);
            if (!bid || *bid >= ff_dims.size() || tensor.shape.size() != 2) {
                fail("openelm proj_1 tensor is malformed: " + name);
                return;
            }
            const uint64_t ff_dim = ff_dims[static_cast<size_t>(*bid)];
            const uint64_t rows = tensor.shape[0];
            const uint64_t cols = tensor.shape[1];
            if (rows != 2 * ff_dim) {
                fail("openelm proj_1 row count disagrees with computed ffn_dim: " + name);
                return;
            }
            std::vector<float> floats = to_floats(tensor);
            auto emit_range = [&](uint64_t begin_row, const char* wire_suffix) {
                SourceTensor part_tensor;
                part_tensor.name = name;
                std::vector<float> part(floats.begin() + static_cast<std::ptrdiff_t>(begin_row * cols),
                                        floats.begin() + static_cast<std::ptrdiff_t>((begin_row + ff_dim) * cols));
                store_floats(part_tensor, part);
                emit_wire(part_tensor, "blk." + std::to_string(*bid) + wire_suffix, {ff_dim, cols}, emitted);
            };
            emit_range(0, ".ffn_gate.weight");
            emit_range(ff_dim, ".ffn_up.weight");
        } else if (spec->id == SpecId::Mpt && ends_with(name, ".ffn.act.scales")) {
            split_handled = true;
            auto bid = extract_block_id(name);
            if (!bid) {
                fail("mpt act.scales tensor has an unparseable block id: " + name);
                return;
            }
            emit_wire(tensor, "blk." + std::to_string(*bid) + ".ffn.act.scales", tensor.shape, emitted);
        } else if ((spec->id == SpecId::GraniteSwa || spec->id == SpecId::GraniteMoeSwa) &&
                   ends_with(name, ".self_attn.sinks")) {
            // Pinned filter appends ".weight" to sinks before name mapping.
            split_handled = true;
            auto bid = extract_block_id(name);
            if (!bid) { fail("granite_swa sinks tensor has an unparseable block id: " + name); return; }
            emit_wire(tensor, "blk." + std::to_string(*bid) + ".attn_sinks.weight", tensor.shape, emitted);
        } else if (spec->id == SpecId::Flint && ends_with(name, ".self_attn.softmax_offset")) {
            // Pinned modify appends ".weight" to softmax_offset before mapping.
            split_handled = true;
            auto bid = extract_block_id(name);
            if (!bid) { fail("flint softmax_offset tensor has an unparseable block id: " + name); return; }
            emit_wire(tensor, "blk." + std::to_string(*bid) + ".attn_sinks.weight", tensor.shape, emitted);
        } else if (spec->id == SpecId::Flint && ends_with(name, ".gate.expert_bias")) {
            // Pinned modify appends ".bias" before mapping (router-off case skipped above).
            split_handled = true;
            auto bid = extract_block_id(name);
            if (!bid) { fail("flint expert_bias tensor has an unparseable block id: " + name); return; }
            emit_wire(tensor, "blk." + std::to_string(*bid) + ".exp_probs_b.bias", tensor.shape, emitted);
        } else if (spec->id == SpecId::K2Horizon && ends_with(name, ".mlp.gate.bias")) {
            // Pinned K2HorizonModel routes mlp.gate.bias to exp_probs_b.bias.
            split_handled = true;
            auto bid = extract_block_id(name);
            if (!bid) { fail("k2-horizon gate.bias tensor has an unparseable block id: " + name); return; }
            emit_wire(tensor, "blk." + std::to_string(*bid) + ".exp_probs_b.bias", tensor.shape, emitted);
        } else if (spec->id == SpecId::BailingMoe &&
                   name.find(".attention.query_key_value.weight") != std::string::npos) {
            // Pinned BailingMoeModel splits query_key_value into q/k/v and
            // permutes q/k rows (LlamaModel.permute semantics).
            split_handled = true;
            auto bid = extract_block_id(name);
            const uint64_t head_dim = geom.head_dim.value_or(0);
            if (!bid || tensor.shape.size() != 2 || heads == 0 || kv == 0 || head_dim == 0) {
                fail("bailingmoe query_key_value tensor is malformed: " + name);
                return;
            }
            const uint64_t rows = tensor.shape[0];
            const uint64_t cols = tensor.shape[1];
            const uint64_t q_rows = heads * head_dim;
            const uint64_t kv_rows = kv * head_dim;
            if (rows != q_rows + 2 * kv_rows) {
                fail("bailingmoe query_key_value row count disagrees with config geometry: " + name);
                return;
            }
            std::vector<float> floats = to_floats(tensor);
            auto part = [&](uint64_t begin, uint64_t count) {
                return std::vector<float>(floats.begin() + static_cast<std::ptrdiff_t>(begin * cols),
                                          floats.begin() + static_cast<std::ptrdiff_t>((begin + count) * cols));
            };
            std::vector<float> q_part = part(0, q_rows);
            std::vector<float> k_part = part(q_rows, kv_rows);
            std::vector<float> v_part = part(q_rows + kv_rows, kv_rows);
            if (!permute_attention_rows(q_part, q_rows, cols, heads) ||
                !permute_attention_rows(k_part, kv_rows, cols, kv)) {
                fail("bailingmoe query_key_value permutation failed for tensor: " + name);
                return;
            }
            auto emit_part = [&](const std::vector<float>& values, const char* wire_suffix, uint64_t part_rows) {
                SourceTensor part_tensor;
                part_tensor.name = name;
                store_floats(part_tensor, values);
                emit_wire(part_tensor, "blk." + std::to_string(*bid) + wire_suffix, {part_rows, cols}, emitted);
            };
            emit_part(q_part, ".attn_q.weight", q_rows);
            emit_part(k_part, ".attn_k.weight", kv_rows);
            emit_part(v_part, ".attn_v.weight", kv_rows);
        } else if ((spec->id == SpecId::Ernie4_5 || spec->id == SpecId::Ernie4_5_Moe) &&
                   name.find(".self_attn.qkv_proj.weight") != std::string::npos) {
            // Pinned Ernie4_5Model splits fused qkv_proj into q/k/v (no permute).
            split_handled = true;
            auto bid = extract_block_id(name);
            const uint64_t head_dim = geom.head_dim.value_or(0);
            if (!bid || tensor.shape.size() != 2 || heads == 0 || kv == 0 || head_dim == 0) {
                fail("ernie qkv_proj tensor is malformed: " + name);
                return;
            }
            const uint64_t rows = tensor.shape[0];
            const uint64_t cols = tensor.shape[1];
            const uint64_t q_rows = heads * head_dim;
            const uint64_t kv_rows = kv * head_dim;
            if (rows != q_rows + 2 * kv_rows) {
                fail("ernie qkv_proj row count disagrees with config geometry: " + name);
                return;
            }
            std::vector<float> floats = to_floats(tensor);
            auto emit_part = [&](uint64_t begin, uint64_t count, const char* wire_suffix) {
                SourceTensor part_tensor;
                part_tensor.name = name;
                std::vector<float> part(floats.begin() + static_cast<std::ptrdiff_t>(begin * cols),
                                        floats.begin() + static_cast<std::ptrdiff_t>((begin + count) * cols));
                store_floats(part_tensor, part);
                emit_wire(part_tensor, "blk." + std::to_string(*bid) + wire_suffix, {count, cols}, emitted);
            };
            emit_part(0, q_rows, ".attn_q.weight");
            emit_part(q_rows, kv_rows, ".attn_k.weight");
            emit_part(q_rows + kv_rows, kv_rows, ".attn_v.weight");
        } else if ((spec->id == SpecId::Ernie4_5 || spec->id == SpecId::Ernie4_5_Moe) &&
                   name.find(".mlp.up_gate_proj.weight") != std::string::npos) {
            // Pinned Ernie4_5Model splits up_gate_proj into gate (first) / up.
            split_handled = true;
            auto bid = extract_block_id(name);
            if (!bid || tensor.shape.size() != 2 || tensor.shape[0] % 2 != 0) {
                fail("ernie up_gate_proj tensor is malformed: " + name);
                return;
            }
            const uint64_t rows = tensor.shape[0];
            const uint64_t cols = tensor.shape[1];
            const uint64_t half = rows / 2;
            std::vector<float> floats = to_floats(tensor);
            auto emit_part = [&](uint64_t begin, const char* wire_suffix) {
                SourceTensor part_tensor;
                part_tensor.name = name;
                std::vector<float> part(floats.begin() + static_cast<std::ptrdiff_t>(begin * cols),
                                        floats.begin() + static_cast<std::ptrdiff_t>((begin + half) * cols));
                store_floats(part_tensor, part);
                emit_wire(part_tensor, "blk." + std::to_string(*bid) + wire_suffix, {half, cols}, emitted);
            };
            emit_part(0, ".ffn_gate.weight");
            emit_part(half, ".ffn_up.weight");
        } else if (spec->id == SpecId::HrmText && name == "model.z_L_init") {
            split_handled = true;
            emit_wire(tensor, "hrm.z_l_init", tensor.shape, emitted);
        } else if (spec->id == SpecId::HrmText &&
                   name.find(".self_attn.gqkv_proj.weight") != std::string::npos) {
            // Pinned HrmTextModel chunks gqkv_proj into gate/q/k/v quarters.
            split_handled = true;
            auto bid = extract_block_id(name);
            if (!bid || tensor.shape.size() != 2 || tensor.shape[0] % 4 != 0) {
                fail("hrm_text gqkv_proj tensor is malformed: " + name);
                return;
            }
            const uint64_t rows = tensor.shape[0];
            const uint64_t cols = tensor.shape[1];
            const uint64_t quarter = rows / 4;
            std::vector<float> floats = to_floats(tensor);
            const char* suffixes[] = {".attn_gate.weight", ".attn_q.weight", ".attn_k.weight", ".attn_v.weight"};
            for (uint64_t part_index = 0; part_index < 4; ++part_index) {
                SourceTensor part_tensor;
                part_tensor.name = name;
                const uint64_t begin = part_index * quarter;
                std::vector<float> part(floats.begin() + static_cast<std::ptrdiff_t>(begin * cols),
                                        floats.begin() + static_cast<std::ptrdiff_t>((begin + quarter) * cols));
                store_floats(part_tensor, part);
                emit_wire(part_tensor, "blk." + std::to_string(*bid) + suffixes[part_index],
                          {quarter, cols}, emitted);
            }
        } else if (spec->id == SpecId::HrmText &&
                   name.find(".mlp.gate_up_proj.weight") != std::string::npos) {
            split_handled = true;
            auto bid = extract_block_id(name);
            if (!bid || tensor.shape.size() != 2 || tensor.shape[0] % 2 != 0) {
                fail("hrm_text gate_up_proj tensor is malformed: " + name);
                return;
            }
            const uint64_t half = tensor.shape[0] / 2;
            const uint64_t cols = tensor.shape[1];
            std::vector<float> floats = to_floats(tensor);
            auto emit_part = [&](uint64_t begin, const char* wire_suffix) {
                SourceTensor part_tensor;
                part_tensor.name = name;
                std::vector<float> part(floats.begin() + static_cast<std::ptrdiff_t>(begin * cols),
                                        floats.begin() + static_cast<std::ptrdiff_t>((begin + half) * cols));
                store_floats(part_tensor, part);
                emit_wire(part_tensor, "blk." + std::to_string(*bid) + wire_suffix, {half, cols}, emitted);
            };
            emit_part(0, ".ffn_gate.weight");
            emit_part(half, ".ffn_up.weight");
        } else if (spec->id == SpecId::Talkie && name.find(".attn_gain.a_g") != std::string::npos) {
            split_handled = true;
            auto bid = extract_block_id(name);
            if (!bid) { fail("talkie attn_gain tensor has an unparseable block id: " + name); return; }
            emit_wire(tensor, "blk." + std::to_string(*bid) + ".attn_output.scale", tensor.shape, emitted);
        } else if (spec->id == SpecId::Talkie && name.find(".mlp_gain.a_g") != std::string::npos) {
            split_handled = true;
            auto bid = extract_block_id(name);
            if (!bid) { fail("talkie mlp_gain tensor has an unparseable block id: " + name); return; }
            emit_wire(tensor, "blk." + std::to_string(*bid) + ".ffn_down.scale", tensor.shape, emitted);
        } else if (spec->id == SpecId::Talkie && ends_with(name, "lm_head_gain.w_g")) {
            // Consumed into the logit_scale metadata (captured pre-loop).
            split_handled = true;
            continue;
        } else if (spec->id == SpecId::Talkie &&
                   name.find(".attn.head_gain.head_g") != std::string::npos) {
            // Pinned TalkieModel unsqueezes head_g by one trailing dim.
            split_handled = true;
            auto bid = extract_block_id(name);
            if (!bid) { fail("talkie head_gain tensor has an unparseable block id: " + name); return; }
            std::vector<uint64_t> shape = tensor.shape;
            shape.push_back(1);
            emit_wire(tensor, "blk." + std::to_string(*bid) + ".attn_q_norm.weight", shape, emitted);
        } else if (spec->id == SpecId::Jais && ends_with(name, "relative_pe.slopes")) {
            // Consumed into max_alibi_bias metadata (captured pre-loop).
            split_handled = true;
            continue;
        } else if (spec->id == SpecId::Ricursive && ends_with(name, ".self_attn.value_res_lambda")) {
            // Pinned RicursiveModel appends .weight (or drops when disabled).
            split_handled = true;
            if (!cfg.boolean("use_valres").value_or(false)) {
                report.skipped_tensors.push_back(name);
                continue;
            }
            auto bid = extract_block_id(name);
            if (!bid) { fail("ricursive value_res_lambda tensor has an unparseable block id: " + name); return; }
            emit_wire(tensor, "blk." + std::to_string(*bid) + ".attn_vres_lambda.weight", tensor.shape, emitted);
        } else if (spec->id == SpecId::Ricursive &&
                   name.find(".self_attn.g_proj.weight") != std::string::npos &&
                   !cfg.boolean("use_gated_attention").value_or(true)) {
            split_handled = true;
            report.skipped_tensors.push_back(name);
            continue;
        } else if ((spec->id == SpecId::GraniteMoe || spec->id == SpecId::GraniteMoeSwa ||
                    spec->id == SpecId::GraniteHybrid) &&
                   (ends_with(name, "block_sparse_moe.input_linear.weight") ||
                    ends_with(name, "block_sparse_moe.experts.gate_up_proj") ||
                    ends_with(name, "block_sparse_moe.experts.gate_up_proj.weight"))) {
            // Pinned GraniteMoeModel splits the merged expert tensor
            // [n_expert, 2*ff, hidden] (JetMoe input_linear in older
            // checkpoints, experts.gate_up_proj in current HF modeling)
            // into stacked gate/up expert tensors.
            split_handled = true;
            auto bid = extract_block_id(name);
            const uint64_t ff_dim = cfg.u64({"intermediate_size"}).value_or(0);
            if (!bid || tensor.shape.size() != 3 || ff_dim == 0 || tensor.shape[1] != 2 * ff_dim) {
                fail("granitemoe fused expert tensor is malformed: " + name);
                return;
            }
            const uint64_t n_exp = tensor.shape[0];
            const uint64_t cols = tensor.shape[2];
            std::vector<float> floats = to_floats(tensor);
            auto collect = [&](bool up_part) {
                std::vector<float> out;
                out.reserve(floats.size() / 2);
                for (uint64_t e = 0; e < n_exp; ++e) {
                    const uint64_t begin = e * 2 * ff_dim + (up_part ? ff_dim : 0);
                    out.insert(out.end(),
                               floats.begin() + static_cast<std::ptrdiff_t>(begin * cols),
                               floats.begin() + static_cast<std::ptrdiff_t>((begin + ff_dim) * cols));
                }
                return out;
            };
            auto emit_experts = [&](const std::vector<float>& values, const char* wire_suffix) {
                SourceTensor part_tensor;
                part_tensor.name = name;
                store_floats(part_tensor, values);
                emit_wire(part_tensor, "blk." + std::to_string(*bid) + wire_suffix,
                          {n_exp, ff_dim, cols}, emitted);
            };
            emit_experts(collect(false), ".ffn_gate_exps.weight");
            emit_experts(collect(true), ".ffn_up_exps.weight");
        } else if ((spec->id == SpecId::GraniteMoe || spec->id == SpecId::GraniteMoeSwa ||
                    spec->id == SpecId::GraniteHybrid) &&
                   ends_with(name, "shared_mlp.input_linear.weight")) {
            split_handled = true;
            auto bid = extract_block_id(name);
            const uint64_t shared_ff = cfg.u64({"shared_intermediate_size"}).value_or(0);
            if (!bid || tensor.shape.size() != 2 || shared_ff == 0 || tensor.shape[0] != 2 * shared_ff) {
                fail("granitemoe shared input_linear tensor is malformed: " + name);
                return;
            }
            const uint64_t cols = tensor.shape[1];
            const bool has_experts = cfg.u64({"num_local_experts"}).value_or(0) > 0;
            std::vector<float> floats = to_floats(tensor);
            auto emit_part = [&](uint64_t begin, const char* shexp_suffix, const char* dense_suffix) {
                SourceTensor part_tensor;
                part_tensor.name = name;
                std::vector<float> part(floats.begin() + static_cast<std::ptrdiff_t>(begin * cols),
                                        floats.begin() + static_cast<std::ptrdiff_t>((begin + shared_ff) * cols));
                store_floats(part_tensor, part);
                emit_wire(part_tensor,
                          "blk." + std::to_string(*bid) + (has_experts ? shexp_suffix : dense_suffix),
                          {shared_ff, cols}, emitted);
            };
            emit_part(0, ".ffn_gate_shexp.weight", ".ffn_gate.weight");
            emit_part(shared_ff, ".ffn_up_shexp.weight", ".ffn_up.weight");
        } else if ((spec->id == SpecId::GraniteMoe || spec->id == SpecId::GraniteHybrid) &&
                   ends_with(name, "shared_mlp.output_linear.weight") &&
                   cfg.u64({"num_local_experts"}).value_or(0) == 0) {
            split_handled = true;
            auto bid = extract_block_id(name);
            if (!bid) { fail("granitemoe shared output_linear tensor has an unparseable block id: " + name); return; }
            emit_wire(tensor, "blk." + std::to_string(*bid) + ".ffn_down.weight", tensor.shape, emitted);
        } else if (spec->id == SpecId::MuseSpark &&
                   ends_with(name, ".mlp.gate.e_score_correction_bias")) {
            split_handled = true;
            auto bid = extract_block_id(name);
            if (!bid) { fail("muse-spark correction bias has an unparseable block id: " + name); return; }
            emit_wire(tensor, "blk." + std::to_string(*bid) + ".exp_probs_b.bias", tensor.shape, emitted);
        } else if (spec->id == SpecId::MuseSpark &&
                   (ends_with(name, ".mlp.experts.gate_up_proj") ||
                    ends_with(name, ".mlp.experts.gate_up_proj.weight"))) {
            // Fused routed experts [n_expert, 2*moe_ff, moe_hidden] split
            // gate-first (pinned modify_tensors chunk order).
            split_handled = true;
            auto bid = extract_block_id(name);
            const uint64_t ff_dim = cfg.u64({"moe_intermediate_size"}).value_or(0);
            if (!bid || tensor.shape.size() != 3 || ff_dim == 0 || tensor.shape[1] != 2 * ff_dim) {
                fail("muse-spark fused expert tensor is malformed: " + name);
                return;
            }
            const uint64_t n_exp = tensor.shape[0];
            const uint64_t cols = tensor.shape[2];
            std::vector<float> floats = to_floats(tensor);
            auto collect = [&](bool up_part) {
                std::vector<float> out;
                out.reserve(floats.size() / 2);
                for (uint64_t e = 0; e < n_exp; ++e) {
                    const uint64_t begin = e * 2 * ff_dim + (up_part ? ff_dim : 0);
                    out.insert(out.end(),
                               floats.begin() + static_cast<std::ptrdiff_t>(begin * cols),
                               floats.begin() + static_cast<std::ptrdiff_t>((begin + ff_dim) * cols));
                }
                return out;
            };
            auto emit_experts = [&](const std::vector<float>& values, const char* wire_suffix) {
                SourceTensor part_tensor;
                part_tensor.name = name;
                store_floats(part_tensor, values);
                emit_wire(part_tensor, "blk." + std::to_string(*bid) + wire_suffix,
                          {n_exp, ff_dim, cols}, emitted);
            };
            emit_experts(collect(false), ".ffn_gate_exps.weight");
            emit_experts(collect(true), ".ffn_up_exps.weight");
        } else if (spec->id == SpecId::MuseSpark &&
                   (ends_with(name, ".post_attention_residual_gate.gate") ||
                    ends_with(name, ".post_feedforward_residual_gate.gate"))) {
            // Pinned residual-gate decomposition: beta=sigmoid(w),
            // alpha=sqrt(clamp(sigmoid(-w)*(1+beta), min=1e-3)),
            // w = gate / residual_gate_temperature.
            split_handled = true;
            auto bid = extract_block_id(name);
            if (!bid) { fail("muse-spark residual gate tensor has an unparseable block id: " + name); return; }
            const bool attn = ends_with(name, ".post_attention_residual_gate.gate");
            const double temp = cfg.f64({"residual_gate_temperature"}).value_or(0.3);
            if (!(temp > 0.0) || !std::isfinite(temp)) {
                fail("muse-spark residual_gate_temperature is invalid: " + name);
                return;
            }
            std::vector<float> floats = to_floats(tensor);
            std::vector<float> alpha(floats.size()), beta(floats.size());
            for (size_t i = 0; i < floats.size(); ++i) {
                const double w = static_cast<double>(floats[i]) / temp;
                const double b = 1.0 / (1.0 + std::exp(-w));
                const double a_sq = (1.0 / (1.0 + std::exp(w))) * (1.0 + b);
                beta[i] = static_cast<float>(b);
                alpha[i] = static_cast<float>(std::sqrt(std::max(a_sq, 1e-3)));
            }
            const std::string pre = "blk." + std::to_string(*bid);
            SourceTensor a_tensor;
            a_tensor.name = name;
            store_floats(a_tensor, alpha);
            emit_wire(a_tensor, pre + (attn ? ".attn_resid_alpha.weight" : ".ffn_resid_alpha.weight"),
                      tensor.shape, emitted);
            SourceTensor b_tensor;
            b_tensor.name = name;
            store_floats(b_tensor, beta);
            emit_wire(b_tensor, pre + (attn ? ".attn_resid_beta.weight" : ".ffn_resid_beta.weight"),
                      tensor.shape, emitted);
        } else if ((spec->id == SpecId::GraniteMoe || spec->id == SpecId::GraniteMoeSwa ||
                    spec->id == SpecId::GraniteHybrid) &&
                   ends_with(name, "block_sparse_moe.experts.down_proj")) {
            // Current HF modeling stores routed down experts as one bare
            // 3D Parameter (no .weight suffix); emit with the wire suffix.
            split_handled = true;
            auto bid = extract_block_id(name);
            if (!bid) { fail("granitemoe experts.down_proj has an unparseable block id: " + name); return; }
            emit_wire(tensor, "blk." + std::to_string(*bid) + ".ffn_down_exps.weight", tensor.shape, emitted);
        } else if (spec->id == SpecId::GraniteHybrid &&
                   ends_with(name, ".mamba.conv1d.weight")) {
            // HF Conv1d weight is [conv_dim, 1, d_conv]; wire layout is 2D.
            split_handled = true;
            auto bid = extract_block_id(name);
            if (!bid || tensor.shape.size() != 3 || tensor.shape[1] != 1) {
                fail("granitehybrid conv1d tensor is malformed: " + name);
                return;
            }
            emit_wire(tensor, "blk." + std::to_string(*bid) + ".ssm_conv1d.weight",
                      {tensor.shape[0], tensor.shape[2]}, emitted);
        } else if (spec->id == SpecId::GraniteHybrid &&
                   (ends_with(name, ".mamba.A_log") || ends_with(name, ".mamba.D") ||
                    ends_with(name, ".mamba.dt_bias") || ends_with(name, ".mamba.norm.weight"))) {
            // Mamba2 side tensors: A/D emit as {n_heads, 1} so wire dims
            // read {1, n_heads}; the gated norm weight emits grouped as
            // {n_groups, d_inner / n_groups}.
            split_handled = true;
            auto bid = extract_block_id(name);
            if (!bid) { fail("granitehybrid mamba tensor has an unparseable block id: " + name); return; }
            const std::string pre = "blk." + std::to_string(*bid);
            if (ends_with(name, ".mamba.A_log")) {
                emit_wire(tensor, pre + ".ssm_a.weight", {tensor.shape[0], 1}, emitted);
            } else if (ends_with(name, ".mamba.D")) {
                emit_wire(tensor, pre + ".ssm_d.weight", {tensor.shape[0], 1}, emitted);
            } else if (ends_with(name, ".mamba.dt_bias")) {
                emit_wire(tensor, pre + ".ssm_dt.bias", tensor.shape, emitted);
            } else {
                uint64_t n_group = cfg.u64({"mamba_n_groups"}).value_or(0);
                double expand = cfg.f64({"mamba_expand"}).value_or(0.0);
                if (expand == 0.0) expand = static_cast<double>(cfg.u64({"mamba_num_heads"}).value_or(0));
                if (const Json* sub = cfg.find("mamba")) {
                    if (n_group == 0) n_group = obj_u64(sub, {"n_groups"}).value_or(0);
                    if (expand == 0.0) {
                        if (auto v = obj_f64(sub, {"expand"})) expand = *v;
                        else if (auto v = obj_u64(sub, {"num_heads"})) expand = static_cast<double>(*v);
                    }
                }
                const uint64_t d_inner = geom.hidden
                    ? static_cast<uint64_t>(expand * static_cast<double>(*geom.hidden)) : 0;
                if (n_group == 0 || d_inner == 0 || tensor.shape.size() != 1 || tensor.shape[0] != d_inner) {
                    fail("granitehybrid mamba norm tensor is malformed: " + name +
                         " (shape[0]=" + std::to_string(tensor.shape.empty() ? 0 : tensor.shape[0]) +
                         " d_inner=" + std::to_string(d_inner) +
                         " n_group=" + std::to_string(n_group) + ")");
                    return;
                }
                emit_wire(tensor, pre + ".ssm_norm.weight", {n_group, d_inner / n_group}, emitted);
            }
        } else if ((spec->id == SpecId::GraniteMoeSwa || spec->id == SpecId::GraniteHybrid) &&
                   ends_with(name, "shared_mlp.output_linear.weight")) {
            split_handled = true;
            auto bid = extract_block_id(name);
            if (!bid) { fail("granitemoe-swa shared output_linear tensor has an unparseable block id: " + name); return; }
            emit_wire(tensor, "blk." + std::to_string(*bid) + ".ffn_down_shexp.weight", tensor.shape, emitted);
        } else if (spec->id == SpecId::MiniCpm5Moe &&
                   name.find(".self_attn.q_proj.weight") != std::string::npos) {
            // Pinned MiniCPM5MoEModel: each HF head stores query rows then
            // gate rows; split per head into attn_q / attn_gate.
            split_handled = true;
            auto bid = extract_block_id(name);
            const uint64_t head_dim = geom.head_dim.value_or(0);
            if (!bid || tensor.shape.size() != 2 || heads == 0 || head_dim == 0 ||
                tensor.shape[0] != 2 * heads * head_dim) {
                fail("minicpm5_moe q_proj tensor is malformed: " + name);
                return;
            }
            const uint64_t cols = tensor.shape[1];
            std::vector<float> floats = to_floats(tensor);
            auto collect = [&](bool gate_part) {
                std::vector<float> out;
                out.reserve(static_cast<size_t>(heads * head_dim * cols));
                for (uint64_t h = 0; h < heads; ++h) {
                    const uint64_t begin = h * 2 * head_dim + (gate_part ? head_dim : 0);
                    out.insert(out.end(),
                               floats.begin() + static_cast<std::ptrdiff_t>(begin * cols),
                               floats.begin() + static_cast<std::ptrdiff_t>((begin + head_dim) * cols));
                }
                return out;
            };
            auto emit_part = [&](const std::vector<float>& values, const char* wire_suffix) {
                SourceTensor part_tensor;
                part_tensor.name = name;
                store_floats(part_tensor, values);
                emit_wire(part_tensor, "blk." + std::to_string(*bid) + wire_suffix,
                          {heads * head_dim, cols}, emitted);
            };
            emit_part(collect(false), ".attn_q.weight");
            emit_part(collect(true), ".attn_gate.weight");
        } else if ((spec->id == SpecId::BailingMoe2 || spec->id == SpecId::SarvamMoe ||
                    spec->id == SpecId::BailingMoe3) &&
                   ends_with(name, ".expert_bias") && !ends_with(name, ".expert_bias.bias")) {
            // Pinned filter appends ".bias" to expert_bias before mapping;
            // sarvam additionally zero-mean normalizes the bias here.
            split_handled = true;
            auto bid = extract_block_id(name);
            if (!bid) { fail("bailingmoe2 expert_bias tensor has an unparseable block id: " + name); return; }
            if (spec->id == SpecId::SarvamMoe) {
                std::vector<float> floats = to_floats(tensor);
                double mean = 0.0;
                for (float v : floats) mean += static_cast<double>(v);
                if (!floats.empty()) mean /= static_cast<double>(floats.size());
                for (float& v : floats) v = static_cast<float>(static_cast<double>(v) - mean);
                store_floats(tensor, floats);
            }
            emit_wire(tensor, "blk." + std::to_string(*bid) + ".exp_probs_b.bias", tensor.shape, emitted);
        } else if (spec->id == SpecId::Raon1Mini && ends_with(name, ".self_attn.g_proj.weight")) {
            split_handled = true;
            auto bid = extract_block_id(name);
            if (!bid) { fail("raon1 g_proj tensor has an unparseable block id: " + name); return; }
            std::set<uint64_t> rda_layers;
            if (const Json* rc = cfg.find("rda_config") != nullptr ? cfg.find("rda_config")
                                                                  : cfg.find("linear_attn_config");
                rc != nullptr) {
                const Json* arr = rc->find("rda_layers");
                if (arr == nullptr || arr->type == Json::Type::Null) arr = rc->find("kda_layers");
                if (arr != nullptr && arr->type == Json::Type::Array) {
                    for (const Json& item : arr->array) {
                        if (auto n = json_u64(&item)) rda_layers.insert(*n);
                    }
                }
            }
            const bool is_rda = rda_layers.count(*bid + 1) != 0;
            emit_wire(tensor,
                      "blk." + std::to_string(*bid) + (is_rda ? ".ssm_g.weight" : ".attn_gate.weight"),
                      tensor.shape, emitted);
        } else if ((spec->id == SpecId::Deepseek2 || spec->id == SpecId::Deepseek32 ||
                    spec->id == SpecId::GlmDsa || spec->id == SpecId::Glm4MoeLite ||
                    spec->id == SpecId::Xing40 || spec->id == SpecId::Dots3Note ||
                    spec->id == SpecId::Raon1Mini || spec->id == SpecId::HyV4 ||
                    spec->id == SpecId::KimiLinear || spec->id == SpecId::MistralMoe) &&
                   (name.find(".self_attn.kv_b_proj.weight") != std::string::npos ||
                    name.find(".attention.kv_b_proj.weight") != std::string::npos)) {
            // Pinned DeepseekV2Model: fused kv_b_proj split into k_b
            // (transposed per head) and v_b along the head-dim axis.
            split_handled = true;
            auto bid = extract_block_id(name);
            uint64_t n_kv = cfg.u64({"num_key_value_heads"}).value_or(0);
            uint64_t v_dim = cfg.u64({"v_head_dim"}).value_or(0);
            uint64_t nope_dim = cfg.u64({"qk_nope_head_dim"}).value_or(0);
            if (spec->id == SpecId::Dots3Note && bid) {
                bool swa = *bid >= geom.layers.value_or(0);
                if (!swa) {
                    if (const Json* arr = cfg.find("layer_types");
                        arr != nullptr && arr->type == Json::Type::Array && *bid < arr->array.size()) {
                        const Json& item = arr->array[static_cast<size_t>(*bid)];
                        swa = item.type == Json::Type::String && item.str == "sliding_attention";
                    }
                }
                if (swa) {
                    n_kv = cfg.u64({"swa_num_attention_heads"}).value_or(n_kv);
                    v_dim = cfg.u64({"swa_v_head_dim"}).value_or(v_dim);
                    nope_dim = cfg.u64({"swa_qk_nope_head_dim"}).value_or(nope_dim);
                }
            }
            if (!bid || tensor.shape.size() != 2 || n_kv == 0 || v_dim == 0 || nope_dim == 0 ||
                tensor.shape[0] != n_kv * (v_dim + nope_dim)) {
                fail("deepseek kv_b_proj tensor is malformed: " + name);
                return;
            }
            const uint64_t cols = tensor.shape[1];
            const uint64_t head_rows = v_dim + nope_dim;
            std::vector<float> floats = to_floats(tensor);
            std::vector<float> k_part;
            std::vector<float> v_part;
            k_part.reserve(static_cast<size_t>(n_kv * nope_dim * cols));
            v_part.reserve(static_cast<size_t>(n_kv * v_dim * cols));
            for (uint64_t h = 0; h < n_kv; ++h) {
                const uint64_t base = h * head_rows;
                v_part.insert(v_part.end(),
                              floats.begin() + static_cast<std::ptrdiff_t>((base + nope_dim) * cols),
                              floats.begin() + static_cast<std::ptrdiff_t>((base + head_rows) * cols));
                // k_b per head transposed: out[col][nope] = in[nope][col]
                for (uint64_t c = 0; c < cols; ++c) {
                    for (uint64_t r = 0; r < nope_dim; ++r) {
                        k_part.push_back(floats[static_cast<size_t>((base + r) * cols + c)]);
                    }
                }
            }
            {
                SourceTensor k_tensor;
                k_tensor.name = name;
                store_floats(k_tensor, k_part);
                // Pinned k_b is 3D [n_kv, cols, nope_dim] after transpose.
                emit_wire(k_tensor, "blk." + std::to_string(*bid) + ".attn_k_b.weight",
                          {n_kv, cols, nope_dim}, emitted);
            }
            {
                SourceTensor v_tensor;
                v_tensor.name = name;
                store_floats(v_tensor, v_part);
                emit_wire(v_tensor, "blk." + std::to_string(*bid) + ".attn_v_b.weight",
                          {n_kv * v_dim, cols}, emitted);
            }
        } else if (spec->id == SpecId::Mimo2 && name.find(".self_attn.qkv_proj.weight") != std::string::npos) {
            // Pinned fused qkv split (default fuse_qkv=False): q/k/v rows at
            // distinct head dims (v uses v_head_dim).
            split_handled = true;
            auto bid = extract_block_id(name);
            const uint64_t n_q = cfg.u64({"num_attention_heads"}).value_or(0);
            const uint64_t hd = cfg.u64({"head_dim"}).value_or(0);
            const uint64_t vhd = cfg.u64({"v_head_dim"}).value_or(0);
            std::vector<uint64_t> kv_arr;
            if (const Json* arr = cfg.find("hybrid_layer_pattern");
                arr != nullptr && arr->type == Json::Type::Array && bid && *bid < arr->array.size()) {
                const Json& item = arr->array[static_cast<size_t>(*bid)];
                const bool swa = json_u64(&item).value_or(0) == 1;
                kv_arr.push_back(swa ? cfg.u64({"swa_num_key_value_heads"}).value_or(0)
                                     : cfg.u64({"num_key_value_heads"}).value_or(0));
            }
            const uint64_t n_kv = *bid && *bid >= geom.layers.value_or(0)
                                      ? cfg.u64({"swa_num_key_value_heads"}).value_or(0)
                                      : (kv_arr.empty() ? cfg.u64({"num_key_value_heads"}).value_or(0) : kv_arr[0]);
            const uint64_t q_rows = n_q * hd;
            const uint64_t kv_rows = n_kv * hd;
            const uint64_t v_rows = n_kv * vhd;
            if (!bid || tensor.shape.size() != 2 || hd == 0 || vhd == 0 ||
                tensor.shape[0] != q_rows + kv_rows + v_rows) {
                fail("mimo2 qkv_proj tensor is malformed: " + name);
                return;
            }
            const uint64_t cols = tensor.shape[1];
            std::vector<float> floats = to_floats(tensor);
            auto emit_part = [&](uint64_t begin, uint64_t count, const char* wire_suffix) {
                SourceTensor part_tensor;
                part_tensor.name = name;
                std::vector<float> part(floats.begin() + static_cast<std::ptrdiff_t>(begin * cols),
                                        floats.begin() + static_cast<std::ptrdiff_t>((begin + count) * cols));
                store_floats(part_tensor, part);
                emit_wire(part_tensor, "blk." + std::to_string(*bid) + wire_suffix, {count, cols}, emitted);
            };
            emit_part(0, q_rows, ".attn_q.weight");
            emit_part(q_rows, kv_rows, ".attn_k.weight");
            emit_part(q_rows + kv_rows, v_rows, ".attn_v.weight");
        } else if (spec->id == SpecId::HyV4 && ends_with(name, "mlp.experts.gate_up_proj")) {
            // Pinned split_gate_up: fused stacked [n_exp, 2*moe_inter, hidden].
            split_handled = true;
            auto bid = extract_block_id(name);
            const uint64_t moe_inter = cfg.u64({"moe_intermediate_size"}).value_or(0);
            if (!bid || tensor.shape.size() != 3 || tensor.shape[1] != 2 * moe_inter) {
                fail("hy_v4 gate_up_proj tensor is malformed: " + name);
                return;
            }
            const uint64_t n_exp = tensor.shape[0];
            const uint64_t cols = tensor.shape[2];
            std::vector<float> floats = to_floats(tensor);
            auto emit_half = [&](bool up_part, const char* wire_suffix) {
                std::vector<float> part;
                part.reserve(static_cast<size_t>(n_exp * moe_inter * cols));
                for (uint64_t e = 0; e < n_exp; ++e) {
                    const uint64_t begin = e * 2 * moe_inter + (up_part ? moe_inter : 0);
                    part.insert(part.end(),
                                floats.begin() + static_cast<std::ptrdiff_t>(begin * cols),
                                floats.begin() + static_cast<std::ptrdiff_t>((begin + moe_inter) * cols));
                }
                SourceTensor part_tensor;
                part_tensor.name = name;
                store_floats(part_tensor, part);
                emit_wire(part_tensor, "blk." + std::to_string(*bid) + wire_suffix, {n_exp, moe_inter, cols}, emitted);
            };
            emit_half(false, ".ffn_gate_exps.weight");
            emit_half(true, ".ffn_up_exps.weight");
        } else if (spec->id == SpecId::BailingMoe3 &&
                   (ends_with(name, ".attention.f_proj.weight") || ends_with(name, ".attention.g_proj.weight"))) {
            // Pinned branch-dependent routing: f_proj only on KDA layers;
            // g_proj -> attn_gate (full) or ssm_g_a (linear).
            split_handled = true;
            auto bid = extract_block_id(name);
            if (!bid) { fail("bailingmoe3 f/g proj tensor has an unparseable block id: " + name); return; }
            const uint64_t n_layer = geom.layers.value_or(0);
            const uint64_t group = cfg.u64({"layer_group_size"}).value_or(0);
            const bool full_attn = group != 0 &&
                                   (*bid >= n_layer || (*bid + 1) % group == 0 ||
                                    *bid >= (n_layer / group) * group);
            if (ends_with(name, ".attention.f_proj.weight")) {
                if (full_attn) {
                    fail("unexpected f_proj on full-attention layer " + std::to_string(*bid));
                    return;
                }
                emit_wire(tensor, "blk." + std::to_string(*bid) + ".ssm_f_a.weight", tensor.shape, emitted);
            } else {
                emit_wire(tensor,
                          "blk." + std::to_string(*bid) + (full_attn ? ".attn_gate.weight" : ".ssm_g_a.weight"),
                          tensor.shape, emitted);
            }
        } else if (spec->id == SpecId::BailingMoe3 &&
                   name.find(".attention.kv_b_proj.weight") != std::string::npos) {
            // Pinned split with view (n_head, v+nope, cols) then split [nope, v].
            split_handled = true;
            auto bid = extract_block_id(name);
            const uint64_t n_head = cfg.u64({"num_attention_heads"}).value_or(0);
            const uint64_t v_dim = cfg.u64({"v_head_dim"}).value_or(0);
            const uint64_t nope_dim = cfg.u64({"qk_nope_head_dim"}).value_or(0);
            if (!bid || tensor.shape.size() != 2 || n_head == 0 ||
                tensor.shape[0] != n_head * (v_dim + nope_dim)) {
                fail("bailingmoe3 kv_b_proj tensor is malformed: " + name);
                return;
            }
            const uint64_t cols = tensor.shape[1];
            const uint64_t head_rows = v_dim + nope_dim;
            std::vector<float> floats = to_floats(tensor);
            std::vector<float> k_part;
            std::vector<float> v_part;
            for (uint64_t h = 0; h < n_head; ++h) {
                const uint64_t base = h * head_rows;
                k_part.reserve(k_part.size() + static_cast<size_t>(cols * nope_dim));
                for (uint64_t c = 0; c < cols; ++c) {
                    for (uint64_t r = 0; r < nope_dim; ++r) {
                        k_part.push_back(floats[static_cast<size_t>((base + r) * cols + c)]);
                    }
                }
                v_part.insert(v_part.end(),
                              floats.begin() + static_cast<std::ptrdiff_t>((base + nope_dim) * cols),
                              floats.begin() + static_cast<std::ptrdiff_t>((base + head_rows) * cols));
            }
            SourceTensor k_tensor;
            k_tensor.name = name;
            store_floats(k_tensor, k_part);
            emit_wire(k_tensor, "blk." + std::to_string(*bid) + ".attn_k_b.weight", {n_head, cols, nope_dim}, emitted);
            SourceTensor v_tensor;
            v_tensor.name = name;
            store_floats(v_tensor, v_part);
            emit_wire(v_tensor, "blk." + std::to_string(*bid) + ".attn_v_b.weight", {n_head * v_dim, cols}, emitted);
        } else if (spec->id == SpecId::Llama4 && name.find("gate_up_proj") != std::string::npos) {
            // Pinned: transpose(-1,-2).split(shape[-1]//2, dim=-2) on the fused tensor.
            split_handled = true;
            auto bid = extract_block_id(name);
            if (!bid || tensor.shape.size() != 2) {
                fail("llama4 gate_up_proj tensor is malformed: " + name);
                return;
            }
            const uint64_t rows = tensor.shape[0];
            const uint64_t cols = tensor.shape[1];
            if (cols % 2 != 0) { fail("llama4 gate_up_proj last dim is odd: " + name); return; }
            const uint64_t half = cols / 2;
            std::vector<float> in = to_floats(tensor);
            // transposed [cols, rows]; split dim0 into halves of `half` rows... pinned
            // dim_half = shape[-1]//2 (original last dim); split along dim=-2 of transposed.
            if (half > cols) { fail("llama4 gate_up_proj split out of range: " + name); return; }
            for (int part = 0; part < 2; ++part) {
                std::vector<float> part_vals;
                part_vals.reserve(static_cast<size_t>(half * rows));
                for (uint64_t r = part * half; r < part * half + half; ++r) {
                    for (uint64_t c = 0; c < rows; ++c) {
                        part_vals.push_back(in[static_cast<size_t>(c * cols + r)]);
                    }
                }
                std::string hf_name = replace_all_bytes(name, "gate_up_proj",
                                                        part == 0 ? "gate_proj.weight" : "up_proj.weight");
                std::string part_wire;
                if (!map_with_rules(hf_name, spec->rules, part_wire)) {
                    fail("llama4: unmapped split tensor: " + hf_name);
                    return;
                }
                SourceTensor part_t;
                part_t.name = name;
                store_floats(part_t, part_vals);
                emit_wire(part_t, part_wire, {half, rows}, emitted);
            }
        } else if ((spec->id == SpecId::Qwen3Next || spec->id == SpecId::CloverMoe ||
                    spec->id == SpecId::Qwen35 || spec->id == SpecId::Qwen35Moe) &&
                   name.find("linear_attn.in_proj_qkvz.weight") != std::string::npos) {
            // Pinned _split_qkvz: per-head [q|k|v|z] interleave -> [q|k|v] + [z].
            split_handled = true;
            auto bid = extract_block_id(name);
            const uint64_t head_k = cfg.u64({"linear_key_head_dim"}).value_or(0);
            const uint64_t head_v = cfg.u64({"linear_value_head_dim"}).value_or(0);
            const uint64_t n_k = cfg.u64({"linear_num_key_heads"}).value_or(0);
            const uint64_t n_v = cfg.u64({"linear_num_value_heads"}).value_or(0);
            if (!bid || tensor.shape.size() != 2 || head_k == 0 || head_v == 0 || n_k == 0 ||
                n_k == 0 || n_v % n_k != 0) {
                fail("qwen3next in_proj_qkvz tensor is malformed: " + name);
                return;
            }
            const uint64_t v_per_k = n_v / n_k;
            const uint64_t per_head = 2 * head_k + 2 * v_per_k * head_v;
            const uint64_t cols = tensor.shape[1];
            if (tensor.shape[0] != n_k * per_head) {
                fail("qwen3next in_proj_qkvz row count disagrees with config geometry: " + name);
                return;
            }
            std::vector<float> in = to_floats(tensor);
            std::vector<float> qkv;
            std::vector<float> z;
            auto append_rows = [&](std::vector<float>& dst, const std::vector<float>& src,
                                   uint64_t begin, uint64_t count) {
                dst.insert(dst.end(), src.begin() + static_cast<std::ptrdiff_t>(begin * cols),
                           src.begin() + static_cast<std::ptrdiff_t>((begin + count) * cols));
            };
            for (uint64_t h = 0; h < n_k; ++h) {
                const uint64_t base = h * per_head;
                append_rows(qkv, in, base, head_k);
                append_rows(qkv, in, base + head_k, head_k);
                append_rows(qkv, in, base + 2 * head_k, v_per_k * head_v);
                append_rows(z, in, base + 2 * head_k + v_per_k * head_v, v_per_k * head_v);
            }
            // Qwen35 dense: shared-input merge folds [qkv|z] into one
            // attn_qkv_gate tensor on linear layers (pinned
            // _merge_shared_input after the qkvz split).
            bool qwen35_merged = false;
            if (spec->id == SpecId::Qwen35 && cfg.find("quantization_config") == nullptr) {
                const Json* ltypes = cfg.find("layer_types");
                bool linear = false;
                if (ltypes != nullptr && ltypes->type == Json::Type::Array &&
                    *bid < ltypes->array.size()) {
                    linear = ltypes->array[*bid].type == Json::Type::String &&
                             ltypes->array[*bid].str == "linear_attention";
                } else {
                    const uint64_t interval = cfg.u64({"full_attention_interval"}).value_or(4);
                    linear = interval != 0 && (*bid + 1) % interval != 0 &&
                             *bid < cfg.u64({"num_hidden_layers"}).value_or(0);
                }
                qwen35_merged = linear;
            }
            if (qwen35_merged) {
                std::vector<float> merged = qkv;
                merged.insert(merged.end(), z.begin(), z.end());
                SourceTensor part_t;
                part_t.name = name;
                store_floats(part_t, merged);
                emit_wire(part_t, "blk." + std::to_string(*bid) + ".attn_qkv_gate.weight",
                          {static_cast<uint64_t>(merged.size() / cols), cols}, emitted);
            } else {
                {
                    SourceTensor part_t;
                    part_t.name = name;
                    store_floats(part_t, qkv);
                    emit_wire(part_t, "blk." + std::to_string(*bid) + ".attn_qkv.weight",
                              {static_cast<uint64_t>(qkv.size() / cols), cols}, emitted);
                }
                {
                    SourceTensor part_t;
                    part_t.name = name;
                    store_floats(part_t, z);
                    emit_wire(part_t, "blk." + std::to_string(*bid) + ".attn_gate.weight",
                              {static_cast<uint64_t>(z.size() / cols), cols}, emitted);
                }
            }
        } else if (spec->id == SpecId::Metis16 && ends_with(name, ".moe.shared_expert.gate_up.weight")) {
            split_handled = true;
            auto bid = extract_block_id(name);
            if (!bid || tensor.shape.size() != 2 || tensor.shape[0] % 2 != 0) {
                fail("metis16 shared gate_up tensor is malformed: " + name);
                return;
            }
            const uint64_t half = tensor.shape[0] / 2;
            const uint64_t cols = tensor.shape[1];
            std::vector<float> floats = to_floats(tensor);
            auto emit_half = [&](bool up_part, const char* wire_suffix) {
                SourceTensor part_t;
                part_t.name = name;
                std::vector<float> part(floats.begin() + static_cast<std::ptrdiff_t>((up_part ? half : 0) * cols),
                                        floats.begin() + static_cast<std::ptrdiff_t>((up_part ? half + half : half) * cols));
                store_floats(part_t, part);
                emit_wire(part_t, "blk." + std::to_string(*bid) + wire_suffix, {half, cols}, emitted);
            };
            emit_half(false, ".ffn_gate_shexp.weight");
            emit_half(true, ".ffn_up_shexp.weight");
        } else if (spec->id == SpecId::GraniteSwitch &&
                   (name.find("self_attn.qkv_proj") != std::string::npos ||
                    name.find("self_attn.o_proj") != std::string::npos ||
                    name.find("shared_mlp.input_linear") != std::string::npos ||
                    name.find("shared_mlp.output_linear") != std::string::npos)) {
            // Pinned GraniteSwitchModel.modify_tensors (loud on unexpected).
            split_handled = true;
            auto bid = extract_block_id(name);
            if (!bid) { fail("graniteswitch: tensor has an unparseable block id: " + name); return; }
            const uint64_t n_head = cfg.u64({"num_attention_heads"}).value_or(0);
            const uint64_t n_kv = cfg.u64({"num_key_value_heads"}).value_or(0);
            const uint64_t head_dim = cfg.u64({"projection_head_dim", "head_dim"}).value_or(
                n_head != 0 ? geom.hidden.value_or(0) / n_head : 0);
            const uint64_t q_size = n_head * head_dim;
            const uint64_t kv_size = n_kv * head_dim;
            auto lora_a = [&](const std::vector<float>& in, const std::vector<uint64_t>& shape,
                              std::vector<float>& out, std::vector<uint64_t>& out_shape) -> bool {
                if (shape.size() != 4 || shape[1] != 1) return false;
                const uint64_t n_ad = shape[0];
                const uint64_t rank = shape[2];
                const uint64_t cols = shape[3];
                out.assign(static_cast<size_t>((n_ad + 1) * rank * cols), 0.0f);
                std::copy(in.begin(), in.end(), out.begin() + static_cast<std::ptrdiff_t>(rank * cols));
                out_shape = {n_ad + 1, rank, cols};
                return true;
            };
            auto lora_b = [&](const std::vector<float>& in, const std::vector<uint64_t>& shape,
                              std::vector<float>& out, std::vector<uint64_t>& out_shape,
                              std::optional<uint64_t> permute_heads) -> bool {
                if (shape.size() != 4 || shape[1] != 1) return false;
                const uint64_t n_ad = shape[0];
                const uint64_t rows = shape[2];
                const uint64_t rank = shape[3];
                std::vector<float> squeezed(in.size());
                std::copy(in.begin(), in.end(), squeezed.begin());
                if (permute_heads) {
                    std::vector<float> permuted(squeezed.size());
                    for (uint64_t a = 0; a < n_ad; ++a) {
                        std::vector<float> slice(squeezed.begin() + static_cast<std::ptrdiff_t>(a * rows * rank),
                                                 squeezed.begin() + static_cast<std::ptrdiff_t>((a + 1) * rows * rank));
                        if (!permute_attention_rows(slice, rows, rank, *permute_heads)) return false;
                        std::copy(slice.begin(), slice.end(),
                                  permuted.begin() + static_cast<std::ptrdiff_t>(a * rows * rank));
                    }
                    squeezed = std::move(permuted);
                }
                out.assign(static_cast<size_t>((n_ad + 1) * rows * rank), 0.0f);
                std::copy(squeezed.begin(), squeezed.end(), out.begin() + static_cast<std::ptrdiff_t>(rows * rank));
                out_shape = {n_ad + 1, rows, rank};
                return true;
            };
            const std::string blk = "blk." + std::to_string(*bid);
            auto emit_part = [&](const std::string& wire_name, const std::vector<float>& values,
                                 const std::vector<uint64_t>& shape) {
                SourceTensor part_t;
                part_t.name = name;
                store_floats(part_t, values);
                emit_wire(part_t, wire_name, shape, emitted);
            };
            if (name.find("self_attn.qkv_proj") != std::string::npos) {
                if (ends_with(name, "base_layer.weight")) {
                    if (tensor.shape.size() != 2 || tensor.shape[0] != q_size + 2 * kv_size) {
                        fail("graniteswitch: qkv base tensor is malformed: " + name);
                        return;
                    }
                    const uint64_t cols = tensor.shape[1];
                    std::vector<float> floats = to_floats(tensor);
                    std::vector<float> q_part(floats.begin(), floats.begin() + static_cast<std::ptrdiff_t>(q_size * cols));
                    std::vector<float> k_part(floats.begin() + static_cast<std::ptrdiff_t>(q_size * cols),
                                              floats.begin() + static_cast<std::ptrdiff_t>((q_size + kv_size) * cols));
                    if (!permute_attention_rows(q_part, q_size, cols, n_head) ||
                        !permute_attention_rows(k_part, kv_size, cols, n_kv)) {
                        fail("graniteswitch: qkv permute failed for tensor: " + name);
                        return;
                    }
                    std::vector<float> fused;
                    fused.insert(fused.end(), q_part.begin(), q_part.end());
                    fused.insert(fused.end(), k_part.begin(), k_part.end());
                    fused.insert(fused.end(), floats.begin() + static_cast<std::ptrdiff_t>((q_size + kv_size) * cols), floats.end());
                    emit_part(blk + ".attn_qkv.weight", fused, {(q_size + 2 * kv_size), cols});
                } else if (name.find("lora_A_slices.") != std::string::npos) {
                    const size_t pos = name.rfind('.');
                    const uint64_t slot = static_cast<uint64_t>(std::stoull(name.substr(pos + 1)));
                    const char* suffix = slot == 0 ? ".attn_q.lora_a" : slot == 1 ? ".attn_k.lora_a" : ".attn_v.lora_a";
                    if (slot > 2) { fail("graniteswitch: unexpected qkv lora_A slice: " + name); return; }
                    std::vector<float> out;
                    std::vector<uint64_t> shape;
                    if (!lora_a(to_floats(tensor), tensor.shape, out, shape)) {
                        fail("graniteswitch: lora_A tensor is malformed: " + name);
                        return;
                    }
                    emit_part(blk + suffix + ".weight", out, shape);
                } else if (name.find("lora_B_slices.") != std::string::npos) {
                    const size_t pos = name.rfind('.');
                    const uint64_t slot = static_cast<uint64_t>(std::stoull(name.substr(pos + 1)));
                    if (slot > 2) { fail("graniteswitch: unexpected qkv lora_B slice: " + name); return; }
                    const char* suffix = slot == 0 ? ".attn_q.lora_b" : slot == 1 ? ".attn_k.lora_b" : ".attn_v.lora_b";
                    const std::optional<uint64_t> ph = slot == 0 ? std::optional<uint64_t>(n_head)
                                                       : slot == 1 ? std::optional<uint64_t>(n_kv)
                                                                   : std::nullopt;
                    std::vector<float> out;
                    std::vector<uint64_t> shape;
                    if (!lora_b(to_floats(tensor), tensor.shape, out, shape, ph)) {
                        fail("graniteswitch: lora_B tensor is malformed: " + name);
                        return;
                    }
                    emit_part(blk + suffix + ".weight", out, shape);
                } else {
                    fail("Unexpected qkv_proj tensor: " + name);
                    return;
                }
            } else if (name.find("self_attn.o_proj") != std::string::npos) {
                if (ends_with(name, "base_layer.weight")) {
                    emit_part(blk + ".attn_output.weight", to_floats(tensor), tensor.shape);
                } else if (ends_with(name, "lora_A")) {
                    std::vector<float> out;
                    std::vector<uint64_t> shape;
                    if (!lora_a(to_floats(tensor), tensor.shape, out, shape)) { fail("graniteswitch: lora_A tensor is malformed: " + name); return; }
                    emit_part(blk + ".attn_output.lora_a.weight", out, shape);
                } else if (name.find("lora_B") != std::string::npos) {
                    std::vector<float> out;
                    std::vector<uint64_t> shape;
                    if (!lora_b(to_floats(tensor), tensor.shape, out, shape, std::nullopt)) { fail("graniteswitch: lora_B tensor is malformed: " + name); return; }
                    emit_part(blk + ".attn_output.lora_b.weight", out, shape);
                } else {
                    fail("Unexpected o_proj tensor: " + name);
                    return;
                }
            } else if (name.find("shared_mlp.input_linear") != std::string::npos) {
                const uint64_t ffn = cfg.u64({"shared_intermediate_size"}).value_or(0);
                if (ends_with(name, "base_layer.weight")) {
                    if (tensor.shape.size() != 2 || tensor.shape[0] != 2 * ffn) {
                        fail("graniteswitch: shared input_linear tensor is malformed: " + name);
                        return;
                    }
                    const uint64_t cols = tensor.shape[1];
                    std::vector<float> floats = to_floats(tensor);
                    std::vector<float> gate(floats.begin(), floats.begin() + static_cast<std::ptrdiff_t>(ffn * cols));
                    std::vector<float> up(floats.begin() + static_cast<std::ptrdiff_t>(ffn * cols), floats.end());
                    emit_part(blk + ".ffn_gate.weight", gate, {ffn, cols});
                    emit_part(blk + ".ffn_up.weight", up, {ffn, cols});
                } else if (name.find("lora_A_slices.") != std::string::npos) {
                    const size_t pos = name.rfind('.');
                    const uint64_t slot = static_cast<uint64_t>(std::stoull(name.substr(pos + 1)));
                    if (slot > 1) { fail("graniteswitch: unexpected shared_mlp lora_A slice: " + name); return; }
                    std::vector<float> out;
                    std::vector<uint64_t> shape;
                    if (!lora_a(to_floats(tensor), tensor.shape, out, shape)) { fail("graniteswitch: lora_A tensor is malformed: " + name); return; }
                    emit_part(blk + (slot == 0 ? ".ffn_gate.lora_a.weight" : ".ffn_up.lora_a.weight"), out, shape);
                } else if (name.find("lora_B_slices.") != std::string::npos) {
                    const size_t pos = name.rfind('.');
                    const uint64_t slot = static_cast<uint64_t>(std::stoull(name.substr(pos + 1)));
                    if (slot > 1) { fail("graniteswitch: unexpected shared_mlp lora_B slice: " + name); return; }
                    std::vector<float> out;
                    std::vector<uint64_t> shape;
                    if (!lora_b(to_floats(tensor), tensor.shape, out, shape, std::nullopt)) { fail("graniteswitch: lora_B tensor is malformed: " + name); return; }
                    emit_part(blk + (slot == 0 ? ".ffn_gate.lora_b.weight" : ".ffn_up.lora_b.weight"), out, shape);
                } else {
                    fail("Unexpected shared_mlp.input_linear tensor: " + name);
                    return;
                }
            } else if (name.find("shared_mlp.output_linear") != std::string::npos) {
                if (ends_with(name, "base_layer.weight")) {
                    emit_part(blk + ".ffn_down.weight", to_floats(tensor), tensor.shape);
                } else if (ends_with(name, "lora_A")) {
                    std::vector<float> out;
                    std::vector<uint64_t> shape;
                    if (!lora_a(to_floats(tensor), tensor.shape, out, shape)) { fail("graniteswitch: lora_A tensor is malformed: " + name); return; }
                    emit_part(blk + ".ffn_down.lora_a.weight", out, shape);
                } else if (name.find("lora_B") != std::string::npos) {
                    std::vector<float> out;
                    std::vector<uint64_t> shape;
                    if (!lora_b(to_floats(tensor), tensor.shape, out, shape, std::nullopt)) { fail("graniteswitch: lora_B tensor is malformed: " + name); return; }
                    emit_part(blk + ".ffn_down.lora_b.weight", out, shape);
                } else {
                    fail("Unexpected shared_mlp.output_linear tensor: " + name);
                    return;
                }
            }
        } else if ((spec->id == SpecId::Afmoe || spec->id == SpecId::Kolibri1) &&
                   ends_with(name, ".expert_bias")) {
            // Pinned AfmoeModel.filter_tensors appends ".bias" before mapping.
            split_handled = true;
            auto bid = extract_block_id(name);
            if (!bid) { fail("expert_bias tensor has an unparseable block id: " + name); return; }
            emit_wire(tensor, "blk." + std::to_string(*bid) + ".exp_probs_b.bias", tensor.shape, emitted);
        } else if (spec->id == SpecId::GptOss && name.find("gate_up_proj_bias") != std::string::npos) {
            // Pinned split of fused gate_up bias along the last dim.
            split_handled = true;
            if (tensor.shape.empty()) { fail("gpt-oss: gate_up_proj_bias tensor is malformed: " + name); return; }
            const uint64_t last = tensor.shape.back();
            if (last % 2 != 0) { fail("gpt-oss: gate_up_proj_bias last dim is odd: " + name); return; }
            uint64_t rows = 1;
            for (size_t i = 0; i + 1 < tensor.shape.size(); ++i) rows *= tensor.shape[i];
            const std::vector<float> in = to_floats(tensor);
            for (int parity = 0; parity < 2; ++parity) {
                std::vector<float> part;
                part.reserve(static_cast<size_t>(rows * (last / 2)));
                for (uint64_t r = 0; r < rows; ++r) {
                    for (uint64_t k = static_cast<uint64_t>(parity); k < last; k += 2) {
                        part.push_back(in[static_cast<size_t>(r * last + k)]);
                    }
                }
                std::string hf_name = replace_all_bytes(name, "gate_up_proj_bias",
                                                        parity == 0 ? "gate_proj.bias" : "up_proj.bias");
                std::string part_wire;
                if (!map_with_rules(hf_name, spec->rules, part_wire)) {
                    fail("gpt-oss: unmapped split bias tensor: " + hf_name);
                    return;
                }
                SourceTensor part_t;
                part_t.name = name;
                store_floats(part_t, part);
                std::vector<uint64_t> part_shape = tensor.shape;
                part_shape.back() = last / 2;
                emit_wire(part_t, part_wire, part_shape, emitted);
            }
        } else if (spec->id == SpecId::GptOss && name.find("gate_up_proj") != std::string::npos &&
                   name.find("_blocks") == std::string::npos && name.find("_scales") == std::string::npos) {
            // Dense (non-MXFP4) gate_up: transpose last two dims, split dim 1.
            split_handled = true;
            if (tensor.shape.size() != 3) { fail("gpt-oss: dense gate_up_proj tensor is malformed: " + name); return; }
            const uint64_t a = tensor.shape[0], b = tensor.shape[1], c = tensor.shape[2];
            const std::vector<float> in = to_floats(tensor);
            std::vector<float> transposed(in.size());
            for (uint64_t x = 0; x < a; ++x) {
                for (uint64_t i = 0; i < c; ++i) {
                    for (uint64_t j = 0; j < b; ++j) {
                        transposed[static_cast<size_t>((x * c + i) * b + j)] =
                            in[static_cast<size_t>((x * b + j) * c + i)];
                    }
                }
            }
            if (c % 2 != 0) { fail("gpt-oss: dense gate_up_proj middle dim is odd: " + name); return; }
            for (int parity = 0; parity < 2; ++parity) {
                std::vector<float> part;
                part.reserve(static_cast<size_t>(a * (c / 2) * b));
                for (uint64_t x = 0; x < a; ++x) {
                    for (uint64_t j = static_cast<uint64_t>(parity); j < c; j += 2) {
                        const uint64_t base = (x * c + j) * b;
                        part.insert(part.end(), transposed.begin() + static_cast<std::ptrdiff_t>(base),
                                    transposed.begin() + static_cast<std::ptrdiff_t>(base + b));
                    }
                }
                std::string hf_name = replace_all_bytes(name, "gate_up_proj", parity == 0 ? "gate_proj" : "up_proj");
                if (!ends_with(hf_name, ".weight")) hf_name += ".weight";
                std::string part_wire;
                if (!map_with_rules(hf_name, spec->rules, part_wire)) {
                    fail("gpt-oss: unmapped dense split tensor: " + hf_name);
                    return;
                }
                SourceTensor part_t;
                part_t.name = name;
                store_floats(part_t, part);
                emit_wire(part_t, part_wire, {a, c / 2, b}, emitted);
            }
        }
        if (split_handled) continue;

        std::string wire_name;
        if (!map_with_rules(name, spec->rules, wire_name)) {
            report.unmapped_tensors.push_back(name);
            continue;
        }
        // Xing4_0 mHC tensors are emitted via format_tensor_name (default
        // .weight suffix) in pinned code.
        if (spec->id == SpecId::Xing40 && wire_name.find(".hc_") != std::string::npos &&
            !ends_with(wire_name, ".weight") && !ends_with(wire_name, ".bias")) {
            wire_name += ".weight";
        }

        // Laguna: cross-check the attention gate width against the declared
        // gate type (pinned _attn_gate_types + modify_tensors guard).
        if (spec->id == SpecId::Laguna &&
            name.find(".self_attn.g_proj.") != std::string::npos && ends_with(name, ".weight")) {
            auto bid = extract_block_id(name);
            std::vector<std::string> gate_types;
            std::string gate_error;
            auto normalize_gate = [&gate_error](const std::string& raw) -> std::string {
                std::string value = raw;
                for (char& c : value) if (c == '-') c = '_';
                if (value == "per_element" || value == "per_head") return value;
                gate_error = "laguna: unrecognised attention gate type '" + raw + "'";
                return "";
            };
            const Json* gating = cfg.find("gating");
            const Json* gating_types = cfg.find("gating_types");
            const uint64_t lag_layers = geom.layers.value_or(0);
            if (gating_types != nullptr && gating_types->type == Json::Type::Array && !gating_types->array.empty()) {
                if (gating_types->array.size() != lag_layers) gate_error = "laguna gating_types length != num_hidden_layers";
                for (const Json& item : gating_types->array) {
                    gate_types.push_back(item.type == Json::Type::String ? normalize_gate(item.str) : "");
                    if (item.type != Json::Type::String) gate_error = "laguna gating_types entry is not a string";
                }
            } else if (gating != nullptr && gating->type == Json::Type::String) {
                gate_types.assign(static_cast<size_t>(lag_layers), normalize_gate(gating->str));
            } else if (gating != nullptr && gating->type == Json::Type::Bool && gating->boolean) {
                gate_types.assign(static_cast<size_t>(lag_layers), "per_head");
            } else {
                gate_error = "laguna: cannot determine attention gate type";
            }
            bool any_per_element = false;
            for (const std::string& t : gate_types) any_per_element = any_per_element || t == "per_element";
            if (gate_error.empty() && any_per_element &&
                !(gating != nullptr && gating->type == Json::Type::String && normalize_gate(gating->str) == "per_element")) {
                gate_error = "laguna config declares a per-element attention gate without gating=\"per-element\"";
            }
            if (!gate_error.empty()) { fail(gate_error); return; }
            if (!bid || *bid >= gate_types.size() || tensor.shape.empty()) {
                fail("laguna g_proj tensor is malformed: " + name);
                return;
            }
            uint64_t layer_heads = heads;
            if (const Json* arr = cfg.find("num_attention_heads_per_layer");
                arr != nullptr && arr->type == Json::Type::Array && *bid < arr->array.size()) {
                if (auto n = json_u64(&arr->array[static_cast<size_t>(*bid)])) layer_heads = *n;
            }
            const uint64_t expected = gate_types[static_cast<size_t>(*bid)] == "per_element"
                                          ? layer_heads * geom.head_dim.value_or(0)
                                          : layer_heads;
            if (tensor.shape[0] != expected) {
                fail("laguna layer " + std::to_string(*bid) + ": g_proj output width " +
                     std::to_string(tensor.shape[0]) + " contradicts the declared " +
                     gate_types[static_cast<size_t>(*bid)] + " gate (expected " +
                     std::to_string(expected) + "): " + name);
                return;
            }
        }

        // Spark2_5: attention gate width must equal the head count (pinned
        // Spark2_5Model.modify_tensors guard).
        if (spec->id == SpecId::Spark2_5 &&
            name.find(".self_attn.g_proj.") != std::string::npos && ends_with(name, ".weight")) {
            if (tensor.shape.empty() || tensor.shape[0] != heads) {
                fail("spark2_5 attention gate width != num_attention_heads: " + name);
                return;
            }
        }

        // --- pinned per-class value transforms ---
        const bool is_qk_weight_or_bias =
            name.find("q_proj") != std::string::npos || name.find("k_proj") != std::string::npos;
        if (spec->id == SpecId::MuseSpark) {
            // Pinned MuseSparkModel.modify_tensors value transforms:
            // offset (delta-around-one) block norms += 1; Q/K unpermute
            // for rope; router weight scaled by output_multiplier.
            static constexpr const char* kOffsetSuffixes[] = {
                "input_layernorm.weight",
                "pre_feedforward_layernorm.weight",
                "post_feedforward_layernorm.weight",
                "pre_expert_norm.weight",
                "post_expert_norm.weight",
            };
            bool offset_norm = false;
            for (const char* suffix : kOffsetSuffixes) {
                if (ends_with(name, suffix)) { offset_norm = true; break; }
            }
            if (offset_norm) {
                std::vector<float> floats = to_floats(tensor);
                for (float& value : floats) value += 1.0f;
                store_floats(tensor, floats);
            } else if (is_qk_weight_or_bias &&
                       (ends_with(name, ".weight") || ends_with(name, ".bias"))) {
                const bool is_q = name.find("q_proj") != std::string::npos;
                const uint64_t rows = tensor.shape[0];
                const uint64_t cols = tensor.shape.size() > 1 ? tensor.shape[1] : 1;
                if (tensor.shape.size() > 2) { fail("q/k tensor has rank > 2: " + name); return; }
                const uint64_t n_head = is_q ? heads : kv;
                std::vector<float> floats = to_floats(tensor);
                if (!unpermute_attention_rows(floats, rows, cols, n_head)) {
                    fail("muse-spark q/k unpermute failed for tensor: " + name);
                    return;
                }
                store_floats(tensor, floats);
            } else if (ends_with(name, ".mlp.gate.weight")) {
                if (auto mult = cfg.f64({"output_multiplier"}); mult && *mult != 0.0) {
                    std::vector<float> floats = to_floats(tensor);
                    for (float& value : floats) value = static_cast<float>(value * *mult);
                    store_floats(tensor, floats);
                }
            }
        }
        if (spec->permute_qk && is_qk_weight_or_bias && !tensor.shape.empty()) {
            const bool is_q = name.find("q_proj") != std::string::npos;
            const uint64_t rows = tensor.shape[0];
            const uint64_t cols = tensor.shape.size() > 1 ? tensor.shape[1] : 1;
            if (tensor.shape.size() > 2) { fail("q/k tensor has rank > 2: " + name); return; }
            uint64_t n_head = heads;
            if (!is_q) {
                if (spec->permute_qk_eff) {
                    n_head = (kv != heads && kv != 0) ? heads / kv : heads;
                } else {
                    n_head = kv;
                }
            }
            std::vector<float> floats = to_floats(tensor);
            if (!permute_attention_rows(floats, rows, cols, n_head)) {
                fail("q/k permutation failed for tensor: " + name);
                return;
            }
            store_floats(tensor, floats);
        } else if (spec->norm_plus_one && ends_with(name, "norm.weight")) {
            std::vector<float> floats = to_floats(tensor);
            for (float& value : floats) value += 1.0f;
            store_floats(tensor, floats);
        } else if (spec->weight_quant && ends_with(name, ".weight") &&
                   (wire_name.find("attn_q") != std::string::npos || wire_name.find("attn_k") != std::string::npos ||
                    wire_name.find("attn_v") != std::string::npos || wire_name.find("attn_output") != std::string::npos ||
                    wire_name.find("ffn_gate") != std::string::npos || wire_name.find("ffn_down") != std::string::npos ||
                    wire_name.find("ffn_up") != std::string::npos)) {
            std::vector<float> floats = to_floats(tensor);
            double scale = 0.0;
            for (float value : floats) scale += std::abs(static_cast<double>(value));
            if (!floats.empty()) scale /= static_cast<double>(floats.size());
            scale = std::max(scale, 1e-5);
            const double iscale = 1.0 / scale;
            for (float& value : floats) {
                double quantized = std::round(std::clamp(static_cast<double>(value) * iscale, -1.0, 1.0)) / iscale;
                value = static_cast<float>(quantized);
            }
            store_floats(tensor, floats);
        }

        // GptOss non-MXFP4 (dense) expert paths + bias splits (pinned
        // GptOssModel.modify_tensors).
        if (spec->id == SpecId::GptOss) {
            auto transpose_last2 = [&](SourceTensor& t) -> bool {
                if (t.shape.size() != 3) return false;
                const uint64_t a = t.shape[0], b = t.shape[1], c = t.shape[2];
                std::vector<float> in = to_floats(t);
                std::vector<float> out(in.size());
                for (uint64_t x = 0; x < a; ++x) {
                    for (uint64_t i = 0; i < c; ++i) {
                        for (uint64_t j = 0; j < b; ++j) {
                            out[static_cast<size_t>((x * c + i) * b + j)] =
                                in[static_cast<size_t>((x * b + j) * c + i)];
                        }
                    }
                }
                store_floats(t, out);
                t.shape = {a, c, b};
                return true;
            };
            if (name.find("down_proj") != std::string::npos &&
                name.find("_blocks") == std::string::npos && name.find("_scales") == std::string::npos &&
                !ends_with(name, ".bias")) {
                if (!transpose_last2(tensor)) { fail("gpt-oss: dense down_proj tensor is malformed: " + name); return; }
                if (!ends_with(tensor.name, ".weight") && !ends_with(tensor.name, ".bias")) tensor.name += ".weight";
                if (!ends_with(wire_name, ".weight") && !ends_with(wire_name, ".bias")) wire_name += ".weight";
                // fall through to normal mapping/emission with transposed shape
            }
        }

        // Ergo stored-transpose projections (pinned modify_tensors):
        // gate_kernel/shared_* are [in,out] -> transpose(0,1); BF16 experts
        // are [n_expert,in,out] -> transpose(1,2).
        if (spec->id == SpecId::Ergo && tensor.shape.size() == 2 &&
            (ends_with(name, "feed_forward.gate_kernel.weight") ||
             ends_with(name, "feed_forward.shared_up_proj.weight") ||
             ends_with(name, "feed_forward.shared_down_proj.weight"))) {
            std::vector<float> in = to_floats(tensor);
            std::vector<float> out = transpose_floats(in, tensor.shape[0], tensor.shape[1]);
            store_floats(tensor, out);
            std::swap(tensor.shape[0], tensor.shape[1]);
        } else if (spec->id == SpecId::Ergo && tensor.shape.size() == 3 &&
                   (ends_with(name, "feed_forward.up_proj.weight") ||
                    ends_with(name, "feed_forward.down_proj.weight"))) {
            const uint64_t a = tensor.shape[0], b = tensor.shape[1], c = tensor.shape[2];
            std::vector<float> in = to_floats(tensor);
            std::vector<float> out(in.size());
            for (uint64_t x = 0; x < a; ++x) {
                for (uint64_t i = 0; i < c; ++i) {
                    for (uint64_t j = 0; j < b; ++j) {
                        out[static_cast<size_t>((x * c + i) * b + j)] =
                            in[static_cast<size_t>((x * b + j) * c + i)];
                    }
                }
            }
            store_floats(tensor, out);
            tensor.shape = {a, c, b};
        }

        // Mamba/Mamba2 pinned transforms.
        if (spec->id == SpecId::Mamba || spec->id == SpecId::Mamba2 || spec->id == SpecId::FalconH1) {
            if (ends_with(name, ".A_log")) {
                std::vector<float> floats = to_floats(tensor);
                for (float& v : floats) v = -std::exp(static_cast<double>(v));
                store_floats(tensor, floats);
            }
            const bool is_conv = wire_name.find("ssm_conv1d") != std::string::npos;
            if (is_conv && tensor.shape.size() > 1) {
                std::vector<uint64_t> squeezed;
                for (uint64_t d : tensor.shape) if (d != 1) squeezed.push_back(d);
                if (!squeezed.empty()) tensor.shape = squeezed;
            }
            if (spec->id == SpecId::Mamba2 || spec->id == SpecId::FalconH1) {
                const bool is_ad = wire_name.find(".ssm_a") != std::string::npos ||
                                   wire_name.find(".ssm_d") != std::string::npos;
                if (is_ad) {
                    tensor.shape.push_back(1);
                }
                if (wire_name.find(".ssm_norm") != std::string::npos) {
                    const uint64_t d_model = cfg.u64({"hidden_size", "d_model", "dim"}).value_or(hidden);
                    const uint64_t expand = cfg.u64({"mamba_expand", "expand"}).value_or(2);
                    uint64_t d_inner = cfg.u64({"mamba_d_ssm", "intermediate_size", "d_inner"})
                                           .value_or(expand * d_model);
                    if (spec->id == SpecId::FalconH1) {
                        if (const Json* sub = cfg.find("mamba")) {
                            if (auto v = obj_u64(sub, {"d_ssm"})) d_inner = *v;
                        }
                        if (auto v = cfg.u64({"mamba_d_ssm"})) d_inner = *v;
                    }
                    const uint64_t n_group = cfg.u64({"n_groups", "mamba_n_groups"}).value_or(1);
                    if (n_group == 0 || d_inner % n_group != 0) {
                        fail("mamba2: ssm norm reshape geometry disagrees with config: " + name);
                        return;
                    }
                    tensor.shape = {n_group, d_inner / n_group};
                }
            }
        }
        // Step35: squeeze fused gate tensors (pinned modify_tensors).
        if (spec->id == SpecId::Step35 &&
            (ends_with(name, ".self_attn.g_proj.weight") || name.find(".moe.gate") != std::string::npos ||
             name.find(".moe.up_proj") != std::string::npos || name.find(".moe.gate_proj") != std::string::npos ||
             name.find(".moe.down_proj") != std::string::npos) && tensor.shape.size() > 1) {
            std::vector<uint64_t> squeezed;
            for (uint64_t d : tensor.shape) if (d != 1) squeezed.push_back(d);
            if (!squeezed.empty()) tensor.shape = squeezed;
        }
        // FalconH1 multiplier scaling (pinned FalconH1Model.modify_tensors,
        // applied after the Mamba2/Llama transforms).
        if (spec->id == SpecId::FalconH1) {
            auto mh_f64 = [&cfg](const char* key) -> std::optional<double> {
                if (auto v = cfg.f64({key})) return v;
                const std::string pk = std::string("mamba_") + key;
                return cfg.f64({pk.c_str()});
            };
            auto mh_f64_arr = [&cfg](const char* key) -> std::vector<double> {
                const Json* arr = cfg.find(key);
                if (arr == nullptr || arr->type != Json::Type::Array) {
                    const std::string pk = std::string("mamba_") + key;
                    arr = cfg.find(pk);
                }
                std::vector<double> out;
                if (arr == nullptr || arr->type != Json::Type::Array) return out;
                for (const Json& item : arr->array) {
                    auto v = json_f64(&item);
                    if (!v) return {};
                    out.push_back(*v);
                }
                return out;
            };
            std::optional<double> scale;
            if (name.find("mlp.down_proj") != std::string::npos) {
                const auto m = mh_f64_arr("mlp_multipliers");
                if (m.size() >= 2) scale = m[1];
            } else if (name.find("mlp.gate_proj") != std::string::npos) {
                const auto m = mh_f64_arr("mlp_multipliers");
                if (!m.empty()) scale = m[0];
            } else if (ends_with(name, "k_proj.weight")) {
                auto a = mh_f64("key_multiplier");
                auto b = mh_f64("attention_in_multiplier");
                if (a && b) scale = *a * *b;
            } else if (ends_with(name, "q_proj.weight") || ends_with(name, "v_proj.weight")) {
                scale = mh_f64("attention_in_multiplier");
            } else if (ends_with(name, "o_proj.weight")) {
                scale = mh_f64("attention_out_multiplier");
            } else if (ends_with(name, "mamba.out_proj.weight")) {
                scale = mh_f64("ssm_out_multiplier");
            } else if (ends_with(name, "mamba.in_proj.weight")) {
                scale = mh_f64("ssm_in_multiplier");
            } else if (name.find("lm_head") != std::string::npos) {
                scale = mh_f64("lm_head_multiplier");
            } else if (name.find("embed_tokens") != std::string::npos) {
                scale = mh_f64("embedding_multiplier");
            }
            if (scale) {
                std::vector<float> floats = to_floats(tensor);
                for (float& v : floats) v = static_cast<float>(static_cast<double>(v) * *scale);
                store_floats(tensor, floats);
            }
            if (ends_with(name, "mamba.in_proj.weight")) {
                const auto mults = mh_f64_arr("ssm_multipliers");
                uint64_t d_ssm = cfg.u64({"mamba_d_ssm"}).value_or(0);
                if (d_ssm == 0) {
                    if (const Json* sub = cfg.find("mamba")) d_ssm = obj_u64(sub, {"d_ssm"}).value_or(0);
                }
                const uint64_t n_groups = cfg.u64({"mamba_n_groups", "n_groups"}).value_or(0);
                const uint64_t d_state = cfg.u64({"mamba_d_state", "state_size"}).value_or(0);
                if (mults.size() >= 5 && d_ssm != 0 && tensor.shape.size() == 2 && tensor.shape[0] >= 2 * d_ssm) {
                    const uint64_t gts = n_groups * d_state;
                    uint64_t row0 = 0;
                    std::vector<float> floats = to_floats(tensor);
                    const uint64_t cols = tensor.shape[1];
                    const uint64_t bands[5][2] = {{0, d_ssm}, {d_ssm, 2 * d_ssm},
                                                  {2 * d_ssm, 2 * d_ssm + gts},
                                                  {2 * d_ssm + gts, 2 * d_ssm + 2 * gts},
                                                  {2 * d_ssm + 2 * gts, UINT64_MAX}};
                    for (int b = 0; b < 5; ++b) {
                        const uint64_t r_end = bands[b][1] == UINT64_MAX ? tensor.shape[0] : bands[b][1];
                        for (uint64_t r = bands[b][0]; r < r_end && r < tensor.shape[0]; ++r) {
                            for (uint64_t c = 0; c < cols; ++c) {
                                float& v = floats[static_cast<size_t>(r * cols + c)];
                                v = static_cast<float>(static_cast<double>(v) * mults[static_cast<size_t>(b)]);
                            }
                        }
                        (void)row0;
                    }
                    store_floats(tensor, floats);
                }
            }
        }

        // Glm4 (pinned): M-RoPE Neox ordering when mrope_section is set
        // (normal_to_neox on q/k weight+bias, partial-rotary aware).
        if (spec->id == SpecId::Glm4 && cfg.rope_obj() != nullptr &&
            cfg.rope_obj()->find("mrope_section") != nullptr &&
            (ends_with(name, "q_proj.weight") || ends_with(name, "q_proj.bias") ||
             ends_with(name, "k_proj.weight") || ends_with(name, "k_proj.bias"))) {
            const bool is_q = ends_with(name, "q_proj.weight") || ends_with(name, "q_proj.bias");
            const uint64_t n_heads_cfg = geom.heads.value_or(0);
            const uint64_t n_kv_cfg = kv;
            const uint64_t head_dim = geom.head_dim.value_or(0);
            const double partial = cfg.rope_f64({"partial_rotary_factor"}).value_or(0.5);
            const uint64_t rotary_dim = static_cast<uint64_t>(static_cast<double>(head_dim) * partial);
            if (head_dim == 0 || rotary_dim % 2 != 0) {
                fail("glm4: mrope neox permute requires even rotary dim: " + name);
                return;
            }
            const uint64_t eff_heads = is_q ? n_heads_cfg : n_kv_cfg;
            const uint64_t rows = tensor.shape.empty() ? 0 : tensor.shape[0];
            const uint64_t cols = tensor.shape.size() > 1 ? tensor.shape[1] : 1;
            if (eff_heads == 0 || rows != eff_heads * head_dim) {
                fail("glm4: mrope neox tensor geometry disagrees with config: " + name);
                return;
            }
            std::vector<float> in = to_floats(tensor);
            std::vector<float> out(in.size());
            for (uint64_t h = 0; h < eff_heads; ++h) {
                for (uint64_t r = 0; r < head_dim; ++r) {
                    uint64_t src_r = r;
                    if (r < rotary_dim) src_r = (r % 2 == 0) ? (r / 2) : (rotary_dim / 2 + r / 2);
                    std::copy(in.begin() + static_cast<std::ptrdiff_t>((h * head_dim + src_r) * cols),
                              in.begin() + static_cast<std::ptrdiff_t>((h * head_dim + src_r + 1) * cols),
                              out.begin() + static_cast<std::ptrdiff_t>((h * head_dim + r) * cols));
                }
            }
            store_floats(tensor, out);
        }

        // Plamo (pinned modify_tensors): norm shifts, renames, conv squeeze;
        // Plamo v1 GQA q/output shuffles (hardcoded 5120 shapes, loud).
        if (spec->id == SpecId::Plamo2 || spec->id == SpecId::Plamo3) {
            auto shift_by = [&](double delta) {
                std::vector<float> floats = to_floats(tensor);
                for (float& v : floats) v = static_cast<float>(static_cast<double>(v) + delta);
                store_floats(tensor, floats);
            };
            if (spec->id == SpecId::Plamo2) {
                if (ends_with(name, ".A_log")) {
                    std::vector<float> floats = to_floats(tensor);
                    for (float& v : floats) v = -std::exp(static_cast<double>(v));
                    store_floats(tensor, floats);
                } else if (ends_with(name, ".conv1d.weight") && wire_name.find("ssm_conv1d") != std::string::npos) {
                    if (tensor.shape.size() > 1) {
                        std::vector<uint64_t> squeezed;
                        for (uint64_t d : tensor.shape) if (d != 1) squeezed.push_back(d);
                        if (squeezed.size() != 2) { fail("plamo2: conv1d tensor must squeeze to 2-D: " + name); return; }
                        tensor.shape = squeezed;
                    }
                }
            }
            if (ends_with(name, ".pre_mixer_norm.weight") || ends_with(name, ".pre_mlp_norm.weight")) {
                shift_by(1.0);
            } else if (ends_with(name, ".post_mixer_norm.weight")) {
                shift_by(1.0 / 5.0);
            } else if (ends_with(name, ".post_mlp_norm.weight")) {
                shift_by(1.0 / std::pow(5.0, 1.5));
            } else if (spec->id == SpecId::Plamo3 &&
                       (ends_with(name, ".mixer.q_norm.weight") || ends_with(name, ".mixer.k_norm.weight"))) {
                shift_by(1.0);
            } else if (ends_with(name, ".norm.weight") && spec->id == SpecId::Plamo2) {
                shift_by(1.0);
            }
        }
        if (spec->id == SpecId::Plamo) {
            if (wire_name == "blk.0.attn_q.weight" || wire_name.find(".attn_q.weight") != std::string::npos) {
                // shuffle_attn_q_weight: (5120,5120) -> (8,5,128,5120) permute(1,0,2,3)
                if (tensor.shape.size() != 2 || tensor.shape[0] != 5120 || tensor.shape[1] != 5120) {
                    fail("plamo: attn_q tensor must be (5120, 5120): " + name);
                    return;
                }
                const uint64_t cols = 5120;
                const std::vector<float> in = to_floats(tensor);
                std::vector<float> out(in.size());
                for (uint64_t g = 0; g < 5; ++g) {          // kv group (was dim1)
                    for (uint64_t q = 0; q < 8; ++q) {      // q-in-group (was dim0)
                        for (uint64_t r = 0; r < 128; ++r) {
                            const uint64_t src_row = (q * 5 + g) * 128 + r;
                            const uint64_t dst_row = (g * 8 + q) * 128 + r;
                            std::copy(in.begin() + static_cast<std::ptrdiff_t>(src_row * cols),
                                      in.begin() + static_cast<std::ptrdiff_t>((src_row + 1) * cols),
                                      out.begin() + static_cast<std::ptrdiff_t>(dst_row * cols));
                        }
                    }
                }
                store_floats(tensor, out);
            } else if (wire_name.find(".attn_output.weight") != std::string::npos) {
                // shuffle_attn_output_weight: (5120,5120) -> (5120,8,5,128) permute(0,2,1,3)
                if (tensor.shape.size() != 2 || tensor.shape[0] != 5120 || tensor.shape[1] != 5120) {
                    fail("plamo: attn_output tensor must be (5120, 5120): " + name);
                    return;
                }
                // View as rows [5120][8][5][128] (row-major flatten of last index 128 per (g,q) chunk):
                // element (r, q*640+g*128+i) move to (r, g*1024+q*128+i) with cols grouped as 8*5*128=5120:
                // dst col = g*1024 + q*128 + i where src col = q*640 + g*128 + i.
                const std::vector<float> in = to_floats(tensor);
                std::vector<float> out(in.size());
                for (uint64_t r = 0; r < 5120; ++r) {
                    for (uint64_t q = 0; q < 8; ++q) {
                        for (uint64_t g = 0; g < 5; ++g) {
                            for (uint64_t i = 0; i < 128; ++i) {
                                const uint64_t src_c = q * 640 + g * 128 + i;
                                const uint64_t dst_c = g * 1024 + q * 128 + i;
                                out[static_cast<size_t>(r * 5120 + dst_c)] = in[static_cast<size_t>(r * 5120 + src_c)];
                            }
                        }
                    }
                }
                store_floats(tensor, out);
            }
        }

        // Zaya1 pinned transforms: token_embd crop to vocab, conv1d
        // squeeze(1), cca grouped conv permute.
        if (spec->id == SpecId::Zaya1) {
            if (wire_name == "token_embd.weight" && tensor.shape.size() == 2 &&
                tensor.shape[0] > tokens.size()) {
                const uint64_t cols = tensor.shape[1];
                std::vector<float> floats = to_floats(tensor);
                floats.resize(static_cast<size_t>(tokens.size() * cols));
                store_floats(tensor, floats);
                tensor.shape = {static_cast<uint64_t>(tokens.size()), cols};
            } else if (wire_name.find("ssm_conv1d") != std::string::npos && tensor.shape.size() >= 2 &&
                       tensor.shape[1] == 1) {
                std::vector<uint64_t> squeezed;
                for (size_t d = 0; d < tensor.shape.size(); ++d) {
                    if (d == 1) continue;
                    squeezed.push_back(tensor.shape[d]);
                }
                tensor.shape = squeezed;
            } else if (wire_name.find("cca_conv_grp") != std::string::npos && tensor.shape.size() == 3) {
                const uint64_t n_group = cfg.u64({"num_attention_heads"}).value_or(0) +
                                         cfg.u64({"num_key_value_heads"}).value_or(0);
                const uint64_t n_out_all = tensor.shape[0];
                const uint64_t n_in = tensor.shape[1];
                const uint64_t n_k = tensor.shape[2];
                if (n_group == 0 || n_out_all % n_group != 0) {
                    fail("zaya1: cca conv grouped tensor geometry disagrees with config: " + name);
                    return;
                }
                const uint64_t n_out = n_out_all / n_group;
                const std::vector<float> in = to_floats(tensor);
                std::vector<float> out(in.size());
                // [g][o][in][k] -> [k][g][o][in]
                for (uint64_t g = 0; g < n_group; ++g) {
                    for (uint64_t o = 0; o < n_out; ++o) {
                        for (uint64_t i2 = 0; i2 < n_in; ++i2) {
                            for (uint64_t k = 0; k < n_k; ++k) {
                                const uint64_t src = ((g * n_out + o) * n_in + i2) * n_k + k;
                                const uint64_t dst = ((k * n_group + g) * n_out + o) * n_in + i2;
                                out[static_cast<size_t>(dst)] = in[static_cast<size_t>(src)];
                            }
                        }
                    }
                }
                store_floats(tensor, out);
                tensor.shape = {n_k, n_group, n_out, n_in};
            }
        }

        // Dots3Note lora rescale fold (pinned modify_tensors).
        if (spec->id == SpecId::Dots3Note && cfg.boolean("apply_mla_qkv_lora_rescale").value_or(false)) {
            const auto bid2 = extract_block_id(name);
            if (bid2) {
                std::optional<double> rescale;
                if (ends_with(name, "q_a_layernorm.weight") && cfg.u64({"q_lora_rank"})) {
                    rescale = std::sqrt(static_cast<double>(hidden) /
                                        static_cast<double>(*cfg.u64({"q_lora_rank"})));
                } else if (ends_with(name, "kv_a_layernorm.weight")) {
                    bool swa = *bid2 >= geom.layers.value_or(0);
                    if (!swa) {
                        if (const Json* arr = cfg.find("layer_types");
                            arr != nullptr && arr->type == Json::Type::Array && *bid2 < arr->array.size()) {
                            const Json& item = arr->array[static_cast<size_t>(*bid2)];
                            swa = item.type == Json::Type::String && item.str == "sliding_attention";
                        }
                    }
                    const uint64_t rank = swa ? cfg.u64({"swa_kv_lora_rank"}).value_or(0)
                                              : cfg.u64({"kv_lora_rank"}).value_or(0);
                    if (rank != 0) rescale = std::sqrt(static_cast<double>(hidden) / static_cast<double>(rank));
                }
                if (rescale) {
                    std::vector<float> floats = to_floats(tensor);
                    for (float& v : floats) v = static_cast<float>(static_cast<double>(v) * *rescale);
                    store_floats(tensor, floats);
                }
            }
        }

        // BailingMoe3 transforms (pinned): conv1d view (1,d_inner,1,d_conv);
        // A_log exp reshape(-1,1).
        if (spec->id == SpecId::BailingMoe3) {
            if ((ends_with(name, ".q_conv1d.weight") || ends_with(name, ".k_conv1d.weight") ||
                 ends_with(name, ".v_conv1d.weight")) && tensor.shape.size() >= 2) {
                const uint64_t d_inner = tensor.shape[0];
                const uint64_t d_conv = tensor.shape.back();
                tensor.shape = {1, d_inner, 1, d_conv};
            } else if (ends_with(name, ".A_log")) {
                std::vector<float> floats = to_floats(tensor);
                for (float& v : floats) v = std::exp(static_cast<double>(v));
                store_floats(tensor, floats);
                tensor.shape = {static_cast<uint64_t>(floats.size()), 1};
            }
        }

        // Beam pinned asserts (modify_tensors shape guards).
        if (spec->id == SpecId::Beam) {
            auto beam_fail = [&](const std::string& msg) -> bool { fail(msg); return true; };
            bool failed = false;
            if (ends_with(name, ".self_attn.gate_proj.bias")) {
                if (tensor.shape.size() != 1 || tensor.shape[0] != cfg.u64({"num_attention_heads"}).value_or(UINT64_MAX)) {
                    failed = beam_fail(name + ": one gate bias per head expected");
                }
            } else if (ends_with(name, ".self_attn.gate_proj.weight")) {
                const uint64_t want_rows = cfg.u64({"num_attention_heads"}).value_or(0) *
                                           cfg.u64({"head_dim"}).value_or(0);
                if (tensor.shape.size() != 2 || tensor.shape[0] != want_rows ||
                    tensor.shape[1] != cfg.u64({"hidden_size"}).value_or(UINT64_MAX)) {
                    failed = beam_fail(name + ": gate_proj shape disagrees with config");
                }
            } else if (ends_with(name, ".mlp.gate.e_score_correction.bias")) {
                if (tensor.shape.size() != 1 || tensor.shape[0] != cfg.u64({"num_experts"}).value_or(UINT64_MAX)) {
                    failed = beam_fail(name + ": e_score_correction shape disagrees with config");
                }
            } else if (ends_with(name, ".self_attn.q_norm.weight") || ends_with(name, ".self_attn.k_norm.weight")) {
                if (tensor.shape.size() != 1 || tensor.shape[0] != cfg.u64({"head_dim"}).value_or(UINT64_MAX)) {
                    failed = beam_fail(name + ": per-head q/k norm expected");
                }
            }
            if (failed) return;
            if (name.find(".mlp.experts.") != std::string::npos &&
                name.find(".mlp.experts.") + 9 < name.size() &&
                name[name.find(".mlp.experts.") + 9] >= '0' && name[name.find(".mlp.experts.") + 9] <= '9') {
                const auto bid = extract_block_id(name);
                uint64_t n_dense = 0;
                if (const Json* mt = cfg.find("mlp_layer_types");
                    mt != nullptr && mt->type == Json::Type::Array) {
                    while (n_dense < mt->array.size() && mt->array[static_cast<size_t>(n_dense)].type == Json::Type::String &&
                           mt->array[static_cast<size_t>(n_dense)].str == "dense") {
                        ++n_dense;
                    }
                }
                if (bid && *bid < n_dense) {
                    fail("Beam: expert tensor " + name + " in a dense layer");
                    return;
                }
                const size_t epos = name.find(".experts.");
                const size_t d1 = name.find('.', epos + 9);
                const size_t d2 = d1 == std::string::npos ? std::string::npos : name.find('.', d1 + 1);
                const std::string proj = d2 == std::string::npos ? "" : name.substr(d1 + 1, d2 - d1 - 1);
                if (proj != "gate_proj" && proj != "up_proj" && proj != "down_proj") {
                    fail("Beam: unexpected expert tensor " + name);
                    return;
                }
            }
        }

        // Qwen3Next/Clover/Qwen35 pinned transforms: A_log -exp, conv
        // squeeze, norm +1 except linear_attn.norm; V-head tiled reorder.
        if (spec->id == SpecId::Qwen3Next || spec->id == SpecId::CloverMoe ||
            spec->id == SpecId::Qwen35 || spec->id == SpecId::Qwen35Moe) {
            if (ends_with(name, ".A_log")) {
                std::vector<float> floats = to_floats(tensor);
                for (float& v : floats) v = -std::exp(static_cast<double>(v));
                store_floats(tensor, floats);
            }
            if (name.find("conv1d") != std::string::npos && tensor.shape.size() > 1) {
                std::vector<uint64_t> squeezed;
                for (uint64_t d : tensor.shape) if (d != 1) squeezed.push_back(d);
                if (!squeezed.empty()) tensor.shape = squeezed;
            }
            if (ends_with(name, "norm.weight") && !ends_with(name, "linear_attn.norm.weight")) {
                std::vector<float> floats = to_floats(tensor);
                for (float& v : floats) v += 1.0f;
                store_floats(tensor, floats);
            }
            if ((spec->id == SpecId::CloverMoe || spec->id == SpecId::Qwen35 ||
                 spec->id == SpecId::Qwen35Moe) &&
                name.find("linear_attn.") != std::string::npos) {
                const uint64_t n_k_heads = cfg.u64({"linear_num_key_heads"}).value_or(0);
                const uint64_t n_v_heads = cfg.u64({"linear_num_value_heads"}).value_or(0);
                const uint64_t head_k_dim = cfg.u64({"linear_key_head_dim"}).value_or(0);
                const uint64_t head_v_dim = cfg.u64({"linear_value_head_dim"}).value_or(0);
                if (n_k_heads != 0 && n_v_heads != 0 && n_k_heads != n_v_heads && n_v_heads % n_k_heads == 0) {
                    const uint64_t v_per_k = n_v_heads / n_k_heads;
                    auto reorder_rows = [&](std::vector<float>& data, uint64_t rows, uint64_t cols,
                                            uint64_t head_dim) -> bool {
                        if (head_dim == 0 || rows != n_k_heads * v_per_k * head_dim) return false;
                        std::vector<float> out(data.size());
                        // grouped [k][v_per_k][head_dim] -> tiled [v_per_k][k][head_dim]
                        for (uint64_t k = 0; k < n_k_heads; ++k) {
                            for (uint64_t v = 0; v < v_per_k; ++v) {
                                for (uint64_t r = 0; r < head_dim; ++r) {
                                    const uint64_t src_row = (k * v_per_k + v) * head_dim + r;
                                    const uint64_t dst_row = (v * n_k_heads + k) * head_dim + r;
                                    std::copy(data.begin() + static_cast<std::ptrdiff_t>(src_row * cols),
                                              data.begin() + static_cast<std::ptrdiff_t>((src_row + 1) * cols),
                                              out.begin() + static_cast<std::ptrdiff_t>(dst_row * cols));
                                }
                            }
                        }
                        data = std::move(out);
                        return true;
                    };
                    std::vector<float> floats = to_floats(tensor);
                    bool ok = true;
                    if (name.find(".in_proj_qkv.") != std::string::npos && tensor.shape.size() == 2) {
                        const uint64_t cols = tensor.shape[1];
                        const uint64_t q_dim = head_k_dim * n_k_heads;
                        const uint64_t total = tensor.shape[0];
                        if (total < 2 * q_dim) ok = false;
                        else {
                            std::vector<float> vpart(floats.begin() + static_cast<std::ptrdiff_t>(2 * q_dim * cols),
                                                     floats.end());
                            ok = reorder_rows(vpart, total - 2 * q_dim, cols, head_v_dim);
                            if (ok) {
                                std::copy(vpart.begin(), vpart.end(),
                                          floats.begin() + static_cast<std::ptrdiff_t>(2 * q_dim * cols));
                            }
                        }
                    } else if (name.find(".in_proj_z.") != std::string::npos && tensor.shape.size() == 2) {
                        ok = reorder_rows(floats, tensor.shape[0], tensor.shape[1], head_v_dim);
                    } else if (name.find(".in_proj_a.") != std::string::npos ||
                               name.find(".in_proj_b.") != std::string::npos) {
                        if (tensor.shape.size() == 2) ok = reorder_rows(floats, tensor.shape[0], tensor.shape[1], 1);
                    } else if (name.find(".A_log") != std::string::npos || name.find(".dt_") != std::string::npos) {
                        if (tensor.shape.size() == 1) {
                            ok = reorder_rows(floats, tensor.shape[0], 1, 1);
                        } else if (tensor.shape.size() == 2) {
                            // dt_proj.weight is (num_v_heads, hidden): reorder rows with head_dim=1.
                            ok = reorder_rows(floats, tensor.shape[0], tensor.shape[1], 1);
                        }
                    } else if (name.find(".conv1d") != std::string::npos && tensor.shape.size() == 2) {
                        const uint64_t cols = tensor.shape[1];
                        const uint64_t qk_channels = head_k_dim * n_k_heads * 2;
                        if (tensor.shape[0] > qk_channels) {
                            std::vector<float> vpart(floats.begin() + static_cast<std::ptrdiff_t>(qk_channels * cols),
                                                     floats.end());
                            ok = reorder_rows(vpart, tensor.shape[0] - qk_channels, cols, head_v_dim);
                            if (ok) {
                                std::copy(vpart.begin(), vpart.end(),
                                          floats.begin() + static_cast<std::ptrdiff_t>(qk_channels * cols));
                            }
                        }
                    } else if (name.find(".out_proj.") != std::string::npos && tensor.shape.size() == 2) {
                        const uint64_t rows = tensor.shape[0];
                        const uint64_t cols = tensor.shape[1];
                        std::vector<float> transposed = transpose_floats(floats, rows, cols);
                        ok = reorder_rows(transposed, cols, rows, head_v_dim);
                        if (ok) floats = transpose_floats(transposed, cols, rows);
                    } else {
                        ok = true; // other linear_attn tensors (norm) unchanged
                    }
                    if (!ok) {
                        fail(std::string(spec->wire_arch) + ": V-head reorder failed for tensor: " + name);
                        return;
                    }
                    store_floats(tensor, floats);
                }
            }
        }

        // Llama4 down_proj transpose (pinned modify_tensors).
        if (spec->id == SpecId::Llama4 && ends_with(name, ".down_proj.weight") && tensor.shape.size() == 2) {
            std::vector<float> in = to_floats(tensor);
            std::vector<float> out = transpose_floats(in, tensor.shape[0], tensor.shape[1]);
            store_floats(tensor, out);
            std::swap(tensor.shape[0], tensor.shape[1]);
        }

        // Metis16 pinned transforms.
        if (spec->id == SpecId::Metis16) {
            if (name == "stream_embeddings.weight" && tensor.shape.size() == 2) {
                std::vector<float> in = to_floats(tensor);
                std::vector<float> out = transpose_floats(in, tensor.shape[0], tensor.shape[1]);
                store_floats(tensor, out);
                std::swap(tensor.shape[0], tensor.shape[1]);
            } else if (name == "depth_memory.metadata_write.weight" && tensor.shape.size() == 2) {
                const uint64_t r_dim = cfg.u64({"route_feature_dim"}).value_or(0);
                const uint64_t n_routed = cfg.u64({"n_routed_experts"}).value_or(0);
                const uint64_t cols = tensor.shape[1];
                if (n_routed <= 1 || cols <= r_dim + 1) {
                    fail("metis16: metadata_write entropy column disagrees with config");
                    return;
                }
                std::vector<float> floats = to_floats(tensor);
                const double denom = std::log(static_cast<double>(n_routed));
                for (uint64_t row = 0; row < tensor.shape[0]; ++row) {
                    float& v = floats[static_cast<size_t>(row * cols + r_dim)];
                    v = static_cast<float>(static_cast<double>(v) / denom);
                }
                store_floats(tensor, floats);
            } else if (name == "depth_memory.stream_gate.weight") {
                const double d = static_cast<double>(hidden);
                if (d <= 0) { fail("metis16: stream_gate requires hidden_size"); return; }
                const double scale = 1.0 / std::sqrt(d);
                std::vector<float> floats = to_floats(tensor);
                for (float& v : floats) v = static_cast<float>(static_cast<double>(v) * scale);
                store_floats(tensor, floats);
            }
            if (ends_with(name, ".mixer.impl.mixer.A_log")) {
                std::vector<float> floats = to_floats(tensor);
                for (float& v : floats) v = -std::exp(static_cast<double>(v));
                store_floats(tensor, floats);
                tensor.shape.push_back(1);
            } else if (ends_with(name, ".mixer.impl.mixer.D")) {
                tensor.shape.push_back(1);
            } else if (ends_with(name, ".mixer.impl.mixer.conv1d.weight") && tensor.shape.size() >= 2 &&
                       tensor.shape[1] == 1) {
                std::vector<uint64_t> squeezed;
                for (size_t d = 0; d < tensor.shape.size(); ++d) {
                    if (d == 1) continue;
                    squeezed.push_back(tensor.shape[d]);
                }
                tensor.shape = squeezed;
            } else if (ends_with(name, ".mixer.impl.mixer.norm.weight")) {
                const uint64_t n_groups = cfg.u64({"mamba_n_groups"}).value_or(0);
                if (n_groups == 0 || tensor.shape.empty() || tensor.shape[0] % n_groups != 0) {
                    fail("metis16: ssm norm reshape geometry disagrees with config: " + name);
                    return;
                }
                tensor.shape = {n_groups, tensor.shape[0] / n_groups};
            } else if (ends_with(name, ".mixer.pass_gates.weight")) {
                const uint64_t n_pass = cfg.u64({"num_passes"}).value_or(0);
                if (tensor.shape.empty() || tensor.shape[0] < n_pass) {
                    fail("metis16: pass_gates rows fewer than num_passes: " + name);
                    return;
                }
                std::vector<float> floats = to_floats(tensor);
                const uint64_t cols = tensor.shape.size() > 1 ? tensor.shape[1] : 1;
                for (uint64_t r = 0; r < n_pass; ++r) {
                    for (uint64_t c = 0; c < cols; ++c) {
                        float& v = floats[static_cast<size_t>(r * cols + c)];
                        const double t = std::tanh(static_cast<double>(v));
                        // bf16 round-to-nearest-even then back to float.
                        const float tf = static_cast<float>(t);
                        uint32_t bits = 0;
                        std::memcpy(&bits, &tf, sizeof(bits));
                        const uint32_t lsb = (bits >> 16) & 1U;
                        bits += 0x7FFFU + lsb;
                        const uint16_t bf = static_cast<uint16_t>(bits >> 16);
                        const uint32_t wide = static_cast<uint32_t>(bf) << 16;
                        std::memcpy(&v, &wide, sizeof(v));
                    }
                }
                store_floats(tensor, floats);
            }
            // Feature splits (route_projection / continuation.hidden).
            const bool is_route = name == "depth_memory.route_projection.weight";
            const bool is_cont = name == "continuation.hidden.weight";
            if ((is_route || is_cont) && tensor.shape.size() == 2) {
                const uint64_t d = hidden;
                const uint64_t cols = tensor.shape[1];
                if (d == 0 || cols < 3 * d) {
                    fail("metis16: feature split tensor disagrees with config: " + name);
                    return;
                }
                const std::vector<float> in = to_floats(tensor);
                const uint64_t rows = tensor.shape[0];
                auto emit_feature = [&](int part, const char* wire_base) {
                    const uint64_t begin = part < 3 ? static_cast<uint64_t>(part) * d : 3 * d;
                    const uint64_t count = part < 3 ? d : cols - 3 * d;
                    std::vector<float> part_vals;
                    part_vals.reserve(static_cast<size_t>(rows * count));
                    for (uint64_t r = 0; r < rows; ++r) {
                        const uint64_t base = r * cols + begin;
                        part_vals.insert(part_vals.end(),
                                         in.begin() + static_cast<std::ptrdiff_t>(base),
                                         in.begin() + static_cast<std::ptrdiff_t>(base + count));
                    }
                    SourceTensor part_t;
                    part_t.name = name;
                    store_floats(part_t, part_vals);
                    emit_wire(part_t, wire_base, {rows, count}, emitted);
                };
                if (is_route) {
                    emit_feature(0, "depth_mem_route_state.weight");
                    emit_feature(1, "depth_mem_route_retr.weight");
                    emit_feature(2, "depth_mem_route_diff.weight");
                    emit_feature(3, "depth_mem_route_hist.weight");
                } else {
                    emit_feature(0, "cont_hidden_state.weight");
                    emit_feature(1, "cont_hidden_retr.weight");
                    emit_feature(2, "cont_hidden_diff.weight");
                    emit_feature(3, "cont_hidden_route.weight");
                }
                continue;
            }
        }

        // Raon1Mini transforms (pinned): conv views, A_log -exp.
        if (spec->id == SpecId::Raon1Mini) {
            if ((ends_with(name, ".q_conv1d.weight") || ends_with(name, ".k_conv1d.weight") ||
                 ends_with(name, ".v_conv1d.weight")) && tensor.shape.size() >= 2) {
                const uint64_t d_inner = tensor.shape[0];
                const uint64_t d_conv = tensor.shape.back();
                tensor.shape = {1, d_inner, 1, d_conv};
            } else if (ends_with(name, ".A_log")) {
                std::vector<float> floats = to_floats(tensor);
                for (float& v : floats) v = -std::exp(static_cast<double>(v));
                store_floats(tensor, floats);
            }
        }

        // KimiLinear transforms (pinned): conv1d (1,d_inner,1,d_conv) view;
        // A_log -exp.
        if (spec->id == SpecId::KimiLinear) {
            if ((ends_with(name, ".q_conv1d.weight") || ends_with(name, ".k_conv1d.weight") ||
                 ends_with(name, ".v_conv1d.weight"))) {
                if (tensor.shape.size() == 2) {
                    tensor.shape = {1, tensor.shape[0], 1, tensor.shape[1]};
                } else if (tensor.shape.size() == 3) {
                    tensor.shape = {1, tensor.shape[0], 1, tensor.shape[2]};
                } else {
                    fail("kimi-linear conv1d tensor is malformed: " + name);
                    return;
                }
            } else if (ends_with(name, ".A_log")) {
                std::vector<float> floats = to_floats(tensor);
                for (float& v : floats) v = -std::exp(static_cast<double>(v));
                store_floats(tensor, floats);
            }
        }

        // LFM2/LFM3 conv squeeze (pinned modify_tensors: conv.conv squeeze(1)).
        if ((spec->id == SpecId::Lfm2 || spec->id == SpecId::Lfm2Moe || spec->id == SpecId::Lfm3) &&
            name.find("conv.conv") != std::string::npos && tensor.shape.size() >= 2 &&
            tensor.shape[1] == 1) {
            std::vector<uint64_t> squeezed;
            for (size_t d = 0; d < tensor.shape.size(); ++d) {
                if (d == 1) continue;
                squeezed.push_back(tensor.shape[d]);
            }
            tensor.shape = squeezed;
        }


        // NemotronH SSM/MoE transforms (pinned NemotronHModel.modify).
        if (spec->id == SpecId::NemotronH) {
            if (name.find("mixer.experts") != std::string::npos ||
                ends_with(name, ".mixer.gate.e_score_correction.bias")) {
                // handled by experts/split path below (e_score passes through)
            }
            if (ends_with(name, ".mixer.dt_bias")) {
                tensor.name = name.substr(0, name.size() - 8) + ".dt.bias";
            }
            if (ends_with(name, ".mixer.conv1d.weight") && tensor.shape.size() > 1) {
                std::vector<uint64_t> squeezed;
                for (uint64_t d : tensor.shape) if (d != 1) squeezed.push_back(d);
                if (!squeezed.empty()) tensor.shape = squeezed;
            } else if (ends_with(name, ".mixer.A_log")) {
                std::vector<float> floats = to_floats(tensor);
                for (float& v : floats) v = -std::exp(static_cast<double>(v));
                std::vector<float> squeezed;
                for (float v : floats) squeezed.push_back(v);
                store_floats(tensor, squeezed);
                tensor.shape.push_back(1);
            } else if (ends_with(name, ".mixer.D")) {
                tensor.shape.push_back(1);
            } else if (ends_with(name, ".mixer.norm.weight") && [&] {
                           // Only SSM (mamba) layers reshape; attention layers keep 1D norm.
                           const auto lbid = extract_block_id(name);
                           if (!lbid) return true;
                           bool is_ssm = false;
                           const Json* pat = cfg.find("hybrid_override_pattern");
                           if (pat == nullptr) pat = cfg.find("layers_block_type");
                           if (pat != nullptr && pat->type == Json::Type::Array && *lbid < pat->array.size()) {
                               const Json& item = pat->array[static_cast<size_t>(*lbid)];
                               is_ssm = item.type == Json::Type::String &&
                                        (item.str == "mamba" || item.str == "linear_attention" || item.str == "M");
                           } else if (pat != nullptr && pat->type == Json::Type::String && *lbid < pat->str.size()) {
                               is_ssm = pat->str[*lbid] == 'M';
                           }
                           return is_ssm;
                       }()) {
                uint64_t n_group = cfg.u64({"mamba_n_groups", "n_groups"}).value_or(0);
                if (n_group == 0) {
                    if (const Json* sub = cfg.find("mamba")) n_group = obj_u64(sub, {"n_groups"}).value_or(0);
                }
                uint64_t d_inner = cfg.u64({"mamba_num_heads", "num_heads"}).value_or(0) *
                                   cfg.u64({"hidden_size", "d_model"}).value_or(0);
                if (d_inner == 0) {
                    if (const Json* sub = cfg.find("mamba")) {
                        d_inner = obj_u64(sub, {"num_heads"}).value_or(0) *
                                  cfg.u64({"hidden_size", "d_model"}).value_or(0);
                    }
                }
                if (n_group == 0 || d_inner == 0 || tensor.shape.empty() || tensor.shape[0] != d_inner) {
                    fail("nemotron_h: ssm norm reshape geometry disagrees with config: " + name +
                         " (shape0=" + std::to_string(tensor.shape.empty() ? 0 : tensor.shape[0]) +
                         " d_inner=" + std::to_string(d_inner) +
                         " n_group=" + std::to_string(n_group) + ")");
                    return;
                }
                tensor.shape = {n_group, d_inner / n_group};
            }
        }

        // GraniteHybrid SSM-layer transforms (pinned Mamba2Model.modify).
        if (spec->id == SpecId::GraniteHybrid && name.find(".mamba.") != std::string::npos) {
            if (ends_with(name, ".A_log")) {
                std::vector<float> floats = to_floats(tensor);
                for (float& v : floats) v = -std::exp(static_cast<double>(v));
                store_floats(tensor, floats);
                tensor.shape.push_back(1);
            } else if (ends_with(name, ".D")) {
                tensor.shape.push_back(1);
            } else if (ends_with(name, ".conv1d.weight") && tensor.shape.size() > 1) {
                std::vector<uint64_t> squeezed;
                for (uint64_t d : tensor.shape) if (d != 1) squeezed.push_back(d);
                if (!squeezed.empty()) tensor.shape = squeezed;
            } else if (ends_with(name, ".norm.weight")) {
                const uint64_t n_group = cfg.u64({"mamba_n_groups", "n_groups", "num_groups"}).value_or(0);
                uint64_t d_inner = cfg.u64({"mamba_expand", "expand"}).value_or(0) *
                                   cfg.u64({"hidden_size", "d_model"}).value_or(0);
                if (const Json* sub = cfg.find("mamba")) {
                    if (auto v = obj_u64(sub, {"d_ssm"})) d_inner = *v;
                }
                if (n_group == 0 || d_inner % n_group != 0) {
                    fail("granitehybrid: ssm norm reshape geometry disagrees with config: " + name);
                    return;
                }
                tensor.shape = {n_group, d_inner / n_group};
            }
        }
        // GraniteHybrid folded-slice handling is by-name above; q/k permute
        // for attention layers runs via the generic permute_qk flag.

        // Deci: per-layer q/k permute (pinned DeciModel.permute with
        // per-layer head counts; q uses layer heads, k uses layer kv when
        // it differs, exactly like the pinned helper).
        if (spec->id == SpecId::Deci &&
            (name.find("q_proj") != std::string::npos || name.find("k_proj") != std::string::npos) &&
            !tensor.shape.empty()) {
            if (tensor.shape.size() > 2) { fail("deci q/k tensor has rank > 2: " + name); return; }
            auto bid = extract_block_id(name);
            if (!bid) { fail("deci q/k tensor has an unparseable block id: " + name); return; }
            const DeciLayerHeads lh = deci_layer_heads(cfg, *bid);
            const bool is_q = name.find("q_proj") != std::string::npos;
            uint64_t n_head = lh.heads;
            if (!is_q && lh.kv != lh.heads) n_head = lh.kv;
            if (n_head == 0) {
                fail(std::string("deci: ") + (is_q ? "q" : "k") +
                     " projection in a layer with no attention heads: " + name);
                return;
            }
            const uint64_t rows = tensor.shape[0];
            const uint64_t cols = tensor.shape.size() > 1 ? tensor.shape[1] : 1;
            std::vector<float> floats = to_floats(tensor);
            if (!permute_attention_rows(floats, rows, cols, n_head)) {
                fail("deci q/k permutation failed for tensor: " + name);
                return;
            }
            store_floats(tensor, floats);
        }

        // Jamba: A_log -> -exp(A_log) (ssm_a); conv1d squeeze (pinned
        // modify_tensors: SSM_CONV1D data_torch.squeeze()).
        if (spec->id == SpecId::Jamba && ends_with(name, ".A_log")) {
            std::vector<float> floats = to_floats(tensor);
            for (float& v : floats) v = -std::exp(static_cast<double>(v));
            store_floats(tensor, floats);
        }
        if (spec->id == SpecId::Jamba && wire_name.find("ssm_conv1d") != std::string::npos &&
            tensor.shape.size() > 1) {
            std::vector<uint64_t> squeezed;
            for (uint64_t d : tensor.shape) {
                if (d != 1) squeezed.push_back(d);
            }
            if (!squeezed.empty() && squeezed.size() != tensor.shape.size()) {
                tensor.shape = squeezed;
            }
        }

        // Talkie: absorb inverse rope into q/k by negating the second half
        // of each head's rows (pinned TalkieModel.modify_tensors).
        if (spec->id == SpecId::Talkie && tensor.shape.size() == 2 &&
            (name.find(".attn.attn_query.") != std::string::npos ||
             name.find(".attn.attn_key.") != std::string::npos)) {
            const uint64_t head_dim = cfg.u64({"head_dim"}).value_or(geom.head_dim.value_or(0));
            const uint64_t rows = tensor.shape[0];
            const uint64_t cols = tensor.shape[1];
            if (head_dim == 0 || rows % head_dim != 0) {
                fail("talkie q/k tensor row count is not a multiple of head_dim: " + name);
                return;
            }
            std::vector<float> floats = to_floats(tensor);
            for (uint64_t head = 0; head < rows / head_dim; ++head) {
                for (uint64_t r = head * head_dim + head_dim / 2; r < (head + 1) * head_dim; ++r) {
                    for (uint64_t c = 0; c < cols; ++c) {
                        floats[static_cast<size_t>(r * cols + c)] =
                            -floats[static_cast<size_t>(r * cols + c)];
                    }
                }
            }
            store_floats(tensor, floats);
        }
        // Chameleon q/k-norm reverse-permute + per-head repeat-interleave.
        if (spec->id == SpecId::Chameleon) {
            const bool q_norm = ends_with(name, ".q_norm.weight") || ends_with(name, ".q_norm.bias");
            const bool k_norm = ends_with(name, ".k_norm.weight") || ends_with(name, ".k_norm.bias");
            if (q_norm || k_norm) {
                const uint64_t n_heads = q_norm ? heads : kv;
                std::vector<float> in = to_floats(tensor);
                std::vector<float> out = chameleon_reverse_hf_permute(in, n_heads, hidden);
                if (out.empty()) { fail("chameleon q/k-norm permute failed for tensor: " + name); return; }
                store_floats(tensor, out);
                tensor.shape = {n_heads, hidden / n_heads};  // shape is replaced; hf_shape read below
            }
        }
        // Jais: muP embed/output scaling (pinned JaisModel.modify_tensors).
        if (spec->id == SpecId::Jais &&
            (wire_name == "token_embd.weight" || wire_name == "output.weight")) {
            const double scale = wire_name == "token_embd.weight" ? jais_embed_scale : jais_output_scale;
            if (scale != 1.0) {
                std::vector<float> floats = to_floats(tensor);
                for (float& v : floats) v = static_cast<float>(static_cast<double>(v) * scale);
                store_floats(tensor, floats);
            }
        }
        // BailingMoE v1 norm_head: output rows normalized per column (pinned
        // modify_tensors norm_head branch).
        if (spec->id == SpecId::BailingMoe && wire_name == "output.weight" &&
            cfg.boolean("norm_head").value_or(false) && tensor.shape.size() == 2 &&
            tensor.shape[0] != 0 && tensor.shape[1] != 0) {
            std::vector<float> floats = to_floats(tensor);
            const uint64_t rows = tensor.shape[0];
            const uint64_t cols = tensor.shape[1];
            for (uint64_t c = 0; c < cols; ++c) {
                double sum = 0.0;
                for (uint64_t r = 0; r < rows; ++r) {
                    const double v = floats[static_cast<size_t>(r * cols + c)];
                    sum += v * v;
                }
                const double denom = std::sqrt(sum) + 1e-7;
                for (uint64_t r = 0; r < rows; ++r) {
                    float& v = floats[static_cast<size_t>(r * cols + c)];
                    v = static_cast<float>(static_cast<double>(v) / denom);
                }
            }
            store_floats(tensor, floats);
        }

        std::vector<uint64_t> hf_shape = tensor.shape;

        // DBRX pinned expert transforms: checkpoint experts are viewed as
        // (n_expert, n_ff, n_embd); v1/w1 keep layout, w2 transposes the
        // inner matrix per expert; output v1/w1 (n_expert,n_ff,n_embd),
        // w2 (n_expert,n_embd,n_ff). Buffers are viewed raw, matching
        // pinned `.view(...)` (checkpoint shape only supplies n_expert).
        if (spec->id == SpecId::Dbrx &&
            (name.find("ffn.experts.mlp.v1") != std::string::npos ||
             name.find("ffn.experts.mlp.w1") != std::string::npos ||
             name.find("ffn.experts.mlp.w2") != std::string::npos)) {
            const bool permute_w2 = name.find("ffn.experts.mlp.w2") != std::string::npos;
            const Json* ffn_config = cfg.find("ffn_config");
            const uint64_t n_embd = hidden;
            const uint64_t n_ff = obj_u64(ffn_config, {"ffn_hidden_size"}).value_or(0);
            const uint64_t n_expert = !tensor.shape.empty() ? tensor.shape[0] : 0;
            if (n_embd == 0 || n_ff == 0 || n_expert == 0) {
                fail("dbrx expert tensor geometry is malformed: " + name); return;
            }
            std::vector<float> in = to_floats(tensor);
            const uint64_t per_expert = n_ff * n_embd;
            if (in.size() != n_expert * per_expert) {
                fail("dbrx expert tensor has wrong element count: " + name); return;
            }
            std::vector<uint64_t> out_shape;
            std::vector<float> out(in.size());
            if (!permute_w2) {
                out = in;
                out_shape = {n_expert, n_ff, n_embd};
            } else {
                // view per expert as (n_ff, n_embd); transpose inner matrix.
                for (uint64_t e = 0; e < n_expert; ++e) {
                    const uint64_t base = e * per_expert;
                    for (uint64_t i = 0; i < n_embd; ++i) {      // out row
                        for (uint64_t j = 0; j < n_ff; ++j) {    // out col
                            const float v = in[static_cast<size_t>(base + j * n_embd + i)];
                            out[static_cast<size_t>(base + i * n_ff + j)] = v;
                        }
                    }
                }
                // out per expert laid out contiguously; reshape HF (n_expert,n_embd,n_ff).
                out_shape = {n_expert, n_embd, n_ff};
            }
            store_floats(tensor, out);
            tensor.shape = out_shape;
            hf_shape = out_shape;
        }

        if (spec->transpose_conv1d && tensor.shape.size() == 2 &&
            (ends_with(name, ".c_attn.weight") || ends_with(name, ".c_proj.weight") ||
             ends_with(name, ".c_fc.weight") || ends_with(name, ".c_fc2.weight"))) {
            std::vector<float> floats = to_floats(tensor);
            std::vector<float> transposed = transpose_floats(floats, tensor.shape[0], tensor.shape[1]);
            store_floats(tensor, transposed);
            hf_shape = {tensor.shape[1], tensor.shape[0]};
            // wire dims are reversed below, i.e. the original HF shape order
        } else if ((spec->regroup_interleaved || spec->regroup_grouped) &&
                   wire_name.find("attn_qkv") != std::string::npos && !tensor.shape.empty()) {
            const uint64_t rows = tensor.shape[0];
            const uint64_t cols = tensor.shape.size() > 1 ? tensor.shape[1] : 1;
            if (heads == 0 || cols == 0) {
                fail("qkv regroup tensor is malformed: " + name);
                return;
            }
            std::vector<float> floats = to_floats(tensor);
            std::vector<float> regrouped;
            if (spec->regroup_interleaved) {
                if (rows % (3 * heads) != 0) {
                    fail("interleaved qkv row count is not divisible by 3*heads: " + name);
                    return;
                }
                regrouped = regroup_qkv_interleaved(floats, rows, cols, heads);
            } else {
                if (kv == 0 || heads % kv != 0 || rows % (heads + 2 * kv) != 0) {
                    fail("grouped qkv row count disagrees with head geometry: " + name);
                    return;
                }
                regrouped = regroup_qkv_grouped(floats, rows, cols, heads, kv);
            }
            store_floats(tensor, regrouped);
        }

        emit_wire(tensor, wire_name, hf_shape, emitted);
    }

    // Zaya1 residual-scale emissions (pinned format_tensor_name yields).
    if (spec->id == SpecId::Zaya1) {
        for (const auto& entry : zaya_res) {
            const uint64_t bid = entry.first.first;
            const bool is_attn = entry.first.second == 0;
            const ZayaResParts& parts = entry.second;
            const std::vector<float> s_hs = to_floats(source_tensors[*parts.hs_scale]);
            const std::vector<float> b_hs = to_floats(source_tensors[*parts.hs_bias]);
            const std::vector<float> s_res = to_floats(source_tensors[*parts.res_scale]);
            const std::vector<float> b_res = to_floats(source_tensors[*parts.res_bias]);
            if (s_hs.size() != b_hs.size() || s_hs.size() != s_res.size() || s_hs.size() != b_res.size()) {
                fail("zaya1: residual scale part shapes disagree for layer " + std::to_string(bid));
                return;
            }
            const std::string base = "blk." + std::to_string(bid) +
                                     (is_attn ? ".attn_res_scale_hs" : ".ffn_res_scale_hs");
            const std::string base_res = "blk." + std::to_string(bid) +
                                         (is_attn ? ".attn_resid_scale" : ".ffn_resid_scale");
            auto emit_gen = [&](const std::string& wire_name, const std::vector<float>& values,
                                const std::vector<uint64_t>& shape) {
                SourceTensor gen;
                gen.name = "model.layers." + std::to_string(bid) + ".residual_scale";
                store_floats(gen, values);
                uint64_t dummy = 0;
                emit_wire(gen, wire_name, shape, dummy);
            };
            emit_gen(base + ".weight", s_hs, source_tensors[*parts.hs_scale].shape);
            emit_gen(base_res + ".weight", s_res, source_tensors[*parts.res_scale].shape);
            std::vector<float> bias(s_hs.size());
            for (size_t k = 0; k < s_hs.size(); ++k) bias[k] = b_hs[k] * s_hs[k] + b_res[k] * s_res[k];
            emit_gen(base_res + ".bias", bias, source_tensors[*parts.res_bias].shape);
        }
    }

    // Raon1Mini generated mHC tensors (pinned format_tensor_name yields).
    for (size_t k = 0; k < raon_mhc_pending.size(); ++k) {
        SourceTensor gen;
        gen.name = "raon_mhc";
        store_floats(gen, raon_mhc_pending[k].second);
        uint64_t dummy = 0;
        emit_wire(gen, raon_mhc_pending[k].first, raon_mhc_shapes[k].second, dummy);
        (void)dummy;
    }

    if (!report.unmapped_tensors.empty() && !options.allow_unmapped) {
        fail("unmapped tensors (no silent drops; pass allow_unmapped explicitly to proceed): " +
             [&report] {
                 std::string joined;
                 for (const std::string& name : report.unmapped_tensors) { if (!joined.empty()) joined += ", "; joined += name; }
                 return joined;
             }());
        return;
    }

    // LFM3 partial-rope freqs (pinned generate_extra_tensors).
    if (spec->id == SpecId::Lfm3) {
        const Json* rope_obj = cfg.rope_obj();
        const Json* full = rope_obj != nullptr ? rope_obj->find("full_attention") : nullptr;
        const double partial = obj_f64(full, {"partial_rotary_factor"}).value_or(1.0);
        const uint64_t head_dim = cfg.u64({"head_dim"}).value_or(0);
        if (head_dim == 0 || head_dim % 2 != 0) {
            fail("lfm3: rope freqs generation requires even head_dim");
            return;
        }
        const uint64_t rope_angles = static_cast<uint64_t>(partial * static_cast<double>(head_dim)) / 2;
        const uint64_t n_pairs = head_dim / 2;
        if (rope_angles == 0 || rope_angles > n_pairs) {
            fail("lfm3: partial rotary factor out of range");
            return;
        }
        ModelWireTensor rope_tensor;
        rope_tensor.name = "rope_freqs";
        rope_tensor.data_type = 0;
        rope_tensor.dimensions = {n_pairs};
        std::vector<float> freqs;
        for (uint64_t i = 0; i < n_pairs; ++i) freqs.push_back(i < rope_angles ? 1.0f : 1e30f);
        rope_tensor.bytes.resize(freqs.size() * sizeof(float));
        if (!freqs.empty()) std::memcpy(rope_tensor.bytes.data(), freqs.data(), freqs.size() * sizeof(float));
        out_file.tensors.push_back(std::move(rope_tensor));
    }

    // Llama3 rope_freqs generation (pinned LlamaModel/ExaoneModel logic).
    if (spec->gen_rope_freqs) {
        std::string rope_type = lower_ascii(cfg.rope_str("rope_type").value_or(cfg.rope_str("type").value_or("")));
        const Json* params = cfg.rope_params();
        if (params != nullptr && params->type == Json::Type::Object) {
            if (const Json* rt = params->find("rope_type")) {
                if (rt->type == Json::Type::String) rope_type = lower_ascii(rt->str);
            }
        }
        if (rope_type == "llama3") {
            const uint64_t dim = geom.head_dim.value_or(0);
            if (dim == 0 || dim % 2 != 0) {
                fail("llama3 rope_freqs generation requires an even head_dim");
                return;
            }
            const double base = cfg.rope_f64({"rope_theta"}).value_or(cfg.f64({"rope_theta"}).value_or(10000.0));
            const double factor = cfg.rope_f64({"factor"})
                                      .value_or(spec->id == SpecId::Exaone || spec->id == SpecId::Exaone4 ||
                                                        spec->id == SpecId::ExaoneMoe
                                                    ? 16.0
                                                    : 8.0);
            const double low_freq_factor = cfg.rope_f64({"low_freq_factor"}).value_or(1.0);
            const double high_freq_factor = cfg.rope_f64({"high_freq_factor"}).value_or(4.0);
            const double old_context = static_cast<double>(cfg.rope_u64({"original_max_position_embeddings"}).value_or(8192));
            ModelWireTensor rope_tensor;
            rope_tensor.name = "rope_freqs";
            rope_tensor.data_type = 0;
            rope_tensor.dimensions = {dim / 2};
            std::vector<float> freqs;
            for (uint64_t i = 0; i < dim / 2; ++i) {
                const double freq = 1.0 / std::pow(base, static_cast<double>(2 * i) / static_cast<double>(dim));
                const double wavelen = 2 * 3.14159265358979323846 / freq;
                double value = 1.0;
                if (wavelen < old_context / high_freq_factor) {
                    value = 1.0;
                } else if (wavelen > old_context / low_freq_factor) {
                    value = factor;
                } else {
                    const double smooth = (old_context / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor);
                    value = 1.0 / ((1.0 - smooth) / factor + smooth);
                }
                freqs.push_back(static_cast<float>(value));
            }
            rope_tensor.bytes.resize(freqs.size() * sizeof(float));
            if (!freqs.empty()) std::memcpy(rope_tensor.bytes.data(), freqs.data(), freqs.size() * sizeof(float));
            // Builders look up blk.{i}.rope_freqs.weight per layer; emit
            // one tensor per layer (previously a single bare "rope_freqs"
            // tensor that no builder binds).
            const uint64_t n_layers = geom.layers.value_or(0);
            for (uint64_t il = 0; il < n_layers; ++il) {
                ModelWireTensor per_layer = rope_tensor;
                per_layer.name = "blk." + std::to_string(il) + ".rope_freqs.weight";
                out_file.tensors.push_back(std::move(per_layer));
            }
        }
    }

    // MuseSpark: HF carries weightless QK norms; pinned conversion
    // synthesizes them (q scaled by qk_scale_factor, k ones) so the
    // plain 1/sqrt(head_dim) graph scale stays exact.
    if (spec->id == SpecId::MuseSpark && geom.layers && geom.head_dim) {
        const double qk_scale = cfg.f64({"qk_scale_factor"}).value_or(5.4730064863875);
        for (uint64_t il = 0; il < *geom.layers; ++il) {
            ModelWireTensor qn;
            qn.name = "blk." + std::to_string(il) + ".attn_q_norm.weight";
            qn.data_type = 0;
            qn.dimensions = {*geom.head_dim};
            qn.bytes.resize(static_cast<size_t>(*geom.head_dim * sizeof(float)));
            std::vector<float> qvals(static_cast<size_t>(*geom.head_dim), static_cast<float>(qk_scale));
            std::memcpy(qn.bytes.data(), qvals.data(), qn.bytes.size());
            out_file.tensors.push_back(std::move(qn));
            ModelWireTensor kn;
            kn.name = "blk." + std::to_string(il) + ".attn_k_norm.weight";
            kn.data_type = 0;
            kn.dimensions = {*geom.head_dim};
            kn.bytes.resize(static_cast<size_t>(*geom.head_dim * sizeof(float)));
            std::vector<float> kvals(static_cast<size_t>(*geom.head_dim), 1.0f);
            std::memcpy(kn.bytes.data(), kvals.data(), kn.bytes.size());
            out_file.tensors.push_back(std::move(kn));
        }
    }

    out_file.metadata.emplace_back("general.architecture", ModelWireValue::make_string(spec->wire_arch));
    out_file.metadata.emplace_back("general.name", ModelWireValue::make_string(leaf_name(input_dir)));
    if (spec->legacy_meta) {
        uint64_t hidden_size = cfg.u64({"hidden_size"}).value_or(0);
        uint64_t head_count = cfg.u64({"num_attention_heads"}).value_or(0);
        uint64_t head_dim = cfg.u64({"head_dim"}).value_or(
            head_count != 0 ? hidden_size / head_count : 0);
        out_file.metadata.emplace_back("general.file_type", ModelWireValue::make_uint32(1));
        emit_legacy_metadata(*spec, cfg, hidden_size,
                             cfg.u64({"intermediate_size"}).value_or(0),
                             cfg.u64({"num_hidden_layers"}).value_or(0),
                             head_count, head_count_kv, head_dim, has_attention_bias, out_file);
    } else {
        out_file.metadata.emplace_back("general.file_type", ModelWireValue::make_uint32(1));
        if (spec->generic_meta) {
            std::string meta_error;
            if (!emit_generic_metadata(*spec, cfg, geom, out_file, meta_error)) {
                fail(meta_error);
                return;
            }
        }
        emit_arch_metadata(*spec, cfg, geom, out_file, rope_attn_factor,
                           is_eagle ? &eagle_target : nullptr);
        if (spec->xielu_scalars && geom.layers) {
            // Pinned emits each array only once every layer's scalar was seen.
            auto emit_xielu = [&out_file, &geom](const char* key, const std::map<uint64_t, float>& values) {
                if (values.size() != *geom.layers) return;
                std::vector<float> ordered;
                ordered.reserve(values.size());
                for (const auto& entry : values) ordered.push_back(entry.second);
                out_file.metadata.emplace_back(key, ModelWireValue::make_float32_array(ordered));
            };
            emit_xielu("xielu.alpha_n", xielu_alpha_n);
            emit_xielu("xielu.alpha_p", xielu_alpha_p);
            emit_xielu("xielu.beta", xielu_beta);
            emit_xielu("xielu.eps", xielu_eps);
        }
    }
    if (spec->id == SpecId::Apertus1p5) {
        const auto eot = added_token_ids.find("<|assistant_end|>");
        const auto eom = added_token_ids.find("<|tools_suffix|>");
        if (eot == added_token_ids.end() || eom == added_token_ids.end()) {
            fail("apertus1p5 requires <|assistant_end|> and <|tools_suffix|> in tokenizer.json added_tokens");
            return;
        }
        out_file.metadata.emplace_back("tokenizer.ggml.eot_token_id",
                                       ModelWireValue::make_uint32(static_cast<uint32_t>(eot->second)));
        out_file.metadata.emplace_back("tokenizer.ggml.eom_token_id",
                                       ModelWireValue::make_uint32(static_cast<uint32_t>(eom->second)));
    }
    if (spec->id == SpecId::Talkie && talkie_logit_scale) {
        out_file.metadata.emplace_back(spec->wire_arch + std::string(".logit_scale"),
                                       ModelWireValue::make_float32(*talkie_logit_scale));
    }
    if (spec->id == SpecId::Jais && jais_max_alibi_bias) {
        out_file.metadata.emplace_back(spec->wire_arch + std::string(".attention.max_alibi_bias"),
                                       ModelWireValue::make_float32(static_cast<float>(*jais_max_alibi_bias)));
    }
    if ((spec->id == SpecId::Ernie4_5 || spec->id == SpecId::Ernie4_5_Moe) && use_spm) {
        // Pinned Ernie4_5Model.set_vocab forwards add_prefix_space from
        // tokenizer_config.json after the sentencepiece vocab.
        if (auto tc_text = read_text_file(tokenizer_dir + "/tokenizer_config.json")) {
            if (auto tc = parse_json_text(*tc_text); tc && tc->type == Json::Type::Object) {
                if (const Json* flag = tc->find("add_prefix_space");
                    flag != nullptr && flag->type == Json::Type::Bool) {
                    out_file.metadata.emplace_back("tokenizer.ggml.add_space_prefix",
                                                   ModelWireValue::make_bool(flag->boolean));
                }
            }
        }
    }
    if (spec->id == SpecId::Glm4 || spec->id == SpecId::Glm4Moe || spec->id == SpecId::GlmDsa ||
        spec->id == SpecId::Glm4MoeLite) {
        // Pinned _set_vocab_glm / Glm4Model vocab specials (SolarOpen
        // branch overrides bos/unk/eot targets).
        bool solar = false;
        if (const Json* a = cfg.find("architectures");
            a != nullptr && a->type == Json::Type::Array && !a->array.empty() &&
            a->array[0].type == Json::Type::String && a->array[0].str == "SolarOpenForCausalLM") {
            solar = true;
        }
        if (solar) {
            if (auto it = added_token_ids.find("<|startoftext|>"); it != added_token_ids.end()) {
                bos_id = static_cast<uint32_t>(it->second);
            }
            if (auto it = added_token_ids.find("<unk>"); it != added_token_ids.end()) {
                unknown_id = static_cast<uint32_t>(it->second);
            }
            if (auto it = added_token_ids.find("<|endoftext|>"); it != added_token_ids.end()) {
                eos_id = static_cast<uint32_t>(it->second);
                out_file.metadata.emplace_back("tokenizer.ggml.eot_token_id",
                                               ModelWireValue::make_uint32(static_cast<uint32_t>(it->second)));
            }
        } else {
            if (auto it = added_token_ids.find("[gMASK]"); it != added_token_ids.end()) {
                bos_id = static_cast<uint32_t>(it->second);
            }
            if (auto it = added_token_ids.find("<|user|>"); it != added_token_ids.end()) {
                out_file.metadata.emplace_back("tokenizer.ggml.eot_token_id",
                                               ModelWireValue::make_uint32(static_cast<uint32_t>(it->second)));
            }
            if (auto it = added_token_ids.find("<|endoftext|>"); it != added_token_ids.end()) {
                unknown_id = static_cast<uint32_t>(it->second);
            }
            if (auto it = added_token_ids.find("<|observation|>"); it != added_token_ids.end()) {
                out_file.metadata.emplace_back("tokenizer.ggml.eom_token_id",
                                               ModelWireValue::make_uint32(static_cast<uint32_t>(it->second)));
            }
        }
    }
    if (spec->id == SpecId::Plamo2 || spec->id == SpecId::Plamo3) {
        // Pinned _set_vocab_plamo: eot by token text + add_space_prefix false.
        const char* eot_text = spec->id == SpecId::Plamo2 ? "<|plamo:op|>" : "<|plamo:tag|>";
        if (auto it = token_ids.find(eot_text); it != token_ids.end()) {
            out_file.metadata.emplace_back("tokenizer.ggml.eot_token_id",
                                           ModelWireValue::make_uint32(it->second));
        }
        out_file.metadata.emplace_back("tokenizer.ggml.add_space_prefix",
                                       ModelWireValue::make_bool(false));
        if (auto tc_text = read_text_file(tokenizer_dir + "/tokenizer_config.json")) {
            if (auto tc = parse_json_text(*tc_text); tc && tc->type == Json::Type::Object) {
                if (const Json* ab = tc->find("add_bos_token");
                    ab != nullptr && ab->type == Json::Type::Bool) {
                    out_file.metadata.emplace_back("tokenizer.ggml.add_bos_token",
                                                   ModelWireValue::make_bool(ab->boolean));
                }
                if (const Json* ae = tc->find("add_eos_token");
                    ae != nullptr && ae->type == Json::Type::Bool) {
                    out_file.metadata.emplace_back("tokenizer.ggml.add_eos_token",
                                                   ModelWireValue::make_bool(ae->boolean));
                }
            }
        }
    }
    if (spec->id == SpecId::Metis16) {
        // Pinned Metis16Model.set_vocab registers first eos list entry as eot.
        if (const Json* eos_list = cfg.find("eos_token_id");
            eos_list != nullptr && eos_list->type == Json::Type::Array && !eos_list->array.empty()) {
            if (auto first = json_u64(&eos_list->array[0])) {
                out_file.metadata.emplace_back("tokenizer.ggml.eot_token_id",
                                               ModelWireValue::make_uint32(static_cast<uint32_t>(*first)));
            }
        }
    }
    if (spec->id == SpecId::Beam) {
        // Pinned BeamModel.set_vocab registers <|return|> as eot.
        if (auto it = token_ids.find("<|return|>"); it != token_ids.end()) {
            out_file.metadata.emplace_back("tokenizer.ggml.eot_token_id",
                                           ModelWireValue::make_uint32(it->second));
        } else if (auto it = added_token_ids.find("<|return|>"); it != added_token_ids.end()) {
            out_file.metadata.emplace_back("tokenizer.ggml.eot_token_id",
                                           ModelWireValue::make_uint32(static_cast<uint32_t>(it->second)));
        }
    }
    if (spec->id == SpecId::ChatGlm) {
        // Pinned ChatGLMModel.set_gguf_parameters adds add_bos_token(False);
        // the non-chatglm3 vocab branch registers eos/unk=<|endoftext|> and
        // eot=<|user|> from the added vocabulary.
        out_file.metadata.emplace_back("tokenizer.ggml.add_bos_token",
                                       ModelWireValue::make_bool(false));
        if (!chatglm3) {
            if (auto it = added_token_ids.find("<|endoftext|>"); it != added_token_ids.end()) {
                eos_id = static_cast<uint32_t>(it->second);
                unknown_id = static_cast<uint32_t>(it->second);
            }
            if (auto it = added_token_ids.find("<|user|>"); it != added_token_ids.end()) {
                out_file.metadata.emplace_back("tokenizer.ggml.eot_token_id",
                                               ModelWireValue::make_uint32(static_cast<uint32_t>(it->second)));
            }
        }
    }
    if (spec->id == SpecId::Laguna || spec->id == SpecId::Ricursive) {
        // Pinned LagunaModel.set_vocab registers the non-bos eos list entry
        // (</assistant>) as eot.
        const Json* eos_list = cfg.find("eos_token_id");
        if (eos_list != nullptr && eos_list->type == Json::Type::Array) {
            const auto bos_cfg = cfg.u64({"bos_token_id"});
            for (const Json& item : eos_list->array) {
                auto id = json_u64(&item);
                if (id && (!bos_cfg || *id != *bos_cfg)) {
                    out_file.metadata.emplace_back("tokenizer.ggml.eot_token_id",
                                                   ModelWireValue::make_uint32(static_cast<uint32_t>(*id)));
                    break;
                }
            }
        }
    }
    out_file.metadata.emplace_back("tokenizer.ggml.model", ModelWireValue::make_string(tokenizer_model));
    if (use_spm) {
        // Pinned _set_vocab_sentencepiece emission order: model, pre, tokens,
        // scores, token_type, then special token ids.
        out_file.metadata.emplace_back("tokenizer.ggml.pre",
                                       ModelWireValue::make_string(chatglm3 ? "chatglm-spm" : "default"));
    }
    out_file.metadata.emplace_back("tokenizer.ggml.tokens", ModelWireValue::make_string_array(tokens));
    if (use_spm) {
        out_file.metadata.emplace_back("tokenizer.ggml.scores", ModelWireValue::make_float32_array(spm_scores));
        out_file.metadata.emplace_back("tokenizer.ggml.token_type", ModelWireValue::make_int32_array(spm_types));
    }
    if (!merges.empty()) {
        out_file.metadata.emplace_back("tokenizer.ggml.merges", ModelWireValue::make_string_array(std::move(merges)));
    }
    if (hunyuan_bos_override) bos_id = *hunyuan_bos_override;
    if (hunyuan_eot_override) {
        out_file.metadata.emplace_back("tokenizer.ggml.eot_token_id",
                                       ModelWireValue::make_uint32(*hunyuan_eot_override));
    }
    if (!minimax_suppress.empty()) {
        out_file.metadata.emplace_back("tokenizer.ggml.suppress_tokens",
                                       ModelWireValue::make_uint32_array(minimax_suppress));
    }
    auto add_u32_meta = [&out_file](const std::string& key, uint64_t value) {
        out_file.metadata.emplace_back(key, ModelWireValue::make_uint32(static_cast<uint32_t>(value)));
    };
    if (bos_id) add_u32_meta("tokenizer.ggml.bos_token_id", *bos_id);
    if (eos_id) add_u32_meta("tokenizer.ggml.eos_token_id", *eos_id);
    if (unknown_id) add_u32_meta("tokenizer.ggml.unknown_token_id", *unknown_id);
    if (sep_id) add_u32_meta("tokenizer.ggml.seperator_token_id", *sep_id);
    if (pad_id) add_u32_meta("tokenizer.ggml.padding_token_id", *pad_id);
    if (mask_id) add_u32_meta("tokenizer.ggml.mask_token_id", *mask_id);
    if (spec->id == SpecId::Ergo && use_spm) {
        // Pinned ErgoModel.set_vocab reads normalizer_spec.add_dummy_prefix
        // from tokenizer.model (proto default true when absent).
        out_file.metadata.emplace_back("tokenizer.ggml.add_space_prefix",
                                       ModelWireValue::make_bool(spm_add_dummy_prefix.value_or(true)));
    }
    if (spec->id == SpecId::Jamba && !use_spm) {
        // Pinned JambaModel.set_vocab (llama_hf branch) adds
        // add_space_prefix=False.
        out_file.metadata.emplace_back("tokenizer.ggml.add_space_prefix",
                                       ModelWireValue::make_bool(false));
    }
    if (use_spm && spec->id == SpecId::Gemma2) {
        // Pinned Gemma2Model.set_vocab registers eot=107 (the prefix/suffix/
        // middle/fsep registrations have no writer handler and are dropped
        // by the pinned writer with a warning, so they are not emitted here).
        add_u32_meta("tokenizer.ggml.eot_token_id", 107);
    }

    if (nvfp4_w4a16 && !nvfp4_prec_names.empty()) {
        // Pinned _tag_prec_a4 emission (W4A16_NVFP4 tensors cannot use
        // 4-bit activations): sorted names + false flags.
        std::sort(nvfp4_prec_names.begin(), nvfp4_prec_names.end());
        nvfp4_prec_names.erase(std::unique(nvfp4_prec_names.begin(), nvfp4_prec_names.end()),
                               nvfp4_prec_names.end());
        erase_meta_key(out_file, "general.tensor_extra.name");
        out_file.metadata.emplace_back("general.tensor_extra.name",
                                       ModelWireValue::make_string_array(nvfp4_prec_names));
        meta_bool_array(out_file, "general.tensor_extra.prec_a4",
                        std::vector<bool>(nvfp4_prec_names.size(), false));
    }

    // .quant is the primary native output: an output path ending in ".quant"
    // writes the native QUA1 container (wire section, lossless); every other
    // path keeps the GGUF bridge container (write_model_wire_file).
    ModelWireIoResult io;
    if (output_path.size() >= 6 &&
        output_path.compare(output_path.size() - 6, 6, ".quant") == 0) {
        write_quant_wire_file(output_path, out_file, io);
    } else {
        write_model_wire_file(output_path, out_file, io);
    }
    if (!io.ok) { fail("writing output failed: " + io.error); return; }
    report.ok = true;
}

} // namespace adapters
} // namespace quant
