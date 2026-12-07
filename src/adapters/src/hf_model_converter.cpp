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
#include "adapters/model_wire.h"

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

// ---- minimal JSON (order-preserving objects) -------------------------------

struct Json {
    enum class Type { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool boolean = false;
    double number = 0.0;
    std::string str;
    std::vector<Json> array;
    std::vector<std::pair<std::string, Json>> object;

    [[nodiscard]] const Json* find(const std::string& key) const {
        if (type != Type::Object) return nullptr;
        for (const auto& entry : object) {
            if (entry.first == key) return &entry.second;
        }
        return nullptr;
    }
};

struct JsonParser {
    const char* p = nullptr;
    const char* end = nullptr;
    bool ok = true;

    void ws() { while (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p; }

    Json value() {
        ws();
        Json out;
        if (p >= end) { ok = false; return out; }
        switch (*p) {
            case '{': {
                out.type = Json::Type::Object;
                ++p;
                ws();
                if (p < end && *p == '}') { ++p; return out; }
                while (true) {
                    Json key = value();
                    if (key.type != Json::Type::String) { ok = false; return out; }
                    ws();
                    if (p >= end || *p != ':') { ok = false; return out; }
                    ++p;
                    Json val = value();
                    out.object.emplace_back(std::move(key.str), std::move(val));
                    ws();
                    if (p < end && *p == ',') { ++p; continue; }
                    if (p < end && *p == '}') { ++p; return out; }
                    ok = false;
                    return out;
                }
            }
            case '[': {
                out.type = Json::Type::Array;
                ++p;
                ws();
                if (p < end && *p == ']') { ++p; return out; }
                while (true) {
                    out.array.push_back(value());
                    ws();
                    if (p < end && *p == ',') { ++p; continue; }
                    if (p < end && *p == ']') { ++p; return out; }
                    ok = false;
                    return out;
                }
            }
            case '"': {
                out.type = Json::Type::String;
                ++p;
                while (p < end && *p != '"') {
                    if (*p == '\\' && p + 1 < end) {
                        ++p;
                        switch (*p) {
                            case 'n': out.str.push_back('\n'); break;
                            case 't': out.str.push_back('\t'); break;
                            case 'r': out.str.push_back('\r'); break;
                            case 'b': out.str.push_back('\b'); break;
                            case 'f': out.str.push_back('\f'); break;
                            case 'u': {
                                if (p + 4 >= end) { ok = false; return out; }
                                unsigned code = 0;
                                for (int i = 1; i <= 4; ++i) {
                                    char c = p[i];
                                    code <<= 4;
                                    if (c >= '0' && c <= '9') code += static_cast<unsigned>(c - '0');
                                    else if (c >= 'a' && c <= 'f') code += static_cast<unsigned>(c - 'a' + 10);
                                    else if (c >= 'A' && c <= 'F') code += static_cast<unsigned>(c - 'A' + 10);
                                    else { ok = false; return out; }
                                }
                                p += 4;
                                // Encode as UTF-8 (BMP only; surrogate pairs in
                                // tokenizer strings are not expected in-scope).
                                if (code < 0x80) {
                                    out.str.push_back(static_cast<char>(code));
                                } else if (code < 0x800) {
                                    out.str.push_back(static_cast<char>(0xC0 | (code >> 6)));
                                    out.str.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                                } else {
                                    out.str.push_back(static_cast<char>(0xE0 | (code >> 12)));
                                    out.str.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
                                    out.str.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                                }
                                break;
                            }
                            default: out.str.push_back(*p); break;
                        }
                        ++p;
                    } else {
                        out.str.push_back(*p);
                        ++p;
                    }
                }
                if (p >= end) { ok = false; return out; }
                ++p;
                return out;
            }
            case 't':
                if (end - p >= 4 && std::strncmp(p, "true", 4) == 0) { p += 4; out.type = Json::Type::Bool; out.boolean = true; return out; }
                ok = false;
                return out;
            case 'f':
                if (end - p >= 5 && std::strncmp(p, "false", 5) == 0) { p += 5; out.type = Json::Type::Bool; out.boolean = false; return out; }
                ok = false;
                return out;
            case 'n':
                if (end - p >= 4 && std::strncmp(p, "null", 4) == 0) { p += 4; return out; }
                ok = false;
                return out;
            default: {
                // Copy only the number token (JSON number characters), never
                // the rest of the document: copying the suffix per number made
                // parsing a large tokenizer vocabulary quadratic.
                const char* token_end = p;
                while (token_end < end) {
                    const char c = *token_end;
                    if ((c >= '0' && c <= '9') || c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-') {
                        ++token_end;
                    } else {
                        break;
                    }
                }
                char buffer[64];
                const size_t token_len = static_cast<size_t>(token_end - p);
                if (token_len == 0 || token_len >= sizeof(buffer)) { ok = false; return out; }
                std::memcpy(buffer, p, token_len);
                buffer[token_len] = '\0';
                char* stop = nullptr;
                const double v = std::strtod(buffer, &stop);
                if (stop != buffer + token_len) { ok = false; return out; }
                p = token_end;
                out.type = Json::Type::Number;
                out.number = v;
                return out;
            }
        }
    }
};

std::optional<Json> parse_json_text(const std::string& text) {
    JsonParser parser{text.data(), text.data() + text.size(), true};
    Json value = parser.value();
    parser.ws();
    if (!parser.ok || parser.p != parser.end) return std::nullopt;
    return value;
}

std::optional<std::string> read_text_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return std::nullopt;
    const std::streamoff size = in.tellg();
    if (size < 0) return std::nullopt;
    in.seekg(0, std::ios::beg);
    std::string text(static_cast<size_t>(size), '\0');
    if (size > 0 && !in.read(text.data(), size)) return std::nullopt;
    return text;
}

bool file_exists(const std::string& path) {
    std::error_code ec;
    return std::filesystem::is_regular_file(path, ec);
}

std::optional<uint64_t> json_u64(const Json* value) {
    if (value == nullptr || value->type != Json::Type::Number) return std::nullopt;
    if (value->number < 0 || std::floor(value->number) != value->number) return std::nullopt;
    return static_cast<uint64_t>(value->number);
}

std::optional<double> json_f64(const Json* value) {
    if (value == nullptr || value->type != Json::Type::Number) return std::nullopt;
    return value->number;
}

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

// ---- config view (top-level overlaid by text_config, as pinned TextModel) --

std::optional<uint64_t> obj_u64(const Json* obj, std::initializer_list<const char*> keys) {
    if (obj == nullptr) return std::nullopt;
    for (const char* key : keys) {
        if (auto v = json_u64(obj->find(key))) return v;
    }
    return std::nullopt;
}

std::optional<double> obj_f64(const Json* obj, std::initializer_list<const char*> keys) {
    if (obj == nullptr) return std::nullopt;
    for (const char* key : keys) {
        if (auto v = json_f64(obj->find(key))) return v;
    }
    return std::nullopt;
}

struct Cfg {
    const Json* root = nullptr;
    const Json* text = nullptr; // text_config object, if any (merged over root)

    [[nodiscard]] const Json* find(const std::string& key) const {
        if (text != nullptr) {
            if (const Json* value = text->find(key)) return value;
        }
        return root != nullptr ? root->find(key) : nullptr;
    }
    [[nodiscard]] std::optional<uint64_t> u64(std::initializer_list<const char*> keys) const {
        for (const char* key : keys) {
            if (auto v = json_u64(find(key))) return v;
        }
        return std::nullopt;
    }
    [[nodiscard]] std::optional<double> f64(std::initializer_list<const char*> keys) const {
        for (const char* key : keys) {
            if (auto v = json_f64(find(key))) return v;
        }
        return std::nullopt;
    }
    [[nodiscard]] std::optional<bool> boolean(const char* key) const {
        const Json* value = find(key);
        if (value != nullptr && value->type == Json::Type::Bool) return value->boolean;
        return std::nullopt;
    }
    [[nodiscard]] const Json* rope_obj() const {
        if (const Json* value = find("rope_parameters")) return value;
        return find("rope_scaling");
    }
    // rope_parameters with the pinned full_attention sub-object selected.
    [[nodiscard]] const Json* rope_params() const {
        const Json* obj = rope_obj();
        if (obj != nullptr && obj->type == Json::Type::Object) {
            if (const Json* sub = obj->find("full_attention")) return sub;
        }
        return obj;
    }
    [[nodiscard]] std::optional<double> rope_f64(std::initializer_list<const char*> keys) const {
        return obj_f64(rope_params(), keys);
    }
    [[nodiscard]] std::optional<uint64_t> rope_u64(std::initializer_list<const char*> keys) const {
        return obj_u64(rope_params(), keys);
    }
    [[nodiscard]] std::optional<std::string> rope_str(const char* key) const {
        const Json* obj = rope_obj();
        const Json* value = obj != nullptr ? obj->find(key) : nullptr;
        if (value != nullptr && value->type == Json::Type::String) return value->str;
        return std::nullopt;
    }
    [[nodiscard]] std::optional<std::vector<double>> rope_f64_array(const char* key) const {
        const Json* obj = rope_obj();
        const Json* value = obj != nullptr ? obj->find(key) : nullptr;
        if (value == nullptr || value->type != Json::Type::Array) return std::nullopt;
        std::vector<double> out;
        for (const Json& item : value->array) {
            auto v = json_f64(&item);
            if (!v) return std::nullopt;
            out.push_back(*v);
        }
        return out;
    }
};

// ---- safetensors input ------------------------------------------------------

struct SourceTensor {
    std::string name;
    std::vector<uint64_t> shape;     // HF order
    std::vector<uint8_t> f32_bytes;  // row-major F32 payload (no float-vector copy)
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

    for (const auto& entry : header->object) {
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
        tensor.f32_bytes.resize(static_cast<size_t>(elems * sizeof(float)));
        if (dtype->str == "F32") {
            if (byte_len != elems * 4) { error = "F32 tensor byte length mismatch: " + entry.first; return false; }
            if (byte_len != 0) std::memcpy(tensor.f32_bytes.data(), base, static_cast<size_t>(byte_len));
        } else if (dtype->str == "F16") {
            if (byte_len != elems * 2) { error = "F16 tensor byte length mismatch: " + entry.first; return false; }
            float* out = reinterpret_cast<float*>(tensor.f32_bytes.data());
            for (uint64_t i = 0; i < elems; ++i) {
                uint16_t bits = 0;
                std::memcpy(&bits, base + i * 2, 2);
                out[i] = fp16_to_float(bits);
            }
        } else if (dtype->str == "BF16") {
            if (byte_len != elems * 2) { error = "BF16 tensor byte length mismatch: " + entry.first; return false; }
            float* out = reinterpret_cast<float*>(tensor.f32_bytes.data());
            for (uint64_t i = 0; i < elems; ++i) {
                uint16_t bits = 0;
                std::memcpy(&bits, base + i * 2, 2);
                out[i] = bf16_to_float(bits);
            }
        } else {
            error = "unsupported safetensors dtype '" + dtype->str + "' for tensor " + entry.first +
                    " (supported: F32, F16, BF16)";
            return false;
        }
        tensors.push_back(std::move(tensor));
    }
    return true;
}

// Single-file model.safetensors, or sharded via model.safetensors.index.json
// (weight_map tensor -> shard file). Shards are read in sorted name order.
bool read_safetensors_dir(const std::string& input_dir, std::vector<SourceTensor>& tensors, std::string& error) {
    const std::string single = input_dir + "/model.safetensors";
    if (file_exists(single)) return read_safetensors_file(single, tensors, error);
    const std::string index_path = input_dir + "/model.safetensors.index.json";
    auto index_text = read_text_file(index_path);
    if (!index_text) {
        error = "missing model.safetensors (and no model.safetensors.index.json) in input directory: " + input_dir;
        return false;
    }
    auto index = parse_json_text(*index_text);
    if (!index || index->type != Json::Type::Object) { error = "model.safetensors.index.json is not a valid JSON object"; return false; }
    const Json* weight_map = index->find("weight_map");
    if (weight_map == nullptr || weight_map->type != Json::Type::Object || weight_map->object.empty()) {
        error = "model.safetensors.index.json weight_map is missing or empty";
        return false;
    }
    std::set<std::string> shards;
    for (const auto& entry : weight_map->object) {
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
    if (tensors.size() != weight_map->object.size()) {
        error = "sharded safetensors tensor count disagrees with weight_map";
        return false;
    }
    return true;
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
};

// Per-expert tensor pattern: hf contains "{bid}" and "{eid}"; wire contains "{bid}".
struct ExpertRule {
    const char* hf;
    const char* wire;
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
    bool spm_tokenizer = false;        // upstream vocab is sentencepiece (deferred)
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
            spec.hf_archs = {"LlamaForCausalLM", "LLaMAForCausalLM", "LlamaModel", "MistralForCausalLM", "llama"};
            spec.rules = llama_family_rules(false, false, true);
            spec.tokenizer_model = "llama";
            spec.legacy_meta = true;
            spec.permute_qk = true;
            spec.multimodal_skip = false;
            spec.gen_rope_freqs = true;
            out.push_back(std::move(spec));
        }
        {   // qwen2 (legacy L8 emission preserved)
            ArchSpec spec;
            spec.id = SpecId::Qwen2;
            spec.wire_arch = "qwen2";
            spec.hf_archs = {"Qwen2ForCausalLM", "Qwen2Model", "KORMoForCausalLM", "qwen2"};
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
            spec.hf_archs = {"GraniteForCausalLM", "granite"};
            spec.rules = llama_family_rules(false, false, false);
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

struct Geometry {
    std::optional<uint64_t> hidden;
    std::optional<uint64_t> layers;
    std::optional<uint64_t> heads;
    std::optional<uint64_t> kv_heads;
    std::optional<uint64_t> head_dim_cfg;
    std::optional<uint64_t> head_dim; // cfg head_dim or hidden/heads
};

Geometry read_geometry(const Cfg& cfg) {
    Geometry geom;
    geom.hidden = cfg.u64({"hidden_size", "n_embd", "dim", "model_dim"});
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

void meta_u32(ModelWireFile& file, const std::string& key, uint64_t value) {
    file.metadata.emplace_back(key, ModelWireValue::make_uint32(static_cast<uint32_t>(value)));
}
void meta_f32(ModelWireFile& file, const std::string& key, double value) {
    file.metadata.emplace_back(key, ModelWireValue::make_float32(static_cast<float>(value)));
}
void meta_bool(ModelWireFile& file, const std::string& key, bool value) {
    file.metadata.emplace_back(key, ModelWireValue::make_bool(value));
}
void meta_str(ModelWireFile& file, const std::string& key, const std::string& value) {
    file.metadata.emplace_back(key, ModelWireValue::make_string(value));
}

std::string arch_key(const std::string& arch, const char* suffix) {
    return arch + suffix;
}

// TextModel base metadata emission (pinned base.py set_gguf_parameters
// subset used by L8: scalars only when present in config). Returns false
// (with `error`) on an unsupported gating value.
// NOTE: pinned set_gguf_parameters has no attention.bias emission; that key
// is legacy llama/qwen2 only (see emit_legacy_metadata).
bool emit_generic_metadata(const ArchSpec& spec, const Cfg& cfg, const Geometry& geom,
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

std::vector<uint64_t> openelm_ffn_dims(const Cfg& cfg) {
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

std::optional<double> partial_rotary_factor(const Cfg& cfg) {
    if (auto v = cfg.f64({"partial_rotary_factor", "rope_pct", "rope_percent"})) return v;
    if (auto v = cfg.rope_f64({"partial_rotary_factor", "rope_pct", "rope_percent"})) return v;
    return std::nullopt;
}

// String-array config pattern, e.g. layer_types -> sliding_attention booleans.
// Returns nullopt when the key is absent or not an array of strings.
std::optional<std::vector<bool>> cfg_bool_pattern(const Cfg& cfg, const char* key, const char* positive) {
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
void emit_arch_metadata(const ArchSpec& spec, const Cfg& cfg, const Geometry& geom,
                        ModelWireFile& file, std::optional<double> rope_attn_factor) {
    const std::string arch = spec.wire_arch;
    switch (spec.id) {
        case SpecId::Granite:
        case SpecId::GraniteSwa:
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
            if (spec.id == SpecId::Granite || spec.id == SpecId::GraniteSwa) {
                if (geom.hidden && geom.heads && *geom.heads != 0) rope_dim = *geom.hidden / *geom.heads;
            } else {
                rope_dim = geom.head_dim;
            }
            if (rope_dim) meta_u32(file, arch_key(arch, ".rope.dimension_count"), *rope_dim);
            if (spec.id == SpecId::Granite || spec.id == SpecId::GraniteSwa) {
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
            if (spec.id == SpecId::GraniteSwa) {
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
        case SpecId::Gemma2: {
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
            if (spec.id == SpecId::Gemma2) {
                if (auto v = cfg.f64({"attn_logit_softcapping"})) meta_f32(file, arch_key(arch, ".attn_logit_softcapping"), *v);
                if (auto v = cfg.f64({"final_logit_softcapping"})) meta_f32(file, arch_key(arch, ".final_logit_softcapping"), *v);
                if (auto v = cfg.u64({"sliding_window"})) meta_u32(file, arch_key(arch, ".attention.sliding_window"), *v);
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
        default:
            break;
    }
}

// Legacy L8 llama/qwen2 emission, preserved byte-for-byte in key set/order.
void emit_legacy_metadata(const ArchSpec& spec, const Cfg& cfg, uint64_t hidden_size, uint64_t intermediate_size,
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
    if (!config_text) { fail("missing config.json in input directory: " + input_dir); return; }
    auto config = parse_json_text(*config_text);
    if (!config || config->type != Json::Type::Object) { fail("config.json is not a valid JSON object"); return; }

    Cfg cfg;
    cfg.root = &*config;
    cfg.text = config->find("text_config");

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
        if (spec == nullptr) {
            fail("unsupported or missing architectures[0] in config.json: '" + hf_arch +
                 "' (model_type '" + model_type + "'; other architectures are tracked follow-ups)");
            return;
        }
    }
    report.architecture = spec->wire_arch;

    const Geometry geom = read_geometry(cfg);
    uint64_t head_count_kv = geom.kv_heads.value_or(geom.heads.value_or(0));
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

    // Tokenizer first: vocab determines token count and special ids.
    auto tokenizer_text = read_text_file(input_dir + "/tokenizer.json");
    if (!tokenizer_text) {
        fail(std::string("missing tokenizer.json in input directory (sentencepiece .model export is a tracked follow-up") +
             (spec->spm_tokenizer ? std::string("; architecture '") + spec->wire_arch +
                                         "' normally ships tokenizer.model, which is not yet supported here)"
                                  : std::string(")")));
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
    std::vector<std::string> tokens(vocab_obj->object.size());
    std::map<std::string, uint32_t> token_ids;
    for (const auto& entry : vocab_obj->object) {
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
    if (vocab_size_config && *vocab_size_config != tokens.size()) {
        fail("config vocab_size disagrees with tokenizer.json vocab size");
        return;
    }

    std::vector<std::string> merges;
    if (model_obj != nullptr) {
        if (const Json* merges_obj = model_obj->find("merges")) {
            if (merges_obj->type != Json::Type::Array) { fail("tokenizer.json model.merges is not an array"); return; }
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

    // tokenizer.json added_tokens (apertus1p5 eot/eom lookup; ids may exceed vocab).
    std::map<std::string, uint64_t> added_token_ids;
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

    std::optional<uint32_t> bos_id, eos_id, unknown_id;
    if (auto tc_text = read_text_file(input_dir + "/tokenizer_config.json")) {
        auto tc = parse_json_text(*tc_text);
        if (tc && tc->type == Json::Type::Object) {
            auto special_id = [&token_ids, &fail](const Json* obj, const char* key) -> std::optional<uint32_t> {
                const Json* v = obj->find(key);
                if (v == nullptr) return std::nullopt;
                if (v->type == Json::Type::String) {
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
        }
    }

    // Phi3: GPT2Tokenizer checkpoints use the gpt2 vocab export instead of SPM.
    // Gemma3: sentencepiece when tokenizer.model is present, gpt2 otherwise.
    std::string tokenizer_model = spec->tokenizer_model;
    if (spec->id == SpecId::Gemma3 && !file_exists(input_dir + "/tokenizer.model")) {
        tokenizer_model = "gpt2";
    }
    if (spec->id == SpecId::Phi3 || spec->id == SpecId::PhiMoe) {
        if (auto tc_text = read_text_file(input_dir + "/tokenizer_config.json")) {
            if (auto tc = parse_json_text(*tc_text)) {
                if (const Json* tc_class = tc->find("tokenizer_class")) {
                    if (tc_class->type == Json::Type::String && tc_class->str == "GPT2Tokenizer") {
                        tokenizer_model = "gpt2";
                    }
                }
            }
        }
    }

    std::vector<SourceTensor> source_tensors;
    std::string st_error;
    if (!read_safetensors_dir(input_dir, source_tensors, st_error)) {
        fail(st_error);
        return;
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
            const uint64_t rope_dims = (spec->id == SpecId::Phi3 || spec->id == SpecId::PhiMoe)
                ? (geom.hidden && geom.heads && *geom.heads != 0
                       ? static_cast<uint64_t>(cfg.rope_f64({"partial_rotary_factor"}).value_or(partial_rotary_factor(cfg).value_or(1.0)) *
                                               static_cast<double>(*geom.hidden)) / *geom.heads
                       : 0)
                : geom.head_dim.value_or(0);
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

    // StableLM: stack per-head q/k layernorms before the main mapping pass.
    std::set<size_t> consumed;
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
                if (expected_experts && group.members.size() != *expected_experts) {
                    fail("expert count for layer " + std::to_string(entry.first.first) + " (" +
                         std::to_string(group.members.size()) + ") disagrees with config (" +
                         std::to_string(*expected_experts) + "): " + entry.first.second);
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
        // Pinned TextModel.prepare_tensors drops these buffers for every arch.
        if (ends_with(name, ".rotary_emb.inv_freq") || ends_with(name, ".attention.masked_bias") ||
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

        // --- per-class fused splits (pinned modify_tensors) ---
        bool split_handled = false;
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
        } else if (spec->id == SpecId::GraniteSwa && ends_with(name, ".self_attn.sinks")) {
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
        } else if ((spec->id == SpecId::Afmoe || spec->id == SpecId::Kolibri1) &&
                   ends_with(name, ".expert_bias")) {
            // Pinned AfmoeModel.filter_tensors appends ".bias" before mapping.
            split_handled = true;
            auto bid = extract_block_id(name);
            if (!bid) { fail("expert_bias tensor has an unparseable block id: " + name); return; }
            emit_wire(tensor, "blk." + std::to_string(*bid) + ".exp_probs_b.bias", tensor.shape, emitted);
        }
        if (split_handled) continue;

        std::string wire_name;
        if (!map_with_rules(name, spec->rules, wire_name)) {
            report.unmapped_tensors.push_back(name);
            continue;
        }

        // --- pinned per-class value transforms ---
        const bool is_qk_weight_or_bias =
            name.find("q_proj") != std::string::npos || name.find("k_proj") != std::string::npos;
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

        std::vector<uint64_t> hf_shape = tensor.shape;
        if (spec->transpose_conv1d && tensor.shape.size() == 2 &&
            (ends_with(name, ".c_attn.weight") || ends_with(name, ".c_proj.weight") ||
             ends_with(name, ".c_fc.weight"))) {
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

    if (!report.unmapped_tensors.empty() && !options.allow_unmapped) {
        fail("unmapped tensors (no silent drops; pass allow_unmapped explicitly to proceed): " +
             [&report] {
                 std::string joined;
                 for (const std::string& name : report.unmapped_tensors) { if (!joined.empty()) joined += ", "; joined += name; }
                 return joined;
             }());
        return;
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
            const double factor = cfg.rope_f64({"factor"}).value_or(8.0);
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
            out_file.tensors.push_back(std::move(rope_tensor));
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
        emit_arch_metadata(*spec, cfg, geom, out_file, rope_attn_factor);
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
    out_file.metadata.emplace_back("tokenizer.ggml.model", ModelWireValue::make_string(tokenizer_model));
    out_file.metadata.emplace_back("tokenizer.ggml.tokens", ModelWireValue::make_string_array(tokens));
    if (!merges.empty()) {
        out_file.metadata.emplace_back("tokenizer.ggml.merges", ModelWireValue::make_string_array(std::move(merges)));
    }
    auto add_u32_meta = [&out_file](const std::string& key, uint64_t value) {
        out_file.metadata.emplace_back(key, ModelWireValue::make_uint32(static_cast<uint32_t>(value)));
    };
    if (bos_id) add_u32_meta("tokenizer.ggml.bos_token_id", *bos_id);
    if (eos_id) add_u32_meta("tokenizer.ggml.eos_token_id", *eos_id);
    if (unknown_id) add_u32_meta("tokenizer.ggml.unknown_token_id", *unknown_id);

    ModelWireIoResult io;
    write_model_wire_file(output_path, out_file, io);
    if (!io.ok) { fail("writing output failed: " + io.error); return; }
    report.ok = true;
}

} // namespace adapters
} // namespace quant
