// ============================================================================
// hf_model_converter.cpp — HF directory -> model wire file (llama, qwen2)
// ----------------------------------------------------------------------------
// Translation notice: rewritten in C++20 for Transformers-Fusion from the
// pinned upstream Python conversion logic for llama/qwen2 (pinned commit
// 4f96610). See hf_model_converter.h for the full notice. Unmapped tensors
// fail the conversion loudly (recorded in the report) unless explicitly
// allowed by the caller — nothing is silently dropped.
// ============================================================================

#include "adapters/hf_model_converter.h"
#include "adapters/model_wire.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <optional>
#include <set>
#include <sstream>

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
                char* stop = nullptr;
                // JSON numbers are ASCII; strtod stops at the first invalid char.
                const std::string rest(p, end);
                double v = std::strtod(rest.c_str(), &stop);
                if (stop == rest.c_str()) { ok = false; return out; }
                p += static_cast<size_t>(stop - rest.c_str());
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
    std::ifstream in(path, std::ios::binary);
    if (!in) return std::nullopt;
    std::ostringstream buffer;
    buffer << in.rdbuf();
    if (in.bad()) return std::nullopt;
    return buffer.str();
}

std::optional<uint64_t> json_u64(const Json* value) {
    if (value == nullptr || value->type != Json::Type::Number) return std::nullopt;
    if (value->number < 0 || std::floor(value->number) != value->number) return std::nullopt;
    return static_cast<uint64_t>(value->number);
}

std::string leaf_name(const std::string& path) {
    std::string trimmed = path;
    while (!trimmed.empty() && (trimmed.back() == '/' || trimmed.back() == '\\')) trimmed.pop_back();
    const size_t pos = trimmed.find_last_of("/\\");
    return pos == std::string::npos ? trimmed : trimmed.substr(pos + 1);
}

// ---- safetensors input ------------------------------------------------------

struct SourceTensor {
    std::string name;
    std::vector<uint64_t> shape;     // HF order
    std::vector<uint8_t> f32_bytes;  // row-major F32 payload (pass 3: no float-vector copy)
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

bool read_safetensors(const std::string& path, std::vector<SourceTensor>& tensors, std::string& error) {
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

bool map_hf_tensor_name(const std::string& hf_name, const std::string& architecture, std::string& wire_name) {
    if (architecture != "llama" && architecture != "qwen2") return false;
    std::string name = hf_name;
    if (name == "lm_head.weight") { wire_name = "output.weight"; return true; }
    if (name.rfind("model.", 0) == 0) name = name.substr(6);

    if (name == "embed_tokens.weight") { wire_name = "token_embd.weight"; return true; }
    if (name == "norm.weight") { wire_name = "output_norm.weight"; return true; }

    // model.layers.{i}.<rest>
    const std::string layers_prefix = "layers.";
    if (name.rfind(layers_prefix, 0) != 0) return false;
    const size_t dot = name.find('.', layers_prefix.size());
    if (dot == std::string::npos) return false;
    const std::string index = name.substr(layers_prefix.size(), dot - layers_prefix.size());
    if (index.empty() || !std::all_of(index.begin(), index.end(), [](char c) { return std::isdigit(static_cast<unsigned char>(c)) != 0; })) {
        return false;
    }
    const std::string rest = name.substr(dot + 1);
    const std::string block = "blk." + index + ".";

    struct Rule { const char* suffix; const char* wire; };
    const bool allow_bias = architecture == "qwen2";
    std::vector<Rule> rules = {
        {"input_layernorm.weight", "attn_norm.weight"},
        {"post_attention_layernorm.weight", "ffn_norm.weight"},
        {"self_attn.q_proj.weight", "attn_q.weight"},
        {"self_attn.k_proj.weight", "attn_k.weight"},
        {"self_attn.v_proj.weight", "attn_v.weight"},
        {"self_attn.o_proj.weight", "attn_output.weight"},
        {"mlp.gate_proj.weight", "ffn_gate.weight"},
        {"mlp.down_proj.weight", "ffn_down.weight"},
        {"mlp.up_proj.weight", "ffn_up.weight"},
    };
    if (allow_bias) {
        rules.push_back({"self_attn.q_proj.bias", "attn_q.bias"});
        rules.push_back({"self_attn.k_proj.bias", "attn_k.bias"});
        rules.push_back({"self_attn.v_proj.bias", "attn_v.bias"});
        rules.push_back({"self_attn.o_proj.bias", "attn_output.bias"});
    }
    for (const Rule& rule : rules) {
        if (rest == rule.suffix) { wire_name = block + rule.wire; return true; }
    }
    return false;
}

void convert_hf_dir_to_model_wire(const std::string& input_dir, const std::string& output_path,
                                  const HfConversionOptions& options, HfConversionReport& report) {
    report = HfConversionReport{};
    auto fail = [&report](std::string message) { report.errors.push_back(std::move(message)); };

    auto config_text = read_text_file(input_dir + "/config.json");
    if (!config_text) { fail("missing config.json in input directory: " + input_dir); return; }
    auto config = parse_json_text(*config_text);
    if (!config || config->type != Json::Type::Object) { fail("config.json is not a valid JSON object"); return; }

    std::string architecture = options.architecture;
    if (architecture.empty()) {
        const Json* archs = config->find("architectures");
        std::string hf_arch;
        if (archs != nullptr && archs->type == Json::Type::Array && !archs->array.empty() &&
            archs->array[0].type == Json::Type::String) {
            hf_arch = archs->array[0].str;
        }
        if (hf_arch.rfind("Llama", 0) == 0) architecture = "llama";
        else if (hf_arch.rfind("Qwen2", 0) == 0) architecture = "qwen2";
        else {
            fail("unsupported or missing architectures[0] in config.json: '" + hf_arch +
                 "' (supported: LlamaForCausalLM, Qwen2ForCausalLM; other architectures are tracked follow-ups)");
            return;
        }
    }
    if (architecture != "llama" && architecture != "qwen2") {
        fail("unsupported architecture override: " + architecture + " (supported: llama, qwen2)");
        return;
    }
    report.architecture = architecture;

    auto required_u64 = [&config, &fail](const char* key) -> std::optional<uint64_t> {
        auto v = json_u64(config->find(key));
        if (!v) fail(std::string("config.json missing or invalid integer field: ") + key);
        return v;
    };
    auto hidden_size = required_u64("hidden_size");
    auto intermediate_size = required_u64("intermediate_size");
    auto block_count = required_u64("num_hidden_layers");
    auto head_count = required_u64("num_attention_heads");
    if (!hidden_size || !intermediate_size || !block_count || !head_count) return;
    uint64_t head_count_kv = *head_count;
    if (auto kv = json_u64(config->find("num_key_value_heads"))) head_count_kv = *kv;
    if (head_count_kv == 0 || *head_count == 0 || *hidden_size % *head_count != 0) {
        fail("config attention geometry is invalid (num_attention_heads must divide hidden_size and be non-zero)");
        return;
    }
    uint64_t head_dim = *hidden_size / *head_count;
    if (auto hd = json_u64(config->find("head_dim"))) head_dim = *hd;
    const auto context_length = json_u64(config->find("max_position_embeddings"));
    const auto vocab_size_config = json_u64(config->find("vocab_size"));
    const Json* rope_theta = config->find("rope_theta");
    const Json* rms_eps = config->find("rms_norm_eps");

    // Tokenizer first: vocab determines token count and special ids.
    auto tokenizer_text = read_text_file(input_dir + "/tokenizer.json");
    if (!tokenizer_text) {
        fail("missing tokenizer.json in input directory (sentencepiece .model export is a tracked follow-up)");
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

    std::vector<SourceTensor> source_tensors;
    std::string st_error;
    if (!read_safetensors(input_dir + "/model.safetensors", source_tensors, st_error)) {
        fail(st_error + " (sharded safetensors index support is a tracked follow-up)");
        return;
    }

    ModelWireFile out_file;
    out_file.version = 3;
    out_file.alignment = 32;
    bool has_attention_bias = false;

    for (SourceTensor& tensor : source_tensors) {
        std::string wire_name;
        if (!map_hf_tensor_name(tensor.name, architecture, wire_name)) {
            report.unmapped_tensors.push_back(tensor.name);
            continue;
        }
        const bool is_q = tensor.name.find("q_proj") != std::string::npos;
        const bool is_k = tensor.name.find("k_proj") != std::string::npos;
        if (architecture == "llama" && (is_q || is_k)) {
            const uint64_t rows = tensor.shape.empty() ? 0 : tensor.shape[0];
            const uint64_t cols = tensor.shape.size() > 1 ? tensor.shape[1] : 1;
            if (tensor.shape.size() > 2) { fail("q/k tensor has rank > 2: " + tensor.name); return; }
            const uint64_t n_head = is_q ? *head_count : (head_count_kv != *head_count ? head_count_kv : *head_count);
            // Floats materialize only here (pass 3), only for permuted q/k.
            std::vector<float> floats(tensor.f32_bytes.size() / sizeof(float));
            if (!floats.empty()) std::memcpy(floats.data(), tensor.f32_bytes.data(), tensor.f32_bytes.size());
            if (!permute_attention_rows(floats, rows, cols, n_head)) {
                fail("q/k permutation failed for tensor: " + tensor.name);
                return;
            }
            if (!floats.empty()) std::memcpy(tensor.f32_bytes.data(), floats.data(), tensor.f32_bytes.size());
        }
        if (wire_name.find(".bias") != std::string::npos) has_attention_bias = true;

        ModelWireTensor wire_tensor;
        wire_tensor.name = wire_name;
        wire_tensor.data_type = 0; // F32
        wire_tensor.dimensions.assign(tensor.shape.rbegin(), tensor.shape.rend());
        wire_tensor.bytes = std::move(tensor.f32_bytes);
        out_file.tensors.push_back(std::move(wire_tensor));
        report.mapped.push_back({tensor.name, wire_name});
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

    auto add_u32 = [&out_file](const std::string& key, uint64_t value) {
        out_file.metadata.emplace_back(key, ModelWireValue::make_uint32(static_cast<uint32_t>(value)));
    };
    out_file.metadata.emplace_back("general.architecture", ModelWireValue::make_string(architecture));
    out_file.metadata.emplace_back("general.name", ModelWireValue::make_string(leaf_name(input_dir)));
    add_u32("general.file_type", 1);
    add_u32(architecture + ".context_length", context_length.value_or(0));
    add_u32(architecture + ".embedding_length", *hidden_size);
    add_u32(architecture + ".block_count", *block_count);
    add_u32(architecture + ".feed_forward_length", *intermediate_size);
    add_u32(architecture + ".attention.head_count", *head_count);
    add_u32(architecture + ".attention.head_count_kv", head_count_kv);
    add_u32(architecture + ".rope.dimension_count", head_dim);
    if (rms_eps != nullptr && rms_eps->type == Json::Type::Number) {
        out_file.metadata.emplace_back(architecture + ".attention.layer_norm_rms_epsilon",
                                       ModelWireValue::make_float32(static_cast<float>(rms_eps->number)));
    }
    if (rope_theta != nullptr && rope_theta->type == Json::Type::Number) {
        out_file.metadata.emplace_back(architecture + ".rope.freq_base",
                                       ModelWireValue::make_float32(static_cast<float>(rope_theta->number)));
    }
    if (has_attention_bias) {
        out_file.metadata.emplace_back(architecture + ".attention.bias", ModelWireValue::make_bool(true));
    }
    out_file.metadata.emplace_back("tokenizer.ggml.model",
                                   ModelWireValue::make_string(architecture == "llama" ? "llama" : "gpt2"));
    out_file.metadata.emplace_back("tokenizer.ggml.tokens", ModelWireValue::make_string_array(tokens));
    if (!merges.empty()) {
        out_file.metadata.emplace_back("tokenizer.ggml.merges", ModelWireValue::make_string_array(std::move(merges)));
    }
    if (bos_id) add_u32("tokenizer.ggml.bos_token_id", *bos_id);
    if (eos_id) add_u32("tokenizer.ggml.eos_token_id", *eos_id);
    if (unknown_id) add_u32("tokenizer.ggml.unknown_token_id", *unknown_id);

    ModelWireIoResult io;
    write_model_wire_file(output_path, out_file, io);
    if (!io.ok) { fail("writing output failed: " + io.error); return; }
    report.ok = true;
}

} // namespace adapters
} // namespace quant
