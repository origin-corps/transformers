// ============================================================================
// quant_wire.cpp — ModelWireFile <-> native .quant (QUA1) implementation.
// See quant_wire.h for the format decision. Clean-room Fusion code.
// ============================================================================

#include "adapters/quant_wire.h"

#include "quant/quant_format.h"
#include "quant/transformer.h"
#include "quant/wire_dequant.h"

#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <vector>

namespace quant {
namespace adapters {
namespace {

constexpr char kSectionMagic[4] = { 'Q', 'W', '0', '1' };
constexpr char kFooterMagic[4] = { 'Q', 'W', 'F', 'E' };
constexpr uint32_t kSectionVersion = 1;
constexpr uint64_t kFooterBytes = 20;  // magic(4) + offset(8) + length(8)
constexpr size_t kMaxDimensions = 4;
constexpr uint64_t kMaxStringLength = 8ull * 1024 * 1024 * 1024;

bool is_power_of_two(uint32_t v) {
    return v != 0 && (v & (v - 1)) == 0;
}

bool checked_mul(uint64_t a, uint64_t b, uint64_t & out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a)
        return false;
    out = a * b;
    return true;
}

// ---- little-endian emit helpers ---------------------------------------------

void put_u16(std::vector<uint8_t> & out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFF));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
}
void put_u32(std::vector<uint8_t> & out, uint32_t v) {
    for (int i = 0; i < 4; ++i)
        out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFF));
}
void put_u64(std::vector<uint8_t> & out, uint64_t v) {
    for (int i = 0; i < 8; ++i)
        out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFF));
}
void put_f32(std::vector<uint8_t> & out, float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    put_u32(out, bits);
}
void put_f64(std::vector<uint8_t> & out, double v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    put_u64(out, bits);
}
void put_string(std::vector<uint8_t> & out, const std::string & s) {
    put_u64(out, static_cast<uint64_t>(s.size()));
    out.insert(out.end(), s.begin(), s.end());
}
void put_bytes(std::vector<uint8_t> & out, const uint8_t * data, size_t size) {
    if (size != 0)
        out.insert(out.end(), data, data + size);
}

// Metadata value encoding mirrors the GGUF wire encoding exactly (same type
// codes, same array layout), including nested-array rejection.
bool value_to_section(const ModelWireValue & value, std::vector<uint8_t> & out, std::string & error) {
    using T = ModelWireValueType;
    switch (value.type) {
        case T::UInt8:
            out.push_back(static_cast<uint8_t>(value.unsigned_value));
            return true;
        case T::Int8:
            out.push_back(static_cast<uint8_t>(value.signed_value));
            return true;
        case T::UInt16:
            put_u16(out, static_cast<uint16_t>(value.unsigned_value));
            return true;
        case T::Int16:
            put_u16(out, static_cast<uint16_t>(value.signed_value));
            return true;
        case T::UInt32:
            put_u32(out, static_cast<uint32_t>(value.unsigned_value));
            return true;
        case T::Int32:
            put_u32(out, static_cast<uint32_t>(value.signed_value));
            return true;
        case T::Float32:
            put_f32(out, static_cast<float>(value.float_value));
            return true;
        case T::Bool:
            out.push_back(value.bool_value ? 1 : 0);
            return true;
        case T::String:
            put_string(out, value.string_value);
            return true;
        case T::UInt64:
            put_u64(out, value.unsigned_value);
            return true;
        case T::Int64:
            put_u64(out, static_cast<uint64_t>(value.signed_value));
            return true;
        case T::Float64:
            put_f64(out, value.float_value);
            return true;
        case T::Array:
            {
                if (value.element_type == T::Array) {
                    error = "nested arrays are not supported in wire metadata";
                    return false;
                }
                put_u32(out, static_cast<uint32_t>(value.element_type));
                put_u64(out, static_cast<uint64_t>(value.array_value.size()));
                for (const ModelWireValue & elem : value.array_value) {
                    if (elem.type != value.element_type) {
                        error = "array element type does not match declared element type";
                        return false;
                    }
                    ModelWireValue copy = elem;
                    copy.type = value.element_type;
                    if (!value_to_section(copy, out, error))
                        return false;
                }
                return true;
            }
    }
    error = "unknown metadata value type";
    return false;
}

size_t scalar_size(ModelWireValueType type) {
    switch (type) {
        case ModelWireValueType::UInt8:
        case ModelWireValueType::Int8:
        case ModelWireValueType::Bool:
            return 1;
        case ModelWireValueType::UInt16:
        case ModelWireValueType::Int16:
            return 2;
        case ModelWireValueType::UInt32:
        case ModelWireValueType::Int32:
        case ModelWireValueType::Float32:
            return 4;
        case ModelWireValueType::UInt64:
        case ModelWireValueType::Int64:
        case ModelWireValueType::Float64:
            return 8;
        case ModelWireValueType::String:
        case ModelWireValueType::Array:
            return 0;
    }
    return 0;
}

// ---- bounds-checked cursor over the section bytes ----------------------------

struct SectionCursor {
    const uint8_t * data = nullptr;
    size_t size = 0;
    size_t pos = 0;

    [[nodiscard]] size_t remaining() const { return size - pos; }

    bool take_u16(uint16_t & v) {
        if (remaining() < 2)
            return false;
        v = static_cast<uint16_t>(data[pos] | (data[pos + 1] << 8));
        pos += 2;
        return true;
    }
    bool take_u32(uint32_t & v) {
        if (remaining() < 4)
            return false;
        v = 0;
        for (int i = 0; i < 4; ++i)
            v |= static_cast<uint32_t>(data[pos + i]) << (8 * i);
        pos += 4;
        return true;
    }
    bool take_u64(uint64_t & v) {
        if (remaining() < 8)
            return false;
        v = 0;
        for (int i = 0; i < 8; ++i)
            v |= static_cast<uint64_t>(data[pos + i]) << (8 * i);
        pos += 8;
        return true;
    }
    bool take_byte(uint8_t & v) {
        if (remaining() < 1)
            return false;
        v = data[pos++];
        return true;
    }
    bool take_string(std::string & s) {
        uint64_t len = 0;
        if (!take_u64(len))
            return false;
        if (len > kMaxStringLength || len > remaining())
            return false;
        s.assign(reinterpret_cast<const char *>(data + pos), static_cast<size_t>(len));
        pos += static_cast<size_t>(len);
        return true;
    }
};

bool value_from_section(SectionCursor & c, ModelWireValueType type, ModelWireValue & out, std::string & error) {
    using T = ModelWireValueType;
    out = ModelWireValue{};
    out.type = type;
    uint16_t u16 = 0;
    uint32_t u32 = 0;
    uint64_t u64 = 0;
    uint8_t byte = 0;
    switch (type) {
        case T::UInt8:
            if (!c.take_byte(byte)) {
                error = "truncated uint8 metadata value";
                return false;
            }
            out.unsigned_value = byte;
            return true;
        case T::Int8:
            if (!c.take_byte(byte)) {
                error = "truncated int8 metadata value";
                return false;
            }
            out.signed_value = static_cast<int8_t>(byte);
            return true;
        case T::Bool:
            if (!c.take_byte(byte)) {
                error = "truncated bool metadata value";
                return false;
            }
            out.bool_value = byte != 0;
            return true;
        case T::UInt16:
            if (!c.take_u16(u16)) {
                error = "truncated uint16 metadata value";
                return false;
            }
            out.unsigned_value = u16;
            return true;
        case T::Int16:
            if (!c.take_u16(u16)) {
                error = "truncated int16 metadata value";
                return false;
            }
            out.signed_value = static_cast<int16_t>(u16);
            return true;
        case T::UInt32:
            if (!c.take_u32(u32)) {
                error = "truncated uint32 metadata value";
                return false;
            }
            out.unsigned_value = u32;
            return true;
        case T::Int32:
            if (!c.take_u32(u32)) {
                error = "truncated int32 metadata value";
                return false;
            }
            out.signed_value = static_cast<int32_t>(u32);
            return true;
        case T::Float32:
            {
                if (!c.take_u32(u32)) {
                    error = "truncated float32 metadata value";
                    return false;
                }
                float f = 0;
                std::memcpy(&f, &u32, sizeof(f));
                out.float_value = f;
                return true;
            }
        case T::UInt64:
            if (!c.take_u64(u64)) {
                error = "truncated uint64 metadata value";
                return false;
            }
            out.unsigned_value = u64;
            return true;
        case T::Int64:
            if (!c.take_u64(u64)) {
                error = "truncated int64 metadata value";
                return false;
            }
            out.signed_value = static_cast<int64_t>(u64);
            return true;
        case T::Float64:
            {
                if (!c.take_u64(u64)) {
                    error = "truncated float64 metadata value";
                    return false;
                }
                double d = 0;
                std::memcpy(&d, &u64, sizeof(d));
                out.float_value = d;
                return true;
            }
        case T::String:
            if (!c.take_string(out.string_value)) {
                error = "truncated string metadata value";
                return false;
            }
            return true;
        case T::Array:
            {
                uint32_t elem_code = 0;
                uint64_t count = 0;
                if (!c.take_u32(elem_code) || !c.take_u64(count)) {
                    error = "truncated array metadata header";
                    return false;
                }
                if (elem_code > static_cast<uint32_t>(T::Float64) || elem_code == static_cast<uint32_t>(T::Array)) {
                    error = "unsupported metadata array element type code " + std::to_string(elem_code);
                    return false;
                }
                const auto elem_type = static_cast<T>(elem_code);
                out.element_type = elem_type;
                const size_t esz = scalar_size(elem_type);
                if (esz > 0 && count > c.remaining() / esz) {
                    error = "truncated metadata array elements";
                    return false;
                }
                if (count > c.remaining() && esz == 0) {  // string arrays: >=8B per elem
                    error = "truncated metadata array elements";
                    return false;
                }
                out.array_value.reserve(static_cast<size_t>(count));
                for (uint64_t i = 0; i < count; ++i) {
                    ModelWireValue elem;
                    if (!value_from_section(c, elem_type, elem, error))
                        return false;
                    out.array_value.push_back(std::move(elem));
                }
                return true;
            }
    }
    error = "unsupported metadata value type code " + std::to_string(static_cast<uint32_t>(type));
    return false;
}

// ---- shared validation (mirrors the GGUF writer invariants) ------------------

bool validate_wire_file(const ModelWireFile & file, std::string & error) {
    if (file.version != 2 && file.version != 3) {
        error = "unsupported wire file version " + std::to_string(file.version) + " (expected 2 or 3)";
        return false;
    }
    if (!is_power_of_two(file.alignment)) {
        error = "alignment must be a non-zero power of two";
        return false;
    }
    std::set<std::string> keys;
    for (const auto & entry : file.metadata) {
        if (entry.first.empty() || entry.first.find('\0') != std::string::npos) {
            error = "metadata key is empty or contains NUL";
            return false;
        }
        if (!keys.insert(entry.first).second) {
            error = "duplicate metadata key: " + entry.first;
            return false;
        }
    }
    // Stacked-expert geometry must agree with declared expert_count when
    // present (uneven stacks fail loud by name instead of slicing wrong).
    {
        const ModelWireValue * arch_v = file.find_metadata("general.architecture");
        const std::string arch = arch_v != nullptr ? arch_v->as_string().value_or("") : "";
        if (!arch.empty()) {
            if (const ModelWireValue * ec = file.find_metadata(arch + ".expert_count")) {
                std::optional<uint64_t> want;
                if (auto u = ec->as_unsigned())
                    want = *u;
                else if (auto s = ec->as_signed())
                    want = static_cast<uint64_t>(*s);
                if (want.has_value()) {
                    for (const ModelWireTensor & t : file.tensors) {
                        const bool stacked =
                            t.dimensions.size() == 3 && (t.name.find(".ffn_gate_exps.weight") != std::string::npos ||
                                                         t.name.find(".ffn_up_exps.weight") != std::string::npos ||
                                                         t.name.find(".ffn_down_exps.weight") != std::string::npos);
                        if (stacked && t.dimensions.back() != *want) {
                            error = "stacked expert tensor '" + t.name + "' has " +
                                    std::to_string(t.dimensions.back()) + " experts but metadata " + arch +
                                    ".expert_count declares " + std::to_string(*want);
                            return false;
                        }
                    }
                }
            }
        }
    }
    std::set<std::string> names;
    for (const ModelWireTensor & tensor : file.tensors) {
        if (tensor.name.empty() || tensor.name.find('\0') != std::string::npos) {
            error = "tensor name is empty or contains NUL";
            return false;
        }
        if (tensor.name.size() > std::numeric_limits<uint16_t>::max()) {
            error = "tensor name exceeds the native .quant u16 name field: " + tensor.name;
            return false;
        }
        if (!names.insert(tensor.name).second) {
            error = "duplicate tensor name: " + tensor.name;
            return false;
        }
        if (tensor.dimensions.size() > kMaxDimensions) {
            error = "tensor " + tensor.name + " exceeds maximum dimensions";
            return false;
        }
        for (uint64_t dim : tensor.dimensions) {
            if (dim == 0) {
                error = "tensor " + tensor.name + " has a zero dimension";
                return false;
            }
        }
    }
    return true;
}

// ---- config mapping (llama metadata -> TransformerConfig) --------------------

std::optional<int64_t> meta_i64(const ModelWireFile & file, const char * key) {
    const ModelWireValue * v = file.find_metadata(key);
    if (v == nullptr)
        return std::nullopt;
    if (auto u = v->as_unsigned())
        return static_cast<int64_t>(*u);
    return v->as_signed();
}

std::optional<double> meta_f64(const ModelWireFile & file, const char * key) {
    const ModelWireValue * v = file.find_metadata(key);
    if (v == nullptr)
        return std::nullopt;
    if (auto f = v->as_float())
        return *f;
    if (auto u = v->as_unsigned())
        return static_cast<double>(*u);
    if (auto s = v->as_signed())
        return static_cast<double>(*s);
    return std::nullopt;
}

TransformerConfig wire_config_blob(const ModelWireFile & file) {
    TransformerConfig cfg{};
    const ModelWireValue * arch = file.find_metadata("general.architecture");
    const std::string prefix = (arch != nullptr) ? arch->as_string().value_or("") : "";
    if (prefix.empty())
        return cfg;
    // GGUF metadata keys are "{arch}.*" for every wire arch the converter
    // emits (llama.*, qwen2moe.*, ...); the same fields map to the native
    // config for DenseModel and MoEModel loaders.
    auto key = [&prefix](const char * suffix) { return prefix + suffix; };
    if (const auto v = meta_i64(file, key(".embedding_length").c_str()))
        cfg.hidden_size = *v;
    if (const auto v = meta_i64(file, key(".block_count").c_str()))
        cfg.num_layers = *v;
    if (const auto v = meta_i64(file, key(".feed_forward_length").c_str()))
        cfg.ffn_hidden_size = *v;
    if (const auto v = meta_i64(file, key(".attention.head_count").c_str()))
        cfg.num_heads = *v;
    if (const auto v = meta_i64(file, key(".attention.head_count_kv").c_str()))
        cfg.num_kv_heads = *v;
    if (const auto v = meta_i64(file, key(".attention.key_length").c_str())) {
        cfg.head_dim = *v;
    } else if (cfg.hidden_size > 0 && cfg.num_heads > 0 && cfg.hidden_size % cfg.num_heads == 0) {
        cfg.head_dim = cfg.hidden_size / cfg.num_heads;  // GGUF runtime default
    }
    if (const auto v = meta_i64(file, key(".context_length").c_str()))
        cfg.max_seq_len = *v;
    if (cfg.num_kv_heads == 0)
        cfg.num_kv_heads = cfg.num_heads;
    if (const auto v = meta_f64(file, key(".attention.layer_norm_rms_epsilon").c_str()))
        cfg.norm_eps = static_cast<float>(*v);
    if (const auto v = meta_f64(file, key(".rope.freq_base").c_str()))
        cfg.rope_theta = static_cast<float>(*v);
    if (const ModelWireTensor * emb = file.find_tensor("token_embd.weight")) {
        if (cfg.hidden_size > 0) {
            if (const auto n = emb->element_count()) {
                if (*n % static_cast<uint64_t>(cfg.hidden_size) == 0)
                    cfg.vocab_size = static_cast<int64_t>(*n / static_cast<uint64_t>(cfg.hidden_size));
            }
        }
    }
    return cfg;
}

// Native-class eligibility for dense aliases: only archs whose semantics
// DenseModel/MoEModel reproduce EXACTLY. The allowlist covers llama dense,
// llama-wire-arch MoE (mixtral), qwen2/qwen3 dense (wire biases + QK-norm
// natively assigned/applied per-head-before-RoPE) and qwen2moe/qwen3moe
// (stacked experts + router/shared + QK-norm). Everything else stays
// wire-section-only for native load (generic arch loader still consumes
// it) and fails loud there by name.
bool native_alias_eligible(const ModelWireFile & file, std::string & reason) {
    const ModelWireValue * arch_v = file.find_metadata("general.architecture");
    const std::string arch = arch_v != nullptr ? arch_v->as_string().value_or("") : "";
    if (arch != "llama" && arch != "qwen2" && arch != "qwen3" && arch != "qwen2moe" && arch != "qwen3moe") {
        reason = "architecture '" + arch +
                 "' has no exact DenseModel/MoEModel mapping "
                 "(allowlist: llama, qwen2, qwen3, qwen2moe, qwen3moe)";
        return false;
    }
    return true;
}

// DenseModel/MoEModel alias for one llama-family wire tensor name
// (empty = no alias). Name-based, not arch-gated: blk.* naming is shared by
// every llama-family wire arch the converter emits.
std::string dense_alias_for(const std::string & wire_name) {
    if (wire_name == "token_embd.weight")
        return "tok_embeddings.weight";
    if (wire_name == "output_norm.weight")
        return "norm.weight";
    if (wire_name == "output.weight")
        return "lm_head.weight";
    static const std::pair<const char *, const char *> kLayerMap[] = {
        { "attn_norm.weight", "attention_norm.weight" },
        { "ffn_norm.weight", "ffn_norm.weight" },
        { "attn_q.weight", "attention.q_proj.weight" },
        { "attn_k.weight", "attention.k_proj.weight" },
        { "attn_v.weight", "attention.v_proj.weight" },
        { "attn_output.weight", "attention.o_proj.weight" },
        { "attn_q.bias", "attention.q_proj.bias" },
        { "attn_k.bias", "attention.k_proj.bias" },
        { "attn_v.bias", "attention.v_proj.bias" },
        { "attn_output.bias", "attention.o_proj.bias" },
        { "attn_q_norm.weight", "attention.q_norm.weight" },
        { "attn_k_norm.weight", "attention.k_norm.weight" },
        { "ffn_gate.weight", "ffn.gate_proj.weight" },
        { "ffn_up.weight", "ffn.up_proj.weight" },
        { "ffn_down.weight", "ffn.down_proj.weight" },
        { "ffn_gate_inp.weight", "moe.router.weight" },
        { "ffn_gate_shexp.weight", "shared_expert.gate_proj.weight" },
        { "ffn_up_shexp.weight", "shared_expert.up_proj.weight" },
        { "ffn_down_shexp.weight", "shared_expert.down_proj.weight" },
    };
    if (wire_name.rfind("blk.", 0) != 0)
        return "";
    const size_t dot = wire_name.find('.', 4);
    if (dot == std::string::npos || dot == 4)
        return "";
    const std::string rest = wire_name.substr(dot + 1);
    for (const auto & [wire_suffix, dense_suffix] : kLayerMap) {
        if (rest == wire_suffix)
            return "layers." + wire_name.substr(4, dot - 4) + "." + dense_suffix;
    }
    return "";
}

bool read_whole_file(const std::string & path, std::vector<uint8_t> & out) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in)
        return false;
    const std::streamoff size = in.tellg();
    if (size < 0)
        return false;
    in.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(size));
    if (!out.empty()) {
        in.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(out.size()));
        if (!in)
            return false;
    }
    return true;
}

uint32_t le_u32(const uint8_t * p) {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i)
        v |= static_cast<uint32_t>(p[i]) << (8 * i);
    return v;
}
uint64_t le_u64(const uint8_t * p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i)
        v |= static_cast<uint64_t>(p[i]) << (8 * i);
    return v;
}

}  // namespace

bool model_wire_file_is_quant(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        return false;
    char magic[4] = {};
    in.read(magic, 4);
    return in.good() && std::memcmp(magic, "QUA1", 4) == 0;
}

bool quant_file_has_wire_section(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        return false;
    char magic[4] = {};
    in.read(magic, 4);
    if (!in.good() || std::memcmp(magic, "QUA1", 4) != 0)
        return false;
    in.seekg(8, std::ios::beg);
    uint8_t fb[4] = {};
    if (!in.read(reinterpret_cast<char *>(fb), 4))
        return false;
    return (le_u32(fb) & QUANT_FLAG_WIRE_SECTION) != 0;
}

std::string quant_wire_unmirrored_message(const std::string & path) {
    ModelWireFile wire;
    ModelWireIoResult io;
    read_quant_wire_file(path, wire, io);
    if (!io.ok)
        return "cannot read wire section of '" + path + "': " + io.error;
    {
        std::string reason;
        if (!native_alias_eligible(wire, reason)) {
            return "no exact native DenseModel/MoEModel mapping for '" + path + "': " + reason +
                   "; tensors exist only in the wire section for native load "
                   "(generic arch loader still applies)";
        }
    }
    auto ends_with = [](const std::string & s, const char * suffix) {
        const size_t n = std::strlen(suffix);
        return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
    };
    for (const ModelWireTensor & t : wire.tensors) {
        const bool f32 = t.data_type == 0 && !t.bytes.empty() && t.bytes.size() % sizeof(float) == 0;
        if (!f32) {
            return "tensor '" + t.name + "' (wire type " + std::to_string(t.data_type) + " '" +
                   wire_tensor_type_name(t.data_type) + "') has no native blocks in '" + path +
                   "'; its bytes exist only in the wire section "
                   "(native loads cannot decode it)";
        }
        const bool stacked = t.dimensions.size() == 3 &&
                             (ends_with(t.name, ".ffn_gate_exps.weight") || ends_with(t.name, ".ffn_up_exps.weight") ||
                              ends_with(t.name, ".ffn_down_exps.weight"));
        if (stacked) {
            const uint64_t experts = t.dimensions.back();
            const uint64_t numel = t.bytes.size() / sizeof(float);
            if (experts == 0 || numel % experts != 0) {
                return "tensor '" + t.name +
                       "' (stacked experts) does not split evenly into per-expert "
                       "native blocks in '" +
                       path + "'; its bytes exist only in the wire section";
            }
        }
    }
    return "";
}

bool quant_wire_peek_info(const std::string & path,
                          std::string & arch_out,
                          uint32_t & context_out,
                          bool & has_chat_template_out) {
    arch_out.clear();
    context_out = 0;
    has_chat_template_out = false;
    std::vector<uint8_t> bytes;
    if (!read_whole_file(path, bytes))
        return false;
    if (bytes.size() < sizeof(QuantHeader) + kFooterBytes)
        return false;
    if (std::memcmp(bytes.data(), "QUA1", 4) != 0)
        return false;
    const uint32_t flags = le_u32(bytes.data() + 8);
    if ((flags & QUANT_FLAG_WIRE_SECTION) == 0)
        return false;
    uint64_t payload_end = bytes.size();
    if ((flags & QUANT_FLAG_SHA256_TAG) != 0) {
        if (payload_end < QUANT_SHA256_TAG_BYTES)
            return false;
        payload_end -= QUANT_SHA256_TAG_BYTES;
    }
    if (payload_end < kFooterBytes + sizeof(QuantHeader))
        return false;
    const uint8_t * footer = bytes.data() + (payload_end - kFooterBytes);
    if (std::memcmp(footer, kFooterMagic, 4) != 0)
        return false;
    const uint64_t section_offset = le_u64(footer + 4);
    const uint64_t section_len = le_u64(footer + 12);
    if (section_offset > payload_end - kFooterBytes || section_len > payload_end - kFooterBytes - section_offset ||
        section_len < 32) {
        return false;
    }
    const uint8_t * section = bytes.data() + section_offset;
    if (std::memcmp(section, kSectionMagic, 4) != 0)
        return false;
    SectionCursor c{ section, static_cast<size_t>(section_len), 0 };
    c.pos = 4;
    uint32_t section_version = 0, wire_version = 0, alignment = 0;
    uint64_t meta_count = 0, tensor_count = 0;
    if (!c.take_u32(section_version) || !c.take_u32(wire_version) || !c.take_u32(alignment) ||
        !c.take_u64(meta_count) || !c.take_u64(tensor_count)) {
        return false;
    }
    if (section_version != kSectionVersion)
        return false;
    if (meta_count > c.remaining() / 12)
        return false;
    std::optional<uint64_t> context;
    std::optional<uint64_t> arch_context;
    for (uint64_t i = 0; i < meta_count; ++i) {
        std::string key;
        uint32_t code = 0;
        if (!c.take_string(key) || !c.take_u32(code))
            return false;
        if (code > static_cast<uint32_t>(ModelWireValueType::Float64))
            return false;
        ModelWireValue value;
        std::string err;
        if (!value_from_section(c, static_cast<ModelWireValueType>(code), value, err))
            return false;
        if (key == "general.architecture") {
            arch_out = value.as_string().value_or("");
        } else if (key == "tokenizer.chat_template") {
            has_chat_template_out = true;
        }
        const bool is_context_key = key.size() >= 15 && key.compare(key.size() - 15, 15, ".context_length") == 0;
        if (is_context_key) {
            std::optional<uint64_t> v;
            if (auto u = value.as_unsigned())
                v = *u;
            else if (auto s = value.as_signed())
                v = static_cast<uint64_t>(*s);
            if (v.has_value()) {
                if (!arch_out.empty() && key == arch_out + ".context_length") {
                    arch_context = *v;
                } else if (!context.has_value()) {
                    context = *v;
                }
            }
        }
    }
    const auto chosen = arch_context.has_value() ? arch_context : context;
    if (chosen.has_value())
        context_out = static_cast<uint32_t>(*chosen);
    return true;
}

void write_quant_wire_file(const std::string & path, const ModelWireFile & file, ModelWireIoResult & result) {
    result = ModelWireIoResult{};
    auto fail = [&result](std::string message) { result.error = std::move(message); };

    if (!validate_wire_file(file, result.error))
        return;

    // Serialize the wire section first (validates metadata encodability
    // before any file bytes are touched).
    std::vector<uint8_t> section;
    section.insert(section.end(), kSectionMagic, kSectionMagic + 4);
    put_u32(section, kSectionVersion);
    put_u32(section, file.version);
    put_u32(section, file.alignment);
    put_u64(section, static_cast<uint64_t>(file.metadata.size()));
    put_u64(section, static_cast<uint64_t>(file.tensors.size()));
    for (const auto & entry : file.metadata) {
        put_string(section, entry.first);
        put_u32(section, static_cast<uint32_t>(entry.second.type));
        if (!value_to_section(entry.second, section, result.error))
            return;
    }
    for (const ModelWireTensor & tensor : file.tensors) {
        put_string(section, tensor.name);
        put_u32(section, static_cast<uint32_t>(tensor.dimensions.size()));
        for (uint64_t dim : tensor.dimensions)
            put_u64(section, dim);
        put_u32(section, tensor.data_type);
        put_u64(section, static_cast<uint64_t>(tensor.bytes.size()));
        put_bytes(section, tensor.bytes.data(), tensor.bytes.size());
    }

    // Native mirror: F32 tensors as Q_32 blocks (32768-weight chunks).
    // Stacked MoE expert tensors (blk.*.ffn_*_exps.weight, 3-D wire dims,
    // eid-major flat layout) are sliced per expert into dense-name entries
    // (layers.{i}.moe.expert.{e}.*_proj.weight); their wire-name entry keeps
    // zero blocks because the dense slices carry the same float ranges.
    std::vector<FormatBlockEntry> format_table;
    std::vector<BlockData> blocks;
    std::vector<TensorEntry> tensor_table;
    std::vector<std::string> tensor_names;
    struct MirrorRange {
        uint32_t start = 0;
        uint32_t count = 0;
    };
    std::map<std::string, MirrorRange> mirrored;
    uint32_t next_block = 0;
    // Returns the emitted block count by value: TensorEntry is #pragma pack(1),
    // so binding a uint32_t& to its num_blocks field is a misaligned reference.
    auto emit_float_range = [&](const uint8_t * src, uint64_t numel) -> uint32_t {
        uint32_t count_out = 0;
        for (uint64_t off = 0; off < numel;) {
            const uint64_t chunk = std::min<uint64_t>(32768, numel - off);
            BlockData bd;
            bd.format = Format::Q_32;
            bd.num_weights = static_cast<uint32_t>(chunk);
            bd.indices.assign(src + off * sizeof(float), src + (off + chunk) * sizeof(float));
            FormatBlockEntry fbe{};
            fbe.block_id = next_block++;
            fbe.format = static_cast<uint8_t>(Format::Q_32);
            fbe.cb_bytes = 0;
            format_table.push_back(fbe);
            blocks.push_back(std::move(bd));
            ++count_out;
            off += chunk;
        }
        return count_out;
    };
    auto ends_with = [](const std::string & s, const char * suffix) {
        const size_t n = std::strlen(suffix);
        return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
    };
    std::string alias_skip_reason;
    const bool alias_eligible = native_alias_eligible(file, alias_skip_reason);
    auto stacked_expert_kind = [&ends_with, alias_eligible](const ModelWireTensor & t) -> const char * {
        if (!alias_eligible || t.dimensions.size() != 3)
            return nullptr;
        if (ends_with(t.name, ".ffn_gate_exps.weight"))
            return "gate_proj";
        if (ends_with(t.name, ".ffn_up_exps.weight"))
            return "up_proj";
        if (ends_with(t.name, ".ffn_down_exps.weight"))
            return "down_proj";
        return nullptr;
    };
    for (const ModelWireTensor & tensor : file.tensors) {
        TensorEntry entry{};
        entry.block_start = next_block;
        entry.num_blocks = 0;
        const bool f32_mirror = tensor.data_type == 0 && tensor.bytes.size() % sizeof(float) == 0;
        const char * expert_kind = f32_mirror ? stacked_expert_kind(tensor) : nullptr;
        if (expert_kind != nullptr) {
            const uint64_t experts = tensor.dimensions.back();
            const uint64_t numel = tensor.bytes.size() / sizeof(float);
            if (experts > 0 && numel % experts == 0) {
                const uint64_t per_expert = numel / experts;
                // Layer index from "blk.{i}." prefix.
                const std::string layer_idx = tensor.name.substr(4, tensor.name.find('.', 4) - 4);
                tensor_table.push_back(entry);  // wire name: zero blocks (slices below)
                tensor_names.push_back(tensor.name);
                for (uint64_t e = 0; e < experts; ++e) {
                    TensorEntry dense_entry{};
                    dense_entry.block_start = next_block;
                    dense_entry.num_blocks =
                        emit_float_range(tensor.bytes.data() + e * per_expert * sizeof(float), per_expert);
                    tensor_table.push_back(dense_entry);
                    tensor_names.push_back("layers." + layer_idx + ".moe.expert." + std::to_string(e) + "." +
                                           expert_kind + ".weight");
                }
                continue;
            }
        }
        if (f32_mirror && !tensor.bytes.empty()) {
            entry.num_blocks = emit_float_range(tensor.bytes.data(), tensor.bytes.size() / sizeof(float));
            mirrored[tensor.name] = MirrorRange{ entry.block_start, entry.num_blocks };
        }
        tensor_table.push_back(entry);
        tensor_names.push_back(tensor.name);
    }
    // DenseModel/MoEModel aliases (name-based, eligibility-gated above),
    // sharing mirrored blocks.
    for (const ModelWireTensor & tensor : file.tensors) {
        if (!alias_eligible)
            break;
        const auto it = mirrored.find(tensor.name);
        if (it == mirrored.end())
            continue;
        const std::string alias = dense_alias_for(tensor.name);
        if (alias.empty())
            continue;
        TensorEntry entry{};
        entry.block_start = it->second.start;
        entry.num_blocks = it->second.count;
        tensor_table.push_back(entry);
        tensor_names.push_back(alias);
    }
    // Tied embeddings: lm_head aliases token_embd when output is absent.
    if (alias_eligible && file.find_tensor("output.weight") == nullptr) {
        const auto it = mirrored.find("token_embd.weight");
        if (it != mirrored.end()) {
            TensorEntry entry{};
            entry.block_start = it->second.start;
            entry.num_blocks = it->second.count;
            tensor_table.push_back(entry);
            tensor_names.push_back("lm_head.weight");
        }
    }

    const TransformerConfig cfg = wire_config_blob(file);
    QuantHeader hdr{};
    std::memcpy(hdr.magic, "QUA1", 4);
    hdr.version = 1;
    hdr.flags = QUANT_FLAG_WIRE_SECTION;
    hdr.config_size = static_cast<uint32_t>(sizeof(TransformerConfig));

    // Section offset (QuantWriter emits no padding anywhere):
    // header+config, u32 count + 9B/format entry, u32 count + entries, blocks.
    uint64_t section_offset = sizeof(QuantHeader) + hdr.config_size + sizeof(uint32_t) +
                              static_cast<uint64_t>(format_table.size()) * sizeof(FormatBlockEntry) + sizeof(uint32_t);
    for (const std::string & n : tensor_names)
        section_offset += sizeof(uint16_t) + n.size() + 2 * sizeof(uint32_t);
    for (const BlockData & bd : blocks)
        section_offset += 3 * sizeof(uint32_t) + bd.codebook.size() + bd.indices.size();

    try {
        QuantWriter writer(path);
        writer.write_header(hdr, reinterpret_cast<const uint8_t *>(&cfg));
        writer.write_format_table(format_table);
        writer.write_tensor_table(tensor_table, tensor_names);
        for (const BlockData & bd : blocks)
            writer.write_block(bd);
        writer.write_raw(reinterpret_cast<const char *>(section.data()), section.size());
        std::vector<uint8_t> footer;
        footer.insert(footer.end(), kFooterMagic, kFooterMagic + 4);
        put_u64(footer, section_offset);
        put_u64(footer, static_cast<uint64_t>(section.size()));
        writer.write_raw(reinterpret_cast<const char *>(footer.data()), footer.size());
        writer.close();
    } catch (const std::exception & e) {
        fail(std::string("writing .quant wire file failed: ") + e.what());
        return;
    }
    result.ok = true;
}

void read_quant_wire_file(const std::string & path, ModelWireFile & out, ModelWireIoResult & result) {
    result = ModelWireIoResult{};
    out = ModelWireFile{};
    auto fail = [&result](std::string message) { result.error = std::move(message); };

    std::vector<uint8_t> bytes;
    if (!read_whole_file(path, bytes)) {
        fail("cannot open input file: " + path);
        return;
    }
    if (bytes.size() < sizeof(QuantHeader) + kFooterBytes) {
        fail("file too small for a .quant header + wire footer");
        return;
    }
    if (std::memcmp(bytes.data(), "QUA1", 4) != 0) {
        fail("not a .quant (QUA1) file: bad magic");
        return;
    }
    const uint32_t flags = le_u32(bytes.data() + 8);
    if ((flags & QUANT_FLAG_WIRE_SECTION) == 0) {
        fail(
            ".quant file has no wire section (QUANT_FLAG_WIRE_SECTION clear): "
            "not a wire-carrying .quant");
        return;
    }
    uint64_t payload_end = bytes.size();
    if ((flags & QUANT_FLAG_SHA256_TAG) != 0) {
        if (payload_end < QUANT_SHA256_TAG_BYTES) {
            fail("truncated .quant SHA256 trailer");
            return;
        }
        payload_end -= QUANT_SHA256_TAG_BYTES;
    }
    if (payload_end < kFooterBytes + sizeof(QuantHeader)) {
        fail("truncated .quant wire footer");
        return;
    }
    const uint8_t * footer = bytes.data() + (payload_end - kFooterBytes);
    if (std::memcmp(footer, kFooterMagic, 4) != 0) {
        fail("missing .quant wire-section footer (QWFE)");
        return;
    }
    const uint64_t section_offset = le_u64(footer + 4);
    const uint64_t section_len = le_u64(footer + 12);
    if (section_offset > payload_end - kFooterBytes || section_len > payload_end - kFooterBytes - section_offset ||
        section_offset < sizeof(QuantHeader)) {
        fail(".quant wire section out of bounds");
        return;
    }
    const uint8_t * section = bytes.data() + section_offset;
    if (section_len < 32 || std::memcmp(section, kSectionMagic, 4) != 0) {
        fail("bad .quant wire section magic (QW01)");
        return;
    }

    // Native-reader agreement + SHA integrity (fail closed).
    {
        QuantReader native(path);
        if (!native.valid()) {
            fail("native QuantReader rejected the .quant file");
            return;
        }
        if (native.has_sha256_tag() && !native.verify_integrity()) {
            fail(".quant SHA256 integrity check failed");
            return;
        }
    }

    SectionCursor c{ section, static_cast<size_t>(section_len), 0 };
    c.pos = 4;  // magic consumed above
    uint32_t section_version = 0;
    uint32_t wire_version = 0;
    uint32_t alignment = 0;
    uint64_t meta_count = 0;
    uint64_t tensor_count = 0;
    if (!c.take_u32(section_version) || !c.take_u32(wire_version) || !c.take_u32(alignment) ||
        !c.take_u64(meta_count) || !c.take_u64(tensor_count)) {
        fail("truncated .quant wire section header");
        return;
    }
    if (section_version != kSectionVersion) {
        fail("unsupported .quant wire section version " + std::to_string(section_version));
        return;
    }
    ModelWireFile parsed;
    parsed.version = wire_version;
    parsed.alignment = alignment;
    if (!validate_wire_file(parsed, result.error))
        return;
    // Count sanity: every entry needs at least 12 bytes after this point.
    if (meta_count > c.remaining() / 12 || tensor_count > c.remaining() / 12) {
        fail(".quant wire section counts exceed section size");
        return;
    }
    parsed.metadata.reserve(static_cast<size_t>(meta_count));
    for (uint64_t i = 0; i < meta_count; ++i) {
        std::string key;
        uint32_t code = 0;
        if (!c.take_string(key) || !c.take_u32(code)) {
            fail("truncated .quant wire metadata entry");
            return;
        }
        if (code > static_cast<uint32_t>(ModelWireValueType::Float64)) {
            fail("unsupported metadata value type code " + std::to_string(code) + " for key '" + key + "'");
            return;
        }
        ModelWireValue value;
        if (!value_from_section(c, static_cast<ModelWireValueType>(code), value, result.error))
            return;
        parsed.metadata.emplace_back(std::move(key), std::move(value));
    }
    parsed.tensors.reserve(static_cast<size_t>(tensor_count));
    for (uint64_t i = 0; i < tensor_count; ++i) {
        ModelWireTensor tensor;
        uint32_t ndims = 0;
        uint64_t byte_len = 0;
        if (!c.take_string(tensor.name) || !c.take_u32(ndims)) {
            fail("truncated .quant wire tensor entry");
            return;
        }
        if (ndims > kMaxDimensions) {
            fail("tensor " + tensor.name + " exceeds maximum dimensions");
            return;
        }
        tensor.dimensions.reserve(ndims);
        for (uint32_t d = 0; d < ndims; ++d) {
            uint64_t dim = 0;
            if (!c.take_u64(dim)) {
                fail("truncated .quant wire tensor dimensions for '" + tensor.name + "'");
                return;
            }
            tensor.dimensions.push_back(dim);
        }
        if (!c.take_u32(tensor.data_type) || !c.take_u64(byte_len)) {
            fail("truncated .quant wire tensor header for '" + tensor.name + "'");
            return;
        }
        if (byte_len > c.remaining()) {
            fail("truncated .quant wire tensor bytes for '" + tensor.name + "'");
            return;
        }
        tensor.bytes.assign(section + c.pos, section + c.pos + static_cast<size_t>(byte_len));
        c.pos += static_cast<size_t>(byte_len);
        parsed.tensors.push_back(std::move(tensor));
    }
    if (c.pos != c.size) {
        fail("trailing bytes in .quant wire section");
        return;
    }
    if (!validate_wire_file(parsed, result.error))
        return;
    out = std::move(parsed);
    result.ok = true;
}

}  // namespace adapters
}  // namespace quant
