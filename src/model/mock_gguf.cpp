// mock_gguf.cpp - minimal in-memory GGUF wire writer/parser + mock specs.
//
// Change notice: new Fusion test-support code for the pinned upstream
// architecture wave (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843).
// Changed: header-only mock files (metadata + tensor table, no payload
// copies) written/read in the unchanged GGUF wire layout; Fusion naming.

#include <quant/mock_gguf.h>

#include <cstring>
#include <stdexcept>

namespace quant {
namespace {

[[noreturn]] void fail(const std::string& msg) {
    throw std::runtime_error("mock gguf: " + msg);
}

// GGUF wire type codes (unchanged)
constexpr uint32_t kWireU32 = 4, kWireI32 = 5, kWireF32 = 6, kWireBool = 7;
constexpr uint32_t kWireStr = 8, kWireArray = 9, kWireU64 = 10, kWireI64 = 11, kWireF64 = 12;

// GGUF tensor type codes (subset written/read by the mock; F32 is the
// only payload-free type the specs emit).
constexpr uint32_t kTensorF32 = 0, kTensorF16 = 1, kTensorQ4_0 = 2, kTensorQ4_1 = 3;
constexpr uint32_t kTensorQ5_0 = 6, kTensorQ5_1 = 7, kTensorQ8_0 = 8, kTensorQ8_1 = 9;
constexpr uint32_t kTensorQ2_K = 10, kTensorQ3_K = 11, kTensorQ4_K = 12, kTensorQ5_K = 13;
constexpr uint32_t kTensorQ6_K = 14, kTensorQ8_K = 15, kTensorI32 = 18;

uint32_t tensor_wire_type(ArchElemType type) {
    switch (type) {
        case ArchElemType::F32: return kTensorF32;
        case ArchElemType::F16: return kTensorF16;
        case ArchElemType::BF16: return 30;
        case ArchElemType::I32: return kTensorI32;
        case ArchElemType::Q8_0: return kTensorQ8_0;
        case ArchElemType::Q4_0: return kTensorQ4_0;
        case ArchElemType::Q4_K: return kTensorQ4_K;
        case ArchElemType::Q5_K: return kTensorQ5_K;
        case ArchElemType::Q6_K: return kTensorQ6_K;
        case ArchElemType::Q8_K: return kTensorQ8_K;
    }
    return kTensorF32;
}

ArchElemType tensor_type_from_wire(uint32_t code) {
    switch (code) {
        case kTensorF32: return ArchElemType::F32;
        case kTensorF16: return ArchElemType::F16;
        case kTensorI32: return ArchElemType::I32;
        case kTensorQ8_0: return ArchElemType::Q8_0;
        case kTensorQ4_0: return ArchElemType::Q4_0;
        case kTensorQ4_K: return ArchElemType::Q4_K;
        case kTensorQ5_K: return ArchElemType::Q5_K;
        case kTensorQ6_K: return ArchElemType::Q6_K;
        case kTensorQ8_K: return ArchElemType::Q8_K;
        case 30: return ArchElemType::BF16;
        default: return ArchElemType::F32;
    }
}

void put_u32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFF));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
}
void put_u64(std::vector<uint8_t>& out, uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFF));
}
void put_str(std::vector<uint8_t>& out, const std::string& s) {
    put_u64(out, s.size());
    out.insert(out.end(), s.begin(), s.end());
}
void put_f32(std::vector<uint8_t>& out, float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    put_u32(out, bits);
}

struct Reader {
    const uint8_t* p;
    const uint8_t* end;
    void need(size_t n) const {
        if (static_cast<size_t>(end - p) < n) fail("unexpected end of buffer");
    }
    uint32_t u32() {
        need(4);
        uint32_t v = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
                     (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
        p += 4;
        return v;
    }
    uint64_t u64() {
        need(8);
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
        p += 8;
        return v;
    }
    std::string str() {
        const uint64_t n = u64();
        need(static_cast<size_t>(n));
        std::string s(reinterpret_cast<const char*>(p), reinterpret_cast<const char*>(p) + n);
        p += n;
        return s;
    }
    FusionKvValue value(uint32_t wire_type) {
        FusionKvValue v;
        switch (wire_type) {
            case kWireU32: v = FusionKvValue::make_u32(u32()); break;
            case kWireI32: {
                const uint32_t bits = u32();
                int32_t iv = 0;
                std::memcpy(&iv, &bits, 4);
                v = FusionKvValue::make_i32(iv);
                break;
            }
            case kWireF32: {
                const uint32_t bits = u32();
                float f = 0.0f;
                std::memcpy(&f, &bits, 4);
                v = FusionKvValue::make_f32(f);
                break;
            }
            case kWireBool: {
                need(1);
                v = FusionKvValue::make_bool(p[0] != 0);
                p += 1;
                break;
            }
            case kWireStr: v = FusionKvValue::make_str(str()); break;
            case kWireArray: {
                const uint32_t elem = u32();
                const uint64_t n = u64();
                v.kind = FusionKvValue::Kind::kArrU32;
                if (elem == kWireU32) {
                    for (uint64_t i = 0; i < n; ++i) v.arr_u32.push_back(u32());
                } else if (elem == kWireI32) {
                    v.kind = FusionKvValue::Kind::kArrI32;
                    for (uint64_t i = 0; i < n; ++i) v.arr_i32.push_back(static_cast<int32_t>(u32()));
                } else if (elem == kWireBool) {
                    need(static_cast<size_t>(n));
                    for (uint64_t i = 0; i < n; ++i) { v.arr_u32.push_back(p[0] != 0 ? 1u : 0u); p += 1; }
                } else if (elem == kWireF32) {
                    v.kind = FusionKvValue::Kind::kArrF32;
                    for (uint64_t i = 0; i < n; ++i) {
                        const uint32_t bits = u32();
                        float f = 0.0f;
                        std::memcpy(&f, &bits, 4);
                        v.arr_f32.push_back(f);
                    }
                } else if (elem == kWireStr) {
                    v.kind = FusionKvValue::Kind::kArrStr;
                    for (uint64_t i = 0; i < n; ++i) v.arr_str.push_back(str());
                } else {
                    fail("unsupported array element type");
                }
                break;
            }
            case kWireU64: v = FusionKvValue::make_u64(u64()); break;
            case kWireI64: {
                const uint64_t bits = u64();
                int64_t iv = 0;
                std::memcpy(&iv, &bits, 8);
                v = FusionKvValue::make_i64(iv);
                break;
            }
            case kWireF64: {
                const uint64_t bits = u64();
                double d = 0.0;
                std::memcpy(&d, &bits, 8);
                v = FusionKvValue::make_f64(d);
                break;
            }
            default: fail("unsupported metadata type code");
        }
        return v;
    }
};

void put_kv(std::vector<uint8_t>& out, const std::string& key, const FusionKvValue& v) {
    put_str(out, key);
    switch (v.kind) {
        case FusionKvValue::Kind::kU32: put_u32(out, kWireU32); put_u32(out, static_cast<uint32_t>(v.u64)); break;
        case FusionKvValue::Kind::kI32: put_u32(out, kWireI32); put_u32(out, static_cast<uint32_t>(v.i64)); break;
        case FusionKvValue::Kind::kU64: put_u32(out, kWireU64); put_u64(out, v.u64); break;
        case FusionKvValue::Kind::kI64: put_u32(out, kWireI64); put_u64(out, static_cast<uint64_t>(v.i64)); break;
        case FusionKvValue::Kind::kF32: put_u32(out, kWireF32); put_f32(out, static_cast<float>(v.f64)); break;
        case FusionKvValue::Kind::kF64: {
            put_u32(out, kWireF64);
            uint64_t bits = 0;
            std::memcpy(&bits, &v.f64, 8);
            put_u64(out, bits);
            break;
        }
        case FusionKvValue::Kind::kBool: put_u32(out, kWireBool); out.push_back(v.boolean ? 1 : 0); break;
        case FusionKvValue::Kind::kStr: put_u32(out, kWireStr); put_str(out, v.str); break;
        case FusionKvValue::Kind::kArrU32:
            put_u32(out, kWireArray); put_u32(out, kWireU32); put_u64(out, v.arr_u32.size());
            for (uint32_t x : v.arr_u32) put_u32(out, x);
            break;
        case FusionKvValue::Kind::kArrF32:
            put_u32(out, kWireArray); put_u32(out, kWireF32); put_u64(out, v.arr_f32.size());
            for (float x : v.arr_f32) put_f32(out, x);
            break;
        case FusionKvValue::Kind::kArrI32:
            put_u32(out, kWireArray); put_u32(out, kWireI32); put_u64(out, v.arr_i32.size());
            for (int32_t x : v.arr_i32) put_u32(out, static_cast<uint32_t>(x));
            break;
        case FusionKvValue::Kind::kArrStr:
            put_u32(out, kWireArray); put_u32(out, kWireStr); put_u64(out, v.arr_str.size());
            for (const auto& s : v.arr_str) put_str(out, s);
            break;
    }
}

} // namespace

void MockGgufWriter::add_u32(const std::string& key, uint32_t value) { kv_.push_back({key, FusionKvValue::make_u32(value)}); }
void MockGgufWriter::add_i32(const std::string& key, int32_t value) { kv_.push_back({key, FusionKvValue::make_i32(value)}); }
void MockGgufWriter::add_u64(const std::string& key, uint64_t value) { kv_.push_back({key, FusionKvValue::make_u64(value)}); }
void MockGgufWriter::add_i64(const std::string& key, int64_t value) { kv_.push_back({key, FusionKvValue::make_i64(value)}); }
void MockGgufWriter::add_f32(const std::string& key, float value) { kv_.push_back({key, FusionKvValue::make_f32(value)}); }
void MockGgufWriter::add_f64(const std::string& key, double value) { kv_.push_back({key, FusionKvValue::make_f64(value)}); }
void MockGgufWriter::add_bool(const std::string& key, bool value) { kv_.push_back({key, FusionKvValue::make_bool(value)}); }
void MockGgufWriter::add_str(const std::string& key, const std::string& value) { kv_.push_back({key, FusionKvValue::make_str(value)}); }
void MockGgufWriter::add_u32_array(const std::string& key, const std::vector<uint32_t>& values) {
    FusionKvValue v;
    v.kind = FusionKvValue::Kind::kArrU32;
    v.arr_u32 = values;
    kv_.push_back({key, v});
}
void MockGgufWriter::add_i32_array(const std::string& key, const std::vector<int32_t>& values) {
    FusionKvValue v;
    v.kind = FusionKvValue::Kind::kArrI32;
    v.arr_i32 = values;
    kv_.push_back({key, v});
}
void MockGgufWriter::add_f32_array(const std::string& key, const std::vector<float>& values) {
    FusionKvValue v;
    v.kind = FusionKvValue::Kind::kArrF32;
    v.arr_f32 = values;
    kv_.push_back({key, v});
}
void MockGgufWriter::add_tensor(const std::string& name, std::array<int64_t, 4> dims, ArchElemType type) {
    // brace-init callers pass only the leading dims; 0 means "absent" -> 1
    for (auto& d : dims) {
        if (d == 0) {
            d = 1;
        }
    }
    tensors_.push_back({name, dims, type});
}

std::vector<uint8_t> MockGgufWriter::build() const {
    std::vector<uint8_t> out;
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    put_u32(out, 3); // wire version
    put_u64(out, tensors_.size());
    put_u64(out, kv_.size());
    for (const auto& e : kv_) {
        put_kv(out, e.key, e.value);
    }
    uint64_t offset = 0;
    for (const auto& t : tensors_) {
        put_str(out, t.name);
        int ndims = 1;
        for (int d = 1; d < 4; ++d) {
            if (t.dims[static_cast<size_t>(d)] != 1) {
                ndims = d + 1;
            }
        }
        put_u32(out, static_cast<uint32_t>(ndims));
        for (int d = ndims - 1; d >= 0; --d) { // wire stores dims reversed
            put_u64(out, static_cast<uint64_t>(t.dims[static_cast<size_t>(d)]));
        }
        put_u32(out, tensor_wire_type(t.type));
        put_u64(out, offset);
        const int64_t row = arch_row_size(t.type, t.dims[0]);
        offset += static_cast<uint64_t>(row * t.dims[1] * t.dims[2] * t.dims[3]);
    }
    // padding to wire alignment (32): payload region starts here
    while (out.size() % 32 != 0) {
        out.push_back(0);
    }
    return out;
}

FusionFileManifest parse_mock_gguf(const std::vector<uint8_t>& bytes) {
    if (bytes.size() < 24) {
        fail("buffer too small");
    }
    Reader r{bytes.data(), bytes.data() + bytes.size()};
    r.need(4);
    if (!(r.p[0] == 'G' && r.p[1] == 'G' && r.p[2] == 'U' && r.p[3] == 'F')) {
        fail("bad magic");
    }
    r.p += 4;
    const uint32_t version = r.u32();
    if (version != 3) {
        fail("unsupported wire version");
    }
    const uint64_t n_tensors = r.u64();
    const uint64_t n_kv = r.u64();
    FusionFileManifest manifest;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = r.str();
        const uint32_t type = r.u32();
        manifest.kv[key] = r.value(type);
    }
    for (uint64_t i = 0; i < n_tensors; ++i) {
        std::string name = r.str();
        const uint32_t ndims = r.u32();
        if (ndims > 4) fail("tensor rank out of range");
        std::array<int64_t, 4> dims{1, 1, 1, 1};
        for (int d = static_cast<int>(ndims) - 1; d >= 0; --d) {
            dims[static_cast<size_t>(d)] = static_cast<int64_t>(r.u64());
        }
        const uint32_t type = r.u32();
        (void) r.u64(); // offset
        manifest.tensors[name] = dims;
        manifest.tensor_types[name] = tensor_type_from_wire(type);
    }
    return manifest;
}

namespace {

void add_common_kv(MockGgufWriter& w, const MockArchSpec& spec, float eps) {
    const std::string& a = spec.wire;
    w.add_str("general.architecture", a);
    w.add_str("general.name", "mock-" + a);
    w.add_u32(a + ".context_length", 128);
    w.add_u32(a + ".embedding_length", spec.n_embd);
    w.add_u32(a + ".block_count", spec.n_layer);
    w.add_u32(a + ".feed_forward_length", spec.n_ff);
    w.add_u32(a + ".attention.head_count", spec.n_head);
    if (spec.n_head_kv != spec.n_head) {
        w.add_u32(a + ".attention.head_count_kv", spec.n_head_kv);
    }
    w.add_u32(a + ".attention.key_length", spec.n_embd / spec.n_head);
    w.add_u32(a + ".attention.value_length", spec.n_embd / spec.n_head);
    w.add_u32(a + ".rope.dimension_count", spec.rot_dim > 0 ? spec.rot_dim : spec.n_embd / spec.n_head);
    w.add_f32(a + ".attention.layer_norm_rms_epsilon", eps);
    w.add_f32(a + ".attention.layer_norm_epsilon", eps);
    w.add_f32(a + ".logit_scale", 1.0f);
    w.add_u32(a + ".vocab_size", spec.n_vocab);
    if (spec.n_expert > 0) {
        w.add_u32(a + ".expert_count", spec.n_expert);
        w.add_u32(a + ".expert_used_count", spec.n_expert_used);
        w.add_u32(a + ".expert_feed_forward_length", spec.n_ff);
        w.add_u32(a + ".expert_shared_count", 1);
    }
    if (spec.n_ff_shexp > 0) {
        w.add_u32(a + ".feed_forward_length_shexp", spec.n_ff_shexp);
    }
    if (spec.parallel_residual) {
        w.add_bool(a + ".use_parallel_residual", true);
    }
    if (spec.gating_wire >= 0) {
        w.add_u32(a + ".expert_gating_func", static_cast<uint32_t>(spec.gating_wire));
    }
    if (spec.moe_step > 0) {
        w.add_u32(a + ".interleave_moe_layer_step", spec.moe_step);
    }
    if (spec.has_dense_lead) {
        w.add_u32(a + ".leading_dense_block_count", spec.dense_lead);
    }
    if (spec.expert_weights_norm) {
        w.add_bool(a + ".expert_weights_norm", true);
    }
}

std::string blk(int il, const std::string& stem, const std::string& kind = "weight") {
    return "blk." + std::to_string(il) + "." + stem + "." + kind;
}

void add_dense_tail(MockGgufWriter& w, const MockArchSpec& spec, bool include_output) {
    w.add_tensor("token_embd.weight", {static_cast<int64_t>(spec.n_embd), static_cast<int64_t>(spec.n_vocab)});
    if (spec.pos_embd) {
        w.add_tensor("position_embd.weight", {static_cast<int64_t>(spec.n_embd), 128});
    }
    if (spec.tok_norm) {
        w.add_tensor("token_embd_norm.weight", {static_cast<int64_t>(spec.n_embd)});
        if (spec.norm_bias) {
            w.add_tensor("token_embd_norm.bias", {static_cast<int64_t>(spec.n_embd)});
        }
    }
    w.add_tensor("output_norm.weight", {static_cast<int64_t>(spec.n_embd)});
    if (spec.norm_bias) {
        w.add_tensor("output_norm.bias", {static_cast<int64_t>(spec.n_embd)});
    }
    if (include_output) {
        w.add_tensor("output.weight", {static_cast<int64_t>(spec.n_embd), static_cast<int64_t>(spec.n_vocab)});
    }
    if (spec.output_bias) {
        w.add_tensor("output.bias", {static_cast<int64_t>(spec.n_vocab)});
    }
}

} // namespace

std::vector<uint8_t> build_mock_dense_bytes(const MockArchSpec& spec) {
    MockGgufWriter w;
    add_common_kv(w, spec, 1e-5f);
    const int64_t head = static_cast<int64_t>(spec.n_embd / spec.n_head);
    const int64_t gqa_k = head * static_cast<int64_t>(spec.n_head_kv);
    add_dense_tail(w, spec, spec.include_output);
    for (uint32_t il = 0; il < spec.n_layer; ++il) {
        const int i = static_cast<int>(il);
        if (!spec.post_norms) {
            w.add_tensor(blk(i, "attn_norm"), {static_cast<int64_t>(spec.n_embd)});
            if (spec.norm_bias) {
                w.add_tensor(blk(i, "attn_norm", "bias"), {static_cast<int64_t>(spec.n_embd)});
            }
            if (spec.second_attn_norm) {
                w.add_tensor(blk(i, "attn_norm_2"), {static_cast<int64_t>(spec.n_embd)});
                if (spec.norm_bias) {
                    w.add_tensor(blk(i, "attn_norm_2", "bias"), {static_cast<int64_t>(spec.n_embd)});
                }
            }
        }
        if (spec.fused_qkv) {
            const int64_t qkv_total = head * spec.n_head + 2 * gqa_k;
            w.add_tensor(blk(i, "attn_qkv"), {static_cast<int64_t>(spec.n_embd), qkv_total});
            if (spec.fused_qkv_bias) {
                w.add_tensor(blk(i, "attn_qkv", "bias"), {qkv_total});
            }
        } else {
            w.add_tensor(blk(i, "attn_q"), {static_cast<int64_t>(spec.n_embd), head * spec.n_head});
            w.add_tensor(blk(i, "attn_k"), {static_cast<int64_t>(spec.n_embd), gqa_k});
            w.add_tensor(blk(i, "attn_v"), {static_cast<int64_t>(spec.n_embd), gqa_k});
        }
        w.add_tensor(blk(i, "attn_output"), {head * spec.n_head, static_cast<int64_t>(spec.n_embd)});
        if (spec.wo_bias) {
            w.add_tensor(blk(i, "attn_output", "bias"), {static_cast<int64_t>(spec.n_embd)});
        }
        if (spec.qk_norm_q_dim > 0) {
            if (spec.qk_norm_2d) {
                w.add_tensor(blk(i, "attn_q_norm"),
                             {static_cast<int64_t>(spec.qk_norm_q_dim), static_cast<int64_t>(spec.n_head)});
            } else {
                w.add_tensor(blk(i, "attn_q_norm"), {static_cast<int64_t>(spec.qk_norm_q_dim)});
            }
        }
        if (spec.qk_norm_k_dim > 0) {
            if (spec.qk_norm_2d) {
                w.add_tensor(blk(i, "attn_k_norm"),
                             {static_cast<int64_t>(spec.qk_norm_k_dim), static_cast<int64_t>(spec.n_head_kv)});
            } else {
                w.add_tensor(blk(i, "attn_k_norm"), {static_cast<int64_t>(spec.qk_norm_k_dim)});
            }
        }
        if (spec.attn_sinks) {
            w.add_tensor(blk(i, "attn_sinks"), {static_cast<int64_t>(spec.n_head)});
        }
        if (spec.attn_gate) {
            w.add_tensor(blk(i, "attn_gate"), {static_cast<int64_t>(spec.n_embd), static_cast<int64_t>(spec.n_head)});
        }
        if (spec.layer_out_scale) {
            w.add_tensor("blk." + std::to_string(i) + ".layer_output_scale", {1});
        }
        if (spec.post_norms || spec.attn_post_as_ffn_norm) {
            w.add_tensor(blk(i, "attn_post_norm"), {static_cast<int64_t>(spec.n_embd)});
        } else if (spec.extra_post_norms) {
            w.add_tensor(blk(i, "attn_post_norm"), {static_cast<int64_t>(spec.n_embd)});
            if (!spec.omit_ffn_norm) {
                w.add_tensor(blk(i, "ffn_norm"), {static_cast<int64_t>(spec.n_embd)});
            }
        } else if (!spec.omit_ffn_norm) {
            w.add_tensor(blk(i, "ffn_norm"), {static_cast<int64_t>(spec.n_embd)});
            if (spec.norm_bias) {
                w.add_tensor(blk(i, "ffn_norm", "bias"), {static_cast<int64_t>(spec.n_embd)});
            }
        }
        const bool moe_layer = spec.n_expert > 0 && (!spec.has_dense_lead || il >= spec.dense_lead);
        if (!moe_layer) {
            if (!spec.seq_ffn) {
                w.add_tensor(blk(i, "ffn_gate"), {static_cast<int64_t>(spec.n_embd), static_cast<int64_t>(spec.n_ff)});
            }
            w.add_tensor(blk(i, "ffn_down"), {static_cast<int64_t>(spec.n_ff), static_cast<int64_t>(spec.n_embd)});
            w.add_tensor(blk(i, "ffn_up"),
                         {static_cast<int64_t>(spec.n_embd),
                          static_cast<int64_t>(spec.ffn_up_fused ? 2 * spec.n_ff : spec.n_ff)});
            if (spec.ff_bias) {
                w.add_tensor(blk(i, "ffn_up", "bias"), {static_cast<int64_t>(spec.n_ff)});
                w.add_tensor(blk(i, "ffn_down", "bias"), {static_cast<int64_t>(spec.n_embd)});
            }
            if (spec.ff_gate_bias) {
                w.add_tensor(blk(i, "ffn_gate", "bias"), {static_cast<int64_t>(spec.n_ff)});
            }
            if (spec.ffn_act_scales) {
                w.add_tensor(blk(i, "ffn_act", "scales"), {static_cast<int64_t>(spec.n_ff)});
            }
        } else {
            w.add_tensor(blk(i, "ffn_gate_inp"), {static_cast<int64_t>(spec.n_embd), static_cast<int64_t>(spec.n_expert)});
            if (spec.exp_probs_b) {
                w.add_tensor(blk(i, "exp_probs_b", "bias"), {static_cast<int64_t>(spec.n_expert)});
            }
            if (spec.expert_biases) {
                w.add_tensor(blk(i, "ffn_gate_inp", "bias"), {static_cast<int64_t>(spec.n_expert)});
                w.add_tensor(blk(i, "ffn_gate_exps", "bias"),
                             {static_cast<int64_t>(spec.n_ff), static_cast<int64_t>(spec.n_expert)});
                w.add_tensor(blk(i, "ffn_down_exps", "bias"),
                             {static_cast<int64_t>(spec.n_embd), static_cast<int64_t>(spec.n_expert)});
                w.add_tensor(blk(i, "ffn_up_exps", "bias"),
                             {static_cast<int64_t>(spec.n_ff), static_cast<int64_t>(spec.n_expert)});
            }
            w.add_tensor(blk(i, "ffn_gate_exps"), {static_cast<int64_t>(spec.n_embd), static_cast<int64_t>(spec.n_ff), static_cast<int64_t>(spec.n_expert)});
            w.add_tensor(blk(i, "ffn_down_exps"), {static_cast<int64_t>(spec.n_ff), static_cast<int64_t>(spec.n_embd), static_cast<int64_t>(spec.n_expert)});
            w.add_tensor(blk(i, "ffn_up_exps"), {static_cast<int64_t>(spec.n_embd), static_cast<int64_t>(spec.n_ff), static_cast<int64_t>(spec.n_expert)});
            if (spec.n_ff_shexp > 0) {
                if (spec.shexp_gate_inp) {
                    w.add_tensor(blk(i, "ffn_gate_inp_shexp"), {static_cast<int64_t>(spec.n_embd)});
                }
                w.add_tensor(blk(i, "ffn_gate_shexp"), {static_cast<int64_t>(spec.n_embd), static_cast<int64_t>(spec.n_ff_shexp)});
                w.add_tensor(blk(i, "ffn_up_shexp"), {static_cast<int64_t>(spec.n_embd), static_cast<int64_t>(spec.n_ff_shexp)});
                w.add_tensor(blk(i, "ffn_down_shexp"), {static_cast<int64_t>(spec.n_ff_shexp), static_cast<int64_t>(spec.n_embd)});
            }
        }
        if (spec.post_norms || spec.extra_post_norms) {
            w.add_tensor(blk(i, "ffn_post_norm"), {static_cast<int64_t>(spec.n_embd)});
        }
    }
    return w.build();
}

std::vector<uint8_t> build_mock_qwen_bytes(const MockArchSpec& spec) {
    MockGgufWriter w;
    add_common_kv(w, spec, 1e-5f);
    const int64_t half_ff = static_cast<int64_t>(spec.n_ff / 2);
    add_dense_tail(w, spec, true); // qwen v1 requires the output tensor
    for (uint32_t il = 0; il < spec.n_layer; ++il) {
        const int i = static_cast<int>(il);
        w.add_tensor(blk(i, "attn_norm"), {static_cast<int64_t>(spec.n_embd)});
        w.add_tensor(blk(i, "attn_qkv"), {static_cast<int64_t>(spec.n_embd), static_cast<int64_t>(spec.n_embd) * 3});
        w.add_tensor(blk(i, "attn_qkv", "bias"), {static_cast<int64_t>(spec.n_embd) * 3});
        w.add_tensor(blk(i, "attn_output"), {static_cast<int64_t>(spec.n_embd), static_cast<int64_t>(spec.n_embd)});
        w.add_tensor(blk(i, "ffn_norm"), {static_cast<int64_t>(spec.n_embd)});
        w.add_tensor(blk(i, "ffn_gate"), {static_cast<int64_t>(spec.n_embd), half_ff});
        w.add_tensor(blk(i, "ffn_down"), {half_ff, static_cast<int64_t>(spec.n_embd)});
        w.add_tensor(blk(i, "ffn_up"), {static_cast<int64_t>(spec.n_embd), half_ff});
    }
    return w.build();
}

std::vector<uint8_t> build_mock_qwen2_bytes(const MockArchSpec& spec) {
    MockGgufWriter w;
    add_common_kv(w, spec, 1e-5f);
    const int64_t head = static_cast<int64_t>(spec.n_embd / spec.n_head);
    const int64_t gqa = head * static_cast<int64_t>(spec.n_head_kv);
    add_dense_tail(w, spec, spec.include_output);
    for (uint32_t il = 0; il < spec.n_layer; ++il) {
        const int i = static_cast<int>(il);
        w.add_tensor(blk(i, "attn_norm"), {static_cast<int64_t>(spec.n_embd)});
        w.add_tensor(blk(i, "attn_q"), {static_cast<int64_t>(spec.n_embd), static_cast<int64_t>(spec.n_embd)});
        w.add_tensor(blk(i, "attn_k"), {static_cast<int64_t>(spec.n_embd), gqa});
        w.add_tensor(blk(i, "attn_v"), {static_cast<int64_t>(spec.n_embd), gqa});
        w.add_tensor(blk(i, "attn_output"), {static_cast<int64_t>(spec.n_embd), static_cast<int64_t>(spec.n_embd)});
        w.add_tensor(blk(i, "ffn_norm"), {static_cast<int64_t>(spec.n_embd)});
        w.add_tensor(blk(i, "ffn_gate"), {static_cast<int64_t>(spec.n_embd), static_cast<int64_t>(spec.n_ff)});
        w.add_tensor(blk(i, "ffn_down"), {static_cast<int64_t>(spec.n_ff), static_cast<int64_t>(spec.n_embd)});
        w.add_tensor(blk(i, "ffn_up"), {static_cast<int64_t>(spec.n_embd), static_cast<int64_t>(spec.n_ff)});
    }
    return w.build();
}

std::vector<uint8_t> build_mock_qwen3_bytes(const MockArchSpec& spec) {
    MockGgufWriter w;
    add_common_kv(w, spec, 1e-5f);
    const int64_t head = static_cast<int64_t>(spec.n_embd / spec.n_head);
    const int64_t gqa = head * static_cast<int64_t>(spec.n_head_kv);
    add_dense_tail(w, spec, spec.include_output);
    for (uint32_t il = 0; il < spec.n_layer; ++il) {
        const int i = static_cast<int>(il);
        w.add_tensor(blk(i, "attn_norm"), {static_cast<int64_t>(spec.n_embd)});
        w.add_tensor(blk(i, "attn_q"), {static_cast<int64_t>(spec.n_embd), head * spec.n_head});
        w.add_tensor(blk(i, "attn_k"), {static_cast<int64_t>(spec.n_embd), gqa});
        w.add_tensor(blk(i, "attn_v"), {static_cast<int64_t>(spec.n_embd), gqa});
        w.add_tensor(blk(i, "attn_output"), {head * spec.n_head, static_cast<int64_t>(spec.n_embd)});
        w.add_tensor(blk(i, "attn_k_norm"), {head});
        w.add_tensor(blk(i, "attn_q_norm"), {head});
        w.add_tensor(blk(i, "ffn_norm"), {static_cast<int64_t>(spec.n_embd)});
        w.add_tensor(blk(i, "ffn_gate"), {static_cast<int64_t>(spec.n_embd), static_cast<int64_t>(spec.n_ff)});
        w.add_tensor(blk(i, "ffn_down"), {static_cast<int64_t>(spec.n_ff), static_cast<int64_t>(spec.n_embd)});
        w.add_tensor(blk(i, "ffn_up"), {static_cast<int64_t>(spec.n_embd), static_cast<int64_t>(spec.n_ff)});
    }
    return w.build();
}

} // namespace quant
