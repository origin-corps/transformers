// arch_model.cpp - FusionArchModelBase loading implementation.
//
// Change notice: ported from pinned upstream src/llama-model.h loader
// behaviour and src/llama-hparams.cpp derived getters (pin
// 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: manifest-driven
// (no file IO here), Fusion naming, throwing checks, C++20.

#include <quant/arch_model.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace quant {
namespace {

[[noreturn]] void fail(const std::string& msg) {
    throw std::runtime_error("arch model: " + msg);
}

const FusionKvValue* require_kv(const FusionFileManifest& file, const std::string& key, bool required) {
    const FusionKvValue* v = file.find_kv(key);
    if (v == nullptr && required) {
        fail("missing metadata key: " + key);
    }
    return v;
}

bool as_u32(const FusionKvValue* v, uint32_t& out) {
    if (v == nullptr) return false;
    switch (v->kind) {
        case FusionKvValue::Kind::kU32:
        case FusionKvValue::Kind::kU64: out = static_cast<uint32_t>(v->u64); return true;
        case FusionKvValue::Kind::kI32:
        case FusionKvValue::Kind::kI64: out = static_cast<uint32_t>(v->i64); return true;
        default: return false;
    }
}

bool as_i64(const FusionKvValue* v, int64_t& out) {
    if (v == nullptr) return false;
    switch (v->kind) {
        case FusionKvValue::Kind::kU32:
        case FusionKvValue::Kind::kU64: out = static_cast<int64_t>(v->u64); return true;
        case FusionKvValue::Kind::kI32:
        case FusionKvValue::Kind::kI64: out = v->i64; return true;
        default: return false;
    }
}

bool as_f64(const FusionKvValue* v, double& out) {
    if (v == nullptr) return false;
    switch (v->kind) {
        case FusionKvValue::Kind::kF32:
        case FusionKvValue::Kind::kF64: out = v->f64; return true;
        case FusionKvValue::Kind::kU32:
        case FusionKvValue::Kind::kU64: out = static_cast<double>(v->u64); return true;
        case FusionKvValue::Kind::kI32:
        case FusionKvValue::Kind::kI64: out = static_cast<double>(v->i64); return true;
        default: return false;
    }
}

bool read_u32(const FusionFileManifest& file, const std::string& key, uint32_t& out, bool required) {
    const FusionKvValue* v = require_kv(file, key, required);
    if (v == nullptr) return false;
    if (!as_u32(v, out)) fail("metadata key is not an integer: " + key);
    return true;
}

bool read_i32(const FusionFileManifest& file, const std::string& key, int32_t& out, bool required) {
    const FusionKvValue* v = require_kv(file, key, required);
    if (v == nullptr) return false;
    int64_t tmp = 0;
    if (!as_i64(v, tmp)) fail("metadata key is not an integer: " + key);
    out = static_cast<int32_t>(tmp);
    return true;
}

bool read_f32(const FusionFileManifest& file, const std::string& key, float& out, bool required) {
    const FusionKvValue* v = require_kv(file, key, required);
    if (v == nullptr) return false;
    double tmp = 0.0;
    if (!as_f64(v, tmp)) fail("metadata key is not a float: " + key);
    out = static_cast<float>(tmp);
    return true;
}

} // namespace

bool FusionArchLoader::get_u32(const std::string& suffix, uint32_t& out, bool required) const {
    return read_u32(file, key(suffix), out, required);
}
bool FusionArchLoader::get_u32_arr(const std::string& suffix, std::vector<uint32_t>& out, bool required) const {
    const FusionKvValue* v = require_kv(file, key(suffix), required);
    if (v == nullptr) return false;
    if (v->kind == FusionKvValue::Kind::kArrU32) {
        out = v->arr_u32;
        return true;
    }
    if (v->kind == FusionKvValue::Kind::kU32 || v->kind == FusionKvValue::Kind::kU64) {
        out.assign(1, static_cast<uint32_t>(v->u64));
        return true;
    }
    if (v->kind == FusionKvValue::Kind::kBool) {
        out.assign(1, v->boolean ? 1u : 0u);
        return true;
    }
    fail("metadata key is not a uint32 array: " + key(suffix));
}
bool FusionArchLoader::get_i32(const std::string& suffix, int32_t& out, bool required) const {
    return read_i32(file, key(suffix), out, required);
}
bool FusionArchLoader::get_f32(const std::string& suffix, float& out, bool required) const {
    return read_f32(file, key(suffix), out, required);
}
bool FusionArchLoader::get_f32_arr(const std::string& suffix, std::vector<float>& out, bool required) const {
    const FusionKvValue* v = require_kv(file, key(suffix), required);
    if (v == nullptr) return false;
    if (v->kind == FusionKvValue::Kind::kArrF32) {
        out = v->arr_f32;
        return true;
    }
    if (v->kind == FusionKvValue::Kind::kF32 || v->kind == FusionKvValue::Kind::kF64) {
        out.assign(1, static_cast<float>(v->f64));
        return true;
    }
    fail("metadata key is not a float32 array: " + key(suffix));
}
bool FusionArchLoader::get_i32_arr(const std::string& suffix, std::vector<int32_t>& out, bool required) const {
    const FusionKvValue* v = require_kv(file, key(suffix), required);
    if (v == nullptr) return false;
    if (v->kind == FusionKvValue::Kind::kArrI32) {
        out = v->arr_i32;
        return true;
    }
    if (v->kind == FusionKvValue::Kind::kArrU32) {
        out.clear();
        for (uint32_t x : v->arr_u32) out.push_back(static_cast<int32_t>(x));
        return true;
    }
    if (v->kind == FusionKvValue::Kind::kI32) {
        out.assign(1, static_cast<int32_t>(v->i64));
        return true;
    }
    fail("metadata key is not an int32 array: " + key(suffix));
}
bool FusionArchLoader::get_bool(const std::string& suffix, bool& out, bool required) const {
    const FusionKvValue* v = require_kv(file, key(suffix), required);
    if (v == nullptr) return false;
    if (v->kind != FusionKvValue::Kind::kBool) fail("metadata key is not a bool: " + key(suffix));
    out = v->boolean;
    return true;
}
bool FusionArchLoader::get_str(const std::string& suffix, std::string& out, bool required) const {
    const FusionKvValue* v = require_kv(file, key(suffix), required);
    if (v == nullptr) return false;
    if (v->kind != FusionKvValue::Kind::kStr) fail("metadata key is not a string: " + key(suffix));
    out = v->str;
    return true;
}
bool FusionArchLoader::get_general_u32(const std::string& suffix, uint32_t& out, bool required) const {
    return read_u32(file, "general." + suffix, out, required);
}
bool FusionArchLoader::get_general_str(const std::string& suffix, std::string& out, bool required) const {
    const FusionKvValue* v = require_kv(file, "general." + suffix, required);
    if (v == nullptr) return false;
    if (v->kind != FusionKvValue::Kind::kStr) fail("metadata key is not a string: general." + suffix);
    out = v->str;
    return true;
}

uint32_t FusionArchHyperparams::n_embd_r() const {
    if (wkv_head_size != 0) {
        return token_shift_count * n_embd;
    }
    if (n_sconv_channels != 0) {
        return n_sconv_channels * (n_shortconv_l_cache - 1);
    }
    if (n_shortconv_l_cache != 0) {
        return n_embd * (n_shortconv_l_cache - 1);
    }
    if (n_embd_head_kda != 0) {
        const uint32_t d_inner = n_head() * n_embd_head_kda;
        return 3 * (ssm_d_conv > 0 ? ssm_d_conv - 1 : 3) * d_inner;
    }
    return (ssm_d_conv > 0 ? ssm_d_conv - 1 : 0) * (ssm_d_inner + 2 * ssm_n_group * ssm_d_state);
}

uint32_t FusionArchHyperparams::n_embd_s() const {
    if (wkv_head_size != 0) {
        return n_embd * wkv_head_size;
    }
    if (n_embd_head_kda != 0) {
        return n_embd_head_kda * n_embd_head_kda * n_head();
    }
    return ssm_d_state * ssm_d_inner;
}

std::string FusionArchModelBase::tn(const std::string& stem, const std::string& kind, int il) {
    std::string out;
    if (il >= 0) {
        out = "blk." + std::to_string(il) + "." + stem;
    } else {
        out = stem;
    }
    if (!kind.empty()) {
        out += "." + kind;
    }
    return out;
}

FusionTensor FusionArchModelBase::create_tensor(const std::string& wire_name, std::vector<int64_t> dims, int32_t flags) {
    if (manifest_ == nullptr) {
        fail("create_tensor before load: " + wire_name);
    }
    auto dup_it = created_by_name_.find(wire_name);
    auto file_it = manifest_->tensors.find(wire_name);
    if (file_it == manifest_->tensors.end()) {
        if ((flags & kTensorDuplicated) && dup_it != created_by_name_.end()) {
            return dup_it->second;
        }
        if (flags & kTensorNotRequired) {
            return FusionTensor::absent();
        }
        fail("missing tensor: " + wire_name);
    }
    std::array<int64_t, 4> want{1, 1, 1, 1};
    for (size_t i = 0; i < std::min<size_t>(dims.size(), 4); ++i) {
        want[i] = dims[i];
    }
    if (file_it->second != want) {
        fail("tensor dims mismatch for " + wire_name + ": file {" +
             std::to_string(file_it->second[0]) + "," + std::to_string(file_it->second[1]) + "," +
             std::to_string(file_it->second[2]) + "," + std::to_string(file_it->second[3]) + "} want {" +
             std::to_string(want[0]) + "," + std::to_string(want[1]) + "," +
             std::to_string(want[2]) + "," + std::to_string(want[3]) + "}");
    }
    FusionTensor t;
    t.present = true;
    t.name = wire_name;
    t.ne = file_it->second;
    auto type_it = manifest_->tensor_types.find(wire_name);
    if (type_it != manifest_->tensor_types.end()) {
        t.type = type_it->second;
    }
    const int64_t es = arch_elem_size(t.type);
    t.nb = {es, arch_row_size(t.type, t.ne[0]), 0, 0};
    t.nb[2] = t.nb[1] * t.ne[1];
    t.nb[3] = t.nb[2] * t.ne[2];
    created_by_name_[wire_name] = t;
    return t;
}

void FusionArchModelBase::create_qkv_tensors(FusionArchLayer& layer, int bid,
                                             int64_t n_embd_in, int64_t n_embd_q, int64_t n_embd_k, int64_t n_embd_v,
                                             int32_t flags) {
    // fused first (legacy/custom files), fall back to separate q/k/v
    const std::string fused = tn("attn_qkv", "weight", bid);
    if (manifest_ != nullptr && manifest_->tensors.count(fused) != 0) {
        layer.set("wqkv", create_tensor(fused, {n_embd_in, n_embd_q + n_embd_k + n_embd_v}, flags));
        layer.set("wqkv_b", create_tensor(tn("attn_qkv", "bias", bid), {n_embd_q + n_embd_k + n_embd_v}, kTensorNotRequired));
        return;
    }
    layer.set("wq", create_tensor(tn("attn_q", "weight", bid), {n_embd_in, n_embd_q}, flags));
    layer.set("wk", create_tensor(tn("attn_k", "weight", bid), {n_embd_in, n_embd_k}, flags));
    layer.set("wv", create_tensor(tn("attn_v", "weight", bid), {n_embd_in, n_embd_v}, flags));
    layer.set("wq_b", create_tensor(tn("attn_q", "bias", bid), {n_embd_q}, kTensorNotRequired));
    layer.set("wk_b", create_tensor(tn("attn_k", "bias", bid), {n_embd_k}, kTensorNotRequired));
    layer.set("wv_b", create_tensor(tn("attn_v", "bias", bid), {n_embd_v}, kTensorNotRequired));
}

void FusionArchModelBase::load(const FusionFileManifest& manifest) {
    manifest_ = &manifest;
    FusionArchLoader ml{manifest, hparams_.arch_wire};

    auto& hp = hparams_;
    ml.get_general_str("architecture", hp.arch_wire, true);
    ml.arch_wire = hp.arch_wire;

    ml.get_u32("context_length", hp.n_ctx_train, false);
    ml.get_u32("embedding_length", hp.n_embd, true);
    ml.get_u32("block_count", hp.n_layer_all, true);
    // Per-layer shape arrays (scalar-or-array metadata): when the file
    // carries an array, record it and seed the scalar from element 0.
    if (const FusionKvValue* v = manifest.find_kv(ml.key("feed_forward_length"));
        v != nullptr && v->kind == FusionKvValue::Kind::kArrU32) {
        hp.n_ff_arr = v->arr_u32;
        if (!hp.n_ff_arr.empty()) hp.n_ff = hp.n_ff_arr[0];
    } else {
        ml.get_u32("feed_forward_length", hp.n_ff, false);
    }
    if (const FusionKvValue* v = manifest.find_kv(ml.key("attention.head_count"));
        v != nullptr && v->kind == FusionKvValue::Kind::kArrU32) {
        hp.n_head_arr = v->arr_u32;
        if (!hp.n_head_arr.empty()) hp.n_head_ = hp.n_head_arr[0];
    } else {
        ml.get_u32("attention.head_count", hp.n_head_, true);
    }
    if (const FusionKvValue* v = manifest.find_kv(ml.key("attention.head_count_kv"));
        v != nullptr && v->kind == FusionKvValue::Kind::kArrU32) {
        hp.n_head_kv_arr = v->arr_u32;
        if (!hp.n_head_kv_arr.empty()) hp.n_head_kv_ = hp.n_head_kv_arr[0];
    } else {
        ml.get_u32("attention.head_count_kv", hp.n_head_kv_, false);
    }
    ml.get_u32("attention.key_length", hp.n_embd_head_k_, false);
    ml.get_u32("attention.value_length", hp.n_embd_head_v_, false);
    ml.get_u32("embedding_length_out", hp.n_embd_out_impl, false);
    ml.get_u32("rope.dimension_count", hp.n_rot_, false);
    ml.get_f32("rope.freq_base", hp.rope_freq_base_train, false);

    // RoPE scaling (wire keys rope.scaling.*; additive; unknown types
    // leave scaling disabled rather than silently approximating).
    {
        std::string scaling_type;
        if (ml.get_str("rope.scaling.type", scaling_type, false)) {
            if (scaling_type == "none" || scaling_type.empty()) hp.rope_scaling_type_train = 0;
            else if (scaling_type == "linear") hp.rope_scaling_type_train = 1;
            else if (scaling_type == "yarn") hp.rope_scaling_type_train = 2;
            else if (scaling_type == "longrope") hp.rope_scaling_type_train = FusionArchHyperparams::kRopeScalingLongrope;
        }
        float scaling_factor = 1.0f;
        if (ml.get_f32("rope.scaling.factor", scaling_factor, false) && scaling_factor > 0.0f && scaling_factor != 1.0f) {
            hp.rope_freq_scale_train = 1.0f / scaling_factor;
        }
        uint32_t orig_ctx = 0;
        if (ml.get_u32("rope.scaling.original_context_length", orig_ctx, false)) hp.n_ctx_orig_yarn = orig_ctx;
        float tmp = 0.0f;
        if (ml.get_f32("rope.scaling.attn_factor", tmp, false)) hp.rope_yarn_attn_factor = tmp;
        if (ml.get_f32("rope.scaling.ext_factor", tmp, false)) hp.rope_yarn_ext_factor = tmp;
        if (ml.get_f32("rope.scaling.beta_fast", tmp, false)) hp.rope_yarn_beta_fast = tmp;
        if (ml.get_f32("rope.scaling.beta_slow", tmp, false)) hp.rope_yarn_beta_slow = tmp;
        // MROPE section sizes (Qwen-VL); four int32 slots.
        if (const FusionKvValue* secs = manifest.find_kv(ml.key("rope.dimension_sections"))) {
            if (secs->kind == FusionKvValue::Kind::kArrU32) {
                for (size_t i = 0; i < 4 && i < secs->arr_u32.size(); ++i) {
                    hp.rope_mrope_sections[i] = static_cast<int32_t>(secs->arr_u32[i]);
                }
            }
        }
    }
    ml.get_u32("expert_count", hp.n_expert, false);
    ml.get_u32("expert_used_count", hp.n_expert_used, false);
    ml.get_u32("feed_forward_length_shexp", hp.n_ff_shexp, false);
    ml.get_u32("vocab_size", hp.n_vocab, false);
    if (hp.n_vocab == 0) {
        // tokenizer list length fallback (wire key unchanged)
        const FusionKvValue* toks = manifest.find_kv("tokenizer.ggml.tokens");
        if (toks != nullptr && toks->kind == FusionKvValue::Kind::kArrStr) {
            hp.n_vocab = static_cast<uint32_t>(toks->arr_str.size());
        }
    }

    // SSM / recurrent fields (only present on recurrent arch files)
    ml.get_u32("ssm.conv_kernel", hp.ssm_d_conv, false);
    ml.get_u32("ssm.inner_size", hp.ssm_d_inner, false);
    ml.get_u32("ssm.state_size", hp.ssm_d_state, false);
    ml.get_u32("ssm.time_step_rank", hp.ssm_dt_rank, false);
    ml.get_u32("ssm.group_count", hp.ssm_n_group, false);
    ml.get_bool("ssm.dt_b_c_rms", hp.ssm_dt_b_c_rms, false);
    ml.get_f32("ssm.norm_epsilon", hp.ssm_norm_eps, false);
    ml.get_u32("attention.wkv_head_size", hp.wkv_head_size, false);
    ml.get_u32("token_shift_count", hp.token_shift_count, false);
    ml.get_u32("shortconv_l_cache", hp.n_shortconv_l_cache, false);
    ml.get_u32("sconv_channels", hp.n_sconv_channels, false);
    ml.get_bool("causal_attn", hp.causal_attn, false);
    ml.get_f32("attention.scale", hp.f_attention_scale, false);
    ml.get_f32("attention.max_alibi_bias", hp.max_alibi_bias, false);
    ml.get_f32("attn_logit_softcapping", hp.attn_logit_softcap, false);
    ml.get_u32("expert_gating_func", hp.expert_gating_func, false);
    ml.get_f32("expert_weights_scale", hp.expert_weights_scale, false);

    // Per-layer expert FFN widths: scalar (broadcast) or u32 array.
    if (const FusionKvValue* ffexp = manifest.find_kv(ml.key("expert_feed_forward_length"))) {
        if (ffexp->kind == FusionKvValue::Kind::kU32 || ffexp->kind == FusionKvValue::Kind::kU64 ||
            ffexp->kind == FusionKvValue::Kind::kI32 || ffexp->kind == FusionKvValue::Kind::kI64) {
            uint32_t v = 0;
            if (as_u32(ffexp, v)) {
                hp.n_ff_exp_arr = {v};
            }
        } else if (ffexp->kind == FusionKvValue::Kind::kArrU32) {
            hp.n_ff_exp_arr = ffexp->arr_u32;
        }
    }

    // defaults derived at load time (upstream hparams post-processing)
    if (hp.n_head_ != 0) {
        if (hp.n_embd_head_k_ == 0) hp.n_embd_head_k_ = hp.n_embd / hp.n_head_;
        if (hp.n_embd_head_v_ == 0) hp.n_embd_head_v_ = hp.n_embd_head_k_;
    }
    if (hp.n_rot_ == 0) hp.n_rot_ = hp.n_embd_head_k_;
    if (hp.n_head_kv_ == 0) hp.n_head_kv_ = hp.n_head_;

    layers_.assign(hp.n_layer_all, FusionArchLayer{});
    load_arch_hparams(ml);
    load_arch_tensors(ml);
    loaded_ = true;
}

bool load_swa_pattern(FusionArchLoader& ml, FusionArchHyperparams& hp,
                      uint32_t n_pattern_default, bool dense_first, bool required) {
    const FusionKvValue* v = ml.file.find_kv(ml.key("attention.sliding_window_pattern"));
    if (v != nullptr && v->kind == FusionKvValue::Kind::kArrU32) {
        const std::vector<uint32_t>& arr = v->arr_u32;
        hp.is_swa_impl.assign(hp.n_layer(), 0);
        for (uint32_t il = 0; il < hp.n_layer(); ++il) {
            hp.is_swa_impl[il] = (il < arr.size() && arr[il] != 0) ? 1 : 0;
        }
        return true;
    }
    uint32_t n_pattern = n_pattern_default;
    const bool found = ml.get_u32("attention.sliding_window_pattern", n_pattern, required);
    if (!found && !required) {
        // no pattern key: fall back to the arch default period
    }
    hp.set_swa_pattern(n_pattern, dense_first);
    return found;
}

bool FusionArchHyperparams::is_swa(uint32_t il) const {
    if (il >= n_layer()) return false;
    if (is_swa_impl.empty()) return n_swa > 0;
    return il < is_swa_impl.size() && is_swa_impl[il] != 0;
}

bool FusionArchHyperparams::has_rope(uint32_t il) const {
    if (rope_pattern.empty()) return true;
    if (il >= n_layer()) return false;
    return il < rope_pattern.size() && rope_pattern[il] != 0;
}

void FusionArchHyperparams::set_swa_pattern(uint32_t n_pattern, bool dense_first) {
    const uint32_t n_layer_count = n_layer();
    is_swa_impl.assign(n_layer_count, 0);
    for (uint32_t il = 0; il < n_layer_count; ++il) {
        if (dense_first) {
            is_swa_impl[il] = (n_pattern == 0 || (il % n_pattern != 0)) ? 1 : 0;
        } else {
            is_swa_impl[il] = (n_pattern == 0 || (il % n_pattern < (n_pattern - 1))) ? 1 : 0;
        }
    }
}

} // namespace quant
