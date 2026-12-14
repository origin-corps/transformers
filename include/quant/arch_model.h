#pragma once

// arch_model.h - FusionArchModelBase port surface for architecture files.
//
// Change notice: ported from pinned upstream src/llama-model.h and
// src/llama-hparams.h (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843).
// Changed: upstream model/loader types replaced by FusionArchModelBase +
// FusionArchLoader over a parsed file manifest (GGUF wire format kept);
// hyperparameter derived getters ported for the fields the W1/W2 builders
// in this slice consume; Fusion naming; native C++20 (throwing checks
// instead of abort macros). Sliding-window attention fields follow the
// pinned upstream SWA layout.

#include <quant/arch_catalog.h>
#include <quant/arch_graph.h>

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace quant {

// ---- parsed container-file manifest (metadata + tensor table) ----
// Defined in quant/mock_gguf.h; forward-declared here to keep the model
// header free of fileIO concerns. Loader helpers are declared in
// mock_gguf.h as FusionArchLoader.

struct FusionKvValue {
    enum class Kind : int32_t { kU32, kI32, kU64, kI64, kF32, kF64, kBool, kStr, kArrU32, kArrF32, kArrStr, kArrI32 };
    Kind kind = Kind::kU32;
    uint64_t u64 = 0;
    int64_t i64 = 0;
    double f64 = 0.0;
    bool boolean = false;
    std::string str;
    std::vector<uint32_t> arr_u32;
    std::vector<int32_t> arr_i32;
    std::vector<float> arr_f32;
    std::vector<std::string> arr_str;

    static FusionKvValue make_u32(uint32_t v) { FusionKvValue r; r.kind = Kind::kU32; r.u64 = v; return r; }
    static FusionKvValue make_i32(int32_t v) { FusionKvValue r; r.kind = Kind::kI32; r.i64 = v; return r; }
    static FusionKvValue make_u64(uint64_t v) { FusionKvValue r; r.kind = Kind::kU64; r.u64 = v; return r; }
    static FusionKvValue make_i64(int64_t v) { FusionKvValue r; r.kind = Kind::kI64; r.i64 = v; return r; }
    static FusionKvValue make_f32(float v) { FusionKvValue r; r.kind = Kind::kF32; r.f64 = v; return r; }
    static FusionKvValue make_f64(double v) { FusionKvValue r; r.kind = Kind::kF64; r.f64 = v; return r; }
    static FusionKvValue make_bool(bool v) { FusionKvValue r; r.kind = Kind::kBool; r.boolean = v; return r; }
    static FusionKvValue make_str(std::string v) { FusionKvValue r; r.kind = Kind::kStr; r.str = std::move(v); return r; }
};

struct FusionFileManifest {
    std::map<std::string, FusionKvValue> kv;
    // tensor name -> dims in Fusion order {ne0, ne1, ne2, ne3}
    std::map<std::string, std::array<int64_t, 4>> tensors;
    std::map<std::string, ArchElemType> tensor_types;

    bool has_kv(const std::string& key) const { return kv.find(key) != kv.end(); }
    const FusionKvValue* find_kv(const std::string& key) const {
        auto it = kv.find(key);
        return it == kv.end() ? nullptr : &it->second;
    }
};

// Reads "<arch_wire>.<suffix>" keys (GGUF wire naming unchanged) and the
// general metadata. Missing required keys throw std::runtime_error.
struct FusionArchLoader {
    const FusionFileManifest& file;
    std::string arch_wire;

    std::string key(const std::string& suffix) const { return arch_wire + "." + suffix; }

    bool get_u32(const std::string& suffix, uint32_t& out, bool required = true) const;
    // uint32 array value; a scalar uint32 key reads as a single-element array.
    bool get_u32_arr(const std::string& suffix, std::vector<uint32_t>& out, bool required = true) const;
    bool get_i32(const std::string& suffix, int32_t& out, bool required = true) const;
    bool get_f32(const std::string& suffix, float& out, bool required = true) const;
    bool get_f32_arr(const std::string& suffix, std::vector<float>& out, bool required = true) const;
    // int32 array (uint32 arrays bitcast per element; taps are small/-1).
    bool get_i32_arr(const std::string& suffix, std::vector<int32_t>& out, bool required = true) const;
    bool get_bool(const std::string& suffix, bool& out, bool required = true) const;
    bool get_str(const std::string& suffix, std::string& out, bool required = true) const;
    // general.* metadata (no arch prefix)
    bool get_general_u32(const std::string& suffix, uint32_t& out, bool required = true) const;
    bool get_general_str(const std::string& suffix, std::string& out, bool required = true) const;
};

// Hyperparameters consumed by the W1 bases and W2 direct-graph archs in
// this slice. Derived getters mirror the pinned upstream hparams rules
// for these fields.
struct FusionArchHyperparams {
    uint32_t n_vocab = 0;
    uint32_t n_ctx_train = 0;
    uint32_t n_embd = 0;
    uint32_t n_layer_all = 0;
    uint32_t n_head_ = 0;
    uint32_t n_head_kv_ = 0;
    uint32_t n_ff = 0;
    uint32_t n_expert = 0;
    uint32_t n_expert_used = 0;
    uint32_t n_expert_shared = 0;
    bool expert_weights_norm = false;
    uint32_t n_ff_shexp = 0;
    uint32_t n_embd_head_k_ = 0;
    uint32_t n_embd_head_v_ = 0;
    uint32_t n_rot_ = 0;
    uint32_t n_shortconv_l_cache = 0;
    uint32_t n_sconv_channels = 0;
    uint32_t wkv_head_size = 0;
    uint32_t token_shift_count = 0;
    uint32_t n_embd_head_kda = 0;
    uint32_t ssm_d_conv = 0;
    uint32_t ssm_d_inner = 0;
    uint32_t ssm_d_state = 0;
    uint32_t ssm_dt_rank = 0;
    uint32_t ssm_n_group = 0;
    uint32_t n_cls_out = 0;
    uint32_t n_embd_out_impl = 0;
    // Target-model hidden width for next-token-prediction assistant
    // archs (upstream n_embd_inp_impl; 0 = fall back to n_embd_out()).
    uint32_t n_embd_inp_impl = 0;
    uint32_t expert_gating_func = 0;
    // Mixed dense/MoE layer layout (leading dense blocks, MoE interleave).
    uint32_t n_layer_dense_lead = 0;
    uint32_t n_moe_layer_step = 0;

    // Sliding-window attention: window size in keys (0 = no sliding window).
    // is_swa_impl marks which layers are sliding-window; empty = every layer
    // when n_swa > 0. rope_pattern marks which layers apply RoPE; empty =
    // rope on every layer (when rope_enabled).
    uint32_t n_swa = 0;
    std::vector<uint8_t> is_swa_impl;
    std::vector<uint8_t> rope_pattern;

    // Sliding-window layer geometry (0 = same as the dense layers).
    uint32_t n_embd_head_k_swa_ = 0;
    uint32_t n_embd_head_v_swa_ = 0;
    uint32_t n_rot_swa_ = 0;

    // Per-layer SwiGLU clamp limits (0 = unclamped; scalar metadata
    // broadcast to one entry per layer by the loader).
    std::vector<float> swiglu_clamp_arr;

    float f_norm_rms_eps = 1e-5f;
    float f_norm_eps = 1e-5f;
    float f_attention_scale = 0.0f;
    // Attention logit soft-capping (0 = none); final output logit
    // soft-capping on the lm_head output (0 = none); ALiBi max slope (0 = no ALiBi).
    float f_attn_logit_softcapping = 0.0f;
    float f_attn_out_scale = 0.0f; // attention logit pre-scale (Grok attention.output_scale)
    float f_final_logit_softcapping = 0.0f;
    float f_max_alibi_bias = 0.0f;
    float f_clamp_kqv = 0.0f; // clamp Q/K/V to [-f_clamp_kqv, +f_clamp_kqv] (0 = no clamp)
    // RoPE frequency base (wire key "rope.freq_base"); the executor's
    // rope op needs it, the IR builder records it in node fparams[0].
    float rope_freq_base_train = 10000.0f;
    // RoPE frequency base on sliding-window layers (wire key
    // "rope.freq_base_swa"); equal to rope_freq_base_train when unset.
    float rope_freq_base_train_swa = 10000.0f;
    float expert_weights_scale = 1.0f;
    float kda_gate_lower_bound = 0.0f; // KDA/Bailingmoe3 gate lower bound (additive)
    float f_post_norm_eps = 0.0f;      // MuseSpark weightless post norms (additive)
    float f_attn_value_scale = 0.0f;   // MiMo2 attention output value scale (additive; 0 = unset)
    // Limite (additive): XSA epsilon, MUDD cross-layer taps, final
    // logit sigmoid capping {scale, shift, temperature} (0 = unset).
    float f_xsa_eps = 0.0f;
    uint32_t n_mudd_taps = 0;
    uint32_t n_mudd_ff = 0;
    std::vector<int32_t> mudd_tap_idx;
    std::array<float, 3> final_logit_sigmoid_capping{0.0f, 0.0f, 0.0f};
    // Zaya1 (additive): router MLP hidden size (router_hidden_size).
    uint32_t n_router_hidden = 0;
    // HRM-Text (additive): low/high stack geometry (hrm.layers_per_stack,
    // hrm.h_cycles, hrm.l_cycles, hrm.prefix_lm).
    uint32_t n_hrm_layers_per_stack = 0;
    uint32_t n_hrm_h_cycles = 0;
    uint32_t n_hrm_l_cycles = 0;
    bool hrm_prefix_lm = false;
    // K2Horizon (additive): group-RMS slice count, MoVA routed-value
    // expert counts, moe_every_n_layers (recorded; upstream graph
    // selects MoE layers by leading_dense_block_count only).
    uint32_t n_norm_groups = 0;
    uint32_t n_value_expert = 0;
    uint32_t n_value_expert_used = 0;
    uint32_t moe_every_n_layers = 0;
    // Per-layer embedding width (upstream n_embd_per_layer, wire key
    // "embedding_length_per_layer_input"): width of each layer's PLE
    // slice. 0 = arch has no per-layer embeddings.
    uint32_t n_embd_per_layer = 0;
    // Gemma3n (additive): AltUp stream count (upstream n_altup default 4)
    // and Laurel low-rank width. Gemma3n stays pending (needs mean/log IR
    // ops); fields recorded so the blocker is explicit, not silent.
    uint32_t n_altup = 4;
    uint32_t laurel_rank = 64;
    // Raon1Mini (additive): hyper-connection streams/eps/magnitude,
    // SITU betas, latent RMS eps for Q/KV projections.
    uint32_t dsv4_hc_mult = 0;
    float dsv4_hc_eps = 0.0f;
    // DeepSeek-V4 (additive): HC sinkhorn iterations, output LoRA
    // groups/rank, compress-rope base, hash-layer count; per-layer
    // compress ratios (0 = raw SWA, 4 = CSA, 128 = HCA) and indexer
    // source layers. Empty ratios = all-raw layers.
    uint32_t dsv4_hc_sinkhorn_iters = 0;
    uint32_t dsv4_o_group_count = 0;
    uint32_t dsv4_o_lora_rank = 0;
    float dsv4_compress_rope_base = 0.0f;
    uint32_t dsv4_hash_layer_count = 0;
    std::vector<int32_t> dsv4_compress_ratios;
    std::vector<int32_t> dsv41_kv_src;
    std::vector<int32_t> dsv41_topk_src;
    float hc_magnitude = 0.0f;
    float situ_beta = 0.0f;
    float situ_linear_beta = 0.0f;
    // Kimi-K3 (additive): cross-layer residual block size (0 = off)
    // and latent expert width (0 = experts run at n_embd).
    uint32_t attn_res_block_size = 0;
    uint32_t n_expert_latent = 0;
    // DFlash (additive): target-layer taps for the draft context.
    std::vector<uint32_t> target_layer_ids;
    // Qwen4Exp (additive): HC low-rank width for the hyper-connection
    // mix projections.
    uint32_t hc_low_rank = 0;
    // Inkling2 (additive): relative-bias geometry, QK clip threshold,
    // log-scaled position knobs, padded vocab.
    uint32_t n_relative = 0;
    uint32_t n_relative_extent = 0;
    float f_relative_clip = 0.0f;
    float f_qk_clip = 0.0f;
    uint32_t n_log_scale_floor = 0;
    float f_log_scale_alpha = 0.0f;
    uint32_t n_vocab_padded = 0;
    uint32_t n_vocab_unpadded = 0;
    // Metis16 (additive): depth-memory geometry + continuation limit.
    uint32_t metis_n_pass = 0;
    uint32_t metis_n_mem = 0;
    uint32_t metis_n_route = 0;
    uint32_t metis_pass_lora_rank = 0;
    float metis_cont_limit = 0.0f;
    uint32_t moe_latent_size = 0;
    float f_norm_rms_eps_latent = 0.0f;
    // GroveMoE chunk-expert routing (additive; 0 = unused by other archs)
    float expert_group_scale = 0.0f;
    uint32_t n_group_experts = 0;
    uint32_t n_ff_chexp = 0;
    float ssm_norm_eps = 0.0f;
    // Granite-family graph scales (0 = scale not applied by this arch)
    float f_embedding_scale = 0.0f;
    float f_residual_scale = 0.0f;
    float f_logit_scale = 0.0f;
    // Per-layer expert FFN widths from metadata (scalar broadcast or array);
    // empty means each arch loader applies its own fallback rule.
    std::vector<uint32_t> n_ff_exp_arr;

    // xIELU activation parameters (per-layer; scalar metadata broadcast to
    // one entry per layer by the loader). Empty = arch is not xIELU.
    std::vector<float> xielu_alpha_n_arr;
    std::vector<float> xielu_alpha_p_arr;
    std::vector<float> xielu_beta_arr;
    std::vector<float> xielu_eps_arr;

    // MLA-style LoRA ranks (attention.q_lora_rank / attention.kv_lora_rank).
    uint32_t n_lora_q = 0;
    uint32_t n_lora_kv = 0;

    // Weight-looping decoder layout: physical layers repeat n_loops times;
    // optionally skip the norm between loops. n_layer_phys() = n_layer()/n_loops.
    uint32_t n_loops = 1;
    bool skip_loop_final_norm = false;

    // Optional per-layer head/FFN arrays (empty = scalar fields for all layers).
    std::vector<uint32_t> n_head_arr;
    std::vector<uint32_t> n_head_kv_arr;
    std::vector<uint32_t> n_ff_arr;

    bool ssm_dt_b_c_rms = false;
    bool causal_attn = true;
    bool use_kq_norm = false;
    bool rope_enabled = true; // false on layers/archs whose rope pattern is off
    bool parallel_residual = false; // attn + ffn branches sum into the residual in parallel
    // upstream rope scaling: 0 = none, 1 = linear, 2 = yarn, 3 = longrope
    int32_t rope_scaling_type_train = 0;
    int32_t rope_mode = 0; // 0 = interleaved-normal, 2 = neox-style, 8/24/40 mrope/vision
    static constexpr int32_t kRopeScalingNone = 0;
    static constexpr int32_t kRopeScalingLinear = 1;
    static constexpr int32_t kRopeScalingYarn = 2;
    static constexpr int32_t kRopeScalingLongrope = 3;
    // RoPE scaling knobs (wire keys rope.scaling.*; additive, defaults
    // leave unscaled rope unchanged). rope_freq_scale_train = 1/factor.
    float rope_freq_scale_train = 1.0f;
    float rope_yarn_ext_factor = -1.0f;   // -1 = auto; 0 disables yarn correction
    float rope_yarn_attn_factor = 1.0f;
    float rope_yarn_beta_fast = 32.0f;
    float rope_yarn_beta_slow = 1.0f;
    uint32_t n_ctx_orig_yarn = 0;         // 0 = n_ctx_train
    std::array<int32_t, 4> rope_mrope_sections{0, 0, 0, 0};
    // Attention extras (wire keys attention.max_alibi_bias,
    // attn_logit_softcapping; 0 = disabled).
    float max_alibi_bias = 0.0f;
    float attn_logit_softcap = 0.0f;
    // Per-token attention temperature scaling of Q (0 = disabled):
    // scale(pos) = log(floor((pos+offset)/floor)+1)*scale+1, or the
    // exp(scale*log1p((pos+offset)/floor)) form when attn_temp_pow.
    float f_attn_temp_scale = 0.0f;
    float f_attn_temp_offset = 0.0f;
    uint32_t n_attn_temp_floor_scale = 0;
    bool attn_temp_pow = false;

    std::string arch_wire;

    // Sliding-window attention queries.
    bool is_swa(uint32_t il) const;
    bool has_rope(uint32_t il) const;
    uint32_t swa_window(uint32_t il) const { return (n_swa > 0 && is_swa(il)) ? n_swa : 0; }
    // Sliding-window mask type (pinned upstream order): 0 = standard
    // banded window (default semantics for every existing arch),
    // 2 = chunked (query attends only keys at/after its chunk start).
    static constexpr int32_t kSwaStandard = 0;
    static constexpr int32_t kSwaChunked = 2;
    int32_t swa_type = kSwaStandard;
    bool swa_chunked(uint32_t il) const { return swa_type == kSwaChunked && swa_window(il) > 0; }
    // Per-layer head/rope geometry: SWA overrides win on SWA layers.
    uint32_t head_k_at(uint32_t il) const {
        return (n_embd_head_k_swa_ > 0 && is_swa(il)) ? n_embd_head_k_swa_ : n_embd_head_k_;
    }
    uint32_t head_v_at(uint32_t il) const {
        return (n_embd_head_v_swa_ > 0 && is_swa(il)) ? n_embd_head_v_swa_ : n_embd_head_v_;
    }
    uint32_t rot_at(uint32_t il) const {
        return (n_rot_swa_ > 0 && is_swa(il)) ? n_rot_swa_ : n_rot_;
    }
    float swiglu_clamp_at(uint32_t il) const {
        if (swiglu_clamp_arr.empty()) return 0.0f;
        return il < swiglu_clamp_arr.size() ? swiglu_clamp_arr[il] : swiglu_clamp_arr.back();
    }
    void set_swa_pattern(uint32_t n_pattern, bool dense_first = false);
    // Expert FFN width recorded in metadata for layer il, when present.
    bool ff_exp_at(uint32_t il, uint32_t& out) const {
        if (n_ff_exp_arr.size() == 1 && n_ff_exp_arr[0] != 0) {
            out = n_ff_exp_arr[0];
            return true;
        }
        if (il < n_ff_exp_arr.size() && n_ff_exp_arr[il] != 0) {
            out = n_ff_exp_arr[il];
            return true;
        }
        return false;
    }
    uint32_t n_layer() const { return n_layer_all; }
    uint32_t n_layer_phys() const { return n_loops > 0 ? n_layer_all / n_loops : n_layer_all; }
    uint32_t n_head() const { return n_head_; }
    // Per-layer shape queries: array entry wins when present (0 is a real
    // value: attention-free / recurrent layers), else the scalar field.
    uint32_t n_head_at(uint32_t il) const { return il < n_head_arr.size() ? n_head_arr[il] : n_head_; }
    uint32_t n_head_kv_at(uint32_t il) const {
        if (il < n_head_kv_arr.size()) return n_head_kv_arr[il];
        return n_head_kv_ != 0 ? n_head_kv_ : n_head_;
    }
    uint32_t n_ff_at(uint32_t il) const { return il < n_ff_arr.size() ? n_ff_arr[il] : n_ff; }
    bool xielu_at(uint32_t il, float& alpha_n, float& alpha_p, float& beta, float& eps) const {
        if (xielu_alpha_n_arr.empty() || xielu_alpha_p_arr.empty() || xielu_beta_arr.empty() ||
            xielu_eps_arr.empty()) {
            return false;
        }
        auto pick = [il](const std::vector<float>& a) { return il < a.size() ? a[il] : a.back(); };
        alpha_n = pick(xielu_alpha_n_arr);
        alpha_p = pick(xielu_alpha_p_arr);
        beta = pick(xielu_beta_arr);
        eps = pick(xielu_eps_arr);
        return true;
    }
    uint32_t n_head_kv(uint32_t il = 0) const;
    uint32_t n_embd_head_k(uint32_t il = 0) const { (void) il; return n_embd_head_k_; }
    uint32_t n_embd_head_v(uint32_t il = 0) const { (void) il; return n_embd_head_v_; }
    uint32_t n_rot(uint32_t il = 0) const { (void) il; return n_rot_; }
    uint32_t n_embd_k_gqa(uint32_t il = 0) const { return n_embd_head_k(il) * n_head_kv(il); }
    uint32_t n_embd_v_gqa(uint32_t il = 0) const { return n_embd_head_v(il) * n_head_kv(il); }
    uint32_t n_embd_gqa(uint32_t il = 0) const { return n_embd_v_gqa(il); }
    uint32_t n_embd_out() const { return n_embd_out_impl > 0 ? n_embd_out_impl : n_embd; }
    // recurrent-state sizes (ported rules: RWKV / shortconv / KDA / SSM)
    uint32_t n_embd_r() const;
    uint32_t n_embd_s() const;
};

// Reads "attention.sliding_window_pattern": explicit per-layer array when
// present, else a scalar layer period; fills hp.is_swa_impl per
// FusionArchHyperparams::set_swa_pattern. Returns false when absent.
bool load_swa_pattern(FusionArchLoader& ml, FusionArchHyperparams& hp,
                      uint32_t n_pattern_default, bool dense_first = false, bool required = false);

inline uint32_t FusionArchHyperparams::n_head_kv(uint32_t /*il*/) const {
    return n_head_kv_ != 0 ? n_head_kv_ : n_head_;
}

// Per-layer weight table keyed by Fusion role name ("attn_q", "ssm_in", ...).
struct FusionArchLayer {
    std::map<std::string, FusionTensor> tensors;

    FusionTensor t(const std::string& role) const {
        auto it = tensors.find(role);
        return it == tensors.end() ? FusionTensor::absent() : it->second;
    }
    bool has(const std::string& role) const {
        auto it = tensors.find(role);
        return it != tensors.end() && it->second.present;
    }
    void set(const std::string& role, FusionTensor tensor) {
        // keep the wire name when present (unique per layer); role is the key
        if (tensor.name.empty()) {
            tensor.name = role;
        }
        tensors[role] = std::move(tensor);
    }
};

// Tensor creation flags (Fusion bitmask, wire behaviour unchanged).
enum : int32_t {
    kTensorRequired = 0,
    kTensorNotRequired = 1 << 0,
    kTensorDuplicated = 1 << 1,
};

class FusionArchModelBase {
public:
    explicit FusionArchModelBase(QuantArch arch) : arch_(arch) {}
    virtual ~FusionArchModelBase() = default;

    QuantArch arch() const { return arch_; }
    const FusionArchHyperparams& hparams() const { return hparams_; }
    FusionArchHyperparams& hparams() { return hparams_; }
    const std::string& model_size_label() const { return size_label_; }

    const FusionTensor& tok_embd() const { return tok_embd_; }
    const FusionTensor& output() const { return output_; }
    const FusionTensor& output_norm() const { return output_norm_; }
    const FusionTensor& output_norm_b() const { return output_norm_b_; }
    const FusionTensor& tok_embd_norm() const { return tok_embd_norm_; }
    const FusionTensor& tok_embd_norm_b() const { return tok_embd_norm_b_; }
    const FusionTensor& res_scale_in() const { return res_scale_in_; }
    const FusionTensor& res_scale_in_b() const { return res_scale_in_b_; }
    const FusionTensor& hrm_z_l_init() const { return hrm_z_l_init_; }
    // Gemma3n (additive): AltUp model-level projections; absent = no
    // AltUp tensors loaded for this arch (see hparams n_altup note).
    const FusionTensor& altup_proj() const { return altup_proj_; }
    const FusionTensor& altup_unembd_proj() const { return altup_unembd_proj_; }
    const FusionTensor& output_b() const { return output_b_; }
    const FusionTensor& pos_embd() const { return pos_embd_; }
    const FusionTensor& cls_out() const { return cls_out_; }
    const FusionTensor& dense_2_out() const { return dense_2_out_; }
    const FusionTensor& dense_2_out_b() const { return dense_2_out_b_; }
    const FusionTensor& hc_head_fn() const { return hc_head_fn_; }
    const FusionTensor& hc_head_base() const { return hc_head_base_; }
    const FusionTensor& hc_head_scale() const { return hc_head_scale_; }

    const FusionArchLayer& layer(int il) const { return layers_.at(static_cast<size_t>(il)); }
    FusionArchLayer& layer(int il) { return layers_.at(static_cast<size_t>(il)); }
    size_t n_layers() const { return layers_.size(); }
    const std::vector<FusionArchLayer>& layers() const { return layers_; }

    // Full load: common hyperparams, then arch-specific hooks.
    void load(const FusionFileManifest& manifest);
    bool loaded() const { return loaded_; }

    virtual void load_arch_hparams(FusionArchLoader& ml) = 0;
    virtual void load_arch_tensors(FusionArchLoader& ml) = 0;
    virtual std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch,
                                                                     FusionArchCparams cparams) const = 0;

protected:
    void set_size_label(const char* label) { size_label_ = label; }
    void set_arch_wire(std::string wire) { hparams_.arch_wire = std::move(wire); }

    // Create (or look up) a tensor by GGUF wire name. Dims are Fusion
    // order. Throws when a required tensor is missing or dims mismatch.
    FusionTensor create_tensor(const std::string& wire_name, std::vector<int64_t> dims, int32_t flags);
    // "blk.<il>.<stem>.<kind>" wire-name builder (GGUF naming unchanged).
    static std::string tn(const std::string& stem, const std::string& kind, int il = -1);

    // Separate-or-fused QKV creation: tries fused first, falls back to
    // separate q/k/v, mirroring the upstream loader helper.
    void create_qkv_tensors(FusionArchLayer& layer, int bid,
                            int64_t n_embd, int64_t n_embd_q, int64_t n_embd_k, int64_t n_embd_v,
                            int32_t flags);

    QuantArch arch_;
    FusionArchHyperparams hparams_;
    std::vector<FusionArchLayer> layers_;
    FusionTensor tok_embd_;
    FusionTensor output_;
    FusionTensor output_norm_;
    FusionTensor output_norm_b_;
    FusionTensor tok_embd_norm_;
    FusionTensor tok_embd_norm_b_;
    FusionTensor res_scale_in_;
    FusionTensor res_scale_in_b_;
    FusionTensor hrm_z_l_init_;
    FusionTensor altup_proj_;
    FusionTensor altup_unembd_proj_;
    FusionTensor output_b_;
    FusionTensor pos_embd_;
    FusionTensor cls_out_;
    FusionTensor dense_2_out_;
    FusionTensor dense_2_out_b_;
    // DeepSeek-V4 hyper-connection head (additive; absent elsewhere).
    FusionTensor hc_head_fn_;
    FusionTensor hc_head_base_;
    FusionTensor hc_head_scale_;
    std::string size_label_ = "unknown";
    const FusionFileManifest* manifest_ = nullptr;
    std::map<std::string, FusionTensor> created_by_name_;
    bool loaded_ = false;
};

} // namespace quant
