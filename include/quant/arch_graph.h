#pragma once

// arch_graph.h - Fusion graph-builder IR for architecture translation.
//
// Change notice: new Fusion-native IR written for the pinned upstream
// architecture wave (upstream src/llama-graph.h and src/llama-model.h
// interfaces, pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed:
// upstream tensor/context types are replaced by FusionTensor /
// FusionArchGraphContext which record a shape-checked node graph instead
// of allocating executor tensors; op names follow Fusion naming; C++20.
//
// The graph context only *records* the builder program (nodes, shape
// propagation, side-effect stores). Numeric evaluation belongs to the
// kernel/executor slices; builders ported here are verified by mock-file
// graph construction tests, not by logits.

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace quant {

enum class ArchElemType : int32_t {
    F32 = 0,
    F16,
    BF16,
    I32,
    Q8_0,
    Q4_0,
    Q4_K,
    Q5_K,
    Q6_K,
    Q8_K,
};

int64_t arch_elem_size(ArchElemType type);
// Bytes of one row of ne0 elements (block-quantized types round up).
int64_t arch_row_size(ArchElemType type, int64_t ne0);

enum class FusionOp : int32_t {
    kNone = 0,
    kInput,
    kWeight,
    kNewTensor,
    kMulMat,
    kMulMatId,
    kAdd,
    kSub,
    kMul,
    kNeg,
    kSqr,
    kSigmoid,
    kSilu,
    kTanh,
    kRelu,
    kExp,
    kScale,
    kRmsNorm,
    kNorm,
    kL2Norm,
    kSumRows,
    kClamp,
    kGetRows,
    kReshape,
    kView,
    kTranspose,
    kPermute,
    kCont,
    kConcat,
    kRepeat,
    kPadExt,
    kRope,
    kSoftmax,
    kAttn,
    kAttnNoCache,
    kSsmConv,
    kSsmScan,
    kGatedDeltaNet,
    kGatedLinearAttn,
    kRwkvWkv6,
    kRwkvWkv7,
    kSwigluSplit,
    kRecurrentRead,
    kStateStore,
    kCpy,
    kDiv,
    kGelu,
    kXielu,
    kSwigluClamp,
    kLightningIndexer,
    kTopK,
    kHadamardRot,
    kSoftplus,
    kSqrt,
    kScaleBias,
    kFill,
    kPoolMax1d,
    kGeluErf,
    kArgsortTopK,
    kStep,
};

const char* fusion_op_name(FusionOp op);

// One tensor value in the recording graph. Weight/input tensors are
// interned as nodes on first use (id >= 0 then); absent optional tensors
// have present == false and id == -1.
struct FusionTensor {
    int32_t id = -1;
    bool present = false;
    ArchElemType type = ArchElemType::F32;
    std::array<int64_t, 4> ne{1, 1, 1, 1};
    std::array<int64_t, 4> nb{0, 0, 0, 0}; // byte strides, valid when id >= 0 or set by creator
    std::string name;

    int64_t ne_dim(int d) const { return ne.at(static_cast<size_t>(d)); }
    int64_t nb_dim(int d) const { return nb.at(static_cast<size_t>(d)); }
    int64_t n_elements() const { return ne[0] * ne[1] * ne[2] * ne[3]; }
    int64_t element_size() const { return arch_elem_size(type); }
    int64_t row_size() const { return arch_row_size(type, ne[0]); }

    static FusionTensor absent() { return FusionTensor{}; }
};

struct FusionArchNode {
    FusionOp op = FusionOp::kNone;
    std::vector<int32_t> inputs;
    FusionTensor output;
    // Integer op parameters. Eight slots so pad_ext can record all eight
    // (left/right x 4 dims) pads instead of silently dropping dims 2-3.
    std::array<int64_t, 8> iparams{};
    std::array<float, 4> fparams{0.0f, 0.0f, 0.0f, 0.0f};
    // Additive extra float parameters (kRope scaling, kAttn bias knobs,
    // kMulMatId extras). Nodes recorded before this field existed read
    // back zeros; executor call sites substitute documented defaults.
    // Callers must treat an all-zero block as "unset", not as explicit
    // zeros, matching fparams back-compatibility. For kAttn nodes,
    // fparams_ext[0]/[1] mirror the ALiBi max_bias / logit_softcap also
    // recorded in fparams[2]/[1] (older nodes may carry only one set).
    std::array<float, 8> fparams_ext{};
    // Additive per-head attention parameters. kAttn/kAttnNoCache nodes
    // record per query-head additive position-bias slopes here (Bloom
    // ALiBi); empty = no per-head slopes.
    std::vector<float> attn_slopes;
    std::string label;
};

struct FusionUbatch {
    int64_t n_tokens = 1;
    int64_t n_seq_tokens = 1;
    int64_t n_seqs = 1;
    bool equal_seqs() const { return n_tokens == n_seq_tokens * n_seqs; }
};

struct FusionArchCparams {
    int64_t n_rs_seq = 0;
    bool rs_replay = false;
    // Embedding-input mode for build_inp_embd(): when true, builders record
    // an "inp_embd" [n_embd, n_tokens] F32 input instead of gathering rows
    // from the token-embedding weight via "inp_tokens". Callers that already
    // hold embedding rows (multimodal text glue) use this so token and
    // embedding positions can share one recorded graph. Default false keeps
    // every existing builder/test on the token path.
    bool inp_embd = false;
    // Attention causality override: -1 = use the model hyperparameter,
    // 0 = non-causal, 1 = causal. The executor reads this from the graph
    // cparams so a runtime context can flip causality per batch (media
    // chunks) without mutating shared model hyperparameters.
    int32_t causal_attn = -1;
    // Encoder-graph selection for two-phase archs (EAGLE3 feature
    // fusion). Default false = decoder graph (all existing builders).
    bool encoder_graph = false;
};

enum class FusionNormType : int32_t { kRms = 0, kLayer, kGroup };
enum class FusionFfnAct : int32_t { kSilu = 0, kGelu, kRelu, kSigmoid, kNone, kReluSqr, kLimitedSwiglu, kXielu, kSwigluClamp, kSitu };
enum class FusionGatingFunc : int32_t { kSoftmax = 0, kSigmoid, kNone, kSoftmaxWeight, kSqrtSoftplus };

// Recurrent (state-space / linear-attention) state storage handed to the
// recurrent graph inputs. Tensors are shape-only values; slot selection
// (head) is recorded, not executed, matching the builder-level port.
struct FusionRecurrentState {
    int64_t head = 0;
    int64_t size = 0;
    std::vector<FusionTensor> r_layers;
    std::vector<FusionTensor> s_layers;
    std::vector<FusionTensor> spk_layers;
    std::vector<FusionTensor> spv_layers;
    std::vector<FusionTensor> spgb_layers;

    int64_t get_head() const { return head; }
    int64_t get_size() const { return size; }
    const FusionTensor& get_r_l(int il) const { return r_layers.at(static_cast<size_t>(il)); }
    const FusionTensor& get_s_l(int il) const { return s_layers.at(static_cast<size_t>(il)); }
    const FusionTensor& get_spk_l(int il) const { return spk_layers.at(static_cast<size_t>(il)); }
    const FusionTensor& get_spv_l(int il) const { return spv_layers.at(static_cast<size_t>(il)); }
    const FusionTensor& get_spgb_l(int il) const { return spgb_layers.at(static_cast<size_t>(il)); }
};

struct FusionGraphInputRs {
    const FusionRecurrentState* mctx = nullptr;
    FusionTensor rep_cols_r;
    FusionTensor rep_cols_p;
    FusionTensor rep_n;
    int64_t n_conv = 0;
};

class FusionArchModelBase;
struct FusionArchLayer;

class FusionArchGraphContext {
public:
    explicit FusionArchGraphContext(const FusionArchModelBase& model,
                                    FusionUbatch ubatch = {},
                                    FusionArchCparams cparams = {});
    virtual ~FusionArchGraphContext() = default;

    FusionArchGraphContext(const FusionArchGraphContext&) = delete;
    FusionArchGraphContext& operator=(const FusionArchGraphContext&) = delete;

    const FusionArchModelBase& model() const { return model_; }
    const FusionUbatch& ubatch() const { return ubatch_; }
    const FusionArchCparams& cparams() const { return cparams_; }
    int64_t n_tokens() const { return ubatch_.n_tokens; }

    const std::vector<FusionArchNode>& nodes() const { return nodes_; }
    size_t node_count(FusionOp op) const;

    // graph results (filled by arch builders)
    FusionTensor t_embd;
    FusionTensor t_logits;
    std::vector<FusionTensor> t_layer_inp;

    // ---- tensor construction ----
    FusionTensor new_tensor(ArchElemType type, int64_t ne0, int64_t ne1 = 1, int64_t ne2 = 1, int64_t ne3 = 1) const;
    FusionTensor input_tensor(const std::string& name, int64_t ne0, int64_t ne1 = 1, int64_t ne2 = 1, int64_t ne3 = 1) const;

    // ---- core recording ops (shape-checked, throw on mismatch) ----
    FusionTensor add(FusionTensor a, FusionTensor b) const;
    FusionTensor sub(FusionTensor a, FusionTensor b) const;
    FusionTensor mul(FusionTensor a, FusionTensor b) const;
    // Raw indexed matmul (single expert bank, no router decomposition):
    // w [in, out, expert], x [in, 1, tokens], ids I32 [n_used, tokens]
    // -> [out, n_used, tokens]. Recorded as kMulMatId with
    // iparams[7] = 2 (vs 1 = sequential MoE, 0 = gated MoE from
    // build_moe_ffn).
    FusionTensor mul_mat_id(FusionTensor w, FusionTensor x, FusionTensor ids) const;
    FusionTensor div(FusionTensor a, FusionTensor b) const;
    FusionTensor gelu(FusionTensor a) const;
    FusionTensor gelu_erf(FusionTensor a) const;
    // Indices of the k largest values per column of [n, nt] scores
    // -> I32 [k, nt] (order unspecified, as in tensor-core top_k).
    FusionTensor argsort_top_k(FusionTensor scores, int64_t k) const;
    // xIELU activation; parameters recorded in fparams[0..3]
    // (alpha_n, alpha_p, beta, eps).
    FusionTensor xielu(FusionTensor a, float alpha_n, float alpha_p, float beta, float eps) const;
    FusionTensor softplus(FusionTensor a) const;
    FusionTensor sqrt(FusionTensor a) const;
    FusionTensor neg(FusionTensor a) const;
    FusionTensor sqr(FusionTensor a) const;
    FusionTensor sigmoid(FusionTensor a) const;
    FusionTensor silu(FusionTensor a) const;
    FusionTensor tanh(FusionTensor a) const;
    FusionTensor relu(FusionTensor a) const;
    FusionTensor exp(FusionTensor a) const;
    FusionTensor scale(FusionTensor a, float f) const;
    FusionTensor scale_bias(FusionTensor a, float scale, float bias) const;
    // Heaviside step: 1 where a > 0, else 0 (ggml step semantics).
    FusionTensor step(FusionTensor a) const;
    FusionTensor fill(FusionTensor a, float value) const;
    FusionTensor pool_max_1d(FusionTensor a, int64_t kernel, int64_t stride, int64_t pad) const;
    FusionTensor clamp(FusionTensor a, float lo, float hi) const;
    FusionTensor rms_norm(FusionTensor a, float eps) const;
    FusionTensor norm(FusionTensor a, float eps) const;
    FusionTensor l2_norm(FusionTensor a, float eps) const;
    FusionTensor sum_rows(FusionTensor a) const;
    FusionTensor softmax(FusionTensor a) const;
    FusionTensor get_rows(FusionTensor a, FusionTensor ids) const;
    FusionTensor mul_mat(FusionTensor w, FusionTensor x) const;
    FusionTensor reshape_2d(FusionTensor a, int64_t ne0, int64_t ne1) const;
    FusionTensor reshape_3d(FusionTensor a, int64_t ne0, int64_t ne1, int64_t ne2) const;
    FusionTensor reshape_4d(FusionTensor a, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3) const;
    FusionTensor view_1d(FusionTensor a, int64_t ne0, int64_t offset) const;
    FusionTensor view_2d(FusionTensor a, int64_t ne0, int64_t ne1, int64_t nb1, int64_t offset) const;
    FusionTensor view_3d(FusionTensor a, int64_t ne0, int64_t ne1, int64_t ne2,
                         int64_t nb1, int64_t nb2, int64_t offset) const;
    FusionTensor view_4d(FusionTensor a, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
                         int64_t nb1, int64_t nb2, int64_t nb3, int64_t offset) const;
    FusionTensor transpose(FusionTensor a) const;
    FusionTensor permute(FusionTensor a, int ax0, int ax1, int ax2, int ax3) const;
    FusionTensor cont(FusionTensor a) const;
    FusionTensor concat(FusionTensor a, FusionTensor b, int dim) const;
    FusionTensor repeat(FusionTensor a, FusionTensor target) const;
    FusionTensor pad_ext(FusionTensor a, int64_t p0, int64_t p1, int64_t p2, int64_t p3,
                         int64_t p4, int64_t p5, int64_t p6, int64_t p7) const;
    FusionTensor ssm_conv(FusionTensor x, FusionTensor w) const;
    FusionTensor ssm_scan(FusionTensor ssm, FusionTensor x, FusionTensor dt, FusionTensor A,
                          FusionTensor B, FusionTensor C, FusionTensor ids, int64_t K) const;
    FusionTensor gated_delta_net(FusionTensor q, FusionTensor k, FusionTensor v, FusionTensor g,
                                 FusionTensor b, FusionTensor s, FusionTensor pk, FusionTensor pv,
                                 FusionTensor pgb, FusionTensor rep_n, bool keep) const;
    FusionTensor gated_linear_attn(FusionTensor k, FusionTensor v, FusionTensor r, FusionTensor w,
                                   FusionTensor s, float scale) const;
    FusionTensor rwkv_wkv6(FusionTensor k, FusionTensor v, FusionTensor r, FusionTensor first,
                           FusionTensor w, FusionTensor s) const;
    FusionTensor rwkv_wkv7(FusionTensor r, FusionTensor w, FusionTensor k, FusionTensor v,
                           FusionTensor kk, FusionTensor ka, FusionTensor s) const;
    FusionTensor swiglu_split(FusionTensor gate, FusionTensor value) const;
    // SwiGLU with clamped gate/value inputs; limit recorded in fparams[0].
    FusionTensor swiglu_clamp(FusionTensor gate, FusionTensor value, float limit) const;

    // record a side-effect copy (state write-back) in the forward program
    void build_forward_expand(FusionTensor t) const;
    FusionTensor cpy(FusionTensor src, FusionTensor dst) const;

    // annotate node with a builder label ("attn_norm" etc.), returns t
    FusionTensor cb(FusionTensor t, const std::string& label, int il) const;

    // ---- shared builder helpers (ported from the upstream graph context) ----
    FusionTensor build_lora_mm(FusionTensor w, FusionTensor x) const;
    FusionTensor build_norm(FusionTensor x, FusionTensor w, FusionTensor b, FusionNormType type, int il) const;
    // Optional per-channel activation scales (sequential FFN only):
    // the activated up projection is divided by them before the down
    // projection. Absent keeps the plain activation.
    FusionTensor build_ffn(FusionTensor x, FusionTensor up, FusionTensor up_b,
                           FusionTensor gate, FusionTensor gate_b, FusionTensor down, FusionTensor down_b,
                           FusionFfnAct act, int il,
                           FusionTensor act_scales = FusionTensor::absent()) const;
    // Expert biases (gate/up/down, appended to the mul_mat_id node in that
    // order when present, mask recorded in iparams[5]) and a precomputed
    // router-probs tensor (computed by the caller on an earlier tensor,
    // e.g. the layer input) are optional trailing extensions; defaults
    // keep every existing caller on the original five-input node.
    FusionTensor build_moe_ffn(FusionTensor x, FusionTensor gate_inp, FusionTensor up_exps,
                               FusionTensor gate_exps, FusionTensor down_exps, FusionTensor exp_probs_b,
                               int64_t n_expert, int64_t n_expert_used, FusionFfnAct act,
                               bool norm_w, float w_scale, FusionGatingFunc gating, int il,
                               FusionTensor gate_exps_b = FusionTensor::absent(),
                               FusionTensor up_exps_b = FusionTensor::absent(),
                               FusionTensor down_exps_b = FusionTensor::absent(),
                               FusionTensor precomp_probs = FusionTensor::absent(),
                               bool weights_before_ffn = false, // llama4 ordering
                               float chunk_remap_divisor = 0.0f, // grovemoe chunk id remap (recorded in fparams[1])
                               float swiglu_clamp_limit = 0.0f, // kSwigluClamp limit (recorded in fparams[2])
                               FusionTensor post_exp_norm = FusionTensor::absent(), // per-expert output norm weights (Ergo), appended input
                               float post_exp_norm_eps = 0.0f, // recorded in fparams[3]
                               float router_softcap = 0.0f, // tanh router logit cap before gating
                               float situ_beta = 0.0f, // kSitu beta (recorded in fparams_ext[0])
                               float situ_linear_beta = 0.0f, // kSitu linear beta (recorded in fparams_ext[1])
                               float weights_norm_eps = 0.0f, // norm_w sum clamp eps (fparams_ext[2]; 0 = legacy default)
                               // Optional caller-selected expert ids
                               // ([n_expert_used, n_tokens] I32), appended
                               // as the last node input (after
                               // post_exp_norm) and flagged in
                               // fparams_ext[3]; the executor gathers
                               // weights by these ids instead of running
                               // argsort_top_k over probs (Zaya1 router:
                               // selection by biased scores, weights from
                               // the full-width softmax probs).
                               FusionTensor expert_ids = FusionTensor::absent()) const;
    struct Qkv {
        FusionTensor q;
        FusionTensor k;
        FusionTensor v;
    };
    Qkv build_qkv(const FusionArchLayer& layer, FusionTensor x,
                  int64_t n_embd_head, int64_t n_head, int64_t n_head_kv, int il) const;
    FusionTensor build_rope(FusionTensor x, FusionTensor pos, int il, float freq_base_override = 0.0f,
                            int32_t mode_override = -1) const;
    // Optional per-head attention sink logits ([n_head]) appended as a
    // fourth node input when present; absent keeps the three-input node.
    // Optional per-head attention sink logits ([n_head]) and additive
    // per-query/key bias tensor ([n_kv, n_q] or [n_kv, n_q, n_head] F32)
    // are appended as further node inputs when present; absent keeps the
    // three-input node. iparams layout: [0]=sliding window (0 = none),
    // [1]=has_sinks, [2]=has_bias. logit_softcap/max_bias are explicit
    // attention knobs; a zero value falls back to the model
    // hyperparameter (attn_logit_softcap / max_alibi_bias). Effective
    // values are recorded in fparams[1]/[2] and mirrored into
    // fparams_ext[1]/[0]; Bloom archs also record per-head slopes.
    FusionTensor build_attn(FusionTensor wo, FusionTensor wo_b, FusionTensor q, FusionTensor k, FusionTensor v,
                            float kq_scale, int il, bool use_cache,
                            FusionTensor attn_sinks = FusionTensor::absent(),
                            int64_t window = 0,
                            float logit_softcap = 0.0f,
                            float max_bias = 0.0f,
                            FusionTensor attn_bias = FusionTensor::absent(),
                            bool chunked_swa = false,
                            bool attn_temp_enabled = true,
                            FusionTensor kv_rows = FusionTensor::absent(), int64_t kv_source_layer = -1) const;
    // Lightning indexer scores: sum_h relu(q_h . k) * w_h (+ optional
    // additive F16 mask). q [d,n_head,n_tok], k [d,1,n_kv], w [n_head,n_tok]
    // -> scores [n_kv, n_tok] F32. Weights are pre-scaled by the caller.
    FusionTensor lightning_indexer(FusionTensor q, FusionTensor k, FusionTensor w,
                                   FusionTensor mask = FusionTensor::absent()) const;
    // Top-k indices per token column of scores [n_kv, n_tok] -> I32 [k, n_tok]
    // (k clamped to n_kv). Indices are in no particular order.
    FusionTensor top_k(FusionTensor scores, int64_t k, bool causal = false) const;
    // Orthonormal Walsh-Hadamard rotation along dim 0 (synthesized
    // Sylvester matrix, no file tensor). Dim 0 must be a power of two.
    FusionTensor hadamard_rot(FusionTensor x) const;
    // Hyper-connection Sinkhorn normalization of comb [dst,src,n_tok]:
    // row softmax over dst, +eps, then column normalization followed by
    // (iters-1) row/column normalization rounds. eps is a 1-element
    // caller-supplied input tensor.
    FusionTensor hc_sinkhorn(FusionTensor comb, FusionTensor eps, int64_t iters) const;
    // Hyper-connection stream collapse: sum_h x[:,h,:] * w[h,:] with
    // x [n_embd,hc,n_tok], w [hc,n_tok] -> [n_embd,n_tok].
    FusionTensor hc_pre(FusionTensor x, FusionTensor weights) const;
    FusionTensor build_inp_embd(FusionTensor tok_embd) const;
    FusionTensor build_inp_pos() const;
    FusionTensor build_inp_out_ids() const;
    FusionTensor build_cvec(FusionTensor x, int il) const;

    using GetStateRows = std::function<FusionTensor(FusionArchGraphContext*, FusionTensor, FusionTensor)>;
    FusionTensor build_rs(const FusionGraphInputRs* inp, FusionTensor state_all,
                          int64_t state_size, int64_t n_seqs,
                          const GetStateRows& get_rows_fn = nullptr, bool in_place = false) const;
    void build_conv_state_store(const FusionGraphInputRs* inp, FusionTensor state_all,
                                FusionTensor conv_x, int64_t n_cols, int64_t offs) const;

    // intern a weight/input tensor as a graph node (idempotent per call copy)
    FusionTensor ensure_node(FusionTensor t) const;

    // append a node; public so builder-local helpers can record raw ops
    int32_t push_node(FusionOp op, std::vector<int32_t> inputs, FusionTensor output,
                      std::array<int64_t, 8> iparams = {}, std::array<float, 4> fparams = {}) const;

protected:

    const FusionArchModelBase& model_;
    FusionUbatch ubatch_;
    FusionArchCparams cparams_;
    mutable std::vector<FusionArchNode> nodes_;
    // perf: wire-name -> weight node id, so repeated ensure_node() on the
    // same loaded weight does not mint duplicate nodes per op.
    mutable std::unordered_map<std::string, int32_t> interned_weights_;
};

} // namespace quant
