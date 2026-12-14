// arch_graph.cpp - FusionArchGraphContext recording implementation.
//
// Change notice: new Fusion-native implementation for the pinned upstream
// architecture wave (upstream src/llama-graph.h interface surface,
// pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: builder helpers
// record shape-checked IR nodes (see arch_graph.h) instead of executor
// tensors; checks throw instead of aborting; Fusion naming; C++20.

#include <quant/arch_graph.h>
#include <quant/arch_model.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace quant {
namespace {

[[noreturn]] void fail(const std::string& msg) {
    throw std::runtime_error("arch graph: " + msg);
}

std::array<int64_t, 4> contiguous_strides(ArchElemType type, const std::array<int64_t, 4>& ne) {
    const int64_t es = arch_elem_size(type);
    std::array<int64_t, 4> nb{es, es * ne[0], es * ne[0] * ne[1], es * ne[0] * ne[1] * ne[2]};
    return nb;
}

} // namespace

int64_t arch_elem_size(ArchElemType type) {
    switch (type) {
        case ArchElemType::F32: return 4;
        case ArchElemType::F16: return 2;
        case ArchElemType::BF16: return 2;
        case ArchElemType::I32: return 4;
        case ArchElemType::Q8_0: return 34; // 32 weights + f16 scale, per block of 32
        case ArchElemType::Q4_0: return 18; // 32 weights + f16 scale, per block of 32
        case ArchElemType::Q4_K: return 144;
        case ArchElemType::Q5_K: return 176;
        case ArchElemType::Q6_K: return 210;
        case ArchElemType::Q8_K: return 292;
    }
    return 4;
}

int64_t arch_row_size(ArchElemType type, int64_t ne0) {
    switch (type) {
        case ArchElemType::Q8_0:
        case ArchElemType::Q4_0: {
            const int64_t block_elems = (type == ArchElemType::Q8_0) ? 32 : 32;
            const int64_t blocks = (ne0 + block_elems - 1) / block_elems;
            return blocks * arch_elem_size(type);
        }
        case ArchElemType::Q4_K: return (ne0 / 256) * arch_elem_size(type);
        case ArchElemType::Q5_K: return (ne0 / 256) * arch_elem_size(type);
        case ArchElemType::Q6_K: return (ne0 / 256) * arch_elem_size(type);
        case ArchElemType::Q8_K: return (ne0 / 256) * arch_elem_size(type);
        default: return ne0 * arch_elem_size(type);
    }
}

const char* fusion_op_name(FusionOp op) {
    switch (op) {
        case FusionOp::kNone: return "none";
        case FusionOp::kInput: return "input";
        case FusionOp::kWeight: return "weight";
        case FusionOp::kNewTensor: return "new_tensor";
        case FusionOp::kMulMat: return "mul_mat";
        case FusionOp::kMulMatId: return "mul_mat_id";
        case FusionOp::kAdd: return "add";
        case FusionOp::kSub: return "sub";
        case FusionOp::kMul: return "mul";
        case FusionOp::kNeg: return "neg";
        case FusionOp::kSqr: return "sqr";
        case FusionOp::kSigmoid: return "sigmoid";
        case FusionOp::kSilu: return "silu";
        case FusionOp::kTanh: return "tanh";
        case FusionOp::kRelu: return "relu";
        case FusionOp::kExp: return "exp";
        case FusionOp::kScale: return "scale";
        case FusionOp::kRmsNorm: return "rms_norm";
        case FusionOp::kNorm: return "norm";
        case FusionOp::kL2Norm: return "l2_norm";
        case FusionOp::kSumRows: return "sum_rows";
        case FusionOp::kClamp: return "clamp";
        case FusionOp::kGetRows: return "get_rows";
        case FusionOp::kReshape: return "reshape";
        case FusionOp::kView: return "view";
        case FusionOp::kTranspose: return "transpose";
        case FusionOp::kPermute: return "permute";
        case FusionOp::kCont: return "cont";
        case FusionOp::kConcat: return "concat";
        case FusionOp::kRepeat: return "repeat";
        case FusionOp::kPadExt: return "pad_ext";
        case FusionOp::kRope: return "rope";
        case FusionOp::kSoftmax: return "softmax";
        case FusionOp::kAttn: return "attn";
        case FusionOp::kAttnNoCache: return "attn_no_cache";
        case FusionOp::kSsmConv: return "ssm_conv";
        case FusionOp::kSsmScan: return "ssm_scan";
        case FusionOp::kGatedDeltaNet: return "gated_delta_net";
        case FusionOp::kGatedLinearAttn: return "gated_linear_attn";
        case FusionOp::kRwkvWkv6: return "rwkv_wkv6";
        case FusionOp::kRwkvWkv7: return "rwkv_wkv7";
        case FusionOp::kSwigluSplit: return "swiglu_split";
        case FusionOp::kSwigluClamp: return "swiglu_clamp";
        case FusionOp::kLightningIndexer: return "lightning_indexer";
        case FusionOp::kTopK: return "top_k";
        case FusionOp::kHadamardRot: return "hadamard_rot";
        case FusionOp::kRecurrentRead: return "recurrent_read";
        case FusionOp::kStateStore: return "state_store";
        case FusionOp::kCpy: return "cpy";
        case FusionOp::kDiv: return "div";
        case FusionOp::kGelu: return "gelu";
        case FusionOp::kGeluErf: return "gelu_erf";
        case FusionOp::kArgsortTopK: return "argsort_top_k";
        case FusionOp::kStep: return "step";
        case FusionOp::kXielu: return "xielu";
        case FusionOp::kSoftplus: return "softplus";
        case FusionOp::kSqrt: return "sqrt";
        case FusionOp::kScaleBias: return "scale_bias";
        case FusionOp::kFill: return "fill";
        case FusionOp::kPoolMax1d: return "pool_max_1d";
    }
    return "?";
}

FusionArchGraphContext::FusionArchGraphContext(const FusionArchModelBase& model,
                                               FusionUbatch ubatch,
                                               FusionArchCparams cparams)
    : model_(model), ubatch_(ubatch), cparams_(cparams) {
    if (ubatch_.n_tokens <= 0 || ubatch_.n_seq_tokens <= 0 || ubatch_.n_seqs <= 0) {
        fail("ubatch dimensions must be positive");
    }
    // Reserve a layer-proportional node pool so deep graphs do not
    // reallocate repeatedly (measured in the perf pass; see test output).
    const size_t est = 64 + static_cast<size_t>(model.hparams().n_layer_all) * 48;
    nodes_.reserve(est);
    t_layer_inp.assign(model.hparams().n_layer_all, FusionTensor::absent());
}

size_t FusionArchGraphContext::node_count(FusionOp op) const {
    size_t n = 0;
    for (const auto& node : nodes_) {
        if (node.op == op) {
            ++n;
        }
    }
    return n;
}

int32_t FusionArchGraphContext::push_node(FusionOp op, std::vector<int32_t> inputs, FusionTensor output,
                                          std::array<int64_t, 8> iparams, std::array<float, 4> fparams) const {
    FusionArchNode node;
    node.op = op;
    node.inputs = std::move(inputs);
    node.output = output;
    node.iparams = iparams;
    node.fparams = fparams;
    const int32_t id = static_cast<int32_t>(nodes_.size());
    node.output.id = id;
    nodes_.push_back(std::move(node));
    return id;
}

FusionTensor FusionArchGraphContext::ensure_node(FusionTensor t) const {
    if (!t.present) {
        fail("absent tensor used in graph: '" + t.name + "'");
    }
    if (t.id >= 0) {
        return t;
    }
    if (!t.name.empty()) {
        auto it = interned_weights_.find(t.name);
        if (it != interned_weights_.end()) {
            FusionTensor out = nodes_.at(static_cast<size_t>(it->second)).output;
            if (out.ne != t.ne || out.type != t.type) {
                fail("interned tensor mismatch for '" + t.name + "'");
            }
            out.id = it->second;
            return out;
        }
    }
    if (t.nb == std::array<int64_t, 4>{0, 0, 0, 0}) {
        t.nb = contiguous_strides(t.type, t.ne);
    }
    t.id = push_node(FusionOp::kWeight, {}, t);
    if (!t.name.empty()) {
        interned_weights_[t.name] = t.id;
    }
    return t;
}

FusionTensor FusionArchGraphContext::new_tensor(ArchElemType type, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3) const {
    FusionTensor t;
    t.present = true;
    t.type = type;
    t.ne = {ne0, ne1, ne2, ne3};
    t.nb = contiguous_strides(type, t.ne);
    t.id = push_node(FusionOp::kNewTensor, {}, t);
    t.id = static_cast<int32_t>(nodes_.size()) - 1;
    return t;
}

FusionTensor FusionArchGraphContext::input_tensor(const std::string& name, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3) const {
    FusionTensor t;
    t.present = true;
    t.name = name;
    t.ne = {ne0, ne1, ne2, ne3};
    t.nb = contiguous_strides(t.type, t.ne);
    t.id = push_node(FusionOp::kInput, {}, t);
    t.id = static_cast<int32_t>(nodes_.size()) - 1;
    return t;
}

namespace {

FusionTensor binary_shape(const FusionArchGraphContext& ctx, FusionOp op, FusionTensor a, FusionTensor b, const char* what) {
    a = ctx.ensure_node(std::move(a));
    b = ctx.ensure_node(std::move(b));
    FusionTensor out;
    out.present = true;
    out.type = a.type;
    for (int d = 0; d < 4; ++d) {
        const int64_t x = a.ne_dim(d);
        const int64_t y = b.ne_dim(d);
        if (x == y || y == 1) {
            out.ne[static_cast<size_t>(d)] = x;
        } else if (x == 1) {
            out.ne[static_cast<size_t>(d)] = y;
        } else {
            fail(std::string(what) + ": shape mismatch on dim " + std::to_string(d));
        }
    }
    out.nb = contiguous_strides(out.type, out.ne);
    out.id = -1;
    return out;
}

} // namespace

FusionTensor FusionArchGraphContext::add(FusionTensor a, FusionTensor b) const {
    FusionTensor out = binary_shape(*this, FusionOp::kAdd, a, b, "add");
    const int32_t ia = ensure_node(a).id;
    const int32_t ib = ensure_node(b).id;
    out.id = push_node(FusionOp::kAdd, {ia, ib}, out);
    return out;
}

FusionTensor FusionArchGraphContext::sub(FusionTensor a, FusionTensor b) const {
    FusionTensor out = binary_shape(*this, FusionOp::kSub, a, b, "sub");
    const int32_t ia = ensure_node(a).id;
    const int32_t ib = ensure_node(b).id;
    out.id = push_node(FusionOp::kSub, {ia, ib}, out);
    return out;
}

FusionTensor FusionArchGraphContext::mul_mat_id(FusionTensor w, FusionTensor x, FusionTensor ids) const {
    auto* self = const_cast<FusionArchGraphContext*>(this);
    if (!ids.present || ids.type != ArchElemType::I32 || x.ne_dim(1) != 1 || w.ne_dim(0) != x.ne_dim(0)) {
        fail("mul_mat_id: needs I32 ids [n_used, tokens], x [in, 1, tokens], w [in, out, expert]");
    }
    FusionTensor out;
    out.present = true;
    out.type = x.type;
    out.ne = {w.ne_dim(1), ids.ne_dim(0), x.ne_dim(2), x.ne_dim(3)};
    out.nb = contiguous_strides(out.type, out.ne);
    out.id = self->push_node(FusionOp::kMulMatId,
                             {self->ensure_node(w).id, self->ensure_node(x).id, self->ensure_node(ids).id},
                             out, {w.ne_dim(2), ids.ne_dim(0), 0, 0, 0, 0, 0, 2});
    return out;
}

FusionTensor FusionArchGraphContext::mul(FusionTensor a, FusionTensor b) const {
    FusionTensor out = binary_shape(*this, FusionOp::kMul, a, b, "mul");
    const int32_t ia = ensure_node(a).id;
    const int32_t ib = ensure_node(b).id;
    out.id = push_node(FusionOp::kMul, {ia, ib}, out);
    return out;
}

FusionTensor FusionArchGraphContext::div(FusionTensor a, FusionTensor b) const {
    FusionTensor out = binary_shape(*this, FusionOp::kDiv, a, b, "div");
    const int32_t ia = ensure_node(a).id;
    const int32_t ib = ensure_node(b).id;
    out.id = push_node(FusionOp::kDiv, {ia, ib}, out);
    return out;
}

namespace {

FusionTensor unary(const FusionArchGraphContext& ctx, FusionOp op, FusionTensor a, float p0 = 0.0f, float p1 = 0.0f) {
    a = ctx.ensure_node(std::move(a));
    FusionTensor out = a;
    out.id = -1;
    out.nb = contiguous_strides(out.type, out.ne);
    out.name.clear();
    out.id = ctx.push_node(op, {a.id}, out, {}, {p0, p1});
    return out;
}

} // namespace

FusionTensor FusionArchGraphContext::neg(FusionTensor a) const { return unary(*this, FusionOp::kNeg, std::move(a)); }
FusionTensor FusionArchGraphContext::sqr(FusionTensor a) const { return unary(*this, FusionOp::kSqr, std::move(a)); }
FusionTensor FusionArchGraphContext::sigmoid(FusionTensor a) const { return unary(*this, FusionOp::kSigmoid, std::move(a)); }
FusionTensor FusionArchGraphContext::silu(FusionTensor a) const { return unary(*this, FusionOp::kSilu, std::move(a)); }
FusionTensor FusionArchGraphContext::tanh(FusionTensor a) const { return unary(*this, FusionOp::kTanh, std::move(a)); }
FusionTensor FusionArchGraphContext::relu(FusionTensor a) const { return unary(*this, FusionOp::kRelu, std::move(a)); }
FusionTensor FusionArchGraphContext::exp(FusionTensor a) const { return unary(*this, FusionOp::kExp, std::move(a)); }
FusionTensor FusionArchGraphContext::gelu(FusionTensor a) const { return unary(*this, FusionOp::kGelu, std::move(a)); }

FusionTensor FusionArchGraphContext::gelu_erf(FusionTensor a) const {
    return unary(*this, FusionOp::kGeluErf, std::move(a));
}

FusionTensor FusionArchGraphContext::argsort_top_k(FusionTensor scores, int64_t k) const {
    auto* self = const_cast<FusionArchGraphContext*>(this);
    if (k <= 0) {
        fail("argsort_top_k: k must be positive");
    }
    const int64_t kc = std::min(k, scores.ne_dim(0));
    FusionTensor out;
    out.present = true;
    out.type = ArchElemType::I32;
    out.ne = {kc, scores.ne_dim(1), scores.ne_dim(2), scores.ne_dim(3)};
    out.nb = contiguous_strides(out.type, out.ne);
    out.id = self->push_node(FusionOp::kArgsortTopK, {self->ensure_node(scores).id}, out, {kc, 0, 0, 0});
    return out;
}
FusionTensor FusionArchGraphContext::xielu(FusionTensor a, float alpha_n, float alpha_p, float beta, float eps) const {
    a = ensure_node(std::move(a));
    FusionTensor out = a;
    out.id = -1;
    out.nb = contiguous_strides(out.type, out.ne);
    out.name.clear();
    out.id = push_node(FusionOp::kXielu, {a.id}, out, {}, {alpha_n, alpha_p, beta, eps});
    return out;
}
FusionTensor FusionArchGraphContext::softplus(FusionTensor a) const { return unary(*this, FusionOp::kSoftplus, std::move(a)); }
FusionTensor FusionArchGraphContext::sqrt(FusionTensor a) const { return unary(*this, FusionOp::kSqrt, std::move(a)); }
FusionTensor FusionArchGraphContext::scale(FusionTensor a, float f) const { return unary(*this, FusionOp::kScale, std::move(a), f); }
FusionTensor FusionArchGraphContext::scale_bias(FusionTensor a, float s, float b) const { return unary(*this, FusionOp::kScaleBias, std::move(a), s, b); }
FusionTensor FusionArchGraphContext::step(FusionTensor a) const { return unary(*this, FusionOp::kStep, std::move(a)); }
FusionTensor FusionArchGraphContext::fill(FusionTensor a, float v) const { return unary(*this, FusionOp::kFill, std::move(a), v); }
FusionTensor FusionArchGraphContext::pool_max_1d(FusionTensor a, int64_t kernel, int64_t stride, int64_t pad) const {
    a = ensure_node(std::move(a));
    if (kernel <= 0 || stride <= 0 || pad < 0) {
        fail("pool_max_1d: bad kernel/stride/pad");
    }
    FusionTensor out = a;
    out.ne = {std::max<int64_t>(1, (a.ne_dim(0) + 2 * pad - kernel) / stride + 1), a.ne_dim(1), a.ne_dim(2), a.ne_dim(3)};
    out.nb = contiguous_strides(out.type, out.ne);
    out.id = push_node(FusionOp::kPoolMax1d, {a.id}, out, {kernel, stride, pad, 0, 0, 0, 0, 0});
    return out;
}
FusionTensor FusionArchGraphContext::clamp(FusionTensor a, float lo, float hi) const { return unary(*this, FusionOp::kClamp, std::move(a), lo, hi); }
FusionTensor FusionArchGraphContext::rms_norm(FusionTensor a, float eps) const { return unary(*this, FusionOp::kRmsNorm, std::move(a), eps); }
FusionTensor FusionArchGraphContext::norm(FusionTensor a, float eps) const { return unary(*this, FusionOp::kNorm, std::move(a), eps); }
FusionTensor FusionArchGraphContext::l2_norm(FusionTensor a, float eps) const { return unary(*this, FusionOp::kL2Norm, std::move(a), eps); }
FusionTensor FusionArchGraphContext::softmax(FusionTensor a) const { return unary(*this, FusionOp::kSoftmax, std::move(a)); }

FusionTensor FusionArchGraphContext::sum_rows(FusionTensor a) const {
    const int32_t ia = ensure_node(a).id;
    FusionTensor out = a;
    out.ne[0] = 1;
    out.nb = contiguous_strides(out.type, out.ne);
    out.id = push_node(FusionOp::kSumRows, {ia}, out);
    return out;
}

FusionTensor FusionArchGraphContext::get_rows(FusionTensor a, FusionTensor ids) const {
    const int32_t ia = ensure_node(a).id;
    const int32_t ib = ensure_node(ids).id;
    FusionTensor out;
    out.present = true;
    out.type = a.type;
    out.ne = {a.ne_dim(0), ids.n_elements(), 1, 1};
    out.nb = contiguous_strides(out.type, out.ne);
    out.id = push_node(FusionOp::kGetRows, {ia, ib}, out);
    return out;
}

FusionTensor FusionArchGraphContext::mul_mat(FusionTensor w, FusionTensor x) const {
    w = ensure_node(std::move(w));
    x = ensure_node(std::move(x));
    if (w.ne_dim(0) != x.ne_dim(0)) {
        fail("mul_mat: contract dim mismatch (w.ne0=" + std::to_string(w.ne_dim(0)) +
             ", x.ne0=" + std::to_string(x.ne_dim(0)) + ")");
    }
    FusionTensor out;
    out.present = true;
    out.type = x.type;
    out.ne = {w.ne_dim(1), x.ne_dim(1), x.ne_dim(2), x.ne_dim(3)};
    out.nb = contiguous_strides(out.type, out.ne);
    out.id = push_node(FusionOp::kMulMat, {w.id, x.id}, out);
    return out;
}

namespace {

FusionTensor reshaped(const FusionArchGraphContext& ctx, FusionTensor a, std::array<int64_t, 4> ne) {
    const int32_t ia = ctx.ensure_node(a).id;
    if (a.n_elements() != ne[0] * ne[1] * ne[2] * ne[3]) {
        fail("reshape: element count mismatch");
    }
    FusionTensor out;
    out.present = true;
    out.type = a.type;
    out.ne = ne;
    out.nb = contiguous_strides(out.type, out.ne);
    out.id = ctx.push_node(FusionOp::kReshape, {ia}, out, {ne[0], ne[1], ne[2], ne[3]});
    return out;
}

FusionTensor viewed(const FusionArchGraphContext& ctx, FusionTensor a, std::array<int64_t, 4> ne,
                    std::array<int64_t, 4> nb, int64_t offset) {
    const int32_t ia = ctx.ensure_node(a).id;
    FusionTensor out;
    out.present = true;
    out.type = a.type;
    out.ne = ne;
    out.nb = nb;
    out.id = ctx.push_node(FusionOp::kView, {ia}, out, {offset, 0, 0, 0});
    return out;
}

} // namespace

FusionTensor FusionArchGraphContext::reshape_2d(FusionTensor a, int64_t ne0, int64_t ne1) const {
    return reshaped(*this, std::move(a), {ne0, ne1, 1, 1});
}
FusionTensor FusionArchGraphContext::reshape_3d(FusionTensor a, int64_t ne0, int64_t ne1, int64_t ne2) const {
    return reshaped(*this, std::move(a), {ne0, ne1, ne2, 1});
}
FusionTensor FusionArchGraphContext::reshape_4d(FusionTensor a, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3) const {
    return reshaped(*this, std::move(a), {ne0, ne1, ne2, ne3});
}

FusionTensor FusionArchGraphContext::view_1d(FusionTensor a, int64_t ne0, int64_t offset) const {
    return viewed(*this, a, {ne0, 1, 1, 1}, {a.element_size(), 0, 0, 0}, offset);
}
FusionTensor FusionArchGraphContext::view_2d(FusionTensor a, int64_t ne0, int64_t ne1, int64_t nb1, int64_t offset) const {
    return viewed(*this, a, {ne0, ne1, 1, 1}, {a.element_size(), nb1, 0, 0}, offset);
}
FusionTensor FusionArchGraphContext::view_3d(FusionTensor a, int64_t ne0, int64_t ne1, int64_t ne2,
                                             int64_t nb1, int64_t nb2, int64_t offset) const {
    return viewed(*this, a, {ne0, ne1, ne2, 1}, {a.element_size(), nb1, nb2, 0}, offset);
}
FusionTensor FusionArchGraphContext::view_4d(FusionTensor a, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
                                             int64_t nb1, int64_t nb2, int64_t nb3, int64_t offset) const {
    return viewed(*this, a, {ne0, ne1, ne2, ne3}, {a.element_size(), nb1, nb2, nb3}, offset);
}

FusionTensor FusionArchGraphContext::transpose(FusionTensor a) const {
    const int32_t ia = ensure_node(a).id;
    FusionTensor out = a;
    std::swap(out.ne[0], out.ne[1]);
    std::swap(out.nb[0], out.nb[1]);
    out.id = push_node(FusionOp::kTranspose, {ia}, out);
    return out;
}

FusionTensor FusionArchGraphContext::permute(FusionTensor a, int ax0, int ax1, int ax2, int ax3) const {
    const int32_t ia = ensure_node(a).id;
    const std::array<int, 4> axes{ax0, ax1, ax2, ax3};
    FusionTensor out = a;
    for (int d = 0; d < 4; ++d) {
        const int src = axes[static_cast<size_t>(d)];
        if (src < 0 || src > 3) {
            fail("permute: axis out of range");
        }
        out.ne[static_cast<size_t>(d)] = a.ne_dim(src);
        out.nb[static_cast<size_t>(d)] = a.nb_dim(src);
    }
    out.id = push_node(FusionOp::kPermute, {ia}, out, {ax0, ax1, ax2, ax3});
    return out;
}

FusionTensor FusionArchGraphContext::cont(FusionTensor a) const {
    const int32_t ia = ensure_node(a).id;
    FusionTensor out = a;
    out.nb = contiguous_strides(out.type, out.ne);
    out.id = push_node(FusionOp::kCont, {ia}, out);
    return out;
}

FusionTensor FusionArchGraphContext::concat(FusionTensor a, FusionTensor b, int dim) const {
    const int32_t ia = ensure_node(a).id;
    const int32_t ib = ensure_node(b).id;
    if (dim < 0 || dim > 3) {
        fail("concat: dim out of range");
    }
    FusionTensor out = a;
    for (int d = 0; d < 4; ++d) {
        if (d == dim) {
            out.ne[static_cast<size_t>(d)] = a.ne_dim(d) + b.ne_dim(d);
        } else if (a.ne_dim(d) != b.ne_dim(d)) {
            fail("concat: shape mismatch on dim " + std::to_string(d));
        }
    }
    out.nb = contiguous_strides(out.type, out.ne);
    out.id = push_node(FusionOp::kConcat, {ia, ib}, out, {dim, 0, 0, 0});
    return out;
}

FusionTensor FusionArchGraphContext::repeat(FusionTensor a, FusionTensor target) const {
    const int32_t ia = ensure_node(a).id;
    const int32_t ib = ensure_node(target).id;
    for (int d = 0; d < 4; ++d) {
        if (target.ne_dim(d) % a.ne_dim(d) != 0) {
            fail("repeat: target dim not a multiple on dim " + std::to_string(d));
        }
    }
    FusionTensor out = target;
    out.id = push_node(FusionOp::kRepeat, {ia, ib}, out);
    return out;
}

FusionTensor FusionArchGraphContext::pad_ext(FusionTensor a, int64_t p0, int64_t p1, int64_t p2, int64_t p3,
                                             int64_t p4, int64_t p5, int64_t p6, int64_t p7) const {
    const int32_t ia = ensure_node(a).id;
    FusionTensor out = a;
    const std::array<int64_t, 8> pads{p0, p1, p2, p3, p4, p5, p6, p7};
    for (int d = 0; d < 4; ++d) {
        out.ne[static_cast<size_t>(d)] = a.ne_dim(d) + pads[static_cast<size_t>(2 * d)] + pads[static_cast<size_t>(2 * d + 1)];
    }
    out.nb = contiguous_strides(out.type, out.ne);
    out.id = push_node(FusionOp::kPadExt, {ia}, out, {p0, p1, p2, p3, p4, p5, p6, p7});
    return out;
}

FusionTensor FusionArchGraphContext::ssm_conv(FusionTensor x, FusionTensor w) const {
    const int32_t ix = ensure_node(x).id;
    const int32_t iw = ensure_node(w).id;
    if (w.ne_dim(1) != x.ne_dim(1)) {
        fail("ssm_conv: weight channels mismatch");
    }
    const int64_t nt = x.ne_dim(0) - w.ne_dim(0) + 1;
    if (nt <= 0) {
        fail("ssm_conv: input shorter than kernel");
    }
    FusionTensor out;
    out.present = true;
    out.type = x.type;
    out.ne = {x.ne_dim(1), nt, x.ne_dim(2), x.ne_dim(3)};
    out.nb = contiguous_strides(out.type, out.ne);
    out.id = push_node(FusionOp::kSsmConv, {ix, iw}, out, {w.ne_dim(0), 0, 0, 0});
    return out;
}

FusionTensor FusionArchGraphContext::ssm_scan(FusionTensor ssm, FusionTensor x, FusionTensor dt, FusionTensor A,
                                              FusionTensor B, FusionTensor C, FusionTensor ids, int64_t K) const {
    const int32_t i0 = ensure_node(ssm).id;
    const int32_t i1 = ensure_node(x).id;
    const int32_t i2 = ensure_node(dt).id;
    const int32_t i3 = ensure_node(A).id;
    const int32_t i4 = ensure_node(B).id;
    const int32_t i5 = ensure_node(C).id;
    const int32_t i6 = ensure_node(ids).id;
    (void) i6;
    // combined [output | state snapshots] layout, as the builders view it.
    // The scan writes K state snapshots of one sequence's state each
    // (ssm state per seq = ssm elems / state slots in its last dim), so
    // the packed size grows with K, not just one final state.
    const int64_t state_per_seq = ssm.ne_dim(3) > 0 ? ssm.n_elements() / ssm.ne_dim(3) : ssm.n_elements();
    const int64_t total = x.n_elements() + K * state_per_seq * x.ne_dim(3);
    FusionTensor out;
    out.present = true;
    out.type = x.type;
    out.ne = {total, 1, 1, 1};
    out.nb = {x.element_size(), 0, 0, 0};
    out.id = push_node(FusionOp::kSsmScan, {i0, i1, i2, i3, i4, i5, i6}, out, {K, 0, 0, 0});
    return out;
}

namespace {

FusionTensor packed_recurrence_output(const FusionArchGraphContext& ctx, FusionOp op,
                                      std::vector<FusionTensor> inputs, int64_t out_elems, int64_t state_elems) {
    std::vector<int32_t> ids;
    ids.reserve(inputs.size());
    for (auto& t : inputs) {
        if (t.present) {
            ids.push_back(ctx.ensure_node(std::move(t)).id);
        }
    }
    FusionTensor out;
    out.present = true;
    out.type = ArchElemType::F32;
    out.ne = {out_elems + state_elems, 1, 1, 1};
    out.nb = {4, 0, 0, 0};
    out.id = ctx.push_node(op, std::move(ids), out, {state_elems, 0, 0, 0});
    return out;
}

} // namespace

FusionTensor FusionArchGraphContext::gated_delta_net(FusionTensor q, FusionTensor k, FusionTensor v, FusionTensor g,
                                                     FusionTensor b, FusionTensor s, FusionTensor pk, FusionTensor pv,
                                                     FusionTensor pgb, FusionTensor rep_n, bool keep) const {
    FusionTensor out = packed_recurrence_output(*this, FusionOp::kGatedDeltaNet,
                                                {q, k, v, g, b, s, pk, pv, pgb, rep_n},
                                                v.ne_dim(0) * v.ne_dim(1) * v.ne_dim(2) * v.ne_dim(3),
                                                s.n_elements());
    nodes_.back().iparams[1] = keep ? 1 : 0;
    return out;
}

FusionTensor FusionArchGraphContext::gated_linear_attn(FusionTensor k, FusionTensor v, FusionTensor r, FusionTensor w,
                                                       FusionTensor s, float attn_scale) const {
    FusionTensor out = packed_recurrence_output(*this, FusionOp::kGatedLinearAttn, {k, v, r, w, s},
                                                v.n_elements(), s.n_elements());
    nodes_.back().fparams[0] = attn_scale;
    return out;
}

FusionTensor FusionArchGraphContext::rwkv_wkv6(FusionTensor k, FusionTensor v, FusionTensor r, FusionTensor first,
                                               FusionTensor w, FusionTensor s) const {
    return packed_recurrence_output(*this, FusionOp::kRwkvWkv6, {k, v, r, first, w, s},
                                    v.n_elements(), s.n_elements());
}

FusionTensor FusionArchGraphContext::rwkv_wkv7(FusionTensor r, FusionTensor w, FusionTensor k, FusionTensor v,
                                               FusionTensor kk, FusionTensor ka, FusionTensor s) const {
    return packed_recurrence_output(*this, FusionOp::kRwkvWkv7, {r, w, k, v, kk, ka, s},
                                    v.n_elements(), s.n_elements());
}

FusionTensor FusionArchGraphContext::swiglu_split(FusionTensor gate, FusionTensor value) const {
    const int32_t ig = ensure_node(gate).id;
    const int32_t iv = ensure_node(value).id;
    FusionTensor out = value;
    out.nb = contiguous_strides(out.type, out.ne);
    out.id = push_node(FusionOp::kSwigluSplit, {ig, iv}, out);
    return out;
}

FusionTensor FusionArchGraphContext::swiglu_clamp(FusionTensor gate, FusionTensor value, float limit) const {
    const int32_t ig = ensure_node(gate).id;
    const int32_t iv = ensure_node(value).id;
    FusionTensor out = value;
    out.nb = contiguous_strides(out.type, out.ne);
    out.id = push_node(FusionOp::kSwigluClamp, {ig, iv}, out, {}, {limit, 0.0f});
    return out;
}

void FusionArchGraphContext::build_forward_expand(FusionTensor t) const {
    const int32_t it = ensure_node(std::move(t)).id;
    FusionTensor out = nodes_.at(static_cast<size_t>(it)).output;
    push_node(FusionOp::kStateStore, {it}, out);
}

FusionTensor FusionArchGraphContext::cpy(FusionTensor src, FusionTensor dst) const {
    const int32_t is = ensure_node(src).id;
    const int32_t id = ensure_node(dst).id;
    FusionTensor out = dst;
    out.id = push_node(FusionOp::kCpy, {is, id}, out);
    return out;
}

FusionTensor FusionArchGraphContext::cb(FusionTensor t, const std::string& label, int il) const {
    if (t.id >= 0 && static_cast<size_t>(t.id) < nodes_.size()) {
        nodes_[static_cast<size_t>(t.id)].label = label + "@" + std::to_string(il);
    }
    (void) il;
    return t;
}

// ---- shared helpers ----

FusionTensor FusionArchGraphContext::build_lora_mm(FusionTensor w, FusionTensor x) const {
    return const_cast<FusionArchGraphContext*>(this)->mul_mat(std::move(w), std::move(x));
}

FusionTensor FusionArchGraphContext::build_norm(FusionTensor x, FusionTensor w, FusionTensor b,
                                                FusionNormType type, int /*il*/) const {
    auto* self = const_cast<FusionArchGraphContext*>(this);
    FusionTensor cur = (type == FusionNormType::kRms)
                           ? self->rms_norm(std::move(x), model_.hparams().f_norm_rms_eps)
                           : self->norm(std::move(x), model_.hparams().f_norm_eps);
    if (w.present) {
        cur = self->mul(cur, w);
        if (b.present) {
            cur = self->add(cur, b);
        }
    }
    return cur;
}

FusionTensor FusionArchGraphContext::build_ffn(FusionTensor x, FusionTensor up, FusionTensor up_b,
                                               FusionTensor gate, FusionTensor gate_b, FusionTensor down, FusionTensor down_b,
                                               FusionFfnAct act, int il, FusionTensor act_scales) const {
    auto* self = const_cast<FusionArchGraphContext*>(this);
    // Sequential FFN (no gate branch): down(act(up(x))). Selected when the
    // caller passes an absent gate tensor, matching upstream FFN_SEQ archs.
    if (!gate.present) {
        FusionTensor cur = self->mul_mat(up, x);
        if (up_b.present) {
            cur = self->add(cur, up_b);
        }
        switch (act) {
            case FusionFfnAct::kSilu: cur = self->silu(cur); break;
            case FusionFfnAct::kGelu: cur = self->gelu(cur); break;
            case FusionFfnAct::kRelu: cur = self->relu(cur); break;
            case FusionFfnAct::kReluSqr: cur = self->sqr(self->relu(cur)); break;
            case FusionFfnAct::kSigmoid: cur = self->sigmoid(cur); break;
            case FusionFfnAct::kNone: break;
            case FusionFfnAct::kXielu: {
                float an = 0.0f, ap = 0.0f, beta = 0.0f, eps = 0.0f;
                if (il < 0 || !model_.hparams().xielu_at(static_cast<uint32_t>(il), an, ap, beta, eps)) {
                    fail("build_ffn: xielu activation needs per-layer xIELU parameters");
                }
                cur = self->xielu(cur, an, ap, beta, eps);
                break;
            }
            case FusionFfnAct::kLimitedSwiglu:
                fail("build_ffn: limited swiglu is an MoE expert activation in this slice");
                break;
        }
        if (act_scales.present) {
            cur = self->div(cur, act_scales);
        }
        cur = self->mul_mat(down, cur);
        if (down_b.present) {
            cur = self->add(cur, down_b);
        }
        return cur;
    }
    FusionTensor cur = self->mul_mat(gate, x);
    if (gate_b.present) {
        cur = self->add(cur, gate_b);
    }
    FusionTensor upcur = self->mul_mat(up, x);
    if (up_b.present) {
        upcur = self->add(upcur, up_b);
    }
    switch (act) {
        case FusionFfnAct::kSilu: cur = self->silu(cur); break;
        case FusionFfnAct::kGelu: cur = self->gelu(cur); break;
        case FusionFfnAct::kRelu: cur = self->relu(cur); break;
        case FusionFfnAct::kReluSqr: cur = self->sqr(self->relu(cur)); break;
        case FusionFfnAct::kSigmoid: cur = self->sigmoid(cur); break;
        case FusionFfnAct::kNone: break;
        case FusionFfnAct::kXielu:
            fail("build_ffn: xielu is a sequential-FFN activation");
            break;
        case FusionFfnAct::kLimitedSwiglu:
            fail("build_ffn: limited swiglu is an MoE expert activation in this slice");
            break;
    }
    cur = self->mul(cur, upcur);
    cur = self->mul_mat(down, cur);
    if (down_b.present) {
        cur = self->add(cur, down_b);
    }
    return cur;
}

FusionTensor FusionArchGraphContext::build_moe_ffn(FusionTensor x, FusionTensor gate_inp, FusionTensor up_exps,
                                                   FusionTensor gate_exps, FusionTensor down_exps, FusionTensor exp_probs_b,
                                                   int64_t n_expert, int64_t n_expert_used, FusionFfnAct act,
                                                   bool norm_w, float w_scale, FusionGatingFunc gating, int /*il*/,
                                                   FusionTensor gate_exps_b, FusionTensor up_exps_b,
                                                   FusionTensor down_exps_b, FusionTensor precomp_probs,
                                                   bool weights_before_ffn, float chunk_remap_divisor,
                                                   float swiglu_clamp_limit, FusionTensor post_exp_norm,
                                                   float post_exp_norm_eps, float router_softcap,
                                                    float situ_beta, float situ_linear_beta,
                                                    float weights_norm_eps, FusionTensor expert_ids) const {
    auto* self = const_cast<FusionArchGraphContext*>(this);
    FusionTensor logits;
    if (precomp_probs.present) {
        // Router scores were computed by the caller on an earlier tensor
        // (e.g. the layer input); the bias-add and matmul happen there.
        if (exp_probs_b.present) {
            fail("build_moe_ffn: precomputed probs and a router bias are mutually exclusive here");
        }
        logits = precomp_probs;
    } else {
        logits = self->mul_mat(gate_inp, x);
        if (exp_probs_b.present) {
            logits = self->add(logits, exp_probs_b);
        }
    }
    if (router_softcap > 0.0f) {
        logits = self->scale(self->tanh(self->scale(logits, 1.0f / router_softcap)), router_softcap);
    }
    if (gating == FusionGatingFunc::kSoftmax) {
        logits = self->softmax(logits);
    } else if (gating == FusionGatingFunc::kSigmoid) {
        logits = self->sigmoid(logits);
    } else if (gating == FusionGatingFunc::kSqrtSoftplus) {
        logits = self->sqrt(self->softplus(logits));
    }
    // kSoftmaxWeight: scores stay raw in the graph; the executor applies
    // softmax over the selected experts' weights (see arch_executor).
    // expert application is one indexed-matmul node; the executor slice
    // owns per-expert dispatch (builder semantics recorded faithfully).
    // Sequential experts (no gate tensor): inputs are
    // [up_exps, down_exps, x, probs] (+ up/down biases) and
    // iparams[7]=1 records the mode for the executor. Gate-less MoE
    // (e.g. Nemotron-H FFN blocks) applies act(up) before down.
    const bool seq_mode = !gate_exps.present;
    if (seq_mode && gate_exps_b.present) {
        fail("build_moe_ffn: sequential experts cannot take a gate expert bias");
    }
    if (seq_mode && weights_before_ffn) {
        fail("build_moe_ffn: sequential experts do not support weights_before_ffn");
    }
    if (post_exp_norm.present && post_exp_norm_eps < 0.0f) {
        fail("build_moe_ffn: post_exp_norm_eps must be >= 0");
    }
    if (act == FusionFfnAct::kSwigluClamp && !(swiglu_clamp_limit > 0.0f)) {
        fail("build_moe_ffn: kSwigluClamp requires a positive swiglu_clamp_limit");
    }
    if (act != FusionFfnAct::kSwigluClamp && swiglu_clamp_limit != 0.0f) {
        fail("build_moe_ffn: swiglu_clamp_limit requires kSwigluClamp activation");
    }
    if (act == FusionFfnAct::kSitu) {
        if (!(situ_beta > 0.0f) || !(situ_linear_beta > 0.0f)) {
            fail("build_moe_ffn: kSitu requires positive situ_beta and situ_linear_beta");
        }
        if (seq_mode) {
            fail("build_moe_ffn: kSitu requires gated experts (gate+up tensors)");
        }
    } else if (situ_beta != 0.0f || situ_linear_beta != 0.0f) {
        fail("build_moe_ffn: situ betas require kSitu activation");
    }
    if (weights_norm_eps < 0.0f) {
        fail("build_moe_ffn: weights_norm_eps must be >= 0");
    }
    if (chunk_remap_divisor != 0.0f) {
        const int64_t div_i = static_cast<int64_t>(chunk_remap_divisor + 0.5f);
        if (div_i < 1 || static_cast<float>(div_i) != chunk_remap_divisor) {
            fail("build_moe_ffn: chunk remap divisor must be a positive integer");
        }
        if (seq_mode || weights_before_ffn) {
            fail("build_moe_ffn: chunk remap requires gated experts without weights_before_ffn");
        }
    }
    if (expert_ids.present) {
        if (seq_mode) {
            fail("build_moe_ffn: explicit expert ids require gated experts (seq_mode)");
        }
        if (chunk_remap_divisor != 0.0f) {
            fail("build_moe_ffn: explicit expert ids cannot combine with chunk remap");
        }
        if (expert_ids.ne_dim(0) != n_expert_used || expert_ids.type != ArchElemType::I32) {
            fail("build_moe_ffn: explicit expert ids must be I32 [n_expert_used, tokens]");
        }
    }
    std::vector<int32_t> in;
    in.push_back(self->ensure_node(up_exps).id);
    if (!seq_mode) {
        in.push_back(self->ensure_node(gate_exps).id);
    }
    in.push_back(self->ensure_node(down_exps).id);
    in.push_back(self->ensure_node(x).id);
    in.push_back(self->ensure_node(logits).id);
    // Optional expert biases in gate/up/down order; iparams[5] is the
    // presence mask so the executor can map extra inputs by slot.
    int64_t bias_mask = 0;
    if (!seq_mode && gate_exps_b.present) {
        bias_mask |= 1;
        in.push_back(self->ensure_node(gate_exps_b).id);
    }
    if (up_exps_b.present) {
        bias_mask |= 2;
        in.push_back(self->ensure_node(up_exps_b).id);
    }
    if (down_exps_b.present) {
        bias_mask |= 4;
        in.push_back(self->ensure_node(down_exps_b).id);
    }
    if (post_exp_norm.present) {
        in.push_back(self->ensure_node(post_exp_norm).id);
    }
    if (expert_ids.present) {
        in.push_back(self->ensure_node(expert_ids).id);
    }
    FusionTensor out;
    out.present = true;
    out.type = x.type;
    out.ne = {down_exps.ne_dim(1), x.ne_dim(1), x.ne_dim(2), x.ne_dim(3)};
    out.nb = contiguous_strides(out.type, out.ne);
    // Record the activation / gating / weight-norm / weight-scale /
    // expert-bias mask the executor needs to decompose this collapsed
    // node; dropping them would make any execution silently diverge
    // from the builder's intent. iparams: [0]=n_expert,
    // [1]=n_expert_used, [2]=act, [3]=norm_w, [4]=gating,
    // [5]=bias_mask (bit0 gate, bit1 up, bit2 down).
    out.id = self->push_node(FusionOp::kMulMatId, in, out,
                             {n_expert, n_expert_used, static_cast<int64_t>(act),
                              norm_w ? 1 : 0, static_cast<int64_t>(gating), bias_mask,
                              weights_before_ffn ? 1 : 0, seq_mode ? 1 : 0},
                             {w_scale, chunk_remap_divisor, swiglu_clamp_limit, post_exp_norm_eps});
    // Additive extras (all-zero block = unset for older nodes):
    // fparams_ext[0]=situ beta, [1]=situ linear beta, [2]=norm_w eps.
    FusionArchNode& moe_node = self->nodes_.at(static_cast<size_t>(out.id));
    moe_node.fparams_ext[0] = situ_beta;
    moe_node.fparams_ext[1] = situ_linear_beta;
    moe_node.fparams_ext[2] = weights_norm_eps;
    // fparams_ext[3]: explicit expert ids appended as the last input.
    moe_node.fparams_ext[3] = expert_ids.present ? 1.0f : 0.0f;
    return out;
}

FusionArchGraphContext::Qkv FusionArchGraphContext::build_qkv(const FusionArchLayer& layer, FusionTensor x,
                                                              int64_t n_embd_head, int64_t n_head,
                                                              int64_t n_head_kv, int il) const {
    auto* self = const_cast<FusionArchGraphContext*>(this);
    const int64_t n_tokens_v = x.ne_dim(1);
    Qkv out;
    if (layer.has("wqkv")) {
        FusionTensor qkv = self->mul_mat(layer.t("wqkv"), x);
        const FusionTensor qkv_b = layer.t("wqkv_b");
        if (qkv_b.present) {
            qkv = self->add(qkv, qkv_b);
        }
        const int64_t n_q = n_embd_head * n_head;
        const int64_t n_k = n_embd_head * n_head_kv;
        const int64_t row = self->nodes_.at(static_cast<size_t>(qkv.id)).output.row_size();
        out.q = self->view_3d(qkv, n_embd_head, n_head, n_tokens_v, row, qkv.nb_dim(1), 0);
        out.k = self->view_3d(qkv, n_embd_head, n_head_kv, n_tokens_v, row, qkv.nb_dim(1),
                              arch_row_size(qkv.type, n_q));
        out.v = self->view_3d(qkv, n_embd_head, n_head_kv, n_tokens_v, row, qkv.nb_dim(1),
                              arch_row_size(qkv.type, n_q + n_k));
        self->cb(out.q, "Qcur", il);
        self->cb(out.k, "Kcur", il);
        self->cb(out.v, "Vcur", il);
        return out;
    }
    out.q = self->mul_mat(layer.t("wq"), x);
    if (layer.t("wq_b").present) {
        out.q = self->add(out.q, layer.t("wq_b"));
    }
    out.q = self->reshape_3d(out.q, n_embd_head, n_head, n_tokens_v);
    self->cb(out.q, "Qcur", il);
    out.k = self->mul_mat(layer.t("wk"), x);
    if (layer.t("wk_b").present) {
        out.k = self->add(out.k, layer.t("wk_b"));
    }
    out.k = self->reshape_3d(out.k, n_embd_head, n_head_kv, n_tokens_v);
    self->cb(out.k, "Kcur", il);
    out.v = self->mul_mat(layer.t("wv"), x);
    if (layer.t("wv_b").present) {
        out.v = self->add(out.v, layer.t("wv_b"));
    }
    out.v = self->reshape_3d(out.v, n_embd_head, n_head_kv, n_tokens_v);
    self->cb(out.v, "Vcur", il);
    return out;
}

FusionTensor FusionArchGraphContext::build_rope(FusionTensor x, FusionTensor pos, int il,
                                               float freq_base_override, int32_t mode_override) const {
    auto* self = const_cast<FusionArchGraphContext*>(this);
    const int32_t ix = self->ensure_node(x).id;
    const int32_t ip = self->ensure_node(pos).id;
    const auto& hp = model_.hparams();
    const int32_t scaling = hp.rope_scaling_type_train;
    const int32_t mode = mode_override >= 0 ? mode_override : hp.rope_mode;

    // Optional per-dimension frequency factors. LongRope selects the
    // long/short factor tables; other scaling uses rope_freqs when the
    // loader provides one. Absent leaves the plain theta schedule.
    FusionTensor freqs = FusionTensor::absent();
    if (il >= 0 && il < static_cast<int>(model_.n_layers())) {
        const auto& layer = model_.layer(il);
        if (scaling == FusionArchHyperparams::kRopeScalingLongrope) {
            FusionTensor l = layer.t("rope_long");
            FusionTensor s = layer.t("rope_short");
            FusionTensor f = layer.t("rope_freqs");
            freqs = l.present ? l : (s.present ? s : f);
        } else {
            freqs = layer.t("rope_freqs");
        }
    }

    std::vector<int32_t> in{ix, ip};
    if (freqs.present) {
        in.push_back(self->ensure_node(freqs).id);
    }

    const float freq_scale =
        (scaling == FusionArchHyperparams::kRopeScalingNone) ? 1.0f : hp.rope_freq_scale_train;
    const float ext_factor =
        (scaling == FusionArchHyperparams::kRopeScalingYarn) ? hp.rope_yarn_ext_factor : 0.0f;
    const int32_t n_ctx_orig =
        hp.n_ctx_orig_yarn != 0 ? static_cast<int32_t>(hp.n_ctx_orig_yarn)
                                : static_cast<int32_t>(hp.n_ctx_train);

    FusionTensor out = x;
    out.nb = contiguous_strides(out.type, out.ne);
    const float freq_base = freq_base_override > 0.0f ? freq_base_override
                                                       : hp.rope_freq_base_train;
    const int64_t rope_dims = (il >= 0 && hp.n_rot_swa_ > 0 && hp.is_swa(static_cast<uint32_t>(il)))
                                  ? static_cast<int64_t>(hp.n_rot_swa_)
                                  : static_cast<int64_t>(hp.n_rot());
    out.id = self->push_node(FusionOp::kRope, in, out,
                             {rope_dims,
                              static_cast<int64_t>(mode),
                              static_cast<int64_t>(scaling),
                              static_cast<int64_t>(n_ctx_orig),
                              static_cast<int64_t>(hp.rope_mrope_sections[0]),
                              static_cast<int64_t>(hp.rope_mrope_sections[1]),
                              static_cast<int64_t>(hp.rope_mrope_sections[2]),
                              static_cast<int64_t>(hp.rope_mrope_sections[3])},
                             {freq_base, 0.0f, 0.0f, 0.0f});
    // Rope-scaling floats (additive; slots documented in arch_graph.h).
    FusionArchNode& node = self->nodes_.at(static_cast<size_t>(out.id));
    node.fparams_ext[0] = freq_scale;            // freq_scale
    node.fparams_ext[1] = ext_factor;            // ext_factor (-1 = auto, 0 = off)
    node.fparams_ext[2] = hp.rope_yarn_attn_factor; // attn_factor
    node.fparams_ext[3] = hp.rope_yarn_beta_fast;   // beta_fast
    node.fparams_ext[4] = hp.rope_yarn_beta_slow;   // beta_slow
    return out;
}

namespace {

// Bloom (HF `build_alibi_tensor`) per-head ALiBi slopes. Supports
// non-power-of-two head counts, matching the upstream formula.
std::vector<float> bloom_alibi_slopes(int64_t n_head) {
    if (n_head <= 0) return {};
    auto slopes_power_of_2 = [](int64_t n) {
        std::vector<float> out;
        out.reserve(static_cast<size_t>(n));
        const double start = std::pow(2.0, -std::pow(2.0, -(std::log2(static_cast<double>(n)) - 3.0)));
        const double ratio = start;
        for (int64_t i = 0; i < n; ++i) {
            out.push_back(static_cast<float>(start * std::pow(ratio, i)));
        }
        return out;
    };
    const int64_t n = n_head;
    // integer check for power of two
    if ((n & (n - 1)) == 0) {
        return slopes_power_of_2(n);
    }
    int64_t closest = 1;
    while (closest * 2 <= n) closest *= 2;
    std::vector<float> out = slopes_power_of_2(closest);
    // HF: append get_slopes(2*closest)[0::2][:n-closest]; for a power-of-two
    // argument, get_slopes(2*closest) == slopes_power_of_2(2*closest).
    const std::vector<float> extra_full = slopes_power_of_2(2 * closest);
    const int64_t want = n - closest;
    int64_t taken = 0;
    for (int64_t i = 0; i + 1 < static_cast<int64_t>(extra_full.size()) && taken < want; i += 2, ++taken) {
        out.push_back(extra_full[static_cast<size_t>(i)]);
    }
    out.resize(static_cast<size_t>(n));
    return out;
}

} // namespace

FusionTensor FusionArchGraphContext::build_attn(FusionTensor wo, FusionTensor wo_b, FusionTensor q, FusionTensor k,
                                                FusionTensor v, float kq_scale, int /*il*/, bool use_cache,
                                                FusionTensor attn_sinks, int64_t window, float logit_softcap,
                                                float max_bias, FusionTensor attn_bias, bool chunked_swa,
                                                bool attn_temp_enabled, FusionTensor kv_rows, int64_t kv_source_layer) const {
    auto* self = const_cast<FusionArchGraphContext*>(this);
    const int32_t iq = self->ensure_node(q).id;
    // Q-only attention (shared-KV reads): absent K/V record node id -1
    // in their slots; the executor requires a kv_source_layer marker
    // for this form (see arch_executor shared-kv read gate).
    const bool q_only = !k.present && !v.present;
    if (q_only && kv_source_layer < 0) {
        fail("build_attn: Q-only attention needs an explicit kv_source_layer");
    }
    const int32_t ik = q_only ? -1 : self->ensure_node(k).id;
    const int32_t iv = q_only ? -1 : self->ensure_node(v).id;
    FusionTensor core;
    core.present = true;
    core.type = q_only ? q.type : v.type;
    // KV heads are repeated to the query head count before the output
    // projection (GQA), so the core width is head_dim * n_head_q. For
    // Q-only reads the value head dim equals the query head dim.
    core.ne = {(q_only ? q.ne_dim(0) : v.ne_dim(0)) * q.ne_dim(1), q.ne_dim(2), 1, 1};
    core.nb = contiguous_strides(core.type, core.ne);
    std::vector<int32_t> attn_inputs{iq, ik, iv};
    if (attn_sinks.present) {
        attn_inputs.push_back(self->ensure_node(attn_sinks).id);
    }
    if (attn_bias.present) {
        attn_inputs.push_back(self->ensure_node(attn_bias).id);
    }
    if (kv_rows.present) {
        if (kv_rows.type != ArchElemType::I32) {
            fail("build_attn: kv_rows must be I32");
        }
        attn_inputs.push_back(self->ensure_node(kv_rows).id);
    }
    if (window < 0) {
        fail("build_attn: negative sliding window");
    }
    const auto& hp = model_.hparams();
    // Explicit knobs win; zero falls back to the recorded hyperparameter
    // (preserves HEAD-style callers/tests that only set hparams).
    const float eff_softcap = logit_softcap != 0.0f ? logit_softcap : hp.attn_logit_softcap;
    const float eff_max_bias = max_bias != 0.0f ? max_bias : hp.max_alibi_bias;
    const int64_t has_sinks = attn_sinks.present ? 1 : 0;
    const int64_t has_bias = attn_bias.present ? 1 : 0;
    // Chunked sliding window (query attends only keys at/after its own
    // chunk start) when requested explicitly or via the hyperparameters.
    if (chunked_swa && window <= 0) {
        fail("build_attn: chunked sliding window needs a positive window");
    }
    const bool eff_chunked =
        window > 0 && (chunked_swa || hp.swa_type == FusionArchHyperparams::kSwaChunked);
    // iparams layout: [0]=window, [1]=has_sinks, [2]=has_bias, [3]=chunked_swa,
    // [4]=has_kv_rows (sparse row selection appended after sinks/bias),
    // [5]=kv_source_layer (-1 = recorded-order ordinal; >=0 = shared-KV
    // cache ordinal of an earlier layer, Gemma4/Gemma3n class).
    const int64_t has_kv_rows = kv_rows.present ? 1 : 0;
    std::array<int64_t, 8> iparams{window, has_sinks, has_bias, eff_chunked ? 1 : 0,
                                   has_kv_rows, kv_source_layer, 0, 0};
    core.id = self->push_node(use_cache ? FusionOp::kAttn : FusionOp::kAttnNoCache, attn_inputs, core,
                              iparams, {kq_scale, eff_softcap, eff_max_bias, 0.0f});
    FusionArchNode& node = self->nodes_.at(static_cast<size_t>(core.id));
    node.fparams_ext[0] = eff_max_bias;    // max_bias (mirrors fparams[2])
    node.fparams_ext[1] = eff_softcap;     // logit_softcap (mirrors fparams[1])
    node.fparams_ext[2] = attn_temp_enabled ? hp.f_attn_temp_scale : 0.0f;
    node.fparams_ext[3] = hp.f_attn_temp_offset;
    node.fparams_ext[4] = static_cast<float>(hp.n_attn_temp_floor_scale);
    node.fparams_ext[5] = hp.attn_temp_pow ? 1.0f : 0.0f;
    if (model_.arch() == QuantArch::Bloom) {
        node.attn_slopes = bloom_alibi_slopes(q.ne_dim(1));
    }
    if (!wo.present) {
        return core;
    }
    FusionTensor cur = self->mul_mat(wo, core);
    if (wo_b.present) {
        cur = self->add(cur, wo_b);
    }
    return cur;
}

FusionTensor FusionArchGraphContext::lightning_indexer(FusionTensor q, FusionTensor k, FusionTensor w,
                                                       FusionTensor mask) const {
    auto* self = const_cast<FusionArchGraphContext*>(this);
    if (q.ne_dim(0) != k.ne_dim(0) || w.ne_dim(0) != q.ne_dim(1) || w.ne_dim(1) != q.ne_dim(2) ||
        k.ne_dim(1) != 1) {
        fail("lightning_indexer: shape mismatch (want q[d,nh,nt], k[d,1,nkv], w[nh,nt])");
    }
    if (mask.present && (mask.ne_dim(0) != k.ne_dim(2) || mask.ne_dim(1) != q.ne_dim(2))) {
        fail("lightning_indexer: mask must be [n_kv, n_tok]");
    }
    std::vector<int32_t> in{self->ensure_node(q).id, self->ensure_node(k).id, self->ensure_node(w).id};
    if (mask.present) {
        in.push_back(self->ensure_node(mask).id);
    }
    FusionTensor out;
    out.present = true;
    out.type = ArchElemType::F32;
    out.ne = {k.ne_dim(2), q.ne_dim(2), 1, 1};
    out.nb = contiguous_strides(out.type, out.ne);
    out.id = self->push_node(FusionOp::kLightningIndexer, in, out);
    return out;
}

FusionTensor FusionArchGraphContext::top_k(FusionTensor scores, int64_t k, bool causal) const {
    auto* self = const_cast<FusionArchGraphContext*>(this);
    if (k <= 0) {
        fail("top_k: k must be positive");
    }
    const int64_t kc = std::min(k, scores.ne_dim(0));
    FusionTensor out;
    out.present = true;
    out.type = ArchElemType::I32;
    out.ne = {kc, scores.ne_dim(1), scores.ne_dim(2), scores.ne_dim(3)};
    out.nb = contiguous_strides(out.type, out.ne);
    out.id = self->push_node(FusionOp::kTopK, {self->ensure_node(scores).id}, out, {kc, causal ? 1 : 0, 0, 0});
    return out;
}

FusionTensor FusionArchGraphContext::hadamard_rot(FusionTensor x) const {
    auto* self = const_cast<FusionArchGraphContext*>(this);
    const int64_t n = x.ne_dim(0);
    if (n <= 0 || (n & (n - 1)) != 0) {
        fail("hadamard_rot: dim 0 must be a positive power of two");
    }
    FusionTensor out = x;
    out.type = ArchElemType::F32;
    out.nb = contiguous_strides(out.type, out.ne);
    out.name.clear();
    out.id = self->push_node(FusionOp::kHadamardRot, {self->ensure_node(x).id}, out);
    return out;
}

FusionTensor FusionArchGraphContext::hc_sinkhorn(FusionTensor comb, FusionTensor eps, int64_t iters) const {
    auto* self = const_cast<FusionArchGraphContext*>(this);
    if (comb.ne_dim(0) <= 0 || comb.ne_dim(1) <= 0 || eps.ne_dim(0) != 1 || eps.ne_dim(1) != 1) {
        fail("hc_sinkhorn: bad shapes (want comb[dst,src,nt], eps[1])");
    }
    FusionTensor cur = self->softmax(comb);
    const FusionTensor eps_t = self->ensure_node(eps);
    cur = self->add(cur, eps_t);
    auto norm_cols = [&]() {
        FusionTensor t = self->cont(self->permute(cur, 1, 0, 2, 3));
        FusionTensor col_sum = self->add(self->sum_rows(t), eps_t);
        col_sum = self->permute(col_sum, 1, 0, 2, 3);
        cur = self->div(cur, col_sum);
    };
    auto norm_rows = [&]() {
        FusionTensor row_sum = self->add(self->sum_rows(cur), eps_t);
        cur = self->div(cur, row_sum);
    };
    norm_cols();
    for (int64_t i = 1; i < iters; ++i) {
        norm_rows();
        norm_cols();
    }
    return cur;
}

FusionTensor FusionArchGraphContext::hc_pre(FusionTensor x, FusionTensor weights) const {
    auto* self = const_cast<FusionArchGraphContext*>(this);
    const int64_t n_embd = x.ne_dim(0);
    const int64_t hc = x.ne_dim(1);
    const int64_t nt = x.ne_dim(2);
    if (hc <= 0 || weights.ne_dim(0) != hc || weights.ne_dim(1) != nt) {
        fail("hc_pre: shape mismatch (want x[n_embd,hc,nt], w[hc,nt])");
    }
    FusionTensor result = FusionTensor::absent();
    for (int64_t h = 0; h < hc; ++h) {
        FusionTensor xh = self->view_2d(x, n_embd, nt, x.nb_dim(2), h * x.nb_dim(1));
        FusionTensor wh = self->view_2d(weights, 1, nt, weights.nb_dim(1), h * weights.nb_dim(0));
        FusionTensor cur = self->mul(xh, wh);
        result = result.present ? self->add(result, cur) : cur;
    }
    return result;
}

FusionTensor FusionArchGraphContext::build_inp_embd(FusionTensor tok_embd) const {
    auto* self = const_cast<FusionArchGraphContext*>(this);
    if (cparams_.inp_embd) {
        // Embedding-input mode (see FusionArchCparams): the caller supplies
        // one row per position directly; tok_embd is not gathered from.
        return self->input_tensor("inp_embd", tok_embd.ne_dim(0), n_tokens());
    }
    FusionTensor rows = self->get_rows(tok_embd, self->input_tensor("inp_tokens", n_tokens()));
    return rows;
}

FusionTensor FusionArchGraphContext::build_inp_pos() const {
    auto* self = const_cast<FusionArchGraphContext*>(this);
    return self->input_tensor("inp_pos", n_tokens());
}

FusionTensor FusionArchGraphContext::build_inp_out_ids() const {
    // single-logit decode path has no out-ids tensor; builders guard on it
    return FusionTensor::absent();
}

FusionTensor FusionArchGraphContext::build_cvec(FusionTensor x, int /*il*/) const {
    return x; // no control-vector tensor in this slice; upstream is identity without one
}

FusionTensor FusionArchGraphContext::build_rs(const FusionGraphInputRs* inp, FusionTensor state_all,
                                              int64_t state_size, int64_t n_seqs,
                                              const GetStateRows& get_rows_fn, bool /*in_place*/) const {
    auto* self = const_cast<FusionArchGraphContext*>(this);
    if (get_rows_fn) {
        FusionTensor ids = self->input_tensor("rs_ids", n_seqs);
        return get_rows_fn(self, state_all, ids);
    }
    const int32_t is = self->ensure_node(state_all).id;
    FusionTensor out;
    out.present = true;
    out.type = state_all.type;
    out.ne = {state_size, n_seqs, 1, 1};
    out.nb = contiguous_strides(out.type, out.ne);
    // Record the head slot: without it the executor cannot know which
    // sequence rows to read out of the state-all tensor.
    const int64_t head = (inp && inp->mctx) ? inp->mctx->get_head() : 0;
    out.id = self->push_node(FusionOp::kRecurrentRead, {is}, out, {state_size, n_seqs, head, 0});
    return out;
}

void FusionArchGraphContext::build_conv_state_store(const FusionGraphInputRs* inp, FusionTensor state_all,
                                                    FusionTensor conv_x, int64_t n_cols, int64_t offs) const {
    auto* self = const_cast<FusionArchGraphContext*>(this);
    const int32_t ix = self->ensure_node(conv_x).id;
    const int32_t is = self->ensure_node(state_all).id;
    FusionTensor out = state_all;
    const int64_t head = (inp && inp->mctx) ? inp->mctx->get_head() : 0;
    self->push_node(FusionOp::kStateStore, {ix, is}, out, {n_cols, offs, head, 0});
}

} // namespace quant
