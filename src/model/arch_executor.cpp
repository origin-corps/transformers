// SPDX-License-Identifier: Apache-2.0
// Fusion change notice: new Fusion-authored executor (see arch_executor.h).

#include "quant/arch_executor.h"

#include "quant_tensor.h"
#include "quant_tensor_backend.h"
#include "quant_tensor_cpu.h"

#include <cstring>
#include <utility>

namespace quant {
namespace {

quant_tensor_type to_tensor_type(ArchElemType t) {
    switch (t) {
        case ArchElemType::F32: return QUANT_TENSOR_TYPE_F32;
        case ArchElemType::F16: return QUANT_TENSOR_TYPE_F16;
        case ArchElemType::BF16: return QUANT_TENSOR_TYPE_BF16;
        case ArchElemType::I32: return QUANT_TENSOR_TYPE_I32;
        case ArchElemType::Q8_0: return QUANT_TENSOR_TYPE_Q8_0;
        case ArchElemType::Q4_0: return QUANT_TENSOR_TYPE_Q4_0;
        case ArchElemType::Q4_K: return QUANT_TENSOR_TYPE_Q4_K;
        case ArchElemType::Q5_K: return QUANT_TENSOR_TYPE_Q5_K;
        case ArchElemType::Q6_K: return QUANT_TENSOR_TYPE_Q6_K;
        case ArchElemType::Q8_K: return QUANT_TENSOR_TYPE_Q8_K;
    }
    return QUANT_TENSOR_TYPE_F32;
}

struct ExecutorState {
    quant_tensor_backend_t backend = nullptr;
    quant_tensor_context * ctx = nullptr;
    std::vector<quant_tensor_tensor *> by_node;
    std::vector<std::pair<quant_tensor_tensor *, const float *>> pending_copies;
    std::vector<quant_tensor_tensor *> zero_on_alloc;
};

quant_tensor_tensor * make_tensor(ExecutorState & st, const FusionTensor & desc) {
    auto * t = quant_tensor_new_tensor(st.ctx, to_tensor_type(desc.type), 4, desc.ne.data());
    if (t && !desc.name.empty()) {
        quant_tensor_set_name(t, desc.name.c_str());
    }
    return t;
}

quant_tensor_tensor * resolve(ExecutorState & st, const FusionArchNode & node, int idx, bool & ok) {
    if (idx < 0 || static_cast<size_t>(idx) >= st.by_node.size() || !st.by_node[idx]) {
        ok = false;
        return nullptr;
    }
    (void)node;
    return st.by_node[idx];
}

} // namespace

FusionExecutor::FusionExecutor() = default;

FusionExecutor::~FusionExecutor() {
    if (ctx_) {
        quant_tensor_free(static_cast<quant_tensor_context *>(ctx_));
    }
    if (backend_) {
        quant_tensor_backend_free(static_cast<quant_tensor_backend_t>(backend_));
    }
}

bool FusionExecutor::run(const FusionArchGraphContext & graph,
                         const std::unordered_map<std::string, FusionExecutorInput> & named_inputs,
                         std::vector<float> & logits_out,
                         std::string * error) {
    auto fail = [&](const std::string & msg) {
        if (error) {
            *error = msg;
        }
        return false;
    };

    // Fresh context+backend per run (v1 simplicity; tensors belong to ctx).
    if (ctx_) {
        quant_tensor_free(static_cast<quant_tensor_context *>(ctx_));
        ctx_ = nullptr;
    }
    if (!backend_) {
        backend_ = quant_tensor_backend_cpu_init();
        if (!backend_) {
            return fail("executor: cpu backend init failed");
        }
    }
    auto * backend = static_cast<quant_tensor_backend_t>(backend_);

    // Estimate ctx pool: sum of all node output sizes (F32 worst case each
    // already accounted by element size) times headroom, min 32 MiB.
    int64_t estimate = 32ll << 20;
    for (const auto & node : graph.nodes()) {
        estimate += node.output.n_elements() * node.output.element_size() * 2 + 4096;
    }
    quant_tensor_init_params params{static_cast<size_t>(estimate), nullptr, true};
    auto * ctx = quant_tensor_init(params);
    if (!ctx) {
        return fail("executor: tensor context init failed (estimate too small?)");
    }
    ctx_ = ctx;

    ExecutorState st;
    st.backend = backend;
    st.ctx = ctx;
    st.by_node.assign(graph.nodes().size(), nullptr);

    const auto & nodes = graph.nodes();
    for (size_t ni = 0; ni < nodes.size(); ++ni) {
        const auto & node = nodes[ni];
        const FusionTensor & out = node.output;
        quant_tensor_tensor * result = nullptr;
        bool ok = true;
        auto in = [&](int k) -> quant_tensor_tensor * {
            return resolve(st, node, node.inputs[static_cast<size_t>(k)], ok);
        };
        switch (node.op) {
            case FusionOp::kInput:
            case FusionOp::kWeight: {
                auto it = named_inputs.find(out.name);
                if (it == named_inputs.end()) {
                    return fail("executor: missing named input '" + out.name + "' at node " +
                                std::to_string(ni));
                }
                if (out.type != ArchElemType::F32) {
                    return fail("executor: v1 supports F32 named inputs only (node " +
                                std::to_string(ni) + ")");
                }
                if (it->second.n_elements != out.n_elements()) {
                    return fail("executor: input '" + out.name + "' element count mismatch");
                }
                result = make_tensor(st, out);
                st.pending_copies.emplace_back(result, it->second.data);
                break;
            }
            case FusionOp::kNewTensor: {
                result = make_tensor(st, out);
                st.zero_on_alloc.push_back(result);
                break;
            }
            case FusionOp::kMulMat: {
                auto * w = in(0);
                auto * x = in(1);
                if (ok) result = quant_tensor_mul_mat(ctx, w, x);
                break;
            }
            case FusionOp::kAdd: { auto * a = in(0); auto * b = in(1); if (ok) result = quant_tensor_add(ctx, a, b); break; }
            case FusionOp::kSub: { auto * a = in(0); auto * b = in(1); if (ok) result = quant_tensor_sub(ctx, a, b); break; }
            case FusionOp::kMul: { auto * a = in(0); auto * b = in(1); if (ok) result = quant_tensor_mul(ctx, a, b); break; }
            case FusionOp::kNeg: { auto * a = in(0); if (ok) result = quant_tensor_neg(ctx, a); break; }
            case FusionOp::kSqr: { auto * a = in(0); if (ok) result = quant_tensor_sqr(ctx, a); break; }
            case FusionOp::kSigmoid: { auto * a = in(0); if (ok) result = quant_tensor_sigmoid(ctx, a); break; }
            case FusionOp::kSilu: { auto * a = in(0); if (ok) result = quant_tensor_silu(ctx, a); break; }
            case FusionOp::kTanh: { auto * a = in(0); if (ok) result = quant_tensor_tanh(ctx, a); break; }
            case FusionOp::kRelu: { auto * a = in(0); if (ok) result = quant_tensor_relu(ctx, a); break; }
            case FusionOp::kExp: { auto * a = in(0); if (ok) result = quant_tensor_exp(ctx, a); break; }
            case FusionOp::kScale: { auto * a = in(0); if (ok) result = quant_tensor_scale(ctx, a, node.fparams[0]); break; }
            case FusionOp::kClamp: { auto * a = in(0); if (ok) result = quant_tensor_clamp(ctx, a, node.fparams[0], node.fparams[1]); break; }
            case FusionOp::kRmsNorm: { auto * a = in(0); if (ok) result = quant_tensor_rms_norm(ctx, a, node.fparams[0]); break; }
            case FusionOp::kNorm: { auto * a = in(0); if (ok) result = quant_tensor_norm(ctx, a, node.fparams[0]); break; }
            case FusionOp::kL2Norm: { auto * a = in(0); if (ok) result = quant_tensor_l2_norm(ctx, a, node.fparams[0]); break; }
            case FusionOp::kSumRows: { auto * a = in(0); if (ok) result = quant_tensor_sum_rows(ctx, a); break; }
            case FusionOp::kSoftmax: { auto * a = in(0); if (ok) result = quant_tensor_soft_max(ctx, a); break; }
            case FusionOp::kGetRows: { auto * a = in(0); auto * b = in(1); if (ok) result = quant_tensor_get_rows(ctx, a, b); break; }
            case FusionOp::kReshape: {
                auto * a = in(0);
                if (ok) {
                    int nd = 4;
                    while (nd > 1 && out.ne[static_cast<size_t>(nd - 1)] == 1) --nd;
                    if (nd == 1) result = quant_tensor_reshape_1d(ctx, a, out.ne[0]);
                    else if (nd == 2) result = quant_tensor_reshape_2d(ctx, a, out.ne[0], out.ne[1]);
                    else if (nd == 3) result = quant_tensor_reshape_3d(ctx, a, out.ne[0], out.ne[1], out.ne[2]);
                    else result = quant_tensor_reshape_4d(ctx, a, out.ne[0], out.ne[1], out.ne[2], out.ne[3]);
                }
                break;
            }
            case FusionOp::kView: {
                auto * a = in(0);
                if (ok) {
                    const int64_t off = node.iparams[0];
                    int nd = 4;
                    while (nd > 1 && out.ne[static_cast<size_t>(nd - 1)] == 1) --nd;
                    if (nd == 1) result = quant_tensor_view_1d(ctx, a, out.ne[0], static_cast<size_t>(off));
                    else if (nd == 2) result = quant_tensor_view_2d(ctx, a, out.ne[0], out.ne[1], static_cast<size_t>(out.nb[1]), static_cast<size_t>(off));
                    else if (nd == 3) result = quant_tensor_view_3d(ctx, a, out.ne[0], out.ne[1], out.ne[2], static_cast<size_t>(out.nb[1]), static_cast<size_t>(out.nb[2]), static_cast<size_t>(off));
                    else result = quant_tensor_view_4d(ctx, a, out.ne[0], out.ne[1], out.ne[2], out.ne[3], static_cast<size_t>(out.nb[1]), static_cast<size_t>(out.nb[2]), static_cast<size_t>(out.nb[3]), static_cast<size_t>(off));
                }
                break;
            }
            case FusionOp::kTranspose: { auto * a = in(0); if (ok) result = quant_tensor_transpose(ctx, a); break; }
            case FusionOp::kPermute: {
                auto * a = in(0);
                if (ok) result = quant_tensor_permute(ctx, a, static_cast<int>(node.iparams[0]), static_cast<int>(node.iparams[1]), static_cast<int>(node.iparams[2]), static_cast<int>(node.iparams[3]));
                break;
            }
            case FusionOp::kCont: { auto * a = in(0); if (ok) result = quant_tensor_cont(ctx, a); break; }
            case FusionOp::kSwigluSplit: {
                auto * gate = in(0);
                auto * value = in(1);
                if (ok) result = quant_tensor_mul(ctx, quant_tensor_silu(ctx, gate), value);
                break;
            }
            case FusionOp::kCpy: {
                auto * src = in(0);
                auto * dst = in(1);
                if (ok) result = quant_tensor_cpy(ctx, src, dst);
                break;
            }
            default:
                return fail(std::string("executor: unsupported op '") + fusion_op_name(node.op) +
                            "' at node " + std::to_string(ni) + " (v1 executor subset)");
        }
        if (!ok || !result) {
            return fail("executor: bad input reference or op construction failed at node " +
                        std::to_string(ni) + " (" + fusion_op_name(node.op) + ")");
        }
        st.by_node[ni] = result;
    }

    const int32_t logits_id = graph.t_logits.id;
    if (logits_id < 0 || static_cast<size_t>(logits_id) >= st.by_node.size() || !st.by_node[logits_id]) {
        return fail("executor: graph.t_logits is not a produced node");
    }
    quant_tensor_tensor * logits_tensor = st.by_node[static_cast<size_t>(logits_id)];

    quant_tensor_cgraph * cgraph = quant_tensor_new_graph(ctx);
    quant_tensor_build_forward_expand(cgraph, logits_tensor);

    if (!quant_tensor_backend_alloc_ctx_tensors(ctx, backend)) {
        return fail("executor: backend tensor allocation failed");
    }
    for (auto & [t, src] : st.pending_copies) {
        if (t->data && src) {
            std::memcpy(t->data, src, static_cast<size_t>(quant_tensor_nbytes(t)));
        }
    }
    for (auto * t : st.zero_on_alloc) {
        if (t->data) {
            std::memset(t->data, 0, static_cast<size_t>(quant_tensor_nbytes(t)));
        }
    }
    if (quant_tensor_backend_graph_compute(backend, cgraph) != QUANT_TENSOR_STATUS_SUCCESS) {
        return fail("executor: graph compute failed");
    }
    if (logits_tensor->type != QUANT_TENSOR_TYPE_F32) {
        return fail("executor: v1 logits must be F32");
    }
    const int64_t n = quant_tensor_nelements(logits_tensor);
    logits_out.assign(static_cast<const float *>(logits_tensor->data),
                      static_cast<const float *>(logits_tensor->data) + n);
    return true;
}

} // namespace quant
