// SPDX-License-Identifier: Apache-2.0
// Fusion change notice: new Fusion-authored executor (see arch_executor.h).
// Op semantics follow the pinned upstream graph builders (rope /
// flash-attention / ssm / gated recurrent ops) translated onto the
// vendored tensor-core ops of the same names under quant_tensor_*.

#include "quant/arch_executor.h"

#include "quant/arch_model.h" // complete FusionArchModelBase for hparams checks

#include "quant_tensor.h"
#include "quant_tensor_backend.h"
#include "quant_tensor_cpu.h"

#include <cmath>
#include <cstring>
#include <limits>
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
    quant_tensor_context * ctx = nullptr;
    const std::vector<FusionArchNode> * nodes = nullptr;
    std::vector<quant_tensor_tensor *> by_node;
    // Caller-owned input buffers copied into tensors after allocation
    // (F32 data or I32 bits reinterpreted; byte count from the tensor).
    std::vector<std::pair<quant_tensor_tensor *, const void *>> pending_copies;
    std::vector<quant_tensor_tensor *> zero_on_alloc;
    // Executor-owned byte buffers (generated masks) copied into tensors
    // after allocation; kept alive in this state until the graph ran.
    std::vector<std::pair<quant_tensor_tensor *, std::vector<uint8_t>>> owned_fills;
    // Results of state_store nodes, expanded into the compute graph in
    // recorded order before the logits expansion (state write-back must
    // be computed even when no live value depends on it).
    std::vector<quant_tensor_tensor *> side_effects;
    // Destination tensors of cpy/state_store writes. After compute, a
    // named input whose allocation contains one of these pointers was
    // mutated by the run and is snapshotted into state_out.
    std::vector<quant_tensor_tensor *> write_destinations;
    // Named input tensors allocated for this run (name, IR type, tensor).
    struct NamedInputTensor {
        std::string name;
        ArchElemType type;
        quant_tensor_tensor * tensor = nullptr;
    };
    std::vector<NamedInputTensor> named_input_tensors;
    // Current-run K/V tensors of kAttn (cache) nodes, in recorded order,
    // with their IR dims, for KV-cache capture after compute.
    struct KvCapture {
        quant_tensor_tensor * k = nullptr;
        quant_tensor_tensor * v = nullptr;
        int64_t head_dim = 0;
        int64_t n_head_kv = 0;
        int64_t n_tokens = 0;
    };
    std::vector<KvCapture> kv_captures;
    int64_t attn_cache_ordinal = 0;
    const FusionExecutorRunOptions * options = nullptr;
};

// Copy a strided F32 tensor out in ggml row-major (ne0-fastest) order.
bool copy_tensor_f32_strided(const quant_tensor_tensor * t, std::vector<float> & out) {
    if (!t || !t->data || t->type != QUANT_TENSOR_TYPE_F32) {
        return false;
    }
    const int64_t n0 = t->ne[0], n1 = t->ne[1], n2 = t->ne[2], n3 = t->ne[3];
    out.assign(static_cast<size_t>(n0 * n1 * n2 * n3), 0.0f);
    const char * base = static_cast<const char *>(t->data);
    for (int64_t i3 = 0; i3 < n3; ++i3) {
        for (int64_t i2 = 0; i2 < n2; ++i2) {
            for (int64_t i1 = 0; i1 < n1; ++i1) {
                const char * row = base + static_cast<size_t>(i3) * t->nb[3] +
                                   static_cast<size_t>(i2) * t->nb[2] +
                                   static_cast<size_t>(i1) * t->nb[1];
                float * dst = out.data() + (i1 + n1 * (i2 + n2 * i3)) * n0;
                for (int64_t i0 = 0; i0 < n0; ++i0) {
                    std::memcpy(dst + i0, row + static_cast<size_t>(i0) * t->nb[0], sizeof(float));
                }
            }
        }
    }
    return true;
}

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

// Shape descriptor of the k-th recorded input (for pre-validation, so
// shape errors fail by name here instead of aborting in tensor-core).
const FusionTensor & input_desc(const ExecutorState & st, const FusionArchNode & node, size_t k) {
    static const FusionTensor absent;
    if (!st.nodes || k >= node.inputs.size()) {
        return absent;
    }
    const int32_t id = node.inputs[k];
    if (id < 0 || static_cast<size_t>(id) >= st.nodes->size()) {
        return absent;
    }
    return (*st.nodes)[static_cast<size_t>(id)].output;
}

// Positions / ids tensors are I32 in tensor-core; the IR records the
// position input as F32 (input_tensor default), so cast F32 -> I32
// (truncating, matching the tensor-core cast contract).
quant_tensor_tensor * ensure_i32(quant_tensor_context * ctx, quant_tensor_tensor * t, bool & ok) {
    if (!t || !ok) {
        return nullptr;
    }
    if (t->type == QUANT_TENSOR_TYPE_I32) {
        return t;
    }
    if (t->type == QUANT_TENSOR_TYPE_F32) {
        return quant_tensor_cast(ctx, t, QUANT_TENSOR_TYPE_I32);
    }
    ok = false;
    return nullptr;
}

// Causal F16 mask [n_kv, n_q]: query i may attend key j iff
// j <= i + (n_kv - n_q). F16 bits 0x0000 = 0, 0xFC00 = -inf.
quant_tensor_tensor * make_causal_mask(ExecutorState & st, int64_t n_kv, int64_t n_q) {
    const int64_t ne[4] = {n_kv, n_q, 1, 1};
    auto * t = quant_tensor_new_tensor(st.ctx, QUANT_TENSOR_TYPE_F16, 4, ne);
    if (!t) {
        return nullptr;
    }
    std::vector<uint8_t> bytes(static_cast<size_t>(n_kv * n_q * 2), 0);
    for (int64_t i = 0; i < n_q; ++i) {
        for (int64_t j = 0; j < n_kv; ++j) {
            if (j > i + (n_kv - n_q)) {
                const size_t off = static_cast<size_t>((j + i * n_kv) * 2);
                bytes[off] = 0x00;
                bytes[off + 1] = 0xFC;
            }
        }
    }
    st.owned_fills.emplace_back(t, std::move(bytes));
    return t;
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
                         std::string * error,
                         std::vector<float> * embd_out) {
    return run(graph, named_inputs, logits_out, error, embd_out, FusionExecutorRunOptions{});
}

bool FusionExecutor::run(const FusionArchGraphContext & graph,
                         const std::unordered_map<std::string, FusionExecutorInput> & named_inputs,
                         std::vector<float> & logits_out,
                         std::string * error,
                         std::vector<float> * embd_out,
                         const FusionExecutorRunOptions & options) {
    auto fail = [&](const std::string & msg) {
        if (error) {
            *error = msg;
        }
        return false;
    };

    // Fresh context per run (tensors belong to ctx).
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

    // Estimate ctx pool: sum of all node output sizes times headroom,
    // min 32 MiB. Attention and MoE nodes materialize extra
    // intermediates (cast K/V, ids, gathered experts), so they get a
    // larger multiple; everything else keeps the original factor.
    int64_t estimate = 32ll << 20;
    for (const auto & node : graph.nodes()) {
        int64_t mult = 2;
        if (node.op == FusionOp::kMulMatId) {
            mult = 6;
        } else if (node.op == FusionOp::kAttn || node.op == FusionOp::kAttnNoCache) {
            mult = 4;
        }
        estimate += node.output.n_elements() * node.output.element_size() * mult + 4096;
    }
    if (options.kv_in) {
        // Past K/V tensors and their concatenations with the current
        // rows are intermediates outside the recorded node outputs.
        for (const auto & layer : *options.kv_in) {
            estimate += static_cast<int64_t>((layer.k.size() + layer.v.size()) * sizeof(float)) * 4 + 4096;
        }
    }
    quant_tensor_init_params params{static_cast<size_t>(estimate), nullptr, true};
    auto * ctx = quant_tensor_init(params);
    if (!ctx) {
        return fail("executor: tensor context init failed (estimate too small?)");
    }
    ctx_ = ctx;

    ExecutorState st;
    st.ctx = ctx;
    st.options = &options;
    st.nodes = &graph.nodes();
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
        auto bad_inputs = [&]() {
            return fail("executor: op '" + std::string(fusion_op_name(node.op)) + "' at node " +
                        std::to_string(ni) + " has " + std::to_string(node.inputs.size()) +
                        " recorded inputs, shape/params do not match the tensor-core op");
        };
        switch (node.op) {
            case FusionOp::kInput:
            case FusionOp::kWeight: {
                // State-threaded source wins over named_inputs: a caller
                // carrying a sequence feeds state tensors solely through
                // state_in and needs no named_inputs entry for them.
                const FusionStateTensor * state_src = nullptr;
                if (options.state_in) {
                    auto sit = options.state_in->find(out.name);
                    if (sit != options.state_in->end()) {
                        state_src = &sit->second;
                    }
                }
                FusionExecutorInput resolved;
                if (state_src) {
                    if (state_src->type != out.type) {
                        return fail("executor: state input '" + out.name +
                                    "' type mismatch at node " + std::to_string(ni));
                    }
                    if (state_src->n_elements() != out.n_elements()) {
                        return fail("executor: state input '" + out.name + "' element count mismatch");
                    }
                    resolved.n_elements = out.n_elements();
                    resolved.data = state_src->f32.empty() ? nullptr : state_src->f32.data();
                    resolved.idata = state_src->i32.empty() ? nullptr : state_src->i32.data();
                    if (out.type == ArchElemType::F32 && !resolved.data && out.n_elements() > 0) {
                        return fail("executor: state input '" + out.name + "' has no F32 data");
                    }
                    if (out.type == ArchElemType::I32 && !resolved.idata && out.n_elements() > 0) {
                        return fail("executor: state input '" + out.name + "' has no I32 data");
                    }
                    // An empty i32 state may still alias valid F32 storage
                    // in a caller-built map; the byte copy below uses the
                    // tensor size, so fall back to the raw storage.
                    if (out.type == ArchElemType::I32 && !resolved.idata) {
                        resolved.idata = state_src->i32.data();
                    }
                } else {
                    auto it = named_inputs.find(out.name);
                    if (it == named_inputs.end()) {
                        return fail("executor: missing named input '" + out.name + "' at node " +
                                    std::to_string(ni));
                    }
                    if (it->second.n_elements != out.n_elements()) {
                        return fail("executor: input '" + out.name + "' element count mismatch");
                    }
                    resolved = it->second;
                }
                result = make_tensor(st, out);
                if (!out.name.empty()) {
                    st.named_input_tensors.push_back({out.name, out.type, result});
                }
                if (out.type == ArchElemType::F32) {
                    if (!resolved.data) {
                        return fail("executor: input '" + out.name + "' has no F32 data");
                    }
                    st.pending_copies.emplace_back(result, resolved.data);
                } else if (out.type == ArchElemType::I32) {
                    // int32 storage may arrive via idata or via the float
                    // pointer reinterpreted; pending_copies memcpy uses
                    // the tensor byte size, so the bits copy directly.
                    const void * bits = resolved.idata ? static_cast<const void *>(resolved.idata)
                                                       : static_cast<const void *>(resolved.data);
                    if (!bits) {
                        return fail("executor: input '" + out.name + "' has no I32 data");
                    }
                    st.pending_copies.emplace_back(result, bits);
                } else {
                    return fail("executor: named inputs support F32/I32 element types only (node " +
                                std::to_string(ni) + ", op '" + fusion_op_name(node.op) + "')");
                }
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
            case FusionOp::kGelu: { auto * a = in(0); if (ok) result = quant_tensor_gelu(ctx, a); break; }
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
            case FusionOp::kGetRows: {
                auto * a = in(0);
                auto * b = in(1);
                if (ok) result = quant_tensor_get_rows(ctx, a, ensure_i32(ctx, b, ok));
                break;
            }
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
                if (dst) {
                    st.write_destinations.push_back(dst);
                }
                if (ok) result = quant_tensor_cpy(ctx, src, dst);
                break;
            }
            case FusionOp::kConcat: {
                auto * a = in(0);
                auto * b = in(1);
                const int64_t dim = node.iparams[0];
                if (dim < 0 || dim > 3) {
                    return fail("executor: concat dim out of range at node " + std::to_string(ni));
                }
                if (ok) result = quant_tensor_concat(ctx, a, b, static_cast<int>(dim));
                break;
            }
            case FusionOp::kRepeat: {
                auto * a = in(0);
                auto * b = in(1);
                const FusionTensor & ad = input_desc(st, node, 0);
                const FusionTensor & bd = input_desc(st, node, 1);
                for (int d = 0; d < 4; ++d) {
                    if (ad.ne_dim(d) <= 0 || bd.ne_dim(d) % ad.ne_dim(d) != 0) {
                        return bad_inputs();
                    }
                }
                if (ok) result = quant_tensor_repeat(ctx, a, b);
                break;
            }
            case FusionOp::kPadExt: {
                auto * a = in(0);
                for (int d = 0; d < 8; ++d) {
                    if (node.iparams[static_cast<size_t>(d)] < 0) {
                        return fail("executor: pad_ext negative pad at node " + std::to_string(ni));
                    }
                }
                if (ok) {
                    result = quant_tensor_pad_ext(
                        ctx, a,
                        static_cast<int>(node.iparams[0]), static_cast<int>(node.iparams[1]),
                        static_cast<int>(node.iparams[2]), static_cast<int>(node.iparams[3]),
                        static_cast<int>(node.iparams[4]), static_cast<int>(node.iparams[5]),
                        static_cast<int>(node.iparams[6]), static_cast<int>(node.iparams[7]));
                }
                break;
            }
            case FusionOp::kRope: {
                auto * a = in(0);
                auto * pos = in(1);
                const FusionTensor & ad = input_desc(st, node, 0);
                const FusionTensor & pd = input_desc(st, node, 1);
                const int64_t n_dims = node.iparams[0];
                const int64_t mode = node.iparams[1];
                if (graph.model().hparams().rope_scaling_type_train != 0) {
                    return fail("executor: rope scaling type " +
                                std::to_string(graph.model().hparams().rope_scaling_type_train) +
                                " at node " + std::to_string(ni) +
                                " is not recorded in the IR (no freq-factor tensor); unsupported");
                }
                if (mode != QUANT_TENSOR_ROPE_TYPE_NORMAL && mode != QUANT_TENSOR_ROPE_TYPE_NEOX) {
                    return fail("executor: rope mode " + std::to_string(mode) + " at node " +
                                std::to_string(ni) + " unsupported (mrope/vision sections not recorded)");
                }
                if (n_dims == 0) {
                    result = a; // upstream build_rope early-returns cur
                    break;
                }
                if (n_dims < 0 || n_dims > ad.ne_dim(0) || (n_dims % 2) != 0) {
                    return bad_inputs();
                }
                if (pd.n_elements() < ad.ne_dim(2)) {
                    return bad_inputs();
                }
                if (ok) {
                    const float freq_base = node.fparams[0] > 0.0f ? node.fparams[0] : 10000.0f;
                    result = quant_tensor_rope_ext(ctx, a, ensure_i32(ctx, pos, ok), nullptr,
                                                   static_cast<int>(n_dims), static_cast<int>(mode),
                                                   0, freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                }
                break;
            }
            case FusionOp::kAttn:
            case FusionOp::kAttnNoCache: {
                auto * q = in(0);
                auto * k = in(1);
                auto * v = in(2);
                const FusionTensor & qd = input_desc(st, node, 0);
                const FusionTensor & kd = input_desc(st, node, 1);
                const FusionTensor & vd = input_desc(st, node, 2);
                const float scale = node.fparams[0];
                // Per-graph cparams override wins over the file-level model
                // hyperparameter (see FusionArchCparams::causal_attn).
                const bool causal = graph.cparams().causal_attn >= 0
                                        ? graph.cparams().causal_attn != 0
                                        : graph.model().hparams().causal_attn;
                if (qd.ne_dim(3) != 1 || kd.ne_dim(3) != 1 || vd.ne_dim(3) != 1 ||
                    qd.ne_dim(0) != kd.ne_dim(0) || kd.ne_dim(1) != vd.ne_dim(1) ||
                    kd.ne_dim(2) != vd.ne_dim(2) || qd.ne_dim(1) <= 0 ||
                    (qd.ne_dim(1) % kd.ne_dim(1)) != 0 || !std::isfinite(scale)) {
                    return bad_inputs();
                }
                // KV-cache threading (kAttn nodes only, recorded order):
                // prepend the caller's past K/V rows to this run's rows.
                // The causal mask below then spans past+current keys, and
                // with one query token every past key is visible.
                const bool kv_threaded = node.op == FusionOp::kAttn &&
                                         (options.kv_in != nullptr || options.kv_out != nullptr);
                const int64_t cache_ordinal = kv_threaded ? st.attn_cache_ordinal : -1;
                if (node.op == FusionOp::kAttn) {
                    ++st.attn_cache_ordinal;
                }
                int64_t n_kv_tokens = kd.ne_dim(2);
                const FusionKvLayerState * past = nullptr;
                if (kv_threaded && options.kv_in &&
                    cache_ordinal < static_cast<int64_t>(options.kv_in->size())) {
                    past = &(*options.kv_in)[static_cast<size_t>(cache_ordinal)];
                }
                if (kv_threaded && past && past->n_tokens > 0) {
                    const int64_t past_elems =
                        past->head_dim * past->n_head_kv * past->n_tokens;
                    if (past->head_dim != kd.ne_dim(0) || past->n_head_kv != kd.ne_dim(1) ||
                        past->k.size() != static_cast<size_t>(past_elems) ||
                        past->v.size() != static_cast<size_t>(past_elems)) {
                        return fail("executor: kv-cache layer " + std::to_string(cache_ordinal) +
                                    " at node " + std::to_string(ni) +
                                    " shape mismatch (head_dim=" + std::to_string(past->head_dim) +
                                    ", n_head_kv=" + std::to_string(past->n_head_kv) +
                                    ", n_tokens=" + std::to_string(past->n_tokens) +
                                    " vs graph K head_dim=" + std::to_string(kd.ne_dim(0)) +
                                    ", n_head_kv=" + std::to_string(kd.ne_dim(1)) + ")");
                    }
                    if (k->type != QUANT_TENSOR_TYPE_F32 || v->type != QUANT_TENSOR_TYPE_F32) {
                        return fail("executor: kv-cache threading at node " + std::to_string(ni) +
                                    " requires F32 K/V tensors");
                    }
                    n_kv_tokens += past->n_tokens;
                }
                if (causal && n_kv_tokens < qd.ne_dim(2)) {
                    return bad_inputs();
                }
                // tensor-core flash-attn asserts the permuted query row
                // stride is 16-byte aligned, i.e. head_dim % 4 == 0.
                if ((qd.ne_dim(0) % 4) != 0) {
                    return fail("executor: attn head_dim " + std::to_string(qd.ne_dim(0)) +
                                " at node " + std::to_string(ni) +
                                " unsupported by flash-attn alignment (needs multiple of 4)");
                }
                if (kv_threaded && options.kv_out) {
                    st.kv_captures.push_back({k, v, kd.ne_dim(0), kd.ne_dim(1), kd.ne_dim(2)});
                }
                if (ok) {
                    quant_tensor_tensor * k_all = k;
                    quant_tensor_tensor * v_all = v;
                    if (past && past->n_tokens > 0) {
                        const int64_t pne[4] = {past->head_dim, past->n_head_kv, past->n_tokens, 1};
                        auto * past_k = quant_tensor_new_tensor(ctx, QUANT_TENSOR_TYPE_F32, 4, pne);
                        auto * past_v = quant_tensor_new_tensor(ctx, QUANT_TENSOR_TYPE_F32, 4, pne);
                        if (past_k && !past->k.empty()) {
                            st.pending_copies.emplace_back(past_k, past->k.data());
                        }
                        if (past_v && !past->v.empty()) {
                            st.pending_copies.emplace_back(past_v, past->v.data());
                        }
                        k_all = (past_k && k) ? quant_tensor_concat(ctx, past_k, k, 2) : nullptr;
                        v_all = (past_v && v) ? quant_tensor_concat(ctx, past_v, v, 2) : nullptr;
                        if (!k_all || !v_all) {
                            ok = false;
                            break;
                        }
                    }
                    auto * qp = quant_tensor_permute(ctx, q, 0, 2, 1, 3);
                    auto * kp = quant_tensor_permute(ctx, k_all, 0, 2, 1, 3);
                    auto * vp = quant_tensor_permute(ctx, v_all, 0, 2, 1, 3);
                    if (kp && kp->type != QUANT_TENSOR_TYPE_F16) {
                        kp = quant_tensor_cast(ctx, kp, QUANT_TENSOR_TYPE_F16);
                    }
                    if (vp && vp->type != QUANT_TENSOR_TYPE_F16) {
                        vp = quant_tensor_cast(ctx, vp, QUANT_TENSOR_TYPE_F16);
                    }
                    quant_tensor_tensor * mask = nullptr;
                    // With a single query token every key is allowed
                    // (the common decode case): an all-zero mask is
                    // equivalent to no mask, so skip building one.
                    if (causal && qd.ne_dim(2) > 1) {
                        mask = make_causal_mask(st, n_kv_tokens, qd.ne_dim(2));
                    }
                    auto * flash = (qp && kp && vp)
                                       ? quant_tensor_flash_attn_ext(ctx, qp, kp, vp, mask, scale, 0.0f, 0.0f)
                                       : nullptr;
                    if (!flash) {
                        ok = false;
                        break;
                    }
                    if (node.inputs.size() >= 4) {
                        // Optional per-head sink logits: one value per query
                        // head, added to the softmax denominator only.
                        auto * sinks = in(3);
                        const FusionTensor & sd = input_desc(st, node, 3);
                        if (!ok || !sinks || sd.n_elements() != qd.ne_dim(1) || sd.type != ArchElemType::F32) {
                            return fail("executor: attn sinks at node " + std::to_string(ni) +
                                        " must be F32 with one logit per query head");
                        }
                        quant_tensor_flash_attn_ext_set_sinks(flash, sinks);
                    }
                    quant_tensor_prec_set_acc(flash, QUANT_TENSOR_PREC_F32);
                    result = quant_tensor_reshape_2d(ctx, flash, out.ne_dim(0), out.ne_dim(1));
                }
                break;
            }
            case FusionOp::kMulMatId: {
                // Five base inputs plus one extra per set expert-bias bit
                // (iparams[5]: bit0 gate, bit1 up, bit2 down, in that order).
                const int64_t bias_mask = node.iparams[5];
                const int64_t bias_count = ((bias_mask & 1) != 0) + ((bias_mask & 2) != 0) + ((bias_mask & 4) != 0);
                if (node.inputs.size() < 5 || node.inputs.size() != 5 + static_cast<size_t>(bias_count)) {
                    return bad_inputs();
                }
                auto * up_exp = in(0);
                auto * gate_exp = in(1);
                auto * down_exp = in(2);
                auto * x = in(3);
                auto * probs = in(4);
                auto * gate_b = (bias_mask & 1) ? in(5) : nullptr;
                auto * up_b = (bias_mask & 2) ? in(5 + ((bias_mask & 1) != 0)) : nullptr;
                auto * down_b = (bias_mask & 4) ? in(5 + ((bias_mask & 1) != 0) + ((bias_mask & 2) != 0)) : nullptr;
                const FusionTensor & upd = input_desc(st, node, 0);
                const FusionTensor & gated = input_desc(st, node, 1);
                const FusionTensor & downd = input_desc(st, node, 2);
                const FusionTensor & xd = input_desc(st, node, 3);
                const FusionTensor & pd = input_desc(st, node, 4);
                const int64_t n_expert = node.iparams[0];
                const int64_t n_used = node.iparams[1];
                const int64_t act = node.iparams[2];
                const bool norm_w = node.iparams[3] != 0;
                const float w_scale = node.fparams[0];
                const int64_t tokens = xd.ne_dim(0) > 0 ? xd.n_elements() / xd.ne_dim(0) : 0;
                if (n_expert <= 0 || n_used <= 0 || n_used > n_expert || pd.ne_dim(0) != n_expert ||
                    pd.n_elements() != n_expert * tokens || upd.ne_dim(2) != n_expert ||
                    upd.ne_dim(0) != xd.ne_dim(0) || gated.ne_dim(0) != xd.ne_dim(0) ||
                    downd.ne_dim(0) != upd.ne_dim(1)) {
                    return bad_inputs();
                }
                if (!ok) {
                    break;
                }
                auto * ids = quant_tensor_argsort_top_k(ctx, probs, static_cast<int>(n_used));
                auto * probs3 = quant_tensor_reshape_3d(ctx, probs, 1, n_expert, tokens);
                auto * weights = quant_tensor_get_rows(ctx, probs3, ids);
                if (node.iparams[4] == static_cast<int64_t>(FusionGatingFunc::kSoftmaxWeight) && weights) {
                    // Raw scores travel in the probs slot; softmax is over
                    // the selected experts only (not renormalized by norm_w).
                    auto * w2 = quant_tensor_reshape_2d(ctx, weights, n_used, tokens);
                    auto * sm = quant_tensor_soft_max(ctx, w2);
                    weights = quant_tensor_reshape_3d(ctx, sm, 1, n_used, tokens);
                }
                if (norm_w && weights) {
                    auto * w2 = quant_tensor_reshape_2d(ctx, weights, n_used, tokens);
                    auto * sum = quant_tensor_sum_rows(ctx, w2);
                    auto * clamped = quant_tensor_clamp(
                        ctx, sum, 6.103515625e-5f, std::numeric_limits<float>::infinity());
                    auto * normed = quant_tensor_div(ctx, w2, clamped);
                    weights = quant_tensor_reshape_3d(ctx, normed, 1, n_used, tokens);
                }
                if (w_scale != 0.0f && w_scale != 1.0f && weights) {
                    weights = quant_tensor_scale(ctx, weights, w_scale);
                }
                auto * x3 = quant_tensor_reshape_3d(ctx, x, xd.ne_dim(0), 1, tokens);
                auto * up_id = quant_tensor_mul_mat_id(ctx, up_exp, x3, ids);
                auto * gate_id = quant_tensor_mul_mat_id(ctx, gate_exp, x3, ids);
                if (gate_b && gate_id) {
                    gate_id = quant_tensor_add_id(ctx, gate_id, gate_b, ids);
                }
                if (up_b && up_id) {
                    up_id = quant_tensor_add_id(ctx, up_id, up_b, ids);
                }
                quant_tensor_tensor * gated_res = nullptr;
                if (gate_id && up_id) {
                    switch (act) {
                        case static_cast<int64_t>(FusionFfnAct::kSilu):
                            gated_res = quant_tensor_mul(ctx, quant_tensor_silu(ctx, gate_id), up_id);
                            break;
                        case static_cast<int64_t>(FusionFfnAct::kGelu):
                            gated_res = quant_tensor_mul(ctx, quant_tensor_gelu(ctx, gate_id), up_id);
                            break;
                        case static_cast<int64_t>(FusionFfnAct::kRelu):
                            gated_res = quant_tensor_mul(ctx, quant_tensor_relu(ctx, gate_id), up_id);
                            break;
                        case static_cast<int64_t>(FusionFfnAct::kSigmoid):
                            gated_res = quant_tensor_mul(ctx, quant_tensor_sigmoid(ctx, gate_id), up_id);
                            break;
                        case static_cast<int64_t>(FusionFfnAct::kNone):
                            gated_res = quant_tensor_mul(ctx, gate_id, up_id);
                            break;
                        case static_cast<int64_t>(FusionFfnAct::kLimitedSwiglu): {
                            // x/(1+exp(-a*x)) * (clamp(y,-L,L)+1), a=1.702,
                            // L=7, gate upper-clamped only (x = min(g, L)).
                            if (up_id->type != QUANT_TENSOR_TYPE_F32) {
                                return fail("executor: limited swiglu needs F32 expert outputs at node " +
                                            std::to_string(ni));
                            }
                            constexpr float kAlpha = 1.702f;
                            constexpr float kLimit = 7.0f;
                            auto * gc = quant_tensor_clamp(
                                ctx, gate_id, -std::numeric_limits<float>::infinity(), kLimit);
                            auto * ga = quant_tensor_silu(ctx, quant_tensor_scale(ctx, gc, kAlpha));
                            auto * g = quant_tensor_scale(ctx, ga, 1.0f / kAlpha);
                            auto * uc = quant_tensor_clamp(ctx, up_id, -kLimit, kLimit);
                            auto * ones = quant_tensor_new_tensor(ctx, uc->type, 4, uc->ne);
                            if (!ones) {
                                ok = false;
                                break;
                            }
                            const size_t n_el = static_cast<size_t>(uc->ne[0]) * static_cast<size_t>(uc->ne[1]) *
                                                  static_cast<size_t>(uc->ne[2]) * static_cast<size_t>(uc->ne[3]);
                            std::vector<uint8_t> fill(n_el * sizeof(float), 0);
                            for (size_t e = 0; e < n_el; ++e) {
                                const float one = 1.0f;
                                std::memcpy(fill.data() + e * sizeof(float), &one, sizeof(float));
                            }
                            st.owned_fills.emplace_back(ones, std::move(fill));
                            gated_res = quant_tensor_mul(ctx, g, quant_tensor_add(ctx, uc, ones));
                            break;
                        }
                        default:
                            return fail("executor: mul_mat_id activation " + std::to_string(act) +
                                        " at node " + std::to_string(ni) + " unsupported");
                    }
                }
                auto * down_id = (gated_res && weights)
                                     ? quant_tensor_mul_mat_id(ctx, down_exp, gated_res, ids)
                                     : nullptr;
                if (down_b && down_id) {
                    // Down bias joins before the router weight multiplies.
                    down_id = quant_tensor_add_id(ctx, down_id, down_b, ids);
                }
                auto * weighted = down_id ? quant_tensor_mul(ctx, down_id, weights) : nullptr;
                if (!weighted) {
                    ok = false;
                    break;
                }
                quant_tensor_tensor * acc = nullptr;
                for (int64_t u = 0; u < n_used; ++u) {
                    auto * slice = quant_tensor_view_3d(
                        ctx, weighted, downd.ne_dim(1), 1, tokens,
                        static_cast<size_t>(weighted->nb[1]), static_cast<size_t>(weighted->nb[2]),
                        static_cast<size_t>(u * downd.ne_dim(1) * weighted->nb[0]));
                    auto * slice2 = quant_tensor_reshape_2d(ctx, slice, downd.ne_dim(1), tokens);
                    acc = acc ? quant_tensor_add(ctx, acc, slice2) : slice2;
                }
                if (!acc) {
                    ok = false;
                    break;
                }
                if (out.ne_dim(2) == 1 && out.ne_dim(3) == 1) {
                    result = quant_tensor_reshape_2d(ctx, acc, out.ne_dim(0), out.ne_dim(1));
                } else {
                    result = quant_tensor_reshape_4d(ctx, acc, out.ne_dim(0), out.ne_dim(1),
                                                     out.ne_dim(2), out.ne_dim(3));
                }
                break;
            }
            case FusionOp::kSsmConv: {
                auto * x = in(0);
                auto * w = in(1);
                const FusionTensor & xd = input_desc(st, node, 0);
                const FusionTensor & wd = input_desc(st, node, 1);
                if (wd.ne_dim(1) != xd.ne_dim(1) || wd.ne_dim(0) > xd.ne_dim(0) ||
                    xd.ne_dim(3) != 1 || wd.ne_dim(2) != 1) {
                    return bad_inputs();
                }
                if (ok) result = quant_tensor_ssm_conv(ctx, x, w);
                break;
            }
            case FusionOp::kSsmScan: {
                if (node.inputs.size() != 7) {
                    return bad_inputs();
                }
                auto * ssm = in(0);
                auto * x = in(1);
                auto * dt = in(2);
                auto * A = in(3);
                auto * B = in(4);
                auto * C = in(5);
                auto * ids = in(6);
                const FusionTensor & xd = input_desc(st, node, 1);
                const FusionTensor & bd = input_desc(st, node, 4);
                const FusionTensor & cd = input_desc(st, node, 5);
                const FusionTensor & idd = input_desc(st, node, 6);
                if (node.iparams[0] < 1 || bd.ne != cd.ne || idd.n_elements() != xd.ne_dim(3)) {
                    return bad_inputs();
                }
                if (ok) {
                    result = quant_tensor_ssm_scan(ctx, ssm, x, dt, A, B, C,
                                                   ensure_i32(ctx, ids, ok), node.iparams[0]);
                }
                break;
            }
            case FusionOp::kGatedDeltaNet: {
                if (node.inputs.size() != 6 && node.inputs.size() != 10) {
                    return bad_inputs();
                }
                auto * q = in(0);
                auto * k = in(1);
                auto * v = in(2);
                auto * g = in(3);
                auto * b = in(4);
                auto * s = in(5);
                quant_tensor_tensor * pk = nullptr;
                quant_tensor_tensor * pv = nullptr;
                quant_tensor_tensor * pgb = nullptr;
                quant_tensor_tensor * n_rep = nullptr;
                if (node.inputs.size() == 10) {
                    pk = in(6);
                    pv = in(7);
                    pgb = in(8);
                    n_rep = ensure_i32(ctx, in(9), ok);
                }
                if (ok) {
                    result = quant_tensor_gated_delta_net_ext(
                        ctx, q, k, v, g, b, s, pk, pv, pgb, n_rep, node.iparams[1] != 0);
                }
                break;
            }
            case FusionOp::kGatedLinearAttn: {
                auto * k = in(0);
                auto * v = in(1);
                auto * r = in(2);
                auto * w = in(3);
                auto * s = in(4);
                if (ok) {
                    result = quant_tensor_gated_linear_attn(ctx, k, v, r, w, s, node.fparams[0]);
                }
                break;
            }
            case FusionOp::kRwkvWkv6: {
                auto * k = in(0);
                auto * v = in(1);
                auto * r = in(2);
                auto * first = in(3);
                auto * w = in(4);
                auto * s = in(5);
                if (ok) result = quant_tensor_rwkv_wkv6(ctx, k, v, r, first, w, s);
                break;
            }
            case FusionOp::kRwkvWkv7: {
                auto * r = in(0);
                auto * w = in(1);
                auto * k = in(2);
                auto * v = in(3);
                auto * kk = in(4);
                auto * ka = in(5);
                auto * s = in(6);
                const FusionTensor & kd = input_desc(st, node, 2);
                // The tensor-core wkv7 SIMD kernel loads full vector
                // steps over the head dim; head sizes that are not a
                // multiple of the widest step (64) would over-write.
                // Real wkv7 heads are 64; fail loudly otherwise.
                if ((kd.ne_dim(0) % 64) != 0) {
                    return fail("executor: rwkv_wkv7 head_size " + std::to_string(kd.ne_dim(0)) +
                                " at node " + std::to_string(ni) +
                                " unsupported (needs multiple of 64 for the SIMD kernel)");
                }
                if (ok) result = quant_tensor_rwkv_wkv7(ctx, r, w, k, v, kk, ka, s);
                break;
            }
            case FusionOp::kRecurrentRead: {
                auto * s = in(0);
                const FusionTensor & sd = input_desc(st, node, 0);
                const int64_t state_size = node.iparams[0];
                const int64_t n_seqs = node.iparams[1];
                const int64_t head = node.iparams[2];
                if (state_size <= 0 || n_seqs <= 0 || head < 0 || sd.ne_dim(2) != 1 ||
                    sd.ne_dim(3) != 1 || head + n_seqs > sd.ne_dim(1)) {
                    return bad_inputs();
                }
                if (ok) {
                    result = quant_tensor_view_2d(ctx, s, state_size, n_seqs,
                                                  static_cast<size_t>(s->nb[1]),
                                                  static_cast<size_t>(head * s->nb[1]));
                }
                break;
            }
            case FusionOp::kStateStore: {
                if (node.inputs.size() == 1) {
                    // build_forward_expand marker: the wrapped copy is
                    // the computation; include it in the graph.
                    result = in(0);
                    if (result) {
                        st.side_effects.push_back(result);
                    }
                    break;
                }
                if (node.inputs.size() != 2) {
                    return bad_inputs();
                }
                if (graph.cparams().n_rs_seq != 0) {
                    return fail("executor: state_store rollback replay (n_rs_seq=" +
                                std::to_string(graph.cparams().n_rs_seq) + ") at node " +
                                std::to_string(ni) + " unsupported");
                }
                auto * conv_x = in(0);
                auto * state = in(1);
                const FusionTensor & cxd = input_desc(st, node, 0);
                const FusionTensor & std_ = input_desc(st, node, 1);
                const int64_t n_cols = node.iparams[0];
                const int64_t offs = node.iparams[1];
                const int64_t head = node.iparams[2];
                if (n_cols <= 0 || head < 0 || cxd.ne_dim(0) < n_cols ||
                    std_.ne_dim(0) < n_cols * cxd.ne_dim(1)) {
                    return bad_inputs();
                }
                if (ok) {
                    const int64_t n_tok = cxd.ne_dim(0) - n_cols;
                    auto * last = quant_tensor_view_3d(
                        ctx, conv_x, n_cols, cxd.ne_dim(1), cxd.ne_dim(2),
                        static_cast<size_t>(conv_x->nb[1]), static_cast<size_t>(conv_x->nb[2]),
                        static_cast<size_t>(n_tok * conv_x->nb[0]));
                    auto * cell = quant_tensor_view_2d(
                        ctx, state, n_cols * cxd.ne_dim(1), cxd.ne_dim(2),
                        static_cast<size_t>(state->nb[1]),
                        static_cast<size_t>(head * state->nb[1] + offs));
                    result = (last && cell) ? quant_tensor_cpy(ctx, last, cell) : nullptr;
                    if (result) {
                        st.side_effects.push_back(result);
                        st.write_destinations.push_back(cell);
                    }
                }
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

    quant_tensor_tensor * embd_tensor = nullptr;
    if (embd_out) {
        const int32_t embd_id = graph.t_embd.id;
        if (embd_id < 0 || static_cast<size_t>(embd_id) >= st.by_node.size() || !st.by_node[static_cast<size_t>(embd_id)]) {
            return fail("executor: graph.t_embd is not a produced node (embeddings requested)");
        }
        embd_tensor = st.by_node[static_cast<size_t>(embd_id)];
        if (embd_tensor->type != QUANT_TENSOR_TYPE_F32) {
            return fail("executor: v1 embeddings must be F32");
        }
    }

    quant_tensor_cgraph * cgraph = quant_tensor_new_graph(ctx);
    // State write-backs first (recorded order), then the logits value:
    // a store that no live value depends on must still be computed.
    for (auto * side : st.side_effects) {
        quant_tensor_build_forward_expand(cgraph, side);
    }
    quant_tensor_build_forward_expand(cgraph, logits_tensor);
    if (embd_tensor) {
        quant_tensor_build_forward_expand(cgraph, embd_tensor);
    }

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
    for (auto & [t, bytes] : st.owned_fills) {
        if (t->data && !bytes.empty()) {
            std::memcpy(t->data, bytes.data(),
                        std::min(bytes.size(), static_cast<size_t>(quant_tensor_nbytes(t))));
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
    if (embd_out) {
        const int64_t m = quant_tensor_nelements(embd_tensor);
        embd_out->assign(static_cast<const float *>(embd_tensor->data),
                         static_cast<const float *>(embd_tensor->data) + m);
    }

    // KV-cache capture, then named-state snapshot. Both run only after a
    // successful compute, so a failed run leaves caller state untouched.
    if (options.kv_out) {
        std::vector<std::pair<std::vector<float>, std::vector<float>>> captured;
        captured.reserve(st.kv_captures.size());
        for (const auto & cap : st.kv_captures) {
            std::vector<float> ck;
            std::vector<float> cv;
            if (!copy_tensor_f32_strided(cap.k, ck) || !copy_tensor_f32_strided(cap.v, cv)) {
                return fail("executor: kv-cache capture requires F32 K/V tensors");
            }
            if (static_cast<int64_t>(ck.size()) != cap.head_dim * cap.n_head_kv * cap.n_tokens ||
                static_cast<int64_t>(cv.size()) != cap.head_dim * cap.n_head_kv * cap.n_tokens) {
                return fail("executor: kv-cache capture shape mismatch");
            }
            captured.emplace_back(std::move(ck), std::move(cv));
        }
        FusionKvCache * kv_out = options.kv_out;
        // Pre-validate every target layer before mutating anything, so
        // a capture failure leaves the caller's cache untouched.
        for (size_t o = 0; o < st.kv_captures.size(); ++o) {
            const auto & cap = st.kv_captures[o];
            const FusionKvLayerState * target = nullptr;
            const FusionKvCache * source = (kv_out == options.kv_in) ? kv_out : options.kv_in;
            if (source && o < source->size()) {
                target = &(*source)[o];
            }
            if (target && (target->n_tokens != 0 || !target->k.empty() || !target->v.empty()) &&
                (target->head_dim != cap.head_dim || target->n_head_kv != cap.n_head_kv ||
                 static_cast<int64_t>(target->k.size()) !=
                     target->head_dim * target->n_head_kv * target->n_tokens ||
                 static_cast<int64_t>(target->v.size()) !=
                     target->head_dim * target->n_head_kv * target->n_tokens)) {
                return fail("executor: kv-cache layer " + std::to_string(o) +
                            " shape mismatch on capture");
            }
        }
        if (kv_out != options.kv_in) {
            *kv_out = options.kv_in ? *options.kv_in : FusionKvCache{};
        }
        if (kv_out->size() < st.kv_captures.size()) {
            kv_out->resize(st.kv_captures.size());
        }
        for (size_t o = 0; o < st.kv_captures.size(); ++o) {
            const auto & cap = st.kv_captures[o];
            auto & layer = (*kv_out)[o];
            if (layer.n_tokens == 0 && layer.head_dim == 0 && layer.n_head_kv == 0) {
                layer.head_dim = cap.head_dim;
                layer.n_head_kv = cap.n_head_kv;
            }
            layer.k.insert(layer.k.end(), captured[o].first.begin(), captured[o].first.end());
            layer.v.insert(layer.v.end(), captured[o].second.begin(), captured[o].second.end());
            layer.n_tokens += cap.n_tokens;
        }
    }

    if (options.state_out) {
        // Snapshot each mutated named input once (first mutated record
        // wins for a repeated name). Buffers are copied to locals first
        // because state_out may alias state_in, whose vectors backed
        // this run's pending copies.
        std::vector<std::pair<std::string, FusionStateTensor>> snapshots;
        for (const auto & rec : st.named_input_tensors) {
            if (!rec.tensor || !rec.tensor->data) {
                continue;
            }
            bool already = false;
            for (const auto & [snap_name, snap] : snapshots) {
                (void) snap;
                if (snap_name == rec.name) {
                    already = true;
                    break;
                }
            }
            if (already) {
                continue;
            }
            const auto * base = static_cast<const char *>(rec.tensor->data);
            const size_t nbytes = static_cast<size_t>(quant_tensor_nbytes(rec.tensor));
            bool mutated = false;
            for (auto * dst : st.write_destinations) {
                if (!dst || !dst->data) {
                    continue;
                }
                const auto * p = static_cast<const char *>(dst->data);
                if (p >= base && p < base + nbytes) {
                    mutated = true;
                    break;
                }
            }
            if (!mutated) {
                continue;
            }
            FusionStateTensor snap;
            snap.type = rec.type;
            const int64_t n = quant_tensor_nelements(rec.tensor);
            if (rec.type == ArchElemType::F32) {
                snap.f32.assign(static_cast<const float *>(rec.tensor->data),
                                static_cast<const float *>(rec.tensor->data) + n);
            } else if (rec.type == ArchElemType::I32) {
                snap.i32.assign(static_cast<const int32_t *>(rec.tensor->data),
                                static_cast<const int32_t *>(rec.tensor->data) + n);
            } else {
                return fail("executor: state snapshot for '" + rec.name +
                            "' supports F32/I32 tensors only");
            }
            snapshots.emplace_back(rec.name, std::move(snap));
        }
        for (auto & [name, snap] : snapshots) {
            (*options.state_out)[name] = std::move(snap);
        }
    }
    return true;
}

} // namespace quant
