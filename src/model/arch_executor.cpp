// SPDX-License-Identifier: Apache-2.0
// Fusion change notice: new Fusion-authored executor (see arch_executor.h).
// Op semantics follow the pinned upstream graph builders (rope /
// flash-attention / ssm / gated recurrent ops) translated onto the
// vendored tensor-core ops of the same names under quant_tensor_*.
//
// Build configurations: this TU is always compiled into quant_arch_models.
// With FUSION_ARCH_EXECUTOR_HAS_TENSOR_CORE (QUANT_TENSOR_CORE=ON) it is
// the real implementation below. Without it, only the loud-fail stub API
// after the #else is compiled: run() returns false with a named error
// (mirroring model_shim_runtime.cpp's FUSION_SERVER_HAS_EXECUTOR-off
// path), never a silent success and never an undefined symbol. Executor
// op semantics live in the real implementation and are not changed here.

#include "quant/arch_executor.h"

#if defined(FUSION_ARCH_EXECUTOR_HAS_TENSOR_CORE)

#    include "quant/arch_model.h"  // complete FusionArchModelBase for hparams checks
#    include "quant_tensor.h"
#    include "quant_tensor_backend.h"
#    include "quant_tensor_cpu.h"
#    if defined(QUANT_TENSOR_HAS_VULKAN_BACKEND)
#        include "quant_tensor_vulkan.h"
#    endif
#    if defined(QUANT_TENSOR_HAS_CUDA_BACKEND)
#        include "quant_tensor_cuda.h"
#    endif
#    if defined(QUANT_TENSOR_HAS_TPU_BACKEND)
#        include "quant_tensor_tpu.h"
#    endif

#    include <cmath>
#    include <cstdio>
#    include <cstdlib>
#    include <cstring>
#    include <limits>
#    include <utility>

namespace quant {
namespace {

quant_tensor_type to_tensor_type(ArchElemType t) {
    switch (t) {
        case ArchElemType::F32:
            return QUANT_TENSOR_TYPE_F32;
        case ArchElemType::F16:
            return QUANT_TENSOR_TYPE_F16;
        case ArchElemType::BF16:
            return QUANT_TENSOR_TYPE_BF16;
        case ArchElemType::I32:
            return QUANT_TENSOR_TYPE_I32;
        case ArchElemType::Q8_0:
            return QUANT_TENSOR_TYPE_Q8_0;
        case ArchElemType::Q4_0:
            return QUANT_TENSOR_TYPE_Q4_0;
        case ArchElemType::Q4_K:
            return QUANT_TENSOR_TYPE_Q4_K;
        case ArchElemType::Q5_K:
            return QUANT_TENSOR_TYPE_Q5_K;
        case ArchElemType::Q6_K:
            return QUANT_TENSOR_TYPE_Q6_K;
        case ArchElemType::Q8_K:
            return QUANT_TENSOR_TYPE_Q8_K;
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
    // F32 conversions of F16/BF16 state inputs, kept alive until compute
    // (pending_copies may reference them after allocation).
    std::vector<std::vector<float>> owned_floats;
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
        int64_t head_dim_v = 0;  // 0 = same as head_dim
        int64_t n_head_kv = 0;
        int64_t n_tokens = 0;
        // Cache slot this capture writes (recorded-order ordinal for
        // plain kAttn nodes; shared-KV source ordinal when the node
        // carries an explicit kv_source_layer).
        int64_t cache_slot = -1;
    };
    std::vector<KvCapture> kv_captures;
    int64_t attn_cache_ordinal = 0;
    const FusionExecutorRunOptions * options = nullptr;
};

// Copy a strided F32 tensor out in ggml row-major (ne0-fastest) order.
// Contiguous tensors are read through the backend (device-safe); the direct
// host-pointer path is only valid for the CPU backend, whose buffers are
// host memory. Non-contiguous tensors on other backends fail loudly.
bool copy_tensor_f32_strided(const quant_tensor_tensor * t, std::vector<float> & out, bool host_accessible) {
    if (!t || t->type != QUANT_TENSOR_TYPE_F32) {
        return false;
    }
    if (quant_tensor_is_contiguous(t)) {
        out.resize(static_cast<size_t>(quant_tensor_nelements(t)));
        quant_tensor_backend_tensor_get(t, out.data(), 0, out.size() * sizeof(float));
        return true;
    }
    if (!host_accessible || !t->data) {
        return false;
    }
    const int64_t n0 = t->ne[0], n1 = t->ne[1], n2 = t->ne[2], n3 = t->ne[3];
    out.assign(static_cast<size_t>(n0 * n1 * n2 * n3), 0.0f);
    const char * base = static_cast<const char *>(t->data);
    for (int64_t i3 = 0; i3 < n3; ++i3) {
        for (int64_t i2 = 0; i2 < n2; ++i2) {
            for (int64_t i1 = 0; i1 < n1; ++i1) {
                const char * row = base + static_cast<size_t>(i3) * t->nb[3] + static_cast<size_t>(i2) * t->nb[2] +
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
    (void) node;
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
// (!masked || j <= i + (n_kv - n_q)) and, for window > 0 (causal only),
// j > i + (n_kv - n_q) - window. Visible cells hold 0, or the
// (key - query) distance when `relative` is set (ALiBi scaling reads
// relative key/query offsets from the mask). F16 bits 0x0000 = 0,
// 0xFC00 = -inf.
quant_tensor_tensor * make_causal_mask(ExecutorState & st,
                                       int64_t n_kv,
                                       int64_t n_q,
                                       bool masked = true,
                                       bool relative = false,
                                       int64_t window = 0,
                                       bool chunked = false) {
    const int64_t ne[4] = { n_kv, n_q, 1, 1 };
    auto * t = quant_tensor_new_tensor(st.ctx, QUANT_TENSOR_TYPE_F16, 4, ne);
    if (!t) {
        return nullptr;
    }
    std::vector<uint8_t> bytes(static_cast<size_t>(n_kv * n_q * 2), 0);
    for (int64_t i = 0; i < n_q; ++i) {
        const int64_t hi = i + (n_kv - n_q);               // last causal key
        const int64_t lo = window > 0 ? hi - window : -1;  // first allowed = lo + 1
        for (int64_t j = 0; j < n_kv; ++j) {
            const size_t off = static_cast<size_t>((j + i * n_kv) * 2);
            const bool chunk_blocked = masked && chunked && window > 0 && j < (hi / window) * window;
            const bool allowed =
                (!masked || j <= hi) && !(masked && window > 0 && !chunked && j <= lo) && !chunk_blocked;
            uint16_t bits = 0x0000;
            if (!allowed) {
                bits = 0xFC00;  // -inf
            } else if (relative) {
                bits = quant_tensor_fp32_to_fp16(static_cast<float>(j - hi));
            }
            bytes[off] = static_cast<uint8_t>(bits & 0xFF);
            bytes[off + 1] = static_cast<uint8_t>((bits >> 8) & 0xFF);
        }
    }
    st.owned_fills.emplace_back(t, std::move(bytes));
    return t;
}

}  // namespace

FusionExecutor::FusionExecutor() = default;

FusionExecutor::~FusionExecutor() {
    if (ctx_) {
        quant_tensor_free(static_cast<quant_tensor_context *>(ctx_));
    }
    if (sched_) {
        quant_tensor_backend_sched_free(static_cast<quant_tensor_backend_sched_t>(sched_));
        sched_ = nullptr;
    }
    for (void * b : sched_backends_) {
        if (b != nullptr) {
            quant_tensor_backend_free(static_cast<quant_tensor_backend_t>(b));
        }
    }
    sched_backends_.clear();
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
    if (!backend_initialized_ || backend_kind_ != options.backend) {
        if (sched_) {
            quant_tensor_backend_sched_free(static_cast<quant_tensor_backend_sched_t>(sched_));
            sched_ = nullptr;
        }
        for (void * b : sched_backends_) {
            if (b != nullptr) {
                quant_tensor_backend_free(static_cast<quant_tensor_backend_t>(b));
            }
        }
        sched_backends_.clear();
        if (backend_) {
            quant_tensor_backend_free(static_cast<quant_tensor_backend_t>(backend_));
            backend_ = nullptr;
        }
        backend_kind_ = options.backend;
        backend_initialized_ = true;
        if (options.backend == FusionExecutorBackend::Vulkan) {
#    if defined(QUANT_TENSOR_HAS_VULKAN_BACKEND)
            backend_ = quant_tensor_backend_vk_init(0);
            if (!backend_) {
                return fail("executor: vulkan backend init failed (no Vulkan device)");
            }
#    else
            return fail(
                "executor: vulkan backend requested but tensor-core Vulkan is not compiled in "
                "(QUANT_TENSOR_VULKAN=OFF)");
#    endif
        } else if (options.backend == FusionExecutorBackend::Cuda) {
#    if defined(QUANT_TENSOR_HAS_CUDA_BACKEND)
            {
                const int dev_count = quant_tensor_backend_cuda_get_device_count();
                if (dev_count <= 0) {
                    backend_initialized_ = false;
                    return fail("executor: cuda backend init failed (no CUDA device)");
                }
                int only_device = -1;
                if (const char * dev_env = std::getenv("FUSION_CUDA_DEVICE")) {
                    only_device = std::atoi(dev_env);
                    if (only_device < 0 || only_device >= dev_count) {
                        backend_initialized_ = false;
                        return fail(std::string("executor: FUSION_CUDA_DEVICE=") + dev_env +
                                    " out of range (devices=" + std::to_string(dev_count) + ")");
                    }
                }
                if (only_device >= 0 || dev_count == 1) {
                    backend_ = quant_tensor_backend_cuda_init(only_device >= 0 ? only_device : 0);
                    if (!backend_) {
                        backend_initialized_ = false;
                        return fail("executor: cuda backend init failed (no CUDA device)");
                    }
                } else {
                    // Multi-GPU: one backend per device + CPU fallback; the
                    // scheduler splits the graph across devices (splits copy
                    // tensors between devices as needed). FUSION_CUDA_DEVICE
                    // pins a single device instead of using all of them.
                    std::vector<quant_tensor_backend_t> bks;
                    bool failed = false;
                    for (int d = 0; d < dev_count && !failed; ++d) {
                        quant_tensor_backend_t b = quant_tensor_backend_cuda_init(d);
                        if (b == nullptr) {
                            failed = true;
                            backend_initialized_ = false;
                            for (quant_tensor_backend_t x : bks) {
                                quant_tensor_backend_free(x);
                            }
                            return fail("executor: cuda backend init failed for device " + std::to_string(d));
                        }
                        bks.push_back(b);
                    }
                    quant_tensor_backend_t cpu_b = quant_tensor_backend_cpu_init();
                    if (cpu_b == nullptr) {
                        backend_initialized_ = false;
                        for (quant_tensor_backend_t x : bks) {
                            quant_tensor_backend_free(x);
                        }
                        return fail("executor: cpu backend init failed (cuda sched fallback)");
                    }
                    bks.push_back(cpu_b);
                    sched_ = quant_tensor_backend_sched_new(bks.data(), nullptr, static_cast<int>(bks.size()),
                                                            QUANT_TENSOR_DEFAULT_GRAPH_SIZE, false, true);
                    if (sched_ == nullptr) {
                        backend_initialized_ = false;
                        for (quant_tensor_backend_t x : bks) {
                            quant_tensor_backend_free(x);
                        }
                        return fail("executor: cuda sched create failed (multi-device)");
                    }
                    for (quant_tensor_backend_t b : bks) {
                        sched_backends_.push_back(b);
                    }
                    backend_ = nullptr;  // owned via sched_backends_ on this path
                }
            }
#    else
            return fail(
                "executor: cuda backend requested but tensor-core CUDA is not compiled in (QUANT_TENSOR_CUDA=OFF)");
#    endif
        } else if (options.backend == FusionExecutorBackend::Tpu) {
#    if defined(QUANT_TENSOR_HAS_TPU_BACKEND)
            backend_ = quant_tensor_backend_tpu_init();
            if (!backend_) {
                return fail("executor: tpu backend init failed (no TPU device)");
            }
#    else
            return fail(
                "executor: tpu backend requested but tensor-core TPU is not compiled in (QUANT_TENSOR_TPU=OFF)");
#    endif
        } else {
            backend_ = quant_tensor_backend_cpu_init();
            if (!backend_) {
                return fail("executor: cpu backend init failed");
            }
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
    quant_tensor_init_params params{ static_cast<size_t>(estimate), nullptr, true };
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
            return fail("executor: op '" + std::string(fusion_op_name(node.op)) + "' at node " + std::to_string(ni) +
                        " has " + std::to_string(node.inputs.size()) +
                        " recorded inputs, shape/params do not match the tensor-core op");
        };
        switch (node.op) {
            case FusionOp::kInput:
            case FusionOp::kWeight:
                {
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
                            return fail("executor: state input '" + out.name + "' type mismatch at node " +
                                        std::to_string(ni));
                        }
                        if (state_src->n_elements() != out.n_elements()) {
                            return fail("executor: state input '" + out.name + "' element count mismatch");
                        }
                        resolved.n_elements = out.n_elements();
                        resolved.data = state_src->f32.empty() ? nullptr : state_src->f32.data();
                        resolved.idata = state_src->i32.empty() ? nullptr : state_src->i32.data();
                        if (!state_src->bytes.empty()) {
                            // Packed quantized state: bytes travel verbatim
                            // (caller map outlives the run, like f32 data).
                            resolved.data = reinterpret_cast<const float *>(state_src->bytes.data());
                        }
                        if ((out.type == ArchElemType::F16 || out.type == ArchElemType::BF16) &&
                            !state_src->h16.empty()) {
                            // Convert raw 16-bit state words to F32; the F16/
                            // BF16 branch below converts back losslessly for
                            // representable values.
                            std::vector<float> conv(state_src->h16.size());
                            if (out.type == ArchElemType::F16) {
                                quant_tensor_fp16_to_fp32_row(
                                    reinterpret_cast<const quant_tensor_fp16_t *>(state_src->h16.data()), conv.data(),
                                    static_cast<int64_t>(conv.size()));
                            } else {
                                quant_tensor_bf16_to_fp32_row(
                                    reinterpret_cast<const quant_tensor_bf16_t *>(state_src->h16.data()), conv.data(),
                                    static_cast<int64_t>(conv.size()));
                            }
                            st.owned_floats.push_back(std::move(conv));
                            resolved.data = st.owned_floats.back().data();
                        }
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
                        st.named_input_tensors.push_back({ out.name, out.type, result });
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
                        const void * bits = resolved.idata ? static_cast<const void *>(resolved.idata) :
                                                             static_cast<const void *>(resolved.data);
                        if (!bits) {
                            return fail("executor: input '" + out.name + "' has no I32 data");
                        }
                        st.pending_copies.emplace_back(result, bits);
                    } else if (out.type == ArchElemType::F16 || out.type == ArchElemType::BF16) {
                        // Raw 16-bit words (`hdata`) copy as-is; otherwise F32
                        // source converted element-wise to F16 / BF16 storage.
                        const int64_t n = out.n_elements();
                        std::vector<uint8_t> bytes(static_cast<size_t>(n) * 2, 0);
                        if (n > 0 && resolved.hdata) {
                            std::memcpy(bytes.data(), resolved.hdata, bytes.size());
                            st.owned_fills.emplace_back(result, std::move(bytes));
                            break;
                        }
                        if (!resolved.data) {
                            return fail("executor: input '" + out.name + "' has no F32 data for F16/BF16 conversion");
                        }
                        if (n > 0) {
                            if (out.type == ArchElemType::F16) {
                                std::vector<quant_tensor_fp16_t> tmp(static_cast<size_t>(n));
                                quant_tensor_fp32_to_fp16_row(resolved.data, tmp.data(), n);
                                std::memcpy(bytes.data(), tmp.data(), bytes.size());
                            } else {
                                std::vector<quant_tensor_bf16_t> tmp(static_cast<size_t>(n));
                                quant_tensor_fp32_to_bf16_row(resolved.data, tmp.data(), n);
                                std::memcpy(bytes.data(), tmp.data(), bytes.size());
                            }
                        }
                        st.owned_fills.emplace_back(result, std::move(bytes));
                    } else {
                        // Quantized types (Q8_0/Q4_0/Q4_K/Q5_K/Q6_K/Q8_K):
                        // `data` carries the packed block bytes; element
                        // count was checked above, byte count comes from the
                        // allocated tensor (pending_copies memcpy nbytes).
                        if (!resolved.data) {
                            return fail("executor: input '" + out.name + "' has no packed quantized data");
                        }
                        st.pending_copies.emplace_back(result, resolved.data);
                    }
                    break;
                }
            case FusionOp::kNewTensor:
                {
                    result = make_tensor(st, out);
                    st.zero_on_alloc.push_back(result);
                    break;
                }
            case FusionOp::kMulMat:
                {
                    auto * w = in(0);
                    auto * x = in(1);
                    if (ok)
                        result = quant_tensor_mul_mat(ctx, w, x);
                    break;
                }
            case FusionOp::kAdd:
                {
                    auto * a = in(0);
                    auto * b = in(1);
                    if (ok)
                        result = quant_tensor_add(ctx, a, b);
                    break;
                }
            case FusionOp::kSub:
                {
                    auto * a = in(0);
                    auto * b = in(1);
                    if (ok)
                        result = quant_tensor_sub(ctx, a, b);
                    break;
                }
            case FusionOp::kMul:
                {
                    auto * a = in(0);
                    auto * b = in(1);
                    if (ok)
                        result = quant_tensor_mul(ctx, a, b);
                    break;
                }
            case FusionOp::kDiv:
                {
                    auto * a = in(0);
                    auto * b = in(1);
                    if (ok)
                        result = quant_tensor_div(ctx, a, b);
                    break;
                }
            case FusionOp::kNeg:
                {
                    auto * a = in(0);
                    if (ok)
                        result = quant_tensor_neg(ctx, a);
                    break;
                }
            case FusionOp::kSqr:
                {
                    auto * a = in(0);
                    if (ok)
                        result = quant_tensor_sqr(ctx, a);
                    break;
                }
            case FusionOp::kSigmoid:
                {
                    auto * a = in(0);
                    if (ok)
                        result = quant_tensor_sigmoid(ctx, a);
                    break;
                }
            case FusionOp::kSilu:
                {
                    auto * a = in(0);
                    if (ok)
                        result = quant_tensor_silu(ctx, a);
                    break;
                }
            case FusionOp::kGelu:
                {
                    auto * a = in(0);
                    if (ok)
                        result = quant_tensor_gelu(ctx, a);
                    break;
                }
            case FusionOp::kGeluErf:
                {
                    auto * a = in(0);
                    if (ok)
                        result = quant_tensor_gelu_erf(ctx, a);
                    break;
                }
            case FusionOp::kArgsortTopK:
                {
                    auto * a = in(0);
                    const int64_t kk = node.iparams[0];
                    if (!ok || !a || kk <= 0) {
                        return bad_inputs();
                    }
                    result = quant_tensor_argsort_top_k(ctx, a, static_cast<int>(kk));
                    break;
                }
            case FusionOp::kXielu:
                {
                    auto * a = in(0);
                    if (ok) {
                        result = quant_tensor_xielu(ctx, a, node.fparams[0], node.fparams[1], node.fparams[2],
                                                    node.fparams[3]);
                    }
                    break;
                }
            case FusionOp::kSoftplus:
                {
                    auto * a = in(0);
                    if (ok)
                        result = quant_tensor_softplus(ctx, a);
                    break;
                }
            case FusionOp::kSqrt:
                {
                    auto * a = in(0);
                    if (ok)
                        result = quant_tensor_sqrt(ctx, a);
                    break;
                }
            case FusionOp::kTanh:
                {
                    auto * a = in(0);
                    if (ok)
                        result = quant_tensor_tanh(ctx, a);
                    break;
                }
            case FusionOp::kRelu:
                {
                    auto * a = in(0);
                    if (ok)
                        result = quant_tensor_relu(ctx, a);
                    break;
                }
            case FusionOp::kExp:
                {
                    auto * a = in(0);
                    if (ok)
                        result = quant_tensor_exp(ctx, a);
                    break;
                }
            case FusionOp::kScale:
                {
                    auto * a = in(0);
                    if (ok)
                        result = quant_tensor_scale(ctx, a, node.fparams[0]);
                    break;
                }
            case FusionOp::kScaleBias:
                {
                    auto * a = in(0);
                    if (ok)
                        result = quant_tensor_scale_bias(ctx, a, node.fparams[0], node.fparams[1]);
                    break;
                }
            case FusionOp::kStep:
                {
                    auto * a = in(0);
                    if (ok)
                        result = quant_tensor_step(ctx, a);
                    break;
                }
            case FusionOp::kFill:
                {
                    auto * a = in(0);
                    if (ok)
                        result = quant_tensor_fill(ctx, a, node.fparams[0]);
                    break;
                }
            case FusionOp::kPoolMax1d:
                {
                    auto * a = in(0);
                    if (ok)
                        result =
                            quant_tensor_pool_1d(ctx, a, QUANT_TENSOR_OP_POOL_MAX, static_cast<int>(node.iparams[0]),
                                                 static_cast<int>(node.iparams[1]), static_cast<int>(node.iparams[2]));
                    break;
                }
            case FusionOp::kClamp:
                {
                    auto * a = in(0);
                    if (ok)
                        result = quant_tensor_clamp(ctx, a, node.fparams[0], node.fparams[1]);
                    break;
                }
            case FusionOp::kRmsNorm:
                {
                    auto * a = in(0);
                    if (ok)
                        result = quant_tensor_rms_norm(ctx, a, node.fparams[0]);
                    break;
                }
            case FusionOp::kNorm:
                {
                    auto * a = in(0);
                    if (ok)
                        result = quant_tensor_norm(ctx, a, node.fparams[0]);
                    break;
                }
            case FusionOp::kL2Norm:
                {
                    auto * a = in(0);
                    if (ok)
                        result = quant_tensor_l2_norm(ctx, a, node.fparams[0]);
                    break;
                }
            case FusionOp::kSumRows:
                {
                    auto * a = in(0);
                    if (ok)
                        result = quant_tensor_sum_rows(ctx, a);
                    break;
                }
            case FusionOp::kSoftmax:
                {
                    auto * a = in(0);
                    if (ok)
                        result = quant_tensor_soft_max(ctx, a);
                    break;
                }
            case FusionOp::kGetRows:
                {
                    auto * a = in(0);
                    auto * b = in(1);
                    if (ok)
                        result = quant_tensor_get_rows(ctx, a, ensure_i32(ctx, b, ok));
                    break;
                }
            case FusionOp::kReshape:
                {
                    auto * a = in(0);
                    if (ok && a && !quant_tensor_is_contiguous(a)) {
                        // Strided views (e.g. fused BA split halves) must be
                        // materialized before tensor-core reshape asserts.
                        a = quant_tensor_cont(ctx, a);
                    }
                    if (ok) {
                        int nd = 4;
                        while (nd > 1 && out.ne[static_cast<size_t>(nd - 1)] == 1)
                            --nd;
                        if (nd == 1)
                            result = quant_tensor_reshape_1d(ctx, a, out.ne[0]);
                        else if (nd == 2) {
                            result = quant_tensor_reshape_2d(ctx, a, out.ne[0], out.ne[1]);
                        } else if (nd == 3)
                            result = quant_tensor_reshape_3d(ctx, a, out.ne[0], out.ne[1], out.ne[2]);
                        else
                            result = quant_tensor_reshape_4d(ctx, a, out.ne[0], out.ne[1], out.ne[2], out.ne[3]);
                    }
                    break;
                }
            case FusionOp::kView:
                {
                    auto * a = in(0);
                    if (ok) {
                        const int64_t off = node.iparams[0];
                        int nd = 4;
                        while (nd > 1 && out.ne[static_cast<size_t>(nd - 1)] == 1)
                            --nd;
                        if (nd == 1)
                            result = quant_tensor_view_1d(ctx, a, out.ne[0], static_cast<size_t>(off));
                        else if (nd == 2)
                            result = quant_tensor_view_2d(ctx, a, out.ne[0], out.ne[1], static_cast<size_t>(out.nb[1]),
                                                          static_cast<size_t>(off));
                        else if (nd == 3)
                            result = quant_tensor_view_3d(ctx, a, out.ne[0], out.ne[1], out.ne[2],
                                                          static_cast<size_t>(out.nb[1]),
                                                          static_cast<size_t>(out.nb[2]), static_cast<size_t>(off));
                        else
                            result =
                                quant_tensor_view_4d(ctx, a, out.ne[0], out.ne[1], out.ne[2], out.ne[3],
                                                     static_cast<size_t>(out.nb[1]), static_cast<size_t>(out.nb[2]),
                                                     static_cast<size_t>(out.nb[3]), static_cast<size_t>(off));
                    }
                    break;
                }
            case FusionOp::kTranspose:
                {
                    auto * a = in(0);
                    if (ok)
                        result = quant_tensor_transpose(ctx, a);
                    break;
                }
            case FusionOp::kPermute:
                {
                    auto * a = in(0);
                    if (ok)
                        result = quant_tensor_permute(
                            ctx, a, static_cast<int>(node.iparams[0]), static_cast<int>(node.iparams[1]),
                            static_cast<int>(node.iparams[2]), static_cast<int>(node.iparams[3]));
                    break;
                }
            case FusionOp::kCont:
                {
                    auto * a = in(0);
                    if (ok)
                        result = quant_tensor_cont(ctx, a);
                    break;
                }
            case FusionOp::kSwigluSplit:
                {
                    auto * gate = in(0);
                    auto * value = in(1);
                    if (ok)
                        result = quant_tensor_mul(ctx, quant_tensor_silu(ctx, gate), value);
                    break;
                }
            case FusionOp::kSwigluClamp:
                {
                    auto * gate = in(0);
                    auto * value = in(1);
                    if (ok)
                        result = quant_tensor_swiglu_clamp(ctx, gate, value, node.fparams[0]);
                    break;
                }
            case FusionOp::kLightningIndexer:
                {
                    // scores[j,t] = sum_h relu(q[:,h,t] . k[:,j]) * w[h,t]
                    // (+ additive mask when recorded). Decomposed into
                    // per-head matmul/relu/mul/add tensor-core ops.
                    auto * iq = in(0);
                    auto * ik = in(1);
                    auto * iw = in(2);
                    const FusionTensor & qd2 = input_desc(st, node, 0);
                    const FusionTensor & kd2 = input_desc(st, node, 1);
                    const FusionTensor & wd2 = input_desc(st, node, 2);
                    const int64_t idim = qd2.ne_dim(0);
                    const int64_t nhead_i = qd2.ne_dim(1);
                    const int64_t ntok_i = qd2.ne_dim(2);
                    const int64_t nkv_i = kd2.ne_dim(2);
                    if (!ok || !iq || !ik || !iw || idim <= 0 || nhead_i <= 0 || ntok_i <= 0 || nkv_i <= 0 ||
                        kd2.ne_dim(0) != idim || kd2.ne_dim(1) != 1 || wd2.ne_dim(0) != nhead_i ||
                        wd2.ne_dim(1) != ntok_i || qd2.type != ArchElemType::F32 || wd2.type != ArchElemType::F32 ||
                        qd2.ne_dim(3) != 1 || kd2.ne_dim(3) != 1) {
                        return bad_inputs();
                    }
                    if (ik->type != QUANT_TENSOR_TYPE_F32) {
                        ik = quant_tensor_cast(ctx, ik, QUANT_TENSOR_TYPE_F32);
                    }
                    auto * k2 = quant_tensor_view_2d(ctx, ik, idim, nkv_i,
                                                     static_cast<size_t>(input_desc(st, node, 1).nb_dim(2)), 0);
                    if (!k2) {
                        ok = false;
                        break;
                    }
                    quant_tensor_tensor * acc = nullptr;
                    for (int64_t h = 0; h < nhead_i && ok; ++h) {
                        auto * qh = quant_tensor_view_2d(ctx, iq, idim, ntok_i, static_cast<size_t>(qd2.nb_dim(2)),
                                                         static_cast<size_t>(h * qd2.nb_dim(1)));
                        auto * sh = qh ? quant_tensor_mul_mat(ctx, k2, qh) : nullptr;
                        sh = sh ? quant_tensor_relu(ctx, sh) : nullptr;
                        auto * wh = quant_tensor_view_2d(ctx, iw, 1, ntok_i, static_cast<size_t>(wd2.nb_dim(1)),
                                                         static_cast<size_t>(h * wd2.nb_dim(0)));
                        auto * weighted = (sh && wh) ? quant_tensor_mul(ctx, sh, wh) : nullptr;
                        if (!weighted) {
                            ok = false;
                            break;
                        }
                        acc = acc ? quant_tensor_add(ctx, acc, weighted) : weighted;
                    }
                    if (!ok || !acc) {
                        ok = false;
                        break;
                    }
                    if (node.inputs.size() >= 4) {
                        auto * mk = in(3);
                        const FusionTensor & md = input_desc(st, node, 3);
                        if (!mk || md.ne_dim(0) != nkv_i || md.ne_dim(1) != ntok_i) {
                            return bad_inputs();
                        }
                        if (mk->type != QUANT_TENSOR_TYPE_F32) {
                            mk = quant_tensor_cast(ctx, mk, QUANT_TENSOR_TYPE_F32);
                        }
                        acc = mk ? quant_tensor_add(ctx, acc, mk) : nullptr;
                        if (!acc) {
                            ok = false;
                            break;
                        }
                    }
                    result = acc;
                    break;
                }
            case FusionOp::kHadamardRot:
                {
                    auto * a = in(0);
                    const FusionTensor & ad = input_desc(st, node, 0);
                    const int64_t n = ad.ne_dim(0);
                    if (!ok || !a || n <= 0 || (n & (n - 1)) != 0) {
                        return bad_inputs();
                    }
                    if (a->type != QUANT_TENSOR_TYPE_F32) {
                        a = quant_tensor_cast(ctx, a, QUANT_TENSOR_TYPE_F32);
                    }
                    const int64_t mne[4] = { n, n, 1, 1 };
                    auto * mat = quant_tensor_new_tensor(ctx, QUANT_TENSOR_TYPE_F32, 4, mne);
                    if (!mat) {
                        ok = false;
                        break;
                    }
                    std::vector<float> vals(static_cast<size_t>(n * n), 0.0f);
                    vals[0] = 1.0f / std::sqrt(static_cast<float>(n));
                    for (int64_t s = 1; s < n; s *= 2) {
                        for (int64_t i = 0; i < s; ++i) {
                            for (int64_t j = 0; j < s; ++j) {
                                const float v = vals[static_cast<size_t>(i * n + j)];
                                vals[static_cast<size_t>((i + s) * n + j)] = v;
                                vals[static_cast<size_t>(i * n + (j + s))] = v;
                                vals[static_cast<size_t>((i + s) * n + (j + s))] = -v;
                            }
                        }
                    }
                    std::vector<uint8_t> mbytes(vals.size() * sizeof(float));
                    std::memcpy(mbytes.data(), vals.data(), mbytes.size());
                    st.owned_fills.emplace_back(mat, std::move(mbytes));
                    result = quant_tensor_mul_mat(ctx, mat, a);
                    break;
                }
            case FusionOp::kTopK:
                {
                    auto * scores = in(0);
                    const FusionTensor & sd2 = input_desc(st, node, 0);
                    const int64_t kk = node.iparams[0];
                    if (!ok || !scores || kk <= 0 || kk > sd2.ne_dim(0)) {
                        return bad_inputs();
                    }
                    if (node.iparams[1] != 0) {
                        // Causal selection: mask future keys to -inf first.
                        auto * cmask = make_causal_mask(st, sd2.ne_dim(0), sd2.ne_dim(1), true);
                        if (!cmask) {
                            ok = false;
                            break;
                        }
                        auto * cmask_f = quant_tensor_cast(ctx, cmask, QUANT_TENSOR_TYPE_F32);
                        scores = cmask_f ? quant_tensor_add(ctx, scores, cmask_f) : nullptr;
                        if (!scores) {
                            ok = false;
                            break;
                        }
                    }
                    result = quant_tensor_top_k(ctx, scores, static_cast<int>(kk));
                    break;
                }
            case FusionOp::kCpy:
                {
                    auto * src = in(0);
                    auto * dst = in(1);
                    if (dst) {
                        st.write_destinations.push_back(dst);
                    }
                    if (ok)
                        result = quant_tensor_cpy(ctx, src, dst);
                    break;
                }
            case FusionOp::kConcat:
                {
                    auto * a = in(0);
                    auto * b = in(1);
                    const int64_t dim = node.iparams[0];
                    if (dim < 0 || dim > 3) {
                        return fail("executor: concat dim out of range at node " + std::to_string(ni));
                    }
                    if (ok)
                        result = quant_tensor_concat(ctx, a, b, static_cast<int>(dim));
                    break;
                }
            case FusionOp::kRepeat:
                {
                    auto * a = in(0);
                    auto * b = in(1);
                    const FusionTensor & ad = input_desc(st, node, 0);
                    const FusionTensor & bd = input_desc(st, node, 1);
                    for (int d = 0; d < 4; ++d) {
                        if (ad.ne_dim(d) <= 0 || bd.ne_dim(d) % ad.ne_dim(d) != 0) {
                            return bad_inputs();
                        }
                    }
                    if (ok)
                        result = quant_tensor_repeat(ctx, a, b);
                    break;
                }
            case FusionOp::kPadExt:
                {
                    auto * a = in(0);
                    for (int d = 0; d < 8; ++d) {
                        if (node.iparams[static_cast<size_t>(d)] < 0) {
                            return fail("executor: pad_ext negative pad at node " + std::to_string(ni));
                        }
                    }
                    if (ok) {
                        result = quant_tensor_pad_ext(
                            ctx, a, static_cast<int>(node.iparams[0]), static_cast<int>(node.iparams[1]),
                            static_cast<int>(node.iparams[2]), static_cast<int>(node.iparams[3]),
                            static_cast<int>(node.iparams[4]), static_cast<int>(node.iparams[5]),
                            static_cast<int>(node.iparams[6]), static_cast<int>(node.iparams[7]));
                    }
                    break;
                }
            case FusionOp::kRope:
                {
                    auto * a = in(0);
                    auto * pos = in(1);
                    const FusionTensor & ad = input_desc(st, node, 0);
                    const FusionTensor & pd = input_desc(st, node, 1);
                    const int64_t n_dims = node.iparams[0];
                    const int64_t mode = node.iparams[1];
                    const int64_t scaling = node.iparams[2];     // recorded rope_scaling_type_train
                    const int64_t n_ctx_orig = node.iparams[3];  // recorded original context
                    (void) scaling;  // scaling itself travels through recorded floats + freq factors
                    const bool mrope = mode == QUANT_TENSOR_ROPE_TYPE_MROPE || mode == QUANT_TENSOR_ROPE_TYPE_VISION ||
                                       mode == QUANT_TENSOR_ROPE_TYPE_IMROPE;
                    if (mode != QUANT_TENSOR_ROPE_TYPE_NORMAL && mode != QUANT_TENSOR_ROPE_TYPE_NEOX && !mrope) {
                        return fail("executor: rope mode " + std::to_string(mode) + " at node " + std::to_string(ni) +
                                    " unsupported");
                    }
                    if (n_dims == 0) {
                        result = a;  // upstream build_rope early-returns cur
                        break;
                    }
                    if (n_dims < 0 || n_dims > ad.ne_dim(0) || (n_dims % 2) != 0) {
                        return bad_inputs();
                    }
                    if (mrope && (n_dims % 4) != 0) {
                        return bad_inputs();
                    }
                    // Positions: one per token; MROPE/IMROPE/VISION carry four
                    // per-token sections (t/h/w/e), each n_tokens int32 values.
                    const int64_t n_pos_per_tok = mrope ? 4 : 1;
                    if (pd.n_elements() < ad.ne_dim(2) * n_pos_per_tok) {
                        return bad_inputs();
                    }
                    // Optional per-dimension frequency factors (input slot 2).
                    quant_tensor_tensor * freq_factors = nullptr;
                    if (node.inputs.size() >= 3) {
                        freq_factors = in(2);
                    }
                    if (ok) {
                        const float freq_base = node.fparams[0] > 0.0f ? node.fparams[0] : 10000.0f;
                        // Recorded scaling floats with documented defaults for
                        // pre-extension nodes (all-zero fparams_ext).
                        const float recorded_scale = node.fparams_ext[0];
                        const float freq_scale = recorded_scale != 0.0f ? recorded_scale : 1.0f;
                        float ext_factor = node.fparams_ext[1];  // -1 = auto; 0 = off
                        if (ext_factor < 0.0f) {
                            // Auto: enable the YaRN correction ramp at full
                            // strength when the caller did not pin it. An
                            // explicitly recorded 0 keeps corrections off.
                            ext_factor = 1.0f;
                        }
                        const float recorded_attn = node.fparams_ext[2];
                        const float attn_factor = recorded_attn != 0.0f ? recorded_attn : 1.0f;
                        const float beta_fast = node.fparams_ext[3];
                        const float beta_slow = node.fparams_ext[4];
                        quant_tensor_tensor * i32_pos = ensure_i32(ctx, pos, ok);
                        if (!ok || !i32_pos) {
                            return bad_inputs();
                        }
                        if (mrope) {
                            int sections[4] = { 0, 0, 0, 0 };
                            for (int s = 0; s < 4; ++s) {
                                sections[s] = static_cast<int>(node.iparams[4 + s]);
                            }
                            if (sections[0] <= 0 && sections[1] <= 0 && sections[2] <= 0) {
                                return fail("executor: mrope/vision rope at node " + std::to_string(ni) +
                                            " has no recorded sections");
                            }
                            result = quant_tensor_rope_multi(
                                ctx, a, i32_pos, freq_factors, static_cast<int>(n_dims), sections,
                                static_cast<int>(mode), static_cast<int>(n_ctx_orig > 0 ? n_ctx_orig : 0), freq_base,
                                freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
                        } else {
                            result = quant_tensor_rope_ext(ctx, a, i32_pos, freq_factors, static_cast<int>(n_dims),
                                                           static_cast<int>(mode),
                                                           static_cast<int>(n_ctx_orig > 0 ? n_ctx_orig : 0), freq_base,
                                                           freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
                        }
                    }
                    break;
                }
            case FusionOp::kAttn:
            case FusionOp::kAttnNoCache:
                {
                    auto * q = in(0);
                    auto * k = in(1);
                    auto * v = in(2);
                    const FusionTensor & qd = input_desc(st, node, 0);
                    const FusionTensor & kd = input_desc(st, node, 1);
                    const FusionTensor & vd = input_desc(st, node, 2);
                    const float scale = node.fparams[0];
                    // Optional sliding window (0 = no window): query i attends keys
                    // j with i + (n_kv - n_q) - window < j <= i + (n_kv - n_q).
                    const int64_t window = node.iparams[0];
                    // Chunked sliding window: query attends only keys at/after
                    // its own chunk start (kpos >= floor(qpos/window)*window).
                    const bool chunked = node.iparams[3] != 0;
                    if (chunked && window <= 0) {
                        return bad_inputs();
                    }
                    // Attention logit soft-capping (0 = none) and ALiBi max bias (0 = none).
                    const float logit_softcap = node.fparams[1];
                    const float max_bias = node.fparams[2];
                    if (window < 0 || !std::isfinite(logit_softcap) || logit_softcap < 0.0f ||
                        !std::isfinite(max_bias) || max_bias < 0.0f) {
                        return bad_inputs();
                    }
                    // Per-graph cparams override wins over the file-level model
                    // hyperparameter (see FusionArchCparams::causal_attn).
                    const bool causal = graph.cparams().causal_attn >= 0 ? graph.cparams().causal_attn != 0 :
                                                                           graph.model().hparams().causal_attn;
                    // Shared-KV read marker on this node (see ordinal block
                    // below): Q-only node whose builder pinned a source
                    // cache ordinal in iparams[5].
                    const bool shared_marker = node.op == FusionOp::kAttnNoCache && node.iparams[5] >= 0 &&
                                               !node.inputs.empty() && node.inputs.size() >= 2 && node.inputs[1] < 0;
                    if (!shared_marker &&
                        (qd.ne_dim(3) != 1 || kd.ne_dim(3) != 1 || vd.ne_dim(3) != 1 || qd.ne_dim(0) != kd.ne_dim(0) ||
                         kd.ne_dim(1) != vd.ne_dim(1) || kd.ne_dim(2) != vd.ne_dim(2) || qd.ne_dim(1) <= 0 ||
                         (qd.ne_dim(1) % kd.ne_dim(1)) != 0 || !std::isfinite(scale))) {
                        return bad_inputs();
                    }
                    if (shared_marker &&
                        (qd.ne_dim(3) != 1 || qd.ne_dim(0) <= 0 || qd.ne_dim(1) <= 0 || !std::isfinite(scale))) {
                        return bad_inputs();
                    }
                    // KV-cache threading (kAttn nodes only, recorded order):
                    // prepend the caller's past K/V rows to this run's rows.
                    // The causal mask below then spans past+current keys, and
                    // with one query token every past key is visible.
                    // Shared-KV layers (Gemma4/Gemma3n): a Q-only node
                    // records its source cache ordinal in iparams[5]; it
                    // reads that slot's past rows and never writes. Older
                    // nodes carry iparams[5] == 0 with no Q-only marker:
                    // only kAttnNoCache nodes with absent K/V inputs are
                    // treated as shared reads, and slot 0 is then the
                    // source only when a kv_rows-free graph also records
                    // the marker via extras (iparams[5] > 0 or an explicit
                    // -1 sentinel is impossible, so kAttnNoCache + absent
                    // K/V + iparams[5] >= 0 with a present Q is the gate,
                    // narrowed below to nodes whose iparams[5] was set by
                    // build_attn's kv_source_layer parameter: builders pass
                    // -1 for plain nodes, >= 0 for shared reads).
                    const int64_t kv_source_layer = node.iparams[5];
                    const bool shared_kv_read = shared_marker;
                    const bool kv_threaded = (node.op == FusionOp::kAttn || shared_kv_read) &&
                                             (options.kv_in != nullptr || options.kv_out != nullptr);
                    const int64_t cache_ordinal =
                        shared_kv_read ? kv_source_layer : (kv_threaded ? st.attn_cache_ordinal : -1);
                    if (node.op == FusionOp::kAttn) {
                        ++st.attn_cache_ordinal;
                    }
                    // Expected current-run K/V dims: recorded K/V for own-KV
                    // nodes; Q-derived dims for shared reads (head_dim from
                    // Q, kv heads divide the query heads — validated
                    // against the cached slot below).
                    int64_t cur_k_hdim = kd.ne_dim(0);
                    int64_t cur_v_hdim = vd.ne_dim(0);
                    int64_t cur_hkv = kd.ne_dim(1);
                    int64_t n_kv_tokens = kd.ne_dim(2);
                    const FusionKvLayerState * past = nullptr;
                    if (kv_threaded && options.kv_in && cache_ordinal < static_cast<int64_t>(options.kv_in->size())) {
                        past = &(*options.kv_in)[static_cast<size_t>(cache_ordinal)];
                    }
                    if (shared_kv_read) {
                        // No current K/V: the cache slot is the whole KV
                        // store. Require a populated slot (a shared read
                        // with an empty cache is a programming error the
                        // caller must surface, not silently zero-attend).
                        if (!past || past->n_tokens <= 0) {
                            return fail("executor: shared-kv read at node " + std::to_string(ni) +
                                        " has no cached K/V in slot " + std::to_string(cache_ordinal));
                        }
                        cur_k_hdim = past->head_dim;
                        cur_v_hdim = past->head_dim_v != 0 ? past->head_dim_v : past->head_dim;
                        cur_hkv = past->n_head_kv;
                        if (past->head_dim != qd.ne_dim(0) || past->n_head_kv <= 0 ||
                            (qd.ne_dim(1) % past->n_head_kv) != 0) {
                            return fail("executor: shared-kv read at node " + std::to_string(ni) +
                                        " cache head dims disagree with Q");
                        }
                        n_kv_tokens = past->n_tokens;
                    } else if (kv_threaded && past && past->n_tokens > 0) {
                        const int64_t past_hdv = past->head_dim_v != 0 ? past->head_dim_v : past->head_dim;
                        const int64_t past_elems = past->head_dim * past->n_head_kv * past->n_tokens;
                        const int64_t past_elems_v = past->eff_head_dim_v() * past->n_head_kv * past->n_tokens;
                        past_hdv * past->n_head_kv * past->n_tokens;
                        if (past->head_dim != kd.ne_dim(0) || past->n_head_kv != kd.ne_dim(1) ||
                            past->eff_head_dim_v() != vd.ne_dim(0) ||
                            past->k.size() != static_cast<size_t>(past_elems) ||
                            past->v.size() != static_cast<size_t>(past_elems_v)) {
                            return fail("executor: kv-cache layer " + std::to_string(cache_ordinal) + " at node " +
                                        std::to_string(ni) +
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

                    // ---- attention extras (additive IR; zeros keep legacy plain attention) ----
                    const int64_t n_head = qd.ne_dim(1);
                    const int64_t n_head_kv = shared_kv_read ? cur_hkv : kd.ne_dim(1);
                    const int64_t head_dim = qd.ne_dim(0);
                    const int64_t n_q = qd.ne_dim(2);
                    const int64_t n_kv = n_kv_tokens;
                    const int64_t n_kv_past = n_kv - n_q;
                    // Optional per-head sink logits ([n_head] F32) appended
                    // first among extra inputs; per-head additive
                    // key/query bias appended after sinks. iparams layout:
                    // [0]=window, [1]=has_sinks, [2]=has_bias; size fallback
                    // keeps older nodes.
                    const bool extras_recorded = node.iparams[1] != 0 || node.iparams[2] != 0 || node.iparams[4] != 0;
                    bool has_sinks = extras_recorded ? node.iparams[1] != 0 : node.inputs.size() >= 4;
                    bool has_bias = extras_recorded ? node.iparams[2] != 0 : false;
                    const bool has_kv_rows = extras_recorded && node.iparams[4] != 0;
                    size_t sinks_slot = 3;
                    size_t bias_slot = has_sinks ? 4 : 3;
                    // A bias-without-sinks node recorded only iparams[2].
                    if (has_bias && !has_sinks && node.inputs.size() >= 4)
                        bias_slot = 3;
                    const size_t rows_slot = 3 + (has_sinks ? 1 : 0) + (has_bias ? 1 : 0);
                    quant_tensor_tensor * rows_t = nullptr;
                    int64_t rows_k = 0;
                    if (has_kv_rows) {
                        if (window > 0 || chunked || max_bias > 0.0f) {
                            return fail(
                                "executor: kv_rows with window/chunked/ALiBi needs a "
                                "per-row mask (unsupported) at node " +
                                std::to_string(ni));
                        }
                        rows_t = in(static_cast<int>(rows_slot));
                        const FusionTensor & rd = input_desc(st, node, rows_slot);
                        rows_k = rd.ne_dim(0);
                        if (!ok || !rows_t || rd.type != ArchElemType::I32 || rd.ne_dim(1) != n_q ||
                            rd.ne_dim(0) <= 0 || rd.ne_dim(0) > n_kv) {
                            return fail("executor: kv_rows at node " + std::to_string(ni) +
                                        " must be I32 [k<=n_kv, n_q]");
                        }
                    }

                    quant_tensor_tensor * sinks_t = nullptr;
                    if (has_sinks) {
                        sinks_t = in(static_cast<int>(sinks_slot));
                        const FusionTensor & sd = input_desc(st, node, sinks_slot);
                        if (!ok || !sinks_t || sd.n_elements() != n_head || sd.type != ArchElemType::F32) {
                            return fail("executor: attn sinks at node " + std::to_string(ni) +
                                        " must be F32 with one logit per query head");
                        }
                    }
                    quant_tensor_tensor * bias_t = nullptr;
                    bool bias_per_head = false;
                    bool bias_shared = false;
                    if (has_bias) {
                        bias_t = in(static_cast<int>(bias_slot));
                        const FusionTensor & bd = input_desc(st, node, bias_slot);
                        if (!ok || !bias_t || bd.type != ArchElemType::F32) {
                            return fail("executor: attn bias at node " + std::to_string(ni) + " must be F32");
                        }
                        const int64_t per_qk = n_kv * n_q;
                        bias_shared = bd.n_elements() == per_qk;
                        bias_per_head = bd.n_elements() == per_qk * n_head;
                        if (!bias_shared && !bias_per_head) {
                            return fail("executor: attn bias at node " + std::to_string(ni) +
                                        " shape must be [n_kv,n_q] or [n_kv,n_q,n_head] F32");
                        }
                    }

                    if (!node.attn_slopes.empty() && static_cast<int64_t>(node.attn_slopes.size()) != n_head) {
                        return fail("executor: attn slopes at node " + std::to_string(ni) +
                                    " must have one value per query head");
                    }

                    // tensor-core flash-attn asserts head_dim % 4 == 0; when
                    // that fails (or a per-head/explicit-bias variant needs
                    // it), take a numerically explicit per-head decomposition
                    // instead of failing. Semantic match: kq = scale*(k.q),
                    // optional cap*tanh(kq/cap) softcap, + causal mask +
                    // ALiBi(slope * (key - query)) + explicit bias, softmax,
                    // per-head sink denominator, then kqv; result concatenated
                    // per head. KV is NOT quantized to F16 on this path.
                    const bool need_manual = (head_dim % 4) != 0 || has_bias || !node.attn_slopes.empty();
                    if (need_manual && has_kv_rows) {
                        return fail(
                            "executor: kv_rows sparse attention needs the flash path "
                            "(head_dim % 4 == 0, no bias/slopes) at node " +
                            std::to_string(ni));
                    }

                    if (kv_threaded && options.kv_out && !shared_kv_read) {
                        st.kv_captures.push_back(
                            { k, v, kd.ne_dim(0), vd.ne_dim(0), kd.ne_dim(1), kd.ne_dim(2), cache_ordinal });
                    }
                    if (ok) {
                        quant_tensor_tensor * k_all = k;
                        quant_tensor_tensor * v_all = v;
                        if (shared_kv_read) {
                            // Materialize the cached slot as the current
                            // K/V tensors (no current rows to prepend).
                            const int64_t pne[4] = { past->head_dim, past->n_head_kv, past->n_tokens, 1 };
                            const int64_t pne_v[4] = { past->eff_head_dim_v(), past->n_head_kv, past->n_tokens, 1 };
                            auto * past_k = quant_tensor_new_tensor(ctx, QUANT_TENSOR_TYPE_F32, 4, pne);
                            auto * past_v = quant_tensor_new_tensor(ctx, QUANT_TENSOR_TYPE_F32, 4, pne_v);
                            if (past_k && !past->k.empty()) {
                                st.pending_copies.emplace_back(past_k, past->k.data());
                            }
                            if (past_v && !past->v.empty()) {
                                st.pending_copies.emplace_back(past_v, past->v.data());
                            }
                            k_all = past_k;
                            v_all = past_v;
                            if (!k_all || !v_all) {
                                ok = false;
                                break;
                            }
                        } else if (past && past->n_tokens > 0) {
                            const int64_t pne[4] = { past->head_dim, past->n_head_kv, past->n_tokens, 1 };
                            const int64_t pne_v[4] = { (past->head_dim_v != 0 ? past->head_dim_v : past->head_dim),
                                                       past->n_head_kv, past->n_tokens, 1 };
                            auto * past_k = quant_tensor_new_tensor(ctx, QUANT_TENSOR_TYPE_F32, 4, pne);
                            auto * past_v = quant_tensor_new_tensor(ctx, QUANT_TENSOR_TYPE_F32, 4, pne_v);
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
                        if (!qp || !kp || !vp) {
                            ok = false;
                            break;
                        }
                        // Per-token attention temperature scaling of Q
                        // (recorded in fparams_ext[2..5] by build_attn).
                        {
                            const float temp_scale = node.fparams_ext[2];
                            if (temp_scale != 0.0f) {
                                const float temp_offset = node.fparams_ext[3];
                                const float floor_scale = node.fparams_ext[4];
                                const bool temp_pow = node.fparams_ext[5] != 0.0f;
                                if (!std::isfinite(temp_scale) || !std::isfinite(temp_offset) ||
                                    !std::isfinite(floor_scale) || floor_scale <= 0.0f) {
                                    return bad_inputs();
                                }
                                if (qp->type != QUANT_TENSOR_TYPE_F32) {
                                    return fail("executor: attn temperature scaling needs F32 Q at node " +
                                                std::to_string(ni));
                                }
                                const int64_t sne[4] = { 1, n_q, 1, 1 };
                                auto * scale_t = quant_tensor_new_tensor(ctx, QUANT_TENSOR_TYPE_F32, 4, sne);
                                if (!scale_t) {
                                    ok = false;
                                    break;
                                }
                                std::vector<float> svals(static_cast<size_t>(n_q), 1.0f);
                                for (int64_t i = 0; i < n_q; ++i) {
                                    const double pos = static_cast<double>(i + n_kv_past);
                                    const double rel = (pos + temp_offset) / static_cast<double>(floor_scale);
                                    svals[static_cast<size_t>(i)] =
                                        temp_pow ?
                                            static_cast<float>(std::exp(temp_scale * std::log1p(rel))) :
                                            static_cast<float>(std::log(std::floor(rel) + 1.0) * temp_scale + 1.0);
                                }
                                std::vector<uint8_t> sbytes(svals.size() * sizeof(float));
                                std::memcpy(sbytes.data(), svals.data(), sbytes.size());
                                st.owned_fills.emplace_back(scale_t, std::move(sbytes));
                                qp = quant_tensor_mul(ctx, qp, scale_t);
                                if (!qp) {
                                    ok = false;
                                    break;
                                }
                            }
                        }

                        if (need_manual) {
                            // Fully explicit per-head attention. qp [D,T,H];
                            // kp/vp [D,n_kv,H_kv]; make contiguous for slicing.
                            auto * qp_c = quant_tensor_cont(ctx, qp);
                            auto * kp_c = quant_tensor_cont(ctx, kp);
                            auto * vp_c = quant_tensor_cont(ctx, vp);
                            const int64_t group = n_head / n_head_kv;
                            const float cap = logit_softcap;
                            const float eff_scale = (cap != 0.0f) ? scale / cap : scale;

                            // tensor-core ALiBi slope table (m0/m1 formula),
                            // matching flash-attn's per-head slopes.
                            auto tc_alibi_slope = [&](int64_t h) -> float {
                                const uint32_t n_head_u = static_cast<uint32_t>(n_head);
                                const uint32_t n_head_log2 =
                                    1u << static_cast<uint32_t>(std::floor(std::log2(static_cast<float>(n_head_u))));
                                const float m0 = std::pow(2.0f, -(max_bias) / static_cast<float>(n_head_log2));
                                const float m1 = std::pow(2.0f, -(max_bias / 2.0f) / static_cast<float>(n_head_log2));
                                const uint32_t hu = static_cast<uint32_t>(h);
                                if (max_bias <= 0.0f)
                                    return 1.0f;
                                return hu < n_head_log2 ? std::pow(m0, static_cast<float>(hu + 1)) :
                                                          std::pow(m1, static_cast<float>(2 * (hu - n_head_log2) + 1));
                            };

                            quant_tensor_tensor * acc3 = nullptr;
                            for (int64_t h = 0; h < n_head; ++h) {
                                const int64_t kvh = h / group;
                                auto * qh =
                                    quant_tensor_view_2d(ctx, qp_c, head_dim, n_q, static_cast<size_t>(qp_c->nb[1]),
                                                         static_cast<size_t>(h * qp_c->nb[2]));
                                auto * kh =
                                    quant_tensor_view_2d(ctx, kp_c, head_dim, n_kv, static_cast<size_t>(kp_c->nb[1]),
                                                         static_cast<size_t>(kvh * kp_c->nb[2]));
                                auto * vh = quant_tensor_view_2d(ctx, vp_c, shared_kv_read ? cur_v_hdim : vd.ne_dim(0),
                                                                 n_kv, static_cast<size_t>(vp_c->nb[1]),
                                                                 static_cast<size_t>(kvh * vp_c->nb[2]));

                                // combined additive per-head mask [n_kv,n_q]:
                                // causal + ALiBi(max_bias) + recorded slopes.
                                const int64_t mne[4] = { n_kv, n_q, 1, 1 };
                                auto * mgen = quant_tensor_new_tensor(ctx, QUANT_TENSOR_TYPE_F32, 4, mne);
                                if (!mgen) {
                                    ok = false;
                                    break;
                                }
                                std::vector<float> mvals(static_cast<size_t>(n_kv * n_q), 0.0f);
                                const float tc_slope = tc_alibi_slope(h);
                                const float custom_slope =
                                    (!node.attn_slopes.empty() && static_cast<size_t>(h) < node.attn_slopes.size()) ?
                                        node.attn_slopes[static_cast<size_t>(h)] :
                                        0.0f;
                                for (int64_t i = 0; i < n_q; ++i) {
                                    const int64_t query_abs = i + n_kv_past;
                                    for (int64_t key = 0; key < n_kv; ++key) {
                                        const bool chunk_blocked =
                                            causal && chunked && window > 0 && key < (query_abs / window) * window;
                                        const bool allowed =
                                            (!causal || key <= query_abs) &&
                                            !(causal && window > 0 && !chunked && key <= query_abs - window) &&
                                            !chunk_blocked;
                                        float val = -std::numeric_limits<float>::infinity();
                                        if (allowed) {
                                            val = 0.0f;
                                            const float rel = static_cast<float>(key - query_abs);
                                            if (max_bias > 0.0f)
                                                val += tc_slope * rel;
                                            if (custom_slope != 0.0f)
                                                val += custom_slope * rel;
                                        }
                                        mvals[static_cast<size_t>(key + i * n_kv)] = val;
                                    }
                                }
                                {
                                    std::vector<uint8_t> bytes(mvals.size() * sizeof(float));
                                    std::memcpy(bytes.data(), mvals.data(), bytes.size());
                                    st.owned_fills.emplace_back(mgen, std::move(bytes));
                                }

                                // kq = scale * (k^T q); optional softcap.
                                auto * kq3 = quant_tensor_mul_mat(ctx, kh, qh);  // [n_kv, n_q, 1]
                                auto * kq = kq3 ? quant_tensor_reshape_2d(ctx, kq3, n_kv, n_q) : nullptr;
                                if (!kq) {
                                    ok = false;
                                    break;
                                }
                                kq = quant_tensor_scale(ctx, kq, eff_scale);
                                if (cap != 0.0f) {
                                    kq = quant_tensor_scale(ctx, quant_tensor_tanh(ctx, kq), cap);
                                }
                                kq = quant_tensor_add(ctx, kq, mgen);
                                // explicit per-head or shared additive bias
                                // (added after scaling, before softmax).
                                if (bias_t) {
                                    quant_tensor_tensor * bias_h = bias_t;
                                    if (bias_per_head) {
                                        bias_h = quant_tensor_view_2d(ctx, bias_t, n_kv, n_q,
                                                                      static_cast<size_t>(bias_t->nb[1]),
                                                                      static_cast<size_t>(h * bias_t->nb[2]));
                                    } else {
                                        bias_h = quant_tensor_view_2d(ctx, bias_t, n_kv, n_q,
                                                                      static_cast<size_t>(bias_t->nb[1]), 0);
                                    }
                                    kq = quant_tensor_add(ctx, kq, bias_h);
                                }
                                auto * kq_sm = quant_tensor_soft_max(ctx, kq);
                                if (sinks_t) {
                                    auto * sink_h =
                                        quant_tensor_view_1d(ctx, sinks_t, 1, static_cast<size_t>(h * sinks_t->nb[0]));
                                    quant_tensor_soft_max_add_sinks(kq_sm, sink_h);
                                }
                                // kqv = v * kq_sm; contiguous v^T [n_kv, D].
                                auto * vh_t = quant_tensor_cont(ctx, quant_tensor_transpose(ctx, vh));  // [n_kv, D]
                                auto * kqv = quant_tensor_mul_mat(ctx, vh_t, kq_sm);                    // [D, n_q]
                                auto * piece = kqv ? quant_tensor_reshape_3d(
                                                         ctx, kqv, shared_kv_read ? cur_v_hdim : vd.ne_dim(0), 1, n_q) :
                                                     nullptr;
                                if (!piece) {
                                    ok = false;
                                    break;
                                }
                                acc3 = acc3 ? quant_tensor_concat(ctx, acc3, piece, 1) : piece;
                            }
                            if (!ok || !acc3) {
                                ok = false;
                                break;
                            }
                            result = quant_tensor_reshape_2d(ctx, acc3, out.ne_dim(0), out.ne_dim(1));
                        } else {
                            // Flash-attention path (head_dim % 4 == 0, no
                            // per-head/explicit-bias extras): tensor-core
                            // flash_attn_ext with ALiBi max_bias + logit
                            // softcap + per-head sinks recorded in the IR.
                            if (kp->type != QUANT_TENSOR_TYPE_F16) {
                                kp = quant_tensor_cast(ctx, kp, QUANT_TENSOR_TYPE_F16);
                            }
                            if (vp->type != QUANT_TENSOR_TYPE_F16) {
                                vp = quant_tensor_cast(ctx, vp, QUANT_TENSOR_TYPE_F16);
                            }
                            quant_tensor_tensor * mask = nullptr;
                            // With a single query token every key is allowed
                            // (the common decode case): an all-zero mask is
                            // equivalent to no mask, so skip building one.
                            const bool need_mask =
                                !has_kv_rows && (max_bias > 0.0f ||
                                                 (causal && (n_q > 1 || (window > 0 && (chunked || n_kv > window)))));
                            if (need_mask) {
                                mask = make_causal_mask(st, n_kv, n_q, causal, max_bias > 0.0f, window, chunked);
                            }
                            if (has_kv_rows) {
                                // Rows path requires a mask sized [k, n_q];
                                // selection is pre-filtered, so all-zero.
                                const int64_t mne[4] = { rows_k, n_q, 1, 1 };
                                mask = quant_tensor_new_tensor(ctx, QUANT_TENSOR_TYPE_F16, 4, mne);
                                if (!mask) {
                                    ok = false;
                                    break;
                                }
                                std::vector<uint8_t> zeros(static_cast<size_t>(rows_k * n_q * 2), 0);
                                st.owned_fills.emplace_back(mask, std::move(zeros));
                            }
                            // Sparse row selection (DSA indexer top-k): the
                            // selection is already causal-filtered by the
                            // builder-side indexer mask, so no mask is built.
                            auto * flash =
                                (qp && kp && vp) ?
                                    (has_kv_rows ? quant_tensor_flash_attn_ext_rows(ctx, qp, kp, vp, mask, rows_t,
                                                                                    scale, max_bias, logit_softcap) :
                                                   quant_tensor_flash_attn_ext(ctx, qp, kp, vp, mask, scale, max_bias,
                                                                               logit_softcap)) :
                                    nullptr;
                            if (!flash) {
                                ok = false;
                                break;
                            }
                            if (sinks_t) {
                                quant_tensor_flash_attn_ext_set_sinks(flash, sinks_t);
                            }
                            quant_tensor_prec_set_acc(flash, QUANT_TENSOR_PREC_F32);
                            result = quant_tensor_reshape_2d(ctx, flash, out.ne_dim(0), out.ne_dim(1));
                        }
                    }
                    break;
                }

            case FusionOp::kMulMatId:
                {
                    // Raw indexed matmul (iparams[7]=2, recorded by the raw
                    // mul_mat_id builder): inputs [w, x, ids] only.
                    if (node.iparams[7] == 2) {
                        if (node.inputs.size() != 3) {
                            return bad_inputs();
                        }
                        auto * raw_w = in(0);
                        auto * raw_x = in(1);
                        auto * raw_ids = ensure_i32(ctx, in(2), ok);
                        const FusionTensor & raw_wd = input_desc(st, node, 0);
                        const FusionTensor & raw_xd = input_desc(st, node, 1);
                        const FusionTensor & raw_idd = input_desc(st, node, 2);
                        if (!ok || !raw_w || !raw_x || !raw_ids || raw_wd.ne_dim(0) != raw_xd.ne_dim(0) ||
                            raw_xd.ne_dim(1) != 1 ||
                            raw_idd.n_elements() != raw_idd.ne_dim(0) * raw_xd.n_elements() / raw_xd.ne_dim(0)) {
                            return bad_inputs();
                        }
                        if (ok) {
                            result = quant_tensor_mul_mat_id(ctx, raw_w, raw_x, raw_ids);
                        }
                        break;
                    }
                    // Sequential experts (iparams[7]=1, recorded by
                    // build_moe_ffn when no gate tensor exists): inputs are
                    // [up_exps, down_exps, x, probs] plus up/down biases
                    // (bias_mask bit1=up, bit2=down). act(up) then down.
                    if (node.iparams[7] != 0) {
                        if (node.fparams[1] > 0.5f) {
                            return fail("executor: sequential mul_mat_id does not support chunk remap at node " +
                                        std::to_string(ni));
                        }
                        const int64_t seq_bias_mask = node.iparams[5];
                        const int64_t seq_bias_count = ((seq_bias_mask & 2) != 0) + ((seq_bias_mask & 4) != 0);
                        const bool seq_has_post_norm =
                            node.inputs.size() == 4 + static_cast<size_t>(seq_bias_count) + 1;
                        if ((seq_bias_mask & 1) != 0 || node.inputs.size() != 4 + static_cast<size_t>(seq_bias_count) ||
                            seq_has_post_norm) {
                            if ((seq_bias_mask & 1) != 0 ||
                                (node.inputs.size() != 4 + static_cast<size_t>(seq_bias_count) && !seq_has_post_norm)) {
                                return bad_inputs();
                            }
                        }
                        auto * seq_up_exp = in(0);
                        auto * seq_down_exp = in(1);
                        auto * seq_x = in(2);
                        auto * seq_probs = in(3);
                        auto * seq_up_b = (seq_bias_mask & 2) ? in(4) : nullptr;
                        auto * seq_down_b = (seq_bias_mask & 4) ? in(4 + ((seq_bias_mask & 2) != 0)) : nullptr;
                        const FusionTensor & seq_upd = input_desc(st, node, 0);
                        const FusionTensor & seq_downd = input_desc(st, node, 1);
                        const FusionTensor & seq_xd = input_desc(st, node, 2);
                        const FusionTensor & seq_pd = input_desc(st, node, 3);
                        const int64_t seq_n_expert = node.iparams[0];
                        const int64_t seq_n_used = node.iparams[1];
                        const int64_t seq_act = node.iparams[2];
                        const bool seq_norm_w = node.iparams[3] != 0;
                        const float seq_w_scale = node.fparams[0];
                        const int64_t seq_tokens = seq_xd.ne_dim(0) > 0 ? seq_xd.n_elements() / seq_xd.ne_dim(0) : 0;
                        if (seq_n_expert <= 0 || seq_n_used <= 0 || seq_n_used > seq_n_expert ||
                            seq_pd.ne_dim(0) != seq_n_expert || seq_pd.n_elements() != seq_n_expert * seq_tokens ||
                            seq_upd.ne_dim(2) != seq_n_expert || seq_upd.ne_dim(0) != seq_xd.ne_dim(0) ||
                            seq_downd.ne_dim(0) != seq_upd.ne_dim(1) || node.iparams[6] != 0) {
                            return bad_inputs();
                        }
                        if (!ok) {
                            break;
                        }
                        auto * seq_ids = quant_tensor_argsort_top_k(ctx, seq_probs, static_cast<int>(seq_n_used));
                        auto * seq_probs3 = quant_tensor_reshape_3d(ctx, seq_probs, 1, seq_n_expert, seq_tokens);
                        auto * seq_weights = quant_tensor_get_rows(ctx, seq_probs3, seq_ids);
                        if (node.iparams[4] == static_cast<int64_t>(FusionGatingFunc::kSoftmaxWeight) && seq_weights) {
                            auto * w2 = quant_tensor_reshape_2d(ctx, seq_weights, seq_n_used, seq_tokens);
                            auto * sm = quant_tensor_soft_max(ctx, w2);
                            seq_weights = quant_tensor_reshape_3d(ctx, sm, 1, seq_n_used, seq_tokens);
                        }
                        if (seq_norm_w && seq_weights) {
                            auto * w2 = quant_tensor_reshape_2d(ctx, seq_weights, seq_n_used, seq_tokens);
                            auto * sum = quant_tensor_sum_rows(ctx, w2);
                            const float seq_eps = node.fparams_ext[2] > 0.0f ? node.fparams_ext[2] : 6.103515625e-5f;
                            auto * clamped =
                                quant_tensor_clamp(ctx, sum, seq_eps, std::numeric_limits<float>::infinity());
                            auto * normed = quant_tensor_div(ctx, w2, clamped);
                            seq_weights = quant_tensor_reshape_3d(ctx, normed, 1, seq_n_used, seq_tokens);
                        }
                        if (seq_w_scale != 0.0f && seq_w_scale != 1.0f && seq_weights) {
                            seq_weights = quant_tensor_scale(ctx, seq_weights, seq_w_scale);
                        }
                        auto * seq_x3 = quant_tensor_reshape_3d(ctx, seq_x, seq_xd.ne_dim(0), 1, seq_tokens);
                        auto * seq_up_id = quant_tensor_mul_mat_id(ctx, seq_up_exp, seq_x3, seq_ids);
                        if (seq_up_b && seq_up_id) {
                            seq_up_id = quant_tensor_add_id(ctx, seq_up_id, seq_up_b, seq_ids);
                        }
                        quant_tensor_tensor * seq_acted = nullptr;
                        if (seq_up_id) {
                            switch (seq_act) {
                                case static_cast<int64_t>(FusionFfnAct::kSilu):
                                    seq_acted = quant_tensor_silu(ctx, seq_up_id);
                                    break;
                                case static_cast<int64_t>(FusionFfnAct::kGelu):
                                    seq_acted = quant_tensor_gelu(ctx, seq_up_id);
                                    break;
                                case static_cast<int64_t>(FusionFfnAct::kRelu):
                                    seq_acted = quant_tensor_relu(ctx, seq_up_id);
                                    break;
                                case static_cast<int64_t>(FusionFfnAct::kSigmoid):
                                    seq_acted = quant_tensor_sigmoid(ctx, seq_up_id);
                                    break;
                                case static_cast<int64_t>(FusionFfnAct::kNone):
                                    seq_acted = seq_up_id;
                                    break;
                                case static_cast<int64_t>(FusionFfnAct::kReluSqr):
                                    seq_acted = quant_tensor_sqr(ctx, quant_tensor_relu(ctx, seq_up_id));
                                    break;
                                case static_cast<int64_t>(FusionFfnAct::kSwigluClamp):
                                    // Sequential experts have no gate branch; the
                                    // clamp activation needs gate+up (recorded
                                    // via the gated path below).
                                    return fail("executor: sequential swiglu_clamp has no gate tensor at node " +
                                                std::to_string(ni));
                                case static_cast<int64_t>(FusionFfnAct::kSitu):
                                    return fail("executor: sequential situ has no gate tensor at node " +
                                                std::to_string(ni));
                                default:
                                    return fail("executor: sequential mul_mat_id activation " +
                                                std::to_string(seq_act) + " at node " + std::to_string(ni) +
                                                " unsupported");
                            }
                        }
                        auto * seq_down_id = (seq_acted && seq_weights) ?
                                                 quant_tensor_mul_mat_id(ctx, seq_down_exp, seq_acted, seq_ids) :
                                                 nullptr;
                        if (seq_down_b && seq_down_id) {
                            seq_down_id = quant_tensor_add_id(ctx, seq_down_id, seq_down_b, seq_ids);
                        }
                        if (seq_has_post_norm && seq_down_id) {
                            // Ergo per-expert output norm: rms_norm(down) *
                            // post_exp_norm[expert] gathered by selected ids,
                            // applied before router weighting.
                            auto * post_norm_w = in(static_cast<int>(4 + seq_bias_count));
                            const FusionTensor & post_norm_d =
                                input_desc(st, node, static_cast<size_t>(4 + seq_bias_count));
                            if (post_norm_d.ne_dim(1) != seq_n_expert || post_norm_d.ne_dim(0) != seq_downd.ne_dim(1)) {
                                return bad_inputs();
                            }
                            auto * normed = quant_tensor_rms_norm(ctx, seq_down_id, node.fparams[3]);
                            auto * ids_flat = quant_tensor_reshape_1d(ctx, seq_ids, seq_n_used * seq_tokens);
                            auto * gathered = quant_tensor_get_rows(ctx, post_norm_w, ids_flat);
                            auto * gathered3 =
                                quant_tensor_reshape_3d(ctx, gathered, seq_downd.ne_dim(1), seq_n_used, seq_tokens);
                            seq_down_id = quant_tensor_mul(ctx, normed, gathered3);
                        }
                        quant_tensor_tensor * seq_weighted =
                            (seq_down_id && seq_weights) ? quant_tensor_mul(ctx, seq_down_id, seq_weights) : nullptr;
                        if (!seq_weighted) {
                            ok = false;
                            break;
                        }
                        quant_tensor_tensor * seq_acc = nullptr;
                        for (int64_t u = 0; u < seq_n_used; ++u) {
                            auto * slice = quant_tensor_view_3d(
                                ctx, seq_weighted, seq_downd.ne_dim(1), 1, seq_tokens,
                                static_cast<size_t>(seq_weighted->nb[1]), static_cast<size_t>(seq_weighted->nb[2]),
                                static_cast<size_t>(u * seq_downd.ne_dim(1) * seq_weighted->nb[0]));
                            auto * slice2 = quant_tensor_reshape_2d(ctx, quant_tensor_cont(ctx, slice),
                                                                    seq_downd.ne_dim(1), seq_tokens);
                            seq_acc = seq_acc ? quant_tensor_add(ctx, seq_acc, slice2) : slice2;
                        }
                        if (!seq_acc) {
                            ok = false;
                            break;
                        }
                        if (out.ne_dim(2) == 1 && out.ne_dim(3) == 1) {
                            result = quant_tensor_reshape_2d(ctx, seq_acc, out.ne_dim(0), out.ne_dim(1));
                        } else {
                            result = quant_tensor_reshape_4d(ctx, seq_acc, out.ne_dim(0), out.ne_dim(1), out.ne_dim(2),
                                                             out.ne_dim(3));
                        }
                        break;
                    }
                    // Five base inputs plus one extra per set expert-bias bit                // Five base inputs plus one extra per set expert-bias bit
                    // (iparams[5]: bit0 gate, bit1 up, bit2 down, in that order).
                    const int64_t bias_mask = node.iparams[5];
                    const int64_t bias_count = ((bias_mask & 1) != 0) + ((bias_mask & 2) != 0) + ((bias_mask & 4) != 0);
                    // fparams_ext[3]: caller-selected expert ids appended as
                    // the last input (after post_exp_norm when present).
                    const bool has_explicit_ids = node.fparams_ext[3] > 0.5f;
                    const bool gated_has_post_norm =
                        node.inputs.size() == 5 + static_cast<size_t>(bias_count) + (has_explicit_ids ? 2 : 1);
                    const bool gated_has_ids =
                        has_explicit_ids &&
                        node.inputs.size() == 5 + static_cast<size_t>(bias_count) + (gated_has_post_norm ? 1 : 0) + 1;
                    if (node.inputs.size() < 5 || (has_explicit_ids && !gated_has_ids) ||
                        (!has_explicit_ids && node.inputs.size() != 5 + static_cast<size_t>(bias_count) &&
                         !gated_has_post_norm)) {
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
                    // GroveMoE chunk remap (fparams[1] = group divisor): probs
                    // span the full expert width; selected ids are divided by
                    // the divisor (truncating, as upstream scale+cast) before
                    // gathering weights/experts from the chunk tensors.
                    const bool chunk_remap = node.fparams[1] > 0.5f;
                    const int64_t probs_width =
                        chunk_remap ? n_expert * static_cast<int64_t>(node.fparams[1] + 0.5f) : n_expert;
                    if (n_expert <= 0 || n_used <= 0 || n_used > n_expert || pd.ne_dim(0) != probs_width ||
                        pd.n_elements() != probs_width * tokens ||
                        (has_explicit_ids ? upd.ne_dim(2) < 1 : upd.ne_dim(2) != n_expert) ||
                        (has_explicit_ids && chunk_remap) || upd.ne_dim(0) != xd.ne_dim(0) ||
                        gated.ne_dim(0) != xd.ne_dim(0) || downd.ne_dim(0) != upd.ne_dim(1)) {
                        return bad_inputs();
                    }
                    if (!ok) {
                        break;
                    }
                    quant_tensor_tensor * ids = nullptr;
                    if (has_explicit_ids) {
                        const size_t ids_idx = static_cast<size_t>(5 + bias_count + (gated_has_post_norm ? 1 : 0));
                        ids = ensure_i32(ctx, in(static_cast<int>(ids_idx)), ok);
                        const FusionTensor & idsd = input_desc(st, node, ids_idx);
                        if (!ids || idsd.ne_dim(0) != n_used || idsd.n_elements() != n_used * tokens) {
                            return bad_inputs();
                        }
                    } else {
                        ids = quant_tensor_argsort_top_k(ctx, probs, static_cast<int>(n_used));
                    }
                    if (!has_explicit_ids && chunk_remap && ids) {
                        auto * ids_f = quant_tensor_cast(ctx, ids, QUANT_TENSOR_TYPE_F32);
                        auto * ids_scaled = quant_tensor_scale(ctx, ids_f, 1.0f / node.fparams[1]);
                        ids = quant_tensor_cast(ctx, ids_scaled, QUANT_TENSOR_TYPE_I32);
                    }
                    auto * probs3 = quant_tensor_reshape_3d(ctx, probs, 1, probs_width, tokens);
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
                        const float norm_eps = node.fparams_ext[2] > 0.0f ? node.fparams_ext[2] : 6.103515625e-5f;
                        auto * clamped = quant_tensor_clamp(ctx, sum, norm_eps, std::numeric_limits<float>::infinity());
                        auto * normed = quant_tensor_div(ctx, w2, clamped);
                        weights = quant_tensor_reshape_3d(ctx, normed, 1, n_used, tokens);
                    }
                    if (w_scale != 0.0f && w_scale != 1.0f && weights) {
                        weights = quant_tensor_scale(ctx, weights, w_scale);
                    }
                    auto * x3 = quant_tensor_reshape_3d(ctx, x, xd.ne_dim(0), 1, tokens);
                    // llama4 ordering: router weights scale expert *inputs*
                    // before the expert FFN; expert outputs are summed
                    // unweighted (w_scale still applies inside `weights`).
                    const bool weights_before_ffn = node.iparams[6] != 0;
                    quant_tensor_tensor * x3_in = x3;
                    if (weights_before_ffn && x3 && weights) {
                        // weights [1,n_used,tokens]; broadcast across expert dim0.
                        x3_in = quant_tensor_mul(ctx, x3, weights);  // [D,n_used,tokens]
                    }
                    auto * up_id = quant_tensor_mul_mat_id(ctx, up_exp, x3_in, ids);
                    auto * gate_id = quant_tensor_mul_mat_id(ctx, gate_exp, x3_in, ids);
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
                            case static_cast<int64_t>(FusionFfnAct::kReluSqr):
                                // ReLU-squared gate * up: relu(gate)^2 * up.
                                gated_res = quant_tensor_mul(
                                    ctx, quant_tensor_sqr(ctx, quant_tensor_relu(ctx, gate_id)), up_id);
                                break;
                            case static_cast<int64_t>(FusionFfnAct::kSwigluClamp):
                                {
                                    // ggml swiglu_clamp: silu(min(gate,limit)) *
                                    // clamp(up,-limit,limit); limit in fparams[2].
                                    const float clamp_limit = node.fparams[2];
                                    if (!(clamp_limit > 0.0f)) {
                                        return fail("executor: swiglu_clamp at node " + std::to_string(ni) +
                                                    " has no positive limit (fparams[2])");
                                    }
                                    if (gate_id->type != QUANT_TENSOR_TYPE_F32 ||
                                        up_id->type != QUANT_TENSOR_TYPE_F32) {
                                        return fail("executor: swiglu_clamp needs F32 expert outputs at node " +
                                                    std::to_string(ni));
                                    }
                                    auto * gc = quant_tensor_clamp(
                                        ctx, gate_id, -std::numeric_limits<float>::infinity(), clamp_limit);
                                    auto * uc = quant_tensor_clamp(ctx, up_id, -clamp_limit, clamp_limit);
                                    gated_res = quant_tensor_mul(ctx, quant_tensor_silu(ctx, gc), uc);
                                    break;
                                }
                            case static_cast<int64_t>(FusionFfnAct::kSitu):
                                {
                                    // situ(g,u) = beta*tanh(g/beta)*sigmoid(g) * lb*tanh(u/lb);
                                    // betas recorded in fparams_ext[0]/[1] by build_moe_ffn.
                                    const float situ_beta = node.fparams_ext[0];
                                    const float situ_lb = node.fparams_ext[1];
                                    if (!(situ_beta > 0.0f) || !(situ_lb > 0.0f)) {
                                        return fail("executor: situ at node " + std::to_string(ni) +
                                                    " has no positive betas (fparams_ext[0]/[1])");
                                    }
                                    if (gate_id->type != QUANT_TENSOR_TYPE_F32 ||
                                        up_id->type != QUANT_TENSOR_TYPE_F32) {
                                        return fail("executor: situ needs F32 expert outputs at node " +
                                                    std::to_string(ni));
                                    }
                                    auto * g_act = quant_tensor_scale(
                                        ctx,
                                        quant_tensor_mul(
                                            ctx,
                                            quant_tensor_tanh(ctx, quant_tensor_scale(ctx, gate_id, 1.0f / situ_beta)),
                                            quant_tensor_sigmoid(ctx, gate_id)),
                                        situ_beta);
                                    auto * u_act = quant_tensor_scale(
                                        ctx, quant_tensor_tanh(ctx, quant_tensor_scale(ctx, up_id, 1.0f / situ_lb)),
                                        situ_lb);
                                    gated_res = quant_tensor_mul(ctx, g_act, u_act);
                                    break;
                                }
                            case static_cast<int64_t>(FusionFfnAct::kLimitedSwiglu):
                                {
                                    // x/(1+exp(-a*x)) * (clamp(y,-L,L)+1), a=1.702,
                                    // L=7, gate upper-clamped only (x = min(g, L)).
                                    if (up_id->type != QUANT_TENSOR_TYPE_F32) {
                                        return fail("executor: limited swiglu needs F32 expert outputs at node " +
                                                    std::to_string(ni));
                                    }
                                    constexpr float kAlpha = 1.702f;
                                    constexpr float kLimit = 7.0f;
                                    auto * gc = quant_tensor_clamp(ctx, gate_id,
                                                                   -std::numeric_limits<float>::infinity(), kLimit);
                                    auto * ga = quant_tensor_silu(ctx, quant_tensor_scale(ctx, gc, kAlpha));
                                    auto * g = quant_tensor_scale(ctx, ga, 1.0f / kAlpha);
                                    auto * uc = quant_tensor_clamp(ctx, up_id, -kLimit, kLimit);
                                    auto * ones = quant_tensor_new_tensor(ctx, uc->type, 4, uc->ne);
                                    if (!ones) {
                                        ok = false;
                                        break;
                                    }
                                    const size_t n_el = static_cast<size_t>(uc->ne[0]) *
                                                        static_cast<size_t>(uc->ne[1]) *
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
                                return fail("executor: mul_mat_id activation " + std::to_string(act) + " at node " +
                                            std::to_string(ni) + " unsupported");
                        }
                    }
                    auto * down_id =
                        (gated_res && weights) ? quant_tensor_mul_mat_id(ctx, down_exp, gated_res, ids) : nullptr;
                    if (down_b && down_id) {
                        // Down bias joins before the router weight multiplies.
                        down_id = quant_tensor_add_id(ctx, down_id, down_b, ids);
                    }
                    if (gated_has_post_norm && down_id) {
                        // Shared broadcast post-exp norm (MuseSpark form):
                        // rms_norm(down) * post_exp_norm[n_embd] broadcast over
                        // expert/token dims, before router weighting.
                        auto * post_norm_w = in(static_cast<int>(5 + bias_count));
                        const FusionTensor & post_norm_d = input_desc(st, node, static_cast<size_t>(5 + bias_count));
                        if (post_norm_d.ne_dim(0) != downd.ne_dim(1) || post_norm_d.n_elements() != downd.ne_dim(1)) {
                            return bad_inputs();
                        }
                        auto * normed = quant_tensor_rms_norm(ctx, down_id, node.fparams[3]);
                        auto * post3 = quant_tensor_reshape_3d(ctx, post_norm_w, downd.ne_dim(1), 1, 1);
                        down_id = quant_tensor_mul(ctx, normed, post3);
                    }
                    // weights_before_ffn (llama4): router weights were applied
                    // to expert inputs; outputs sum unweighted. Otherwise the
                    // router weights multiply expert outputs (default).
                    quant_tensor_tensor * weighted = nullptr;
                    if (weights_before_ffn) {
                        weighted = down_id;
                    } else if (down_id && weights) {
                        weighted = quant_tensor_mul(ctx, down_id, weights);
                    }
                    if (!weighted) {
                        ok = false;
                        break;
                    }
                    quant_tensor_tensor * acc = nullptr;
                    for (int64_t u = 0; u < n_used; ++u) {
                        auto * slice = quant_tensor_view_3d(ctx, weighted, downd.ne_dim(1), 1, tokens,
                                                            static_cast<size_t>(weighted->nb[1]),
                                                            static_cast<size_t>(weighted->nb[2]),
                                                            static_cast<size_t>(u * downd.ne_dim(1) * weighted->nb[0]));
                        auto * slice2 =
                            quant_tensor_reshape_2d(ctx, quant_tensor_cont(ctx, slice), downd.ne_dim(1), tokens);
                        acc = acc ? quant_tensor_add(ctx, acc, slice2) : slice2;
                    }
                    if (!acc) {
                        ok = false;
                        break;
                    }
                    if (out.ne_dim(2) == 1 && out.ne_dim(3) == 1) {
                        result = quant_tensor_reshape_2d(ctx, acc, out.ne_dim(0), out.ne_dim(1));
                    } else {
                        result = quant_tensor_reshape_4d(ctx, acc, out.ne_dim(0), out.ne_dim(1), out.ne_dim(2),
                                                         out.ne_dim(3));
                    }
                    break;
                }
            case FusionOp::kSsmConv:
                {
                    auto * x = in(0);
                    auto * w = in(1);
                    const FusionTensor & xd = input_desc(st, node, 0);
                    const FusionTensor & wd = input_desc(st, node, 1);
                    if (wd.ne_dim(1) != xd.ne_dim(1) || wd.ne_dim(0) > xd.ne_dim(0) || xd.ne_dim(3) != 1 ||
                        wd.ne_dim(2) != 1) {
                        return bad_inputs();
                    }
                    if (ok)
                        result = quant_tensor_ssm_conv(ctx, x, w);
                    break;
                }
            case FusionOp::kSsmScan:
                {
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
                        result =
                            quant_tensor_ssm_scan(ctx, ssm, x, dt, A, B, C, ensure_i32(ctx, ids, ok), node.iparams[0]);
                    }
                    break;
                }
            case FusionOp::kGatedDeltaNet:
                {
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
                        result = quant_tensor_gated_delta_net_ext(ctx, q, k, v, g, b, s, pk, pv, pgb, n_rep,
                                                                  node.iparams[1] != 0);
                    }
                    break;
                }
            case FusionOp::kGatedLinearAttn:
                {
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
            case FusionOp::kRwkvWkv6:
                {
                    auto * k = in(0);
                    auto * v = in(1);
                    auto * r = in(2);
                    auto * first = in(3);
                    auto * w = in(4);
                    auto * s = in(5);
                    if (ok)
                        result = quant_tensor_rwkv_wkv6(ctx, k, v, r, first, w, s);
                    break;
                }
            case FusionOp::kRwkvWkv7:
                {
                    auto * r = in(0);
                    auto * w = in(1);
                    auto * k = in(2);
                    auto * v = in(3);
                    auto * kk = in(4);
                    auto * ka = in(5);
                    auto * s = in(6);
                    // Head sizes that are not a multiple of the widest SIMD
                    // step route inside tensor-core to a scalar per-channel
                    // recurrence (numerically identical); no longer rejected.
                    // The kernel is F32-only: F16/BF16 inputs are cast to F32
                    // (lossless widening), and the packed [y | state] result
                    // is cast back when the recorded output is 16-bit.
                    if (ok) {
                        auto to_f32 = [&](quant_tensor_tensor * t) {
                            return (t && t->type != QUANT_TENSOR_TYPE_F32) ?
                                       quant_tensor_cast(ctx, t, QUANT_TENSOR_TYPE_F32) :
                                       t;
                        };
                        auto * r32 = to_f32(r);
                        auto * w32 = to_f32(w);
                        auto * k32 = to_f32(k);
                        auto * v32 = to_f32(v);
                        auto * a32 = to_f32(kk);
                        auto * b32 = to_f32(ka);
                        auto * s32 = to_f32(s);
                        if (r32 && w32 && k32 && v32 && a32 && b32 && s32) {
                            result = quant_tensor_rwkv_wkv7(ctx, r32, w32, k32, v32, a32, b32, s32);
                        }
                        if (result && out.type != ArchElemType::F32) {
                            result = quant_tensor_cast(ctx, result, to_tensor_type(out.type));
                        }
                    }
                    break;
                }
            case FusionOp::kRecurrentRead:
                {
                    auto * s = in(0);
                    const FusionTensor & sd = input_desc(st, node, 0);
                    const int64_t state_size = node.iparams[0];
                    const int64_t n_seqs = node.iparams[1];
                    const int64_t head = node.iparams[2];
                    if (state_size <= 0 || n_seqs <= 0 || head < 0 || sd.ne_dim(2) != 1 || sd.ne_dim(3) != 1 ||
                        head + n_seqs > sd.ne_dim(1)) {
                        return bad_inputs();
                    }
                    if (ok) {
                        result = quant_tensor_view_2d(ctx, s, state_size, n_seqs, static_cast<size_t>(s->nb[1]),
                                                      static_cast<size_t>(head * s->nb[1]));
                    }
                    break;
                }
            case FusionOp::kStateStore:
                {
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
                    auto * conv_x = in(0);
                    auto * state = in(1);
                    const FusionTensor & cxd = input_desc(st, node, 0);
                    const FusionTensor & std_ = input_desc(st, node, 1);
                    const int64_t n_cols = node.iparams[0];
                    const int64_t offs = node.iparams[1];  // byte offset into per-seq state
                    const int64_t head = node.iparams[2];
                    // Rollback replay (n_rs_seq > 0), upstream layout
                    // (llama-graph.cpp build_conv_state_store, TAG_RECURRENT_
                    // ROLLBACK_SPLITS): K = n_rs_seq+1 slots; only
                    // Kw = min(n_seq_tokens, K) windows are written; slot j
                    // (0 = newest) holds the window starting at column
                    // n_seq_tokens - j; slots >= Kw are left unwritten. All
                    // snapshots are overlapping slices of conv_x alone.
                    const int64_t n_rs_seq = graph.cparams().n_rs_seq;
                    if (n_cols <= 0 || head < 0 || cxd.ne_dim(0) < n_cols || std_.ne_dim(0) < n_cols * cxd.ne_dim(1)) {
                        return bad_inputs();
                    }
                    if (n_rs_seq > 0) {
                        // Extra slots are n_cols*C floats each, appended
                        // per seq after the current slot at `offs`.
                        const int64_t slot_elems = n_cols * cxd.ne_dim(1);
                        const int64_t elem_bytes = conv_x->nb[0];  // element byte size
                        const int64_t offs_elems = offs / (elem_bytes > 0 ? elem_bytes : 1);
                        const int64_t total_elems = offs_elems + slot_elems * (1 + n_rs_seq);
                        if (std_.ne_dim(0) < total_elems) {
                            return fail("executor: state_store rollback replay (n_rs_seq=" + std::to_string(n_rs_seq) +
                                        ") at node " + std::to_string(ni) + " needs per-seq state >= " +
                                        std::to_string(total_elems) + " elems, have " + std::to_string(std_.ne_dim(0)));
                        }
                    }
                    if (ok) {
                        const int64_t n_tok = cxd.ne_dim(0) - n_cols;
                        const int64_t slot_bytes = n_cols * cxd.ne_dim(1) * conv_x->nb[0];
                        const int64_t n_seqs = cxd.ne_dim(2);
                        auto * last = quant_tensor_view_3d(
                            ctx, conv_x, n_cols, cxd.ne_dim(1), n_seqs, static_cast<size_t>(conv_x->nb[1]),
                            static_cast<size_t>(conv_x->nb[2]), static_cast<size_t>(n_tok * conv_x->nb[0]));
                        auto * cell = quant_tensor_view_2d(ctx, state, n_cols * cxd.ne_dim(1), n_seqs,
                                                           static_cast<size_t>(state->nb[1]),
                                                           static_cast<size_t>(head * state->nb[1] + offs));
                        result = (last && cell) ? quant_tensor_cpy(ctx, last, cell) : nullptr;
                        if (result) {
                            st.side_effects.push_back(result);
                            st.write_destinations.push_back(cell);
                        }
                        // Rollback snapshots (newest-first): slot r gets the
                        // conv_x window starting r tokens earlier. Only
                        // Kw = min(n_tok, K) windows exist; higher slots are
                        // unwritten (upstream leaves them untouched).
                        const int64_t n_slots = n_rs_seq > 0 ? std::min<int64_t>(n_tok, n_rs_seq + 1) : 1;
                        if (n_rs_seq > 0 && n_tok < 1) {
                            return fail(
                                "executor: state_store rollback replay needs at least one"
                                " new token at node " +
                                std::to_string(ni));
                        }
                        for (int64_t r = 1; r < n_slots && result; ++r) {
                            int64_t src_row = n_tok - r;
                            auto * snapshot = quant_tensor_view_3d(
                                ctx, conv_x, n_cols, cxd.ne_dim(1), n_seqs, static_cast<size_t>(conv_x->nb[1]),
                                static_cast<size_t>(conv_x->nb[2]), static_cast<size_t>(src_row * conv_x->nb[0]));
                            auto * rollcell = quant_tensor_view_2d(
                                ctx, state, n_cols * cxd.ne_dim(1), n_seqs, static_cast<size_t>(state->nb[1]),
                                static_cast<size_t>(head * state->nb[1] + offs + r * slot_bytes));
                            auto * roll = (snapshot && rollcell) ? quant_tensor_cpy(ctx, snapshot, rollcell) : nullptr;
                            if (roll) {
                                st.side_effects.push_back(roll);
                                st.write_destinations.push_back(rollcell);
                            } else {
                                result = nullptr;
                            }
                        }
                    }
                    break;
                }
            default:
                return fail(std::string("executor: unsupported op '") + fusion_op_name(node.op) + "' at node " +
                            std::to_string(ni) + " (v1 executor subset)");
        }
        if (!ok || !result) {
            return fail("executor: bad input reference or op construction failed at node " + std::to_string(ni) + " (" +
                        fusion_op_name(node.op) + ")");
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
        if (embd_id < 0 || static_cast<size_t>(embd_id) >= st.by_node.size() ||
            !st.by_node[static_cast<size_t>(embd_id)]) {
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

    // CUDA multi-device allocates through the scheduler (it places
    // tensors per split); every other path keeps the direct allocation.
    const bool use_sched = (sched_ != nullptr);
    if (!use_sched && !quant_tensor_backend_alloc_ctx_tensors(ctx, backend)) {
        return fail("executor: backend tensor allocation failed");
    }
    if (use_sched &&
        !quant_tensor_backend_sched_alloc_graph(static_cast<quant_tensor_backend_sched_t>(sched_), cgraph)) {
        return fail("executor: sched graph allocation failed (cuda multi-device)");
    }
    // Backend-safe transfers: tensor data pointers are only host memory on
    // the CPU backend; device backends require tensor_set/tensor_get.
    for (auto & [t, src] : st.pending_copies) {
        if (src) {
            quant_tensor_backend_tensor_set(t, src, 0, static_cast<size_t>(quant_tensor_nbytes(t)));
        }
    }
    for (auto * t : st.zero_on_alloc) {
        std::vector<uint8_t> zeros(static_cast<size_t>(quant_tensor_nbytes(t)), 0);
        quant_tensor_backend_tensor_set(t, zeros.data(), 0, zeros.size());
    }
    for (auto & [t, bytes] : st.owned_fills) {
        if (!bytes.empty()) {
            quant_tensor_backend_tensor_set(t, bytes.data(), 0,
                                            std::min(bytes.size(), static_cast<size_t>(quant_tensor_nbytes(t))));
        }
    }
    const enum quant_tensor_status compute_status =
        use_sched ?
            quant_tensor_backend_sched_graph_compute(static_cast<quant_tensor_backend_sched_t>(sched_), cgraph) :
            quant_tensor_backend_graph_compute(backend, cgraph);
    if (compute_status != QUANT_TENSOR_STATUS_SUCCESS) {
        return fail(use_sched ? "executor: sched graph compute failed (cuda multi-device)" :
                                "executor: graph compute failed");
    }
    if (logits_tensor->type != QUANT_TENSOR_TYPE_F32) {
        return fail("executor: v1 logits must be F32");
    }
    const int64_t n = quant_tensor_nelements(logits_tensor);
    logits_out.resize(static_cast<size_t>(n));
    quant_tensor_backend_tensor_get(logits_tensor, logits_out.data(), 0, static_cast<size_t>(n) * sizeof(float));
    if (embd_out) {
        const int64_t m = quant_tensor_nelements(embd_tensor);
        embd_out->resize(static_cast<size_t>(m));
        quant_tensor_backend_tensor_get(embd_tensor, embd_out->data(), 0, static_cast<size_t>(m) * sizeof(float));
    }

    // KV-cache capture, then named-state snapshot. Both run only after a
    // successful compute, so a failed run leaves caller state untouched.
    if (options.kv_out) {
        std::vector<std::pair<std::vector<float>, std::vector<float>>> captured;
        captured.reserve(st.kv_captures.size());
        for (const auto & cap : st.kv_captures) {
            std::vector<float> ck;
            std::vector<float> cv;
            const bool host_accessible = (options.backend == FusionExecutorBackend::Cpu);
            if (!copy_tensor_f32_strided(cap.k, ck, host_accessible) ||
                !copy_tensor_f32_strided(cap.v, cv, host_accessible)) {
                return fail(
                    "executor: kv-cache capture requires F32 K/V tensors (contiguous, or strided on the CPU backend)");
            }
            const int64_t cap_hdv = cap.head_dim_v != 0 ? cap.head_dim_v : cap.head_dim;
            if (static_cast<int64_t>(ck.size()) != cap.head_dim * cap.n_head_kv * cap.n_tokens ||
                static_cast<int64_t>(cv.size()) != cap_hdv * cap.n_head_kv * cap.n_tokens) {
                return fail("executor: kv-cache capture shape mismatch");
            }
            captured.emplace_back(std::move(ck), std::move(cv));
        }
        FusionKvCache * kv_out = options.kv_out;
        // Pre-validate every target layer before mutating anything, so
        // a capture failure leaves the caller's cache untouched.
        // Target slot: explicit cache_slot when recorded (shared-KV
        // graphs keep ordinals sparse), else the recorded-order index.
        for (size_t o = 0; o < st.kv_captures.size(); ++o) {
            const auto & cap = st.kv_captures[o];
            const size_t slot = cap.cache_slot >= 0 ? static_cast<size_t>(cap.cache_slot) : o;
            const FusionKvLayerState * target = nullptr;
            const FusionKvCache * source = (kv_out == options.kv_in) ? kv_out : options.kv_in;
            if (source && slot < source->size()) {
                target = &(*source)[slot];
            }
            const int64_t cap_hdv_pre = cap.head_dim_v != 0 ? cap.head_dim_v : cap.head_dim;
            const int64_t tgt_hdv =
                (target && target->head_dim_v != 0) ? target->head_dim_v : (target ? target->head_dim : 0);
            if (target && (target->n_tokens != 0 || !target->k.empty() || !target->v.empty()) &&
                (target->head_dim != cap.head_dim || tgt_hdv != cap_hdv_pre || target->n_head_kv != cap.n_head_kv ||
                 static_cast<int64_t>(target->k.size()) != target->head_dim * target->n_head_kv * target->n_tokens ||
                 static_cast<int64_t>(target->v.size()) != tgt_hdv * target->n_head_kv * target->n_tokens)) {
                return fail("executor: kv-cache layer " + std::to_string(slot) + " shape mismatch on capture");
            }
        }
        if (kv_out != options.kv_in) {
            *kv_out = options.kv_in ? *options.kv_in : FusionKvCache{};
        }
        size_t max_slot = st.kv_captures.size();
        for (const auto & cap : st.kv_captures) {
            if (cap.cache_slot >= 0) {
                max_slot = std::max(max_slot, static_cast<size_t>(cap.cache_slot) + 1);
            }
        }
        if (kv_out->size() < max_slot) {
            kv_out->resize(max_slot);
        }
        for (size_t o = 0; o < st.kv_captures.size(); ++o) {
            const auto & cap = st.kv_captures[o];
            const size_t slot = cap.cache_slot >= 0 ? static_cast<size_t>(cap.cache_slot) : o;
            auto & layer = (*kv_out)[slot];
            if (layer.n_tokens == 0 && layer.head_dim == 0 && layer.n_head_kv == 0) {
                layer.head_dim = cap.head_dim;
                layer.head_dim_v = cap.head_dim_v;
                layer.head_dim_v = cap.head_dim_v != cap.head_dim ? cap.head_dim_v : 0;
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
            if (!rec.tensor) {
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
            // Named inputs are contiguous allocations; read them back through
            // the backend so device buffers work too.
            std::vector<uint8_t> host_bytes(static_cast<size_t>(quant_tensor_nbytes(rec.tensor)));
            quant_tensor_backend_tensor_get(rec.tensor, host_bytes.data(), 0, host_bytes.size());
            if (rec.type == ArchElemType::F32) {
                snap.f32.resize(static_cast<size_t>(n));
                std::memcpy(snap.f32.data(), host_bytes.data(), static_cast<size_t>(n) * sizeof(float));
            } else if (rec.type == ArchElemType::I32) {
                snap.i32.resize(static_cast<size_t>(n));
                std::memcpy(snap.i32.data(), host_bytes.data(), static_cast<size_t>(n) * sizeof(int32_t));
            } else if (rec.type == ArchElemType::F16 || rec.type == ArchElemType::BF16) {
                snap.h16.resize(static_cast<size_t>(n));
                std::memcpy(snap.h16.data(), host_bytes.data(), static_cast<size_t>(n) * sizeof(uint16_t));
            } else {
                // Quantized: snapshot the packed block bytes verbatim.
                snap.bytes = host_bytes;
                snap.elem_count = n;
            }
            snapshots.emplace_back(rec.name, std::move(snap));
        }
        for (auto & [name, snap] : snapshots) {
            (*options.state_out)[name] = std::move(snap);
        }
    }
    return true;
}

}  // namespace quant

#else  // !FUSION_ARCH_EXECUTOR_HAS_TENSOR_CORE

// Loud-fail stub API for QUANT_TENSOR_CORE=OFF builds. The header API is
// unchanged; construction/destruction succeed (no tensor-core state to
// own) and every run() fails loudly by name. Consumers that require
// numeric execution must be built with QUANT_TENSOR_CORE=ON; tests that
// exercise executor numerics (test_arch_executor) will fail honestly in
// OFF builds instead of the whole build dying at link time.
namespace quant {

FusionExecutor::FusionExecutor() = default;
FusionExecutor::~FusionExecutor() = default;

bool FusionExecutor::run(const FusionArchGraphContext & /*graph*/,
                         const std::unordered_map<std::string, FusionExecutorInput> & /*named_inputs*/,
                         std::vector<float> & /*logits_out*/,
                         std::string * error,
                         std::vector<float> * /*embd_out*/) {
    if (error != nullptr) {
        *error =
            "FusionExecutor: not compiled into this build (QUANT_TENSOR_CORE=OFF); "
            "missing op: quant::FusionExecutor::run";
    }
    return false;
}

bool FusionExecutor::run(const FusionArchGraphContext & /*graph*/,
                         const std::unordered_map<std::string, FusionExecutorInput> & /*named_inputs*/,
                         std::vector<float> & /*logits_out*/,
                         std::string * error,
                         std::vector<float> * /*embd_out*/,
                         const FusionExecutorRunOptions & /*options*/) {
    if (error != nullptr) {
        *error =
            "FusionExecutor: not compiled into this build (QUANT_TENSOR_CORE=OFF); "
            "missing op: quant::FusionExecutor::run";
    }
    return false;
}

}  // namespace quant

#endif  // FUSION_ARCH_EXECUTOR_HAS_TENSOR_CORE
