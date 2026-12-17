#pragma once

// arch_executor.h - executes recorded FusionArchGraphContext programs on
// the vendored tensor-core CPU backend.
//
// Change notice: new Fusion-authored executor. It consumes the IR recorded
// by the arch builders (quant/arch_graph.h) and evaluates it with
// quant_tensor_* tensor-core ops. Supported scope: named inputs in
// F32 (float buffers), I32 (via idata), F16/BF16 (converted from F32
// buffers), and quantized packed bytes (Q8_0/Q4_0/Q4_K/Q5_K/Q6_K/Q8_K),
// plus the elementwise/norm/matmul/view/reshape/permute/cont/softmax/
// get_rows/sum_rows/clamp/swiglu-split/cpy ops, plus rope
// (normal/neox/mrope/vision/imrope with recorded scaling), scaled
// dot-product attention via the
// flash-attention tensor-core op (causal mask generated from the IR
// shapes when the model is causal), concat/repeat/pad_ext, mul_mat_id
// decomposed into top-k ids + three indexed matmuls, and the recurrent
// family (ssm_conv, ssm_scan, gated_delta_net, gated_linear_attn,
// rwkv_wkv6, rwkv_wkv7, recurrent_read, conv state_store). Anything
// outside that scope fails loudly by op name; nothing is silently
// skipped or faked. On success the caller feeds logits_out to
// fusion_context_set_logits (see context/fusion_context.h).
//
// Cross-step state (FusionExecutorRunOptions): a recorded decode graph
// is single-ubatch, so sequence history travels through two explicit
// channels owned by the caller:
//   - Named state tensors (FusionStateMap): builders write recurrent
//     state back into named state inputs (state_store nodes and cpy
//     destinations that are views of a named input). After a successful
//     run the executor snapshots every named input tensor that was a
//     cpy/state_store destination into state_out, keyed by input name.
//     Feeding that map back as state_in on the next run (state_in wins
//     over named_inputs for matching names) continues SSM/recurrent/
//     conv sequences step by step.
//   - KV cache (FusionKvCache): one layer per kAttn node, in recorded
//     order. When kv_in/kv_out are supplied the executor prepends the
//     cached K/V rows to the current run's K/V at every such node and
//     appends the current rows to kv_out, so a single-position run
//     attends over the whole prefix with absolute rope positions.
//     kv_in and kv_out may alias (in-place threading); with distinct
//     pointers kv_out receives kv_in plus the current rows. On failure
//     neither map nor cache is modified.

#include "quant/arch_graph.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace quant {

struct FusionExecutorInput {
    // F32 elements (ggml row-major) for F32/F16/BF16 nodes (F16/BF16 are
    // converted from these F32 values); packed block bytes for quantized
    // nodes (Q8_0/Q4_0/Q4_K/Q5_K/Q6_K/Q8_K), byte count derived from the
    // target tensor. n_elements always counts elements, not bytes.
    const float * data = nullptr;
    int64_t n_elements = 0;
    // Optional int32 view of the same buffer for I32-typed nodes
    // (positions / expert ids). When null, an I32 node's elements are
    // read through `data` reinterpreted as int32 storage.
    const int32_t * idata = nullptr;
    // Optional raw 16-bit words for F16/BF16-typed nodes. When set, the
    // words are copied as-is (no F32 conversion); takes precedence over
    // `data` for those types.
    const uint16_t * hdata = nullptr;
};

// One named state tensor carried between executor runs. Exactly one
// payload holds the elements, matching `type`: f32 (F32), i32 (I32),
// h16 (raw 16-bit words for F16/BF16), bytes (packed quantized blocks;
// elem_count records the element count, which bytes cannot imply).
struct FusionStateTensor {
    ArchElemType type = ArchElemType::F32;
    std::vector<float> f32;
    std::vector<int32_t> i32;
    std::vector<uint16_t> h16;
    std::vector<uint8_t> bytes;
    int64_t elem_count = 0;
    int64_t n_elements() const {
        if (type == ArchElemType::I32)
            return static_cast<int64_t>(i32.size());
        if (type == ArchElemType::F16 || type == ArchElemType::BF16)
            return static_cast<int64_t>(h16.size());
        if (!bytes.empty())
            return elem_count;
        return static_cast<int64_t>(f32.size());
    }
};

using FusionStateMap = std::unordered_map<std::string, FusionStateTensor>;

// Past K/V rows for one kAttn node, in ggml row-major layout
// ([head_dim, n_head_kv, n_tokens], ne0 fastest), F32 elements.
struct FusionKvLayerState {
    int64_t head_dim = 0;
    // Value head dim when it differs from head_dim (absorbed-form MLA:
    // K carries the rope-augmented width, V the latent width).
    // 0 = same as head_dim (all equal-width layers).
    int64_t head_dim_v = 0;
    int64_t n_head_kv = 0;
    int64_t n_tokens = 0;
    std::vector<float> k;
    std::vector<float> v;
    int64_t eff_head_dim_v() const { return head_dim_v != 0 ? head_dim_v : head_dim; }
};

using FusionKvCache = std::vector<FusionKvLayerState>;

// Which tensor-core backend executes the graph. Cpu is the default and
// always available; Vulkan requires the tensor-core Vulkan backend to be
// compiled in (QUANT_TENSOR_VULKAN) and a Vulkan device at runtime, and
// Cuda requires the tensor-core CUDA backend compiled in
// (QUANT_TENSOR_CUDA) and a CUDA device at runtime, and Tpu requires
// the tensor-core TPU/PJRT backend compiled in (QUANT_TENSOR_TPU) and
// a libtpu runtime with a TPU device - requesting any of them without
// those fails loudly, never silently falls back.
enum class FusionExecutorBackend {
    Cpu,
    Vulkan,
    Cuda,
    Tpu,
};

struct FusionExecutorRunOptions {
    FusionExecutorBackend backend = FusionExecutorBackend::Cpu;
    // Fed for matching named inputs, taking precedence over
    // named_inputs. A name present here needs no named_inputs entry.
    const FusionStateMap * state_in = nullptr;
    // Mutated named inputs (cpy/state_store destinations) are copied
    // here after a successful run, keyed by input name. May alias
    // state_in (in-place threading).
    FusionStateMap * state_out = nullptr;
    // Past K/V rows per kAttn node (recorded order). Null = no past.
    const FusionKvCache * kv_in = nullptr;
    // Receives kv_in plus this run's K/V rows. May alias kv_in.
    FusionKvCache * kv_out = nullptr;
};

class FusionExecutor {
public:
    FusionExecutor();
    ~FusionExecutor();

    FusionExecutor(const FusionExecutor &) = delete;
    FusionExecutor & operator=(const FusionExecutor &) = delete;

    // Run the recorded graph. named_inputs supplies F32 buffers for
    // kInput/kWeight nodes by IR tensor name. On success logits_out holds
    // the F32 elements of graph.t_logits in row-major order.
    // When embd_out is non-null, the F32 elements of graph.t_embd are
    // additionally copied there (same row-major order); a graph without a
    // produced t_embd then fails loudly instead of returning partial data.
    bool run(const FusionArchGraphContext & graph,
             const std::unordered_map<std::string, FusionExecutorInput> & named_inputs,
             std::vector<float> & logits_out,
             std::string * error = nullptr,
             std::vector<float> * embd_out = nullptr);

    // Stateful overload: identical to the plain run() plus the options
    // above (named state write-back and KV-cache threading).
    bool run(const FusionArchGraphContext & graph,
             const std::unordered_map<std::string, FusionExecutorInput> & named_inputs,
             std::vector<float> & logits_out,
             std::string * error,
             std::vector<float> * embd_out,
             const FusionExecutorRunOptions & options);

private:
    void * ctx_ = nullptr;      // quant_tensor_context*
    void * backend_ = nullptr;  // quant_tensor_backend_t
    FusionExecutorBackend backend_kind_ = FusionExecutorBackend::Cpu;
    bool backend_initialized_ = false;
    // CUDA multi-device only: scheduler spanning every CUDA device plus a
    // CPU fallback (backend_ stays nullptr on this path; ownership lives
    // in sched_backends_). Null on every other backend path.
    void * sched_ = nullptr;  // quant_tensor_backend_sched_t
    std::vector<void *> sched_backends_;
};

}  // namespace quant
