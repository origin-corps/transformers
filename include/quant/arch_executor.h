#pragma once

// arch_executor.h - executes recorded FusionArchGraphContext programs on
// the vendored tensor-core CPU backend.
//
// Change notice: new Fusion-authored executor. It consumes the IR recorded
// by the arch builders (quant/arch_graph.h) and evaluates it with
// quant_tensor_* tensor-core ops. Supported scope: F32 named inputs
// (weights/inputs supplied as float buffers; I32 via idata) and the
// elementwise/norm/matmul/view/reshape/permute/cont/softmax/get_rows/
// sum_rows/clamp/swiglu-split/cpy ops, plus rope (normal/neox, no
// recorded scaling factors), scaled dot-product attention via the
// flash-attention tensor-core op (causal mask generated from the IR
// shapes when the model is causal), concat/repeat/pad_ext, mul_mat_id
// decomposed into top-k ids + three indexed matmuls, and the recurrent
// family (ssm_conv, ssm_scan, gated_delta_net, gated_linear_attn,
// rwkv_wkv6, rwkv_wkv7, recurrent_read, conv state_store). Anything
// outside that scope fails loudly by op name; nothing is silently
// skipped or faked. On success the caller feeds logits_out to
// fusion_context_set_logits (see context/fusion_context.h).

#include "quant/arch_graph.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace quant {

struct FusionExecutorInput {
    const float * data = nullptr; // F32 elements, ggml row-major layout
    int64_t n_elements = 0;
    // Optional int32 view of the same buffer for I32-typed nodes
    // (positions / expert ids). When null, an I32 node's elements are
    // read through `data` reinterpreted as int32 storage.
    const int32_t * idata = nullptr;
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

private:
    void * ctx_ = nullptr;     // quant_tensor_context*
    void * backend_ = nullptr; // quant_tensor_backend_t
};

} // namespace quant
