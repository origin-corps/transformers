#pragma once

// arch_executor.h - executes recorded FusionArchGraphContext programs on
// the vendored tensor-core CPU backend.
//
// Change notice: new Fusion-authored executor. It consumes the IR recorded
// by the arch builders (quant/arch_graph.h) and evaluates it with
// quant_tensor_* tensor-core ops. Version 1 scope (honest subset):
// F32 named inputs (weights/inputs supplied as float buffers), and the
// elementwise/norm/matmul/view/reshape/permute/cont/softmax/get_rows/
// sum_rows/clamp/swiglu-split/cpy op subset. Attention, rope, SSM and
// recurrent ops fail loudly by name until their executor mappings land;
// nothing is silently skipped or faked.

#include "quant/arch_graph.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace quant {

struct FusionExecutorInput {
    const float * data = nullptr; // F32 elements, ggml row-major layout
    int64_t n_elements = 0;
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
    bool run(const FusionArchGraphContext & graph,
             const std::unordered_map<std::string, FusionExecutorInput> & named_inputs,
             std::vector<float> & logits_out,
             std::string * error = nullptr);

private:
    void * ctx_ = nullptr;     // quant_tensor_context*
    void * backend_ = nullptr; // quant_tensor_backend_t
};

} // namespace quant
