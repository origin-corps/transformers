#include "common.cuh"
#include "quant_tensor.h"

#include <initializer_list>

// Rows that one CUDA block handles.
#define TOPK_MOE_ROWS_PER_BLOCK 8

struct quant_tensor_cuda_topk_moe_args {
    bool sigmoid{};
    bool sqrt_softplus{};
    bool softmax{};
    bool delayed_softmax{};
    bool prob_bias{};
    bool norm{};
    bool norm_bias{};    // the weight sum gets SCALE (sum + bias) instead of CLAMP
    bool scale{};
    int  n_groups{};     // > 0: pick experts only from the top n_group_used expert groups
    int  n_group_used{};
};

void quant_tensor_cuda_op_topk_moe(quant_tensor_backend_cuda_context &     ctx,
                           const quant_tensor_tensor *             logits,
                           quant_tensor_tensor *                   weights,
                           quant_tensor_tensor *                   ids,
                           const quant_tensor_tensor *             denom,
                           const quant_tensor_tensor *             scale,
                           const quant_tensor_tensor *             bias,
                           const quant_tensor_cuda_topk_moe_args & args);

bool quant_tensor_cuda_should_use_topk_moe(const quant_tensor_tensor * gating_op,
                                   const quant_tensor_tensor * weights,
                                   const quant_tensor_tensor * logits,
                                   const quant_tensor_tensor * ids);
