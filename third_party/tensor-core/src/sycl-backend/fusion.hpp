#ifndef QUANT_TENSOR_SYCL_FUSION_HPP
#define QUANT_TENSOR_SYCL_FUSION_HPP

#include <initializer_list>

#include "common.hpp"

// Backend-side fusability test. `ops` names a candidate op sequence starting at cgraph node
// `node_idx`, and `unary_ops` the QUANT_TENSOR_UNARY_OP each QUANT_TENSOR_OP_UNARY in `ops` must carry, in
// order; the result is true only if quant_tensor considers that subgraph fusable *and* the SYCL
// kernel which would service it accepts the tensors involved (types, shapes, contiguity).
//
// Lives in its own translation unit because it grows a branch per supported op sequence.
bool quant_tensor_sycl_can_fuse(const quant_tensor_cgraph * cgraph, int node_idx, std::initializer_list<enum quant_tensor_op> ops,
                        std::initializer_list<enum quant_tensor_unary_op> unary_ops);

#endif  // QUANT_TENSOR_SYCL_FUSION_HPP
