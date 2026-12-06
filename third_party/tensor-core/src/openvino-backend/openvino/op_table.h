#pragma once

#include "node_context.h"

namespace ov {
namespace frontend {
namespace quant_tensor {

namespace op {

#define QUANT_TENSOR_OP_CONVERTER(op) OutputVector op(const NodeContext & context)

QUANT_TENSOR_OP_CONVERTER(translate_add);
QUANT_TENSOR_OP_CONVERTER(translate_arange);
QUANT_TENSOR_OP_CONVERTER(translate_cont);
QUANT_TENSOR_OP_CONVERTER(translate_concat);
QUANT_TENSOR_OP_CONVERTER(translate_add_id);
QUANT_TENSOR_OP_CONVERTER(translate_div);
QUANT_TENSOR_OP_CONVERTER(translate_fill);
QUANT_TENSOR_OP_CONVERTER(translate_get_rows);
QUANT_TENSOR_OP_CONVERTER(translate_im2col);
QUANT_TENSOR_OP_CONVERTER(translate_im2col_3d);
QUANT_TENSOR_OP_CONVERTER(translate_mulmat);
QUANT_TENSOR_OP_CONVERTER(translate_mul_mat_id);
QUANT_TENSOR_OP_CONVERTER(translate_moe_tiled);
QUANT_TENSOR_OP_CONVERTER(translate_permute);
QUANT_TENSOR_OP_CONVERTER(translate_reshape);
QUANT_TENSOR_OP_CONVERTER(translate_rms_norm);
QUANT_TENSOR_OP_CONVERTER(translate_norm);
QUANT_TENSOR_OP_CONVERTER(translate_l2_norm);
QUANT_TENSOR_OP_CONVERTER(translate_sum_rows);
QUANT_TENSOR_OP_CONVERTER(translate_sqr);
QUANT_TENSOR_OP_CONVERTER(translate_rope);
QUANT_TENSOR_OP_CONVERTER(translate_scale);
QUANT_TENSOR_OP_CONVERTER(translate_sqrt);
QUANT_TENSOR_OP_CONVERTER(translate_unary_softplus);
QUANT_TENSOR_OP_CONVERTER(translate_soft_max);
QUANT_TENSOR_OP_CONVERTER(translate_transpose);
QUANT_TENSOR_OP_CONVERTER(translate_view);
QUANT_TENSOR_OP_CONVERTER(translate_glu_swiglu);
QUANT_TENSOR_OP_CONVERTER(translate_glu_swiglu_oai);
QUANT_TENSOR_OP_CONVERTER(translate_glu_swiglu_clamp);
QUANT_TENSOR_OP_CONVERTER(translate_glu_geglu);
QUANT_TENSOR_OP_CONVERTER(translate_glu_geglu_quick);
QUANT_TENSOR_OP_CONVERTER(translate_set_rows);
QUANT_TENSOR_OP_CONVERTER(translate_cpy);
QUANT_TENSOR_OP_CONVERTER(translate_argmax);
QUANT_TENSOR_OP_CONVERTER(translate_argsort);
QUANT_TENSOR_OP_CONVERTER(translate_top_k);
QUANT_TENSOR_OP_CONVERTER(translate_flash_attn_ext);
QUANT_TENSOR_OP_CONVERTER(translate_clamp);
QUANT_TENSOR_OP_CONVERTER(translate_pad);
QUANT_TENSOR_OP_CONVERTER(translate_ssm_conv);
QUANT_TENSOR_OP_CONVERTER(translate_ssm_scan);
QUANT_TENSOR_OP_CONVERTER(translate_gated_delta_net);
// The device runs GatedDeltaNet with a gate per key dimension; otherwise the translator falls back to its reference loop
bool gdn_per_key_gate_supported();
OutputVector translate_recurrent_gated_delta_net_replay(const NodeContext & context, const OutputVector & banks);
QUANT_TENSOR_OP_CONVERTER(translate_repeat);
QUANT_TENSOR_OP_CONVERTER(translate_cumsum);
QUANT_TENSOR_OP_CONVERTER(translate_set);
QUANT_TENSOR_OP_CONVERTER(translate_diag);
QUANT_TENSOR_OP_CONVERTER(translate_tri);
QUANT_TENSOR_OP_CONVERTER(translate_pool_1d);
QUANT_TENSOR_OP_CONVERTER(translate_pool_2d);
QUANT_TENSOR_OP_CONVERTER(translate_roll);
QUANT_TENSOR_OP_CONVERTER(translate_upscale);
QUANT_TENSOR_OP_CONVERTER(translate_mean);
QUANT_TENSOR_OP_CONVERTER(translate_sum);
QUANT_TENSOR_OP_CONVERTER(translate_unary_gelu);
QUANT_TENSOR_OP_CONVERTER(translate_unary_gelu_erf);
QUANT_TENSOR_OP_CONVERTER(translate_unary_gelu_quick);
QUANT_TENSOR_OP_CONVERTER(translate_unary_elu);
QUANT_TENSOR_OP_CONVERTER(translate_unary_hardsigmoid);
QUANT_TENSOR_OP_CONVERTER(translate_unary_step);
QUANT_TENSOR_OP_CONVERTER(translate_unary_round);
QUANT_TENSOR_OP_CONVERTER(translate_unary_expm1);
QUANT_TENSOR_OP_CONVERTER(translate_conv_2d);
QUANT_TENSOR_OP_CONVERTER(translate_conv_2d_dw);
QUANT_TENSOR_OP_CONVERTER(translate_conv_transpose_1d);
QUANT_TENSOR_OP_CONVERTER(translate_conv_transpose_2d);
QUANT_TENSOR_OP_CONVERTER(translate_conv_3d);

}  // namespace op

std::unordered_map<std::string, CreatorFunction> get_supported_ops();

}  // namespace quant_tensor
}  // namespace frontend
}  // namespace ov
