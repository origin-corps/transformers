#pragma once

#include "metal-backend-device.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct quant_tensor_metal_op * quant_tensor_metal_op_t;

struct quant_tensor_metal_fusion; // forward decl (metal-backend-device.h)

quant_tensor_metal_op_t quant_tensor_metal_op_init(
        quant_tensor_metal_device_t dev,
        quant_tensor_metal_cmd_buf_t cmd_buf,
        struct quant_tensor_cgraph * gf,
        struct quant_tensor_metal_fusion_info * finfo,
        int  idx_start,
        int  idx_end,
        bool use_concurrency,
        bool use_capture,
        int  debug_graph);

void quant_tensor_metal_op_free(quant_tensor_metal_op_t ctx);

int quant_tensor_metal_op_n_nodes(quant_tensor_metal_op_t ctx);

int quant_tensor_metal_op_encode(quant_tensor_metal_op_t ctx, int idx);

//
// available ops:
//

// tokens per expert
size_t quant_tensor_metal_op_mul_mat_id_extra_tpe(const struct quant_tensor_tensor * op);

// id map [n_tokens, n_expert]
size_t quant_tensor_metal_op_mul_mat_id_extra_ids(const struct quant_tensor_tensor * op);

// return true if we should use the FA vector kernel for this op
bool quant_tensor_metal_op_flash_attn_ext_use_vec(const struct quant_tensor_tensor * op);

size_t quant_tensor_metal_op_flash_attn_ext_extra_pad(const struct quant_tensor_tensor * op);
size_t quant_tensor_metal_op_flash_attn_ext_extra_blk(const struct quant_tensor_tensor * op);
size_t quant_tensor_metal_op_flash_attn_ext_extra_tmp(const struct quant_tensor_tensor * op);
size_t quant_tensor_metal_op_flash_attn_ext_extra_kv_f16(const struct quant_tensor_tensor * op);
size_t quant_tensor_metal_op_flash_attn_ext_extra_idx(const struct quant_tensor_tensor * op);
size_t quant_tensor_metal_op_flash_attn_ext_extra_rows(const struct quant_tensor_tensor * op);

size_t quant_tensor_metal_op_argmax_extra(const struct quant_tensor_tensor * op);

// return true if the top-k op uses the radix path
bool quant_tensor_metal_op_top_k_use_radix(const struct quant_tensor_tensor * op);

size_t quant_tensor_metal_op_top_k_extra(const struct quant_tensor_tensor * op);

size_t quant_tensor_metal_op_conv_2d_extra_tmp(const struct quant_tensor_tensor * op);

int quant_tensor_metal_op_concat            (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_repeat            (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_acc               (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_unary             (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_glu               (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_sum               (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_sum_rows          (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_cumsum            (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_get_rows          (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_set_rows          (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_diag              (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_lightning_indexer (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_top_k_mask        (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_dsv4_hc           (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_soft_max          (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_ssm_conv          (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_ssm_scan          (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_rwkv              (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_gated_delta_net   (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_solve_tri         (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_set               (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_cpy               (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_pool_1d           (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_pool_2d           (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_fwht              (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_mul_mat           (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_mul_mat_id        (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_add_id            (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_flash_attn_ext    (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_bin               (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_silu_back         (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_l2_norm           (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_group_norm        (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_norm              (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_rope              (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_im2col            (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_conv_2d           (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_conv_2d_dw        (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_conv_3d           (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_conv_transpose_1d (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_conv_transpose_2d (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_col2im_1d         (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_snake_fused       (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_upscale           (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_pad               (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_pad_reflect_1d    (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_roll              (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_arange            (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_timestep_embedding(quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_argmax            (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_argsort           (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_top_k             (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_topk_moe          (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_moe_reduce        (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_tri               (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_opt_step_adamw    (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_opt_step_sgd      (quant_tensor_metal_op_t ctx, int idx);
int quant_tensor_metal_op_count_equal       (quant_tensor_metal_op_t ctx, int idx);

#ifdef __cplusplus
}
#endif
