#pragma once

#include "quant_tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

struct quant_tensor_metal_buffer_id {
    void * metal; // id<MTLBuffer>
    size_t offs;
};

typedef struct quant_tensor_metal_device * quant_tensor_metal_device_t;

//
// MTLFunctionConstantValues wrapper
//

typedef struct quant_tensor_metal_cv * quant_tensor_metal_cv_t;

quant_tensor_metal_cv_t quant_tensor_metal_cv_init(void);
void quant_tensor_metal_cv_free(quant_tensor_metal_cv_t cv);

void quant_tensor_metal_cv_set_int16(quant_tensor_metal_cv_t cv, int16_t value, int32_t idx);
void quant_tensor_metal_cv_set_int32(quant_tensor_metal_cv_t cv, int32_t value, int32_t idx);
void quant_tensor_metal_cv_set_bool (quant_tensor_metal_cv_t cv, bool    value, int32_t idx);

//
// MTLComputePipelineState wrapper
//

typedef struct quant_tensor_metal_pipeline * quant_tensor_metal_pipeline_t;

quant_tensor_metal_pipeline_t quant_tensor_metal_pipeline_init(void);
void quant_tensor_metal_pipeline_free(quant_tensor_metal_pipeline_t pipeline);

// a collection of pipelines
typedef struct quant_tensor_metal_pipelines * quant_tensor_metal_pipelines_t;

quant_tensor_metal_pipelines_t quant_tensor_metal_pipelines_init(void);
void quant_tensor_metal_pipelines_free(quant_tensor_metal_pipelines_t ppls);

void                  quant_tensor_metal_pipelines_add(quant_tensor_metal_pipelines_t ppls, const char * name, quant_tensor_metal_pipeline_t pipeline);
quant_tensor_metal_pipeline_t quant_tensor_metal_pipelines_get(quant_tensor_metal_pipelines_t ppls, const char * name);

struct quant_tensor_metal_pipeline_with_params {
    quant_tensor_metal_pipeline_t pipeline;

    int nsg;

    int nr0;
    int nr1;

    size_t smem;

    bool c4;
    bool cnt;
};

int quant_tensor_metal_pipeline_max_theads_per_threadgroup(struct quant_tensor_metal_pipeline_with_params pipeline);

//
// MTLCommandBuffer wrapper
//

typedef void * quant_tensor_metal_cmd_buf_t;

//
// MTLComputeCommandEncoder wrapper
//

typedef struct quant_tensor_metal_encoder * quant_tensor_metal_encoder_t;

quant_tensor_metal_encoder_t quant_tensor_metal_encoder_init(quant_tensor_metal_cmd_buf_t cmd_buf_raw, bool concurrent);
void quant_tensor_metal_encoder_free(quant_tensor_metal_encoder_t encoder);

void quant_tensor_metal_encoder_debug_group_push(quant_tensor_metal_encoder_t encoder, const char * name);
void quant_tensor_metal_encoder_debug_group_pop (quant_tensor_metal_encoder_t encoder);

void quant_tensor_metal_encoder_set_pipeline(quant_tensor_metal_encoder_t encoder, struct quant_tensor_metal_pipeline_with_params pipeline);

void quant_tensor_metal_encoder_set_bytes (quant_tensor_metal_encoder_t encoder, void * data, size_t size, int idx);
void quant_tensor_metal_encoder_set_buffer(quant_tensor_metal_encoder_t encoder, struct quant_tensor_metal_buffer_id buffer, int idx);

void quant_tensor_metal_encoder_set_threadgroup_memory_size(quant_tensor_metal_encoder_t encoder, size_t size, int idx);

void quant_tensor_metal_encoder_dispatch_threadgroups(quant_tensor_metal_encoder_t encoder, int tg0, int tg1, int tg2, int tptg0, int tptg1, int tptg2);

void quant_tensor_metal_encoder_memory_barrier(quant_tensor_metal_encoder_t encoder);

void quant_tensor_metal_encoder_end_encoding(quant_tensor_metal_encoder_t encoder);

//
// MTLLibrary wrapper
//

typedef struct quant_tensor_metal_library * quant_tensor_metal_library_t;

quant_tensor_metal_library_t quant_tensor_metal_library_init            (quant_tensor_metal_device_t dev);
quant_tensor_metal_library_t quant_tensor_metal_library_init_from_source(quant_tensor_metal_device_t dev, const char * source, bool verbose);

void quant_tensor_metal_library_free(quant_tensor_metal_library_t lib);

quant_tensor_metal_device_t quant_tensor_metal_library_get_device(quant_tensor_metal_library_t lib);

struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline    (quant_tensor_metal_library_t lib, const char * name);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_compile_pipeline(quant_tensor_metal_library_t lib, const char * base, const char * name, quant_tensor_metal_cv_t cv);

struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_base              (quant_tensor_metal_library_t lib, enum quant_tensor_op op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_cpy               (quant_tensor_metal_library_t lib, enum quant_tensor_type tsrc, enum quant_tensor_type tdst);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_mul_mat_scale     (quant_tensor_metal_library_t lib);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_pool_1d           (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op, enum quant_tensor_op_pool op_pool);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_pool_2d           (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op, enum quant_tensor_op_pool op_pool);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_get_rows          (quant_tensor_metal_library_t lib, enum quant_tensor_type tsrc);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_set_rows          (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_diag              (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_repeat            (quant_tensor_metal_library_t lib, enum quant_tensor_type tsrc);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_concat            (quant_tensor_metal_library_t lib, enum quant_tensor_type tsrc);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_unary             (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_silu_back         (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_glu               (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_sum               (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_sum_rows          (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_cumsum_blk        (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_cumsum_add        (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_tri               (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_soft_max          (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_lightning_indexer (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_top_k_mask        (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op, bool fill, bool has_score, bool has_blocks, bool has_extra, bool vec);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_dsv4_hc           (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_ssm_conv          (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op, int32_t nc, bool use_silu);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_ssm_conv_batched  (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op, int ssm_conv_bs, int32_t nc, bool use_silu);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_ssm_scan          (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op, bool tail);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_ssm_scan_ssd_mma  (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_rwkv              (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_gated_delta_net   (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_solve_tri         (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_mul_mv_ext        (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op, int nsg, int nxpsg, int r1ptg);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_mul_mv_mma        (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op, int nsg, int nt, int rt, bool add);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_mul_mv_mma_auto   (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op, bool add);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_mul_mm            (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_mul_mv            (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_mul_mm_id_map0    (quant_tensor_metal_library_t lib, int ne02, int ne20);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_mul_mm_id_zero    (quant_tensor_metal_library_t lib);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_mul_mm_id         (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_mul_mv_id         (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_argmax            (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_argmax_part       (quant_tensor_metal_library_t lib);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_argmax_final      (quant_tensor_metal_library_t lib);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_argsort           (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_argsort_merge     (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_fwht              (quant_tensor_metal_library_t lib, int n, enum quant_tensor_type tsrc);

struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_top_k             (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_top_k_radix       (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_top_k_merge       (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_topk_moe          (quant_tensor_metal_library_t lib, int32_t n_expert, int32_t top_k, bool with_norm, int32_t gating, bool pbias);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_moe_reduce        (quant_tensor_metal_library_t lib, int32_t n_expert_used);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_bin               (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op, int32_t n_fuse);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_bin_one           (quant_tensor_metal_library_t lib, enum quant_tensor_op op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_l2_norm           (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_group_norm        (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_norm              (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op, int32_t n_fuse);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_norm_scale        (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_rope              (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_im2col            (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_conv_transpose_1d (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_conv_transpose_2d (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_col2im_1d         (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_snake             (quant_tensor_metal_library_t lib, enum quant_tensor_type type);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_conv_2d           (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_conv_2d_mm        (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_conv_2d_mm_reduce (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_conv_2d_dw        (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op, bool tiled);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_conv_3d           (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_upscale           (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_pad               (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_pad_reflect_1d    (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_roll              (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_arange            (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_timestep_embedding(quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_opt_step_adamw    (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_opt_step_sgd      (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_memset            (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);
struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_count_equal       (quant_tensor_metal_library_t lib, const struct quant_tensor_tensor * op);

struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_flash_attn_ext_pad(
        quant_tensor_metal_library_t lib,
        const struct quant_tensor_tensor * op,
        bool    has_mask,
        int32_t ncpsg);

struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_flash_attn_ext_kv_f16(
        quant_tensor_metal_library_t lib,
        const struct quant_tensor_tensor * op);

struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_flash_attn_ext_blk(
        quant_tensor_metal_library_t lib,
        const struct quant_tensor_tensor * op,
        int32_t nqptg,
        int32_t ncpsg);

struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_flash_attn_ext_tensor(
        quant_tensor_metal_library_t lib,
        const struct quant_tensor_tensor * op,
        bool has_mask,
        bool has_sinks,
        bool has_bias,
        bool has_scap);

struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_flash_attn_ext(
        quant_tensor_metal_library_t lib,
        const struct quant_tensor_tensor * op,
        bool    has_mask,
        bool    has_sinks,
        bool    has_bias,
        bool    has_scap,
        bool    has_kvpad,
        int32_t nsg,
        bool    use_kv_f16,
        int32_t ns10,
        int32_t ns20);

struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_flash_attn_ext_rows(
        quant_tensor_metal_library_t lib,
        const struct quant_tensor_tensor * op);

struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_flash_attn_ext_vec_idx(
        quant_tensor_metal_library_t lib,
        const struct quant_tensor_tensor * op);

struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_flash_attn_ext_vec(
        quant_tensor_metal_library_t lib,
        const struct quant_tensor_tensor * op,
        bool    has_mask,
        bool    has_sinks,
        bool    has_bias,
        bool    has_scap,
        bool    has_kvpad,
        bool    has_sparse,
        bool    has_rows,
        int32_t nqpsg,
        int32_t ne,
        int32_t nsg,
        int32_t nwg,
        bool    use_kv_f16,
        int32_t ns10,
        int32_t ns20);

struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_flash_attn_ext_vec_reduce(
        quant_tensor_metal_library_t lib,
        const struct quant_tensor_tensor * op,
        int32_t dv,
        int32_t nwg);

// MTLResidencySet wrapper

typedef void * quant_tensor_metal_rset_t;

// a collection of residency sets (non-owning)
typedef struct quant_tensor_metal_rsets * quant_tensor_metal_rsets_t;

quant_tensor_metal_rsets_t quant_tensor_metal_rsets_init(quant_tensor_metal_device_t dev);
void quant_tensor_metal_rsets_free(quant_tensor_metal_rsets_t rsets);

//
// device
//

enum quant_tensor_metal_device_id {
    QUANT_TENSOR_METAL_DEVICE_GENERIC = 0,

    QUANT_TENSOR_METAL_DEVICE_M1,
    QUANT_TENSOR_METAL_DEVICE_M1_PRO,
    QUANT_TENSOR_METAL_DEVICE_M1_MAX,
    QUANT_TENSOR_METAL_DEVICE_M1_ULTRA,
    QUANT_TENSOR_METAL_DEVICE_M2,
    QUANT_TENSOR_METAL_DEVICE_M2_PRO,
    QUANT_TENSOR_METAL_DEVICE_M2_MAX,
    QUANT_TENSOR_METAL_DEVICE_M2_ULTRA,
    QUANT_TENSOR_METAL_DEVICE_M3,
    QUANT_TENSOR_METAL_DEVICE_M3_PRO,
    QUANT_TENSOR_METAL_DEVICE_M3_MAX,
    QUANT_TENSOR_METAL_DEVICE_M3_ULTRA,
    QUANT_TENSOR_METAL_DEVICE_M4,
    QUANT_TENSOR_METAL_DEVICE_M4_PRO,
    QUANT_TENSOR_METAL_DEVICE_M4_MAX,
    QUANT_TENSOR_METAL_DEVICE_M5,
    QUANT_TENSOR_METAL_DEVICE_M5_PRO,
    QUANT_TENSOR_METAL_DEVICE_M5_MAX,
    QUANT_TENSOR_METAL_DEVICE_M5_ULTRA,
    QUANT_TENSOR_METAL_DEVICE_A18_PRO,
};

const char * quant_tensor_metal_device_id_token(enum quant_tensor_metal_device_id id);

struct quant_tensor_metal_device_props {
    int device;
    int device_phys;
    int device_virt;
    char name[128];
    char desc[128];

    size_t max_buffer_size;
    size_t max_working_set_size;
    size_t max_theadgroup_memory_size;

    bool has_simdgroup_reduction;
    bool has_simdgroup_mm;
    bool has_unified_memory;
    bool has_bfloat;
    bool has_tensor;
    bool use_residency_sets;
    bool use_shared_buffers;

    enum quant_tensor_metal_device_id device_id;
    int gpu_family;

    int op_offload_min_batch_size;
};

typedef struct quant_tensor_metal_event * quant_tensor_metal_event_t;

void quant_tensor_metal_event_encode_signal(quant_tensor_metal_event_t ev, quant_tensor_metal_cmd_buf_t cmd_buf);
void quant_tensor_metal_event_encode_wait  (quant_tensor_metal_event_t ev, quant_tensor_metal_cmd_buf_t cmd_buf);

quant_tensor_metal_device_t quant_tensor_metal_device_init(int device, int n_devices);
void quant_tensor_metal_device_free(quant_tensor_metal_device_t dev);

quant_tensor_metal_device_t quant_tensor_metal_device_get(int device, int n_devices);

void * quant_tensor_metal_device_get_obj  (quant_tensor_metal_device_t dev); // id<MTLDevice>
void * quant_tensor_metal_device_get_queue(quant_tensor_metal_device_t dev); // id<MTLCommandQueue>

quant_tensor_metal_library_t quant_tensor_metal_device_get_library(quant_tensor_metal_device_t dev);

void quant_tensor_metal_device_rsets_add(quant_tensor_metal_device_t dev, quant_tensor_metal_rset_t rset);
void quant_tensor_metal_device_rsets_rm (quant_tensor_metal_device_t dev, quant_tensor_metal_rset_t rset);

void quant_tensor_metal_device_rsets_keep_alive(quant_tensor_metal_device_t dev);

quant_tensor_metal_event_t quant_tensor_metal_device_event_init(quant_tensor_metal_device_t dev);
void quant_tensor_metal_device_event_free(quant_tensor_metal_device_t dev, quant_tensor_metal_event_t ev);
void quant_tensor_metal_device_event_synchronize(quant_tensor_metal_device_t dev, quant_tensor_metal_event_t ev);

void quant_tensor_metal_device_get_memory(quant_tensor_metal_device_t dev, size_t * free, size_t * total);
bool quant_tensor_metal_device_supports_op(quant_tensor_metal_device_t dev, const struct quant_tensor_tensor * op);

const struct quant_tensor_metal_device_props * quant_tensor_metal_device_get_props(quant_tensor_metal_device_t dev);

struct quant_tensor_metal_fusion_info;

// the device-owned fusion debugging context (NULL unless fusion debugging is enabled)
struct quant_tensor_metal_fusion_info * quant_tensor_metal_device_get_fusion_info(quant_tensor_metal_device_t dev);

//
// device buffers
//

typedef struct quant_tensor_metal_buffer * quant_tensor_metal_buffer_t;

quant_tensor_metal_buffer_t quant_tensor_metal_buffer_init(quant_tensor_metal_device_t dev, size_t size, bool shared);
quant_tensor_metal_buffer_t quant_tensor_metal_buffer_map (quant_tensor_metal_device_t dev, void * ptr, size_t size, size_t max_tensor_size);

void   quant_tensor_metal_buffer_free     (quant_tensor_metal_buffer_t buf);
void * quant_tensor_metal_buffer_get_base (quant_tensor_metal_buffer_t buf);
bool   quant_tensor_metal_buffer_is_shared(quant_tensor_metal_buffer_t buf);

void   quant_tensor_metal_buffer_memset_tensor(quant_tensor_metal_buffer_t buf, struct quant_tensor_tensor * tensor, uint8_t value, size_t offset, size_t size);
void   quant_tensor_metal_buffer_set_tensor   (quant_tensor_metal_buffer_t buf, struct quant_tensor_tensor * tensor, const void * data, size_t offset, size_t size);
void   quant_tensor_metal_buffer_get_tensor   (quant_tensor_metal_buffer_t buf, const struct quant_tensor_tensor * tensor, void * data, size_t offset, size_t size);
void   quant_tensor_metal_buffer_set_tensor_n (quant_tensor_metal_buffer_t buf, struct quant_tensor_tensor * const * tensors, const void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors);
void   quant_tensor_metal_buffer_get_tensor_n (quant_tensor_metal_buffer_t buf, const struct quant_tensor_tensor * const * tensors,       void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors);
bool   quant_tensor_metal_buffer_cpy_tensor   (quant_tensor_metal_buffer_t buf, const struct quant_tensor_tensor * src, struct quant_tensor_tensor * dst);
bool   quant_tensor_metal_buffer_cpy_tensor_n (quant_tensor_metal_buffer_t buf, const struct quant_tensor_tensor * const * srcs, struct quant_tensor_tensor * const * dsts, size_t n_tensors);
void   quant_tensor_metal_buffer_clear        (quant_tensor_metal_buffer_t buf, uint8_t value);

// finds the Metal buffer that contains the tensor data on the GPU device
// the assumption is that there is 1-to-1 mapping between the host and device memory buffers, so we can find the
// Metal buffer based on the host memory pointer
//
struct quant_tensor_metal_buffer_id quant_tensor_metal_buffer_get_id(quant_tensor_metal_buffer_t buf, const struct quant_tensor_tensor * t);

#ifdef __cplusplus
}
#endif
