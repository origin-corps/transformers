#ifndef HTP_COMMON_H
#define HTP_COMMON_H

#include "htp-opnode.h"
#include "htp-repack.h"

extern int    opt_arch;
extern size_t opt_ndev;
extern size_t opt_nhvx;
extern int    opt_nhmx;
extern size_t opt_vmem;
extern int    opt_etm;
extern int    opt_verbose;
extern int    opt_profile;
extern bool   opt_hostbuf;
extern bool   opt_dma64;
extern int    opt_power_mode;

extern size_t opt_mbuf_dyn;
extern size_t opt_mbuf_static;
extern size_t opt_mbuf_total;

extern int    opt_mm_select;
extern int    opt_mm_fwht;
extern int    opt_fa_select;
extern int    opt_fa_split;
extern int    opt_li_select;
extern int    opt_gdn_select;
extern int    opt_ssm_select;
extern int    opt_ar_select;
extern int    opt_ar_scatter;

extern int    opt_opbatch;
extern int    opt_opqueue;
extern int    opt_optrace;
extern int    opt_oppoll;
extern int    opt_opfusion;
extern int    opt_oplower;
extern int    opt_rt_repack;

#ifndef HEX_VERBOSE
#define HEX_VERBOSE(...) \
    if (opt_verbose) QUANT_TENSOR_LOG_DEBUG(__VA_ARGS__)
#endif

static inline uint32_t quant_tensor_hexagon_tensor_get_flags(const struct quant_tensor_tensor * t) {
    return (uint32_t) (uintptr_t) t->extra;
}

static inline void quant_tensor_hexagon_tensor_set_flags(struct quant_tensor_tensor * t, uint32_t flags) {
    t->extra = (void *) (uintptr_t) (quant_tensor_hexagon_tensor_get_flags(t) | flags);
}

static inline void quant_tensor_hexagon_tensor_clear_flags(struct quant_tensor_tensor * t, uint32_t flags) {
    t->extra = (void *) (uintptr_t) (quant_tensor_hexagon_tensor_get_flags(t) & ~flags);
}

static inline bool quant_tensor_hexagon_tensor_is_fuseable(const struct quant_tensor_tensor * t) {
    return (quant_tensor_hexagon_tensor_get_flags(t) & HTP_TENSOR_FUSEABLE) != 0;
}

static inline bool quant_tensor_hexagon_tensor_is_tiled(const struct quant_tensor_tensor * t) {
    return (quant_tensor_hexagon_tensor_get_flags(t) & HTP_TENSOR_TILED) != 0;
}

static inline const struct quant_tensor_tensor * htp_tensor_root(const struct quant_tensor_tensor * t) {
    while (t && t->view_src) {
        t = t->view_src;
    }
    return t;
}

static inline void quant_tensor_hexagon_tensor_clear_lowered(struct quant_tensor_tensor * t) {
    for (; t != nullptr; t = t->view_src) {
        quant_tensor_hexagon_tensor_clear_flags(t, HTP_TENSOR_LOWERED_F16);
    }
}

static inline bool quant_tensor_hexagon_tensor_is_lowered_f16(const struct quant_tensor_tensor * t) {
    return t && (quant_tensor_hexagon_tensor_get_flags(t) & HTP_TENSOR_LOWERED_F16) != 0;
}

static inline bool htp_tensor_is_stored_f16(const struct quant_tensor_tensor * t) {
    return t && t->type == QUANT_TENSOR_TYPE_F32 &&
           (quant_tensor_hexagon_tensor_is_lowered_f16(t) || quant_tensor_hexagon_tensor_is_lowered_f16(htp_tensor_root(t)));
}

static inline enum quant_tensor_type htp_effective_type(const struct quant_tensor_tensor * t) {
    return quant_tensor_hexagon_tensor_is_lowered_f16(t) ? QUANT_TENSOR_TYPE_F16 : t->type;
}

static inline uint8_t * htp_tensor_data_ptr(const struct quant_tensor_tensor * t) {
    if (!quant_tensor_hexagon_tensor_is_lowered_f16(t) || !t->view_src) {
        return (uint8_t *) t->data;
    }
    const struct quant_tensor_tensor * root = htp_tensor_root(t);
    return (uint8_t *) root->data + ((const uint8_t *) t->data - (const uint8_t *) root->data) / 2;
}

static inline size_t htp_tensor_nbytes(const struct quant_tensor_tensor * t) {
    return quant_tensor_hexagon_tensor_is_lowered_f16(t) ? (quant_tensor_nbytes(t) / 2) : quant_tensor_nbytes(t);
}

// Lower a tagged F32 tensor to F16 on the stack and clear HTP_TENSOR_LOWERED_F16 so lowering is idempotent.
static inline struct quant_tensor_tensor htp_tensor_lower_f16(const struct quant_tensor_tensor * t) {
    struct quant_tensor_tensor m = *t;
    if (quant_tensor_hexagon_tensor_is_lowered_f16(t)) {
        m.type = QUANT_TENSOR_TYPE_F16;
        for (int d = 0; d < QUANT_TENSOR_MAX_DIMS; ++d) {
            m.nb[d] /= 2;
        }
        m.view_offs /= 2;
        m.data       = htp_tensor_data_ptr(t);
        m.extra      = (void *) (uintptr_t) (quant_tensor_hexagon_tensor_get_flags(t) & ~HTP_TENSOR_LOWERED_F16);
    }
    return m;
}

static inline bool quant_tensor_hexagon_tensor_can_tile(const struct quant_tensor_tensor * t) {
    if (opt_rt_repack == 0) {
        return false;
    }
    if (!quant_tensor_op_is_empty(t->op)) {
        return false;
    }
    if (t->buffer) {
        if (quant_tensor_backend_buft_is_host(t->buffer->buft) ||
            quant_tensor_backend_buffer_get_usage(t->buffer) == QUANT_TENSOR_BACKEND_BUFFER_USAGE_COMPUTE) {
            return false;
        }
    }
    return htp_is_tiled_weight_tensor(t);
}

static inline bool quant_tensor_hexagon_tensor_will_tile(const struct quant_tensor_tensor * t) {
    return quant_tensor_hexagon_tensor_is_tiled(t) || quant_tensor_hexagon_tensor_can_tile(t);
}

static inline bool htp_tensors_overlap(const struct quant_tensor_tensor * a, const struct quant_tensor_tensor * b) {
    const uintptr_t a0 = (uintptr_t) htp_tensor_data_ptr(a);
    const uintptr_t b0 = (uintptr_t) htp_tensor_data_ptr(b);
    const uintptr_t a1 = a0 + htp_tensor_nbytes(a);
    const uintptr_t b1 = b0 + htp_tensor_nbytes(b);

    return a0 < b1 && b0 < a1;
}

struct quant_tensor_hexagon_session;

const char * htp_session_name(const struct quant_tensor_hexagon_session * sess);
size_t       htp_session_vtcm_size(const struct quant_tensor_hexagon_session * sess);
uint32_t     htp_session_n_hvx(const struct quant_tensor_hexagon_session * sess);
uint32_t     htp_session_n_hmx(const struct quant_tensor_hexagon_session * sess);
uint32_t     htp_session_mdev_count(const struct quant_tensor_hexagon_session * sess);

htp_op_code  htp_op_remap(const struct quant_tensor_tensor * t);

enum htp_mm_scale_mode {
    HTP_MM_SCALE_NONE = 0,
    HTP_MM_SCALE_PER_TENSOR,
    HTP_MM_SCALE_PER_CHANNEL,
    HTP_MM_SCALE_PER_EXPERT,
    HTP_MM_SCALE_PER_CHANNEL_EXPERT,
};

// classify weight scale (src_scale(op, 0)) of QUANT_TENSOR_OP_MUL_MAT / QUANT_TENSOR_OP_MUL_MAT_ID
static inline enum htp_mm_scale_mode htp_get_mm_scale_mode(const struct quant_tensor_tensor * op) {
    const struct quant_tensor_tensor * scale = quant_tensor_get_src_scale(op, 0);
    if (!scale) {
        return HTP_MM_SCALE_NONE;
    }
    if (quant_tensor_is_scalar(scale)) {
        return HTP_MM_SCALE_PER_TENSOR;
    }
    if (op->op == QUANT_TENSOR_OP_MUL_MAT_ID) {
        const int64_t n_out    = op->src[0]->ne[1];
        const int64_t n_expert = op->src[0]->ne[2];
        if (scale->ne[0] == n_out && scale->ne[1] == n_expert && scale->ne[2] == 1 && scale->ne[3] == 1) {
            return HTP_MM_SCALE_PER_CHANNEL_EXPERT;
        }
        if (quant_tensor_is_vector(scale) && scale->ne[0] == n_expert) {
            return HTP_MM_SCALE_PER_EXPERT;
        }
        QUANT_TENSOR_ABORT("invalid MUL_MAT_ID weight scale shape");
    }
    if (quant_tensor_is_vector(scale) && scale->ne[0] == op->src[0]->ne[1]) {
        return HTP_MM_SCALE_PER_CHANNEL;
    }
    QUANT_TENSOR_ABORT("invalid MUL_MAT weight scale shape");
}

#endif // HTP_COMMON_H
