#ifndef HTP_REPACK_H
#define HTP_REPACK_H

#include <stddef.h>
#include <stdint.h>

#include "quant_tensor.h"
#include "htp/htp-tensor.h"

static inline bool htp_is_tiled_weight_type(enum quant_tensor_type type) {
    return type == QUANT_TENSOR_TYPE_Q1_0  || type == QUANT_TENSOR_TYPE_Q2_0   ||
           type == QUANT_TENSOR_TYPE_Q4_0  || type == QUANT_TENSOR_TYPE_Q4_1   ||
           type == QUANT_TENSOR_TYPE_Q5_0  || type == QUANT_TENSOR_TYPE_Q5_1   ||
           type == QUANT_TENSOR_TYPE_MXFP4 || type == QUANT_TENSOR_TYPE_IQ4_NL ||
           type == QUANT_TENSOR_TYPE_NVFP4 || type == QUANT_TENSOR_TYPE_IQ2_XXS ||
           type == QUANT_TENSOR_TYPE_Q8_0  || type == QUANT_TENSOR_TYPE_Q6_K   ||
           type == QUANT_TENSOR_TYPE_Q2_K  || type == QUANT_TENSOR_TYPE_Q3_K   ||
           type == QUANT_TENSOR_TYPE_Q4_K  || type == QUANT_TENSOR_TYPE_Q5_K   ||
           type == QUANT_TENSOR_TYPE_F16   || type == QUANT_TENSOR_TYPE_F32    ||
           type == QUANT_TENSOR_TYPE_BF16  || type == QUANT_TENSOR_TYPE_F8_E4M3;
}

static inline bool htp_is_quantized_weight_type(enum quant_tensor_type type) {
    return quant_tensor_is_quantized(type) || type == QUANT_TENSOR_TYPE_F8_E4M3;
}

static inline bool htp_is_tiled_weight_tensor(const struct quant_tensor_tensor * t) {
    if (!htp_is_tiled_weight_type(t->type)) {
        return false;
    }
    if (!quant_tensor_is_contiguous(t) || quant_tensor_is_view(t)) {
        return false;
    }
    if (t->ne[0] < 32 || (t->ne[0] % 32 != 0) || t->ne[3] != 1) {
        return false;
    }
    if (!htp_is_quantized_weight_type(t->type)) {
        return t->ne[1] > 1;
    }
    return true;
}

// Size of one tiled row in the DSP tiled layout. The Q3_K..Q6_K tiles store uncompressed scales/mins,
// so they are larger than the quant_tensor blocks. For the other tiled types (Q2_K included) the tile has the same size.
static inline size_t htp_tiled_row_size(enum quant_tensor_type type, int64_t ne0) {
    if (type == QUANT_TENSOR_TYPE_F16 || type == QUANT_TENSOR_TYPE_F32 || type == QUANT_TENSOR_TYPE_BF16) {
        return (size_t) ne0 * sizeof(quant_tensor_fp16_t);
    }
    if (type == QUANT_TENSOR_TYPE_Q6_K) {
        return (size_t) (ne0 / 32) * (HTP_TENSOR_TILE_SIZE_Q6_K / 32);
    }
    if (type == QUANT_TENSOR_TYPE_Q2_0) {
        return (size_t) (ne0 / 64) * 18;
    }
    if (type == QUANT_TENSOR_TYPE_Q4_K) {
        return (size_t) (ne0 / 32) * (HTP_TENSOR_TILE_SIZE_Q4_K / 32);
    }
    if (type == QUANT_TENSOR_TYPE_Q5_K) {
        return (size_t) (ne0 / 32) * (HTP_TENSOR_TILE_SIZE_Q5_K / 32);
    }
    if (type == QUANT_TENSOR_TYPE_Q3_K) {
        return (size_t) (ne0 / 32) * (HTP_TENSOR_TILE_SIZE_Q3_K / 32);
    }
    return quant_tensor_row_size(type, ne0);
}

void htp_repack_tensor_tiled(struct quant_tensor_tensor * t, const void * data, size_t size);
void htp_unpack_tensor_tiled(void * data, const struct quant_tensor_tensor * t, size_t offset, size_t size);

#endif // HTP_REPACK_H
