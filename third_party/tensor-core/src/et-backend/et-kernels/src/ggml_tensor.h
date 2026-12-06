// ET kernel entry-point parameter structs and tensor helpers.

#ifndef QUANT_TENSOR_TENSOR_H
#define QUANT_TENSOR_TENSOR_H

#include <stddef.h>
#include <stdint.h>

#include "quant_tensor.h"

struct quant_tensor_et_binary_params {
    struct quant_tensor_tensor src0;
    struct quant_tensor_tensor src1;
    struct quant_tensor_tensor dst;
};

// bias.data == NULL -> unfused MUL_MAT; otherwise dst = mat_mul(...) + bias.
struct quant_tensor_et_mm_q8_params {
    struct quant_tensor_tensor src0;
    struct quant_tensor_tensor src1;
    struct quant_tensor_tensor dst;
    struct quant_tensor_tensor bias;
};

struct quant_tensor_et_mul_mat_id_params {
    struct quant_tensor_tensor src0;  // [K, M, n_expert]
    struct quant_tensor_tensor src1;  // [K, n_expert_used, batch]
    struct quant_tensor_tensor src2;  // [n_expert_used, batch] (I32 expert indices)
    struct quant_tensor_tensor dst;   // [M, n_expert_used, batch, 1]
};

// ne[i] == 1 axes are skipped: their stride is unobservable.
static inline int quant_tensor_tensor_is_contiguous(const struct quant_tensor_tensor * t, int type_size) {
    int64_t expected = type_size;
    for (int i = 0; i < QUANT_TENSOR_MAX_DIMS; i++) {
        if (t->ne[i] > 1 && (int64_t) t->nb[i] != expected) {
            return 0;
        }
        expected *= t->ne[i];
    }
    return 1;
}

#endif  // QUANT_TENSOR_TENSOR_H
