#include "metal-backend-device.h"
#include "metal-backend-common.h"

#include "metal-backend-impl.h"
#include "metal-backend-tuning.h"

#include "quant_tensor_impl.h"

#include <cassert>
#include <memory>
#include <string>
#include <unordered_map>

struct quant_tensor_metal_device_deleter {
    void operator()(quant_tensor_metal_device_t ctx) {
        quant_tensor_metal_device_free(ctx);
    }
};

typedef std::unique_ptr<quant_tensor_metal_device, quant_tensor_metal_device_deleter> quant_tensor_metal_device_ptr;

quant_tensor_metal_device_t quant_tensor_metal_device_get(int device, int n_devices) {
    static std::vector<quant_tensor_metal_device_ptr> devs;

    devs.emplace_back(quant_tensor_metal_device_init(device, n_devices));

    return devs.back().get();
}

struct quant_tensor_metal_pipelines {
    std::unordered_map<std::string, quant_tensor_metal_pipeline_t> data;
};

quant_tensor_metal_pipelines_t quant_tensor_metal_pipelines_init(void) {
    quant_tensor_metal_pipelines_t res = new quant_tensor_metal_pipelines();

    return res;
}

void quant_tensor_metal_pipelines_free(quant_tensor_metal_pipelines_t ppls) {
    if (!ppls) {
        return;
    }

    for (auto it = ppls->data.begin(); it != ppls->data.end(); ++it) {
        quant_tensor_metal_pipeline_free(it->second);
    }

    delete ppls;
}

void quant_tensor_metal_pipelines_add(quant_tensor_metal_pipelines_t ppls, const char * name, quant_tensor_metal_pipeline_t pipeline) {
    ppls->data[name] = pipeline;
}

quant_tensor_metal_pipeline_t quant_tensor_metal_pipelines_get(quant_tensor_metal_pipelines_t ppls, const char * name) {
    const auto it = ppls->data.find(name);
    if (it == ppls->data.end()) {
        return nullptr;
    }

    return it->second;
}

struct quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_base(quant_tensor_metal_library_t lib, quant_tensor_op op) {
    char base[256];
    char name[256];

    const char * op_str = "undefined";
    switch (op) {
        case QUANT_TENSOR_OP_ADD_ID: op_str = "add_id"; break;
        default: QUANT_TENSOR_ABORT("fatal error");
    };

    snprintf(base, 256, "kernel_%s", op_str);
    snprintf(name, 256, "%s", base);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_cpy(quant_tensor_metal_library_t lib, quant_tensor_type tsrc, quant_tensor_type tdst) {
    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_cpy_%s_%s", quant_tensor_type_name(tsrc), quant_tensor_type_name(tdst));
    snprintf(name, 256, "%s", base);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_mul_mat_scale(quant_tensor_metal_library_t lib) {
    const char * name = "kernel_mul_mat_scale";

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, name, name, nullptr);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_pool_1d(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op, quant_tensor_op_pool op_pool) {
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(op->src[0]));
    QUANT_TENSOR_ASSERT(op->src[0]->type == QUANT_TENSOR_TYPE_F32 && op->src[0]->type == op->type);

    const char * pool_str = "undefined";
    switch (op_pool) {
        case QUANT_TENSOR_OP_POOL_AVG: pool_str = "avg"; break;
        case QUANT_TENSOR_OP_POOL_MAX: pool_str = "max"; break;
        default: QUANT_TENSOR_ASSERT(false && "not implemented");
    };

    char base[256];
    char name[256];

    snprintf(base, sizeof(base), "kernel_pool_1d_%s_%s", pool_str, quant_tensor_type_name(op->src[0]->type));
    snprintf(name, sizeof(name), "%s", base);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_pool_2d(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op, quant_tensor_op_pool op_pool) {
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(op->src[0]));
    QUANT_TENSOR_ASSERT(op->src[0]->type == QUANT_TENSOR_TYPE_F32 && op->src[0]->type == op->type);

    const char * pool_str = "undefined";
    switch (op_pool) {
        case QUANT_TENSOR_OP_POOL_AVG: pool_str = "avg"; break;
        case QUANT_TENSOR_OP_POOL_MAX: pool_str = "max"; break;
        default: QUANT_TENSOR_ASSERT(false && "not implemented");
    };

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_pool_2d_%s_%s", pool_str, quant_tensor_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_get_rows(quant_tensor_metal_library_t lib, quant_tensor_type tsrc) {
    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_get_rows_%s", quant_tensor_type_name(tsrc));
    snprintf(name, 256, "%s", base);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_set_rows(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    char base[256];
    char name[256];

    const auto tsrc = op->src[0]->type;
    const auto tidx = op->src[1]->type;
    const auto tdst = op->type;

    snprintf(base, 256, "kernel_set_rows_%s_%s_%s", quant_tensor_type_name(tsrc), quant_tensor_type_name(tidx), quant_tensor_type_name(tdst));
    snprintf(name, 256, "%s", base);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_diag(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    char base[256];
    char name[256];

    const int n = op->src[0]->ne[0];

    snprintf(base, 256, "kernel_diag_%s", quant_tensor_type_name(op->src[0]->type));
    snprintf(name, 256, "%s_n=%d", base, n);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    res.nsg  = 1;
    res.smem = 0;

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_repeat(quant_tensor_metal_library_t lib, quant_tensor_type tsrc) {
    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_repeat_%s", quant_tensor_type_name(tsrc));
    snprintf(name, 256, "%s", base);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_concat(quant_tensor_metal_library_t lib, quant_tensor_type tsrc) {
    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_concat_%s", quant_tensor_type_name(tsrc));
    snprintf(name, 256, "%s", base);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_unary(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    char base[256];
    char name[256];

    int op_num = -1;

    switch (op->op) {
        case QUANT_TENSOR_OP_SCALE:      op_num = OP_UNARY_NUM_SCALE;      break;
        case QUANT_TENSOR_OP_FILL:       op_num = OP_UNARY_NUM_FILL;       break;
        case QUANT_TENSOR_OP_CLAMP:      op_num = OP_UNARY_NUM_CLAMP;      break;
        case QUANT_TENSOR_OP_SQR:        op_num = OP_UNARY_NUM_SQR;        break;
        case QUANT_TENSOR_OP_SQRT:       op_num = OP_UNARY_NUM_SQRT;       break;
        case QUANT_TENSOR_OP_SIN:        op_num = OP_UNARY_NUM_SIN;        break;
        case QUANT_TENSOR_OP_COS:        op_num = OP_UNARY_NUM_COS;        break;
        case QUANT_TENSOR_OP_LOG:        op_num = OP_UNARY_NUM_LOG;        break;
        case QUANT_TENSOR_OP_LEAKY_RELU: op_num = OP_UNARY_NUM_LEAKY_RELU; break;
        case QUANT_TENSOR_OP_UNARY:
            switch (quant_tensor_get_unary_op(op)) {
                case QUANT_TENSOR_UNARY_OP_TANH:        op_num = OP_UNARY_NUM_TANH;        break;
                case QUANT_TENSOR_UNARY_OP_RELU:        op_num = OP_UNARY_NUM_RELU;        break;
                case QUANT_TENSOR_UNARY_OP_SIGMOID:     op_num = OP_UNARY_NUM_SIGMOID;     break;
                case QUANT_TENSOR_UNARY_OP_GELU:        op_num = OP_UNARY_NUM_GELU;        break;
                case QUANT_TENSOR_UNARY_OP_GELU_ERF:    op_num = OP_UNARY_NUM_GELU_ERF;    break;
                case QUANT_TENSOR_UNARY_OP_GELU_QUICK:  op_num = OP_UNARY_NUM_GELU_QUICK;  break;
                case QUANT_TENSOR_UNARY_OP_SILU:        op_num = OP_UNARY_NUM_SILU;        break;
                case QUANT_TENSOR_UNARY_OP_ELU:         op_num = OP_UNARY_NUM_ELU;         break;
                case QUANT_TENSOR_UNARY_OP_NEG:         op_num = OP_UNARY_NUM_NEG;         break;
                case QUANT_TENSOR_UNARY_OP_ABS:         op_num = OP_UNARY_NUM_ABS;         break;
                case QUANT_TENSOR_UNARY_OP_SGN:         op_num = OP_UNARY_NUM_SGN;         break;
                case QUANT_TENSOR_UNARY_OP_STEP:        op_num = OP_UNARY_NUM_STEP;        break;
                case QUANT_TENSOR_UNARY_OP_HARDSWISH:   op_num = OP_UNARY_NUM_HARDSWISH;   break;
                case QUANT_TENSOR_UNARY_OP_HARDSIGMOID: op_num = OP_UNARY_NUM_HARDSIGMOID; break;
                case QUANT_TENSOR_UNARY_OP_EXP:         op_num = OP_UNARY_NUM_EXP;         break;
                case QUANT_TENSOR_UNARY_OP_SOFTPLUS:    op_num = OP_UNARY_NUM_SOFTPLUS;    break;
                case QUANT_TENSOR_UNARY_OP_EXPM1:       op_num = OP_UNARY_NUM_EXPM1;       break;
                case QUANT_TENSOR_UNARY_OP_FLOOR:       op_num = OP_UNARY_NUM_FLOOR;       break;
                case QUANT_TENSOR_UNARY_OP_CEIL:        op_num = OP_UNARY_NUM_CEIL;        break;
                case QUANT_TENSOR_UNARY_OP_ROUND:       op_num = OP_UNARY_NUM_ROUND;       break;
                case QUANT_TENSOR_UNARY_OP_TRUNC:       op_num = OP_UNARY_NUM_TRUNC;       break;
                case QUANT_TENSOR_UNARY_OP_XIELU:       op_num = OP_UNARY_NUM_XIELU;       break;
                default: QUANT_TENSOR_ABORT("fatal error");
            } break;
        default: QUANT_TENSOR_ABORT("fatal error");
    };

    const char * t0_str = quant_tensor_type_name(op->src[0]->type);
    const char * t_str  = quant_tensor_type_name(op->type);

    const bool is_c4 = op->src[0]->ne[0] % 4 == 0;
    const bool is_cnt = quant_tensor_is_contiguous(op->src[0]) && quant_tensor_nelements(op) < 32768;

    snprintf(base, 256, "kernel_unary_%s_%s%s", t0_str, t_str, is_c4 ? "_4" : "");
    snprintf(name, 256, "%s_op=%d_cnt=%d", base, op_num, is_cnt);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        quant_tensor_metal_cv_t cv = quant_tensor_metal_cv_init();

        quant_tensor_metal_cv_set_int16(cv, op_num, FC_UNARY + 0);
        quant_tensor_metal_cv_set_bool (cv, is_cnt, FC_UNARY + 1);

        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, cv);

        quant_tensor_metal_cv_free(cv);
    }

    res.c4  = is_c4;
    res.cnt = is_cnt;

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_glu(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous_1(op->src[0]));

    char base[256];
    char name[256];

    const char * op_str = "undefined";
    switch (op->op) {
        case QUANT_TENSOR_OP_GLU:
            switch (quant_tensor_get_glu_op(op)) {
                case QUANT_TENSOR_GLU_OP_REGLU:        op_str = "reglu";        break;
                case QUANT_TENSOR_GLU_OP_GEGLU:        op_str = "geglu";        break;
                case QUANT_TENSOR_GLU_OP_SWIGLU:       op_str = "swiglu";       break;
                case QUANT_TENSOR_GLU_OP_SWIGLU_OAI:   op_str = "swiglu_oai";   break;
                case QUANT_TENSOR_GLU_OP_GEGLU_ERF:    op_str = "geglu_erf";    break;
                case QUANT_TENSOR_GLU_OP_GEGLU_QUICK:  op_str = "geglu_quick";  break;
                case QUANT_TENSOR_GLU_OP_SWIGLU_CLAMP: op_str = "swiglu_clamp"; break;
                default: QUANT_TENSOR_ABORT("fatal error");
            } break;
        default: QUANT_TENSOR_ABORT("fatal error");
    };

    snprintf(base, 256, "kernel_%s_%s", op_str, quant_tensor_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_sum(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    assert(op->op == QUANT_TENSOR_OP_SUM);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_op_sum_%s", quant_tensor_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_sum_rows(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous_rows(op->src[0]));

    char base[256];
    char name[256];

    int op_num = -1;

    switch (op->op) {
        case QUANT_TENSOR_OP_SUM_ROWS: op_num = OP_SUM_ROWS_NUM_SUM_ROWS; break;
        case QUANT_TENSOR_OP_MEAN:     op_num = OP_SUM_ROWS_NUM_MEAN;     break;
        default: QUANT_TENSOR_ABORT("fatal error");
    };

    const char * t0_str = quant_tensor_type_name(op->src[0]->type);
    const char * t_str  = quant_tensor_type_name(op->type);

    const bool is_short = op->src[0]->ne[0] <= N_SHORT_ROW_NCOLS;
    const bool is_c4    = op->src[0]->ne[0] % 4 == 0 && !is_short;

    snprintf(base, 256, "kernel_sum_rows_%s%s_%s%s", is_short ? "short_" : "", t0_str, t_str, is_c4 ? "_4" : "");
    snprintf(name, 256, "%s_op=%d", base, op_num);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        quant_tensor_metal_cv_t cv = quant_tensor_metal_cv_init();

        quant_tensor_metal_cv_set_int16(cv, op_num, FC_SUM_ROWS + 0);

        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, cv);

        quant_tensor_metal_cv_free(cv);
    }

    res.smem = is_short ? 0 : 32*sizeof(float);

    if (is_c4) {
        res.smem *= 4;
    }

    res.c4  = is_c4;

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_cumsum_blk(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    QUANT_TENSOR_ASSERT(op->op == QUANT_TENSOR_OP_CUMSUM);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_cumsum_blk_%s", quant_tensor_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_cumsum_add(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    QUANT_TENSOR_ASSERT(op->op == QUANT_TENSOR_OP_CUMSUM);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_cumsum_add_%s", quant_tensor_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_tri(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    QUANT_TENSOR_ASSERT(op->op == QUANT_TENSOR_OP_TRI);
    QUANT_TENSOR_ASSERT(op->src[0]->nb[0] == quant_tensor_type_size(op->src[0]->type));

    char base[256];
    char name[256];

    const char * op_str = "tri";
    const int ttype = op->op_params[0];

    snprintf(base, 256, "kernel_%s_%s_%d", op_str, quant_tensor_type_name(op->src[0]->type), ttype);

    snprintf(name, 256, "%s", base);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_soft_max(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    QUANT_TENSOR_ASSERT(!op->src[1] || op->src[1]->type == QUANT_TENSOR_TYPE_F16 || op->src[1]->type == QUANT_TENSOR_TYPE_F32);

    char base[256];
    char name[256];

    const char * suffix = "";

    const bool is_short = op->src[0]->ne[0] <= N_SHORT_ROW_NCOLS;

    if (op->src[0]->ne[0] % 4 == 0 && !is_short) {
        suffix = "_4";
    }

    const quant_tensor_type tsrc1 = op->src[1] ? op->src[1]->type : QUANT_TENSOR_TYPE_F32;

    snprintf(base, 256, "kernel_soft_max_%s%s%s", is_short ? "short_" : "", quant_tensor_type_name(tsrc1), suffix);
    snprintf(name, 256, "%s", base);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    res.smem = is_short ? 0 : 32*sizeof(float);

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_lightning_indexer(
        quant_tensor_metal_library_t lib,
        const quant_tensor_tensor * op) {
    QUANT_TENSOR_ASSERT(op->op == QUANT_TENSOR_OP_LIGHTNING_INDEXER);

    char base[256];
    char name[256];

    const int16_t nh = op->src[0]->ne[1];

    snprintf(base, 256, "kernel_lightning_indexer_%s", quant_tensor_type_name(op->src[1]->type));
    snprintf(name, 256, "%s_nh=%d", base, nh);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        quant_tensor_metal_cv_t cv = quant_tensor_metal_cv_init();

        quant_tensor_metal_cv_set_int16(cv, nh, FC_LIGHTNING_INDEXER + 0);

        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, cv);

        quant_tensor_metal_cv_free(cv);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_top_k_mask(
        quant_tensor_metal_library_t lib,
        const quant_tensor_tensor * op,
        bool    fill,
        bool    has_score,
        bool    has_blocks,
        bool    has_extra,
        bool    vec) {
    QUANT_TENSOR_ASSERT(op->op == QUANT_TENSOR_OP_TOP_K_MASK);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_top_k_mask%s_%s", fill ? "_fill" : "", quant_tensor_type_name(op->type));

    quant_tensor_metal_pipeline_with_params res;

    quant_tensor_metal_cv_t cv = quant_tensor_metal_cv_init();

    if (fill) {
        snprintf(name, 256, "%s_vec=%d", base, vec ? 1 : 0);

        quant_tensor_metal_cv_set_bool(cv, vec, FC_TOP_K_MASK + 3);
    } else {
        snprintf(name, 256, "%s_sc=%d_bl=%d_ex=%d", base, has_score ? 1 : 0, has_blocks ? 1 : 0, has_extra ? 1 : 0);

        quant_tensor_metal_cv_set_bool(cv, has_score,  FC_TOP_K_MASK + 0);
        quant_tensor_metal_cv_set_bool(cv, has_blocks, FC_TOP_K_MASK + 1);
        quant_tensor_metal_cv_set_bool(cv, has_extra,  FC_TOP_K_MASK + 2);
    }

    res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, cv);
    }

    quant_tensor_metal_cv_free(cv);

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_dsv4_hc(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    char name[256];
    const char * base = nullptr;

    switch (op->op) {
        case QUANT_TENSOR_OP_DSV4_HC_COMB:
            base = "kernel_dsv4_hc_comb_f32";
            snprintf(name, 256, "%s", base);
            break;
        case QUANT_TENSOR_OP_DSV4_HC_PRE:
            base = quant_tensor_get_op_params_i32(op, 1) != 0 ? "kernel_dsv4_hc_pre_gated_f32" : "kernel_dsv4_hc_pre_f32";
            snprintf(name, 256, "%s_n_hc=%d", base, (int) op->src[0]->ne[1]);
            break;
        case QUANT_TENSOR_OP_DSV4_HC_POST:
            base = op->src[3] ? "kernel_dsv4_hc_post_f32" : "kernel_dsv4_hc_post_nocomb_f32";
            snprintf(name, 256, "%s", base);
            break;
        default:
            QUANT_TENSOR_ABORT("fatal error");
    }

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        quant_tensor_metal_cv_t cv = nullptr;

        if (op->op == QUANT_TENSOR_OP_DSV4_HC_PRE) {
            cv = quant_tensor_metal_cv_init();
            quant_tensor_metal_cv_set_int32(cv, (int32_t) op->src[0]->ne[1], FC_DSV4_HC + 0);
        }

        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, cv);

        if (cv) {
            quant_tensor_metal_cv_free(cv);
        }
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_ssm_conv(
        quant_tensor_metal_library_t lib, const quant_tensor_tensor * op, int32_t nc, bool use_silu) {
    QUANT_TENSOR_ASSERT(op->src[0]->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(op->src[1]->type == QUANT_TENSOR_TYPE_F32);

    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(op->src[0]));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(op->src[1]));

    char base[256];
    char name[256];

    const char * suffix = "";

    if (op->src[1]->ne[0] % 4 == 0) {
        suffix = "_4";
    }

    snprintf(base, 256, "kernel_ssm_conv_%s_%s%s", quant_tensor_type_name(op->src[0]->type), quant_tensor_type_name(op->src[1]->type), suffix);
    snprintf(name, 256, "%s_nc=%d_silu=%d", base, nc, use_silu ? 1 : 0);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        quant_tensor_metal_cv_t cv = quant_tensor_metal_cv_init();
        quant_tensor_metal_cv_set_bool(cv, use_silu, FC_SSM_CONV + 1);
        quant_tensor_metal_cv_set_int32(cv, nc,      FC_SSM_CONV + 2);

        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, cv);

        quant_tensor_metal_cv_free(cv);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_ssm_conv_batched(
        quant_tensor_metal_library_t lib, const quant_tensor_tensor * op, int ssm_conv_bs, int32_t nc, bool use_silu) {
    QUANT_TENSOR_ASSERT(op->src[0]->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(op->src[1]->type == QUANT_TENSOR_TYPE_F32);

    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(op->src[0]));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(op->src[1]));

    char base[256];
    char name[256];

    const char * suffix = "";
    if (op->src[1]->ne[0] % 4 == 0) {
        suffix = "_4";
    }

    snprintf(base, 256, "kernel_ssm_conv_%s_%s_batched%s", quant_tensor_type_name(op->src[0]->type), quant_tensor_type_name(op->src[1]->type), suffix);
    snprintf(name, 256, "%s_ssm_conv_bs=%d_nc=%d_silu=%d", base, ssm_conv_bs, nc, use_silu ? 1 : 0);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        quant_tensor_metal_cv_t cv = quant_tensor_metal_cv_init();

        quant_tensor_metal_cv_set_int16(cv, ssm_conv_bs, FC_SSM_CONV + 0);
        quant_tensor_metal_cv_set_bool(cv, use_silu,     FC_SSM_CONV + 1);
        quant_tensor_metal_cv_set_int32(cv, nc,          FC_SSM_CONV + 2);

        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, cv);

        quant_tensor_metal_cv_free(cv);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_ssm_scan(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op, bool tail)  {
    QUANT_TENSOR_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);

    char base[256];
    char name[256];

    const int nsg = (ne00 + 31)/32;

    snprintf(base, 256, "kernel_ssm_scan_%s%s", quant_tensor_type_name(op->src[0]->type), tail ? "_tail" : "");
    snprintf(name, 256, "%s_nsg=%d", base, nsg);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    // Shared memory layout:
    // - sgptg * NW floats for partial sums (nsg * 32)
    // - sgptg floats for shared_x_dt (nsg)
    // - sgptg floats for shared_dA (nsg)
    // Total: nsg * (32 + 2) floats
    res.smem = QUANT_TENSOR_PAD((32 + 2)*sizeof(float)*nsg, 16);

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_ssm_scan_ssd_mma(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op)  {
    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_ssm_scan_ssd_mma_%s", quant_tensor_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    // acs/exp(acs)/state-decay vectors + dtX + SAM rows + two 8x8 tiles per simdgroup
    res.smem = (3*OP_SSM_SCAN_SSD_CS +
                OP_SSM_SCAN_SSD_CS*OP_SSM_SCAN_SSD_HD +
                OP_SSM_SCAN_SSD_NSG*8*OP_SSM_SCAN_SSD_CS +
                OP_SSM_SCAN_SSD_NSG*2*8*8)*sizeof(float);

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_rwkv(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    char base[256];
    char name[256];

    const int64_t C = op->ne[0];
    const int64_t H = op->src[0]->ne[1];

    switch (op->op) {
        case QUANT_TENSOR_OP_RWKV_WKV6:
            {
                QUANT_TENSOR_ASSERT(op->src[5]->type == QUANT_TENSOR_TYPE_F32);
                QUANT_TENSOR_ASSERT(C % H == 0);
                QUANT_TENSOR_ASSERT(C / H == 64);

                snprintf(base, 256, "kernel_rwkv_wkv6_%s", quant_tensor_type_name(op->src[0]->type));
            } break;
        case QUANT_TENSOR_OP_RWKV_WKV7:
            {
                QUANT_TENSOR_ASSERT(op->src[6]->type == QUANT_TENSOR_TYPE_F32);
                QUANT_TENSOR_ASSERT(C % H == 0);
                QUANT_TENSOR_ASSERT(C / H == 64);

                snprintf(base, 256, "kernel_rwkv_wkv7_%s", quant_tensor_type_name(op->src[0]->type));
            } break;
        default:
            QUANT_TENSOR_ABORT("fatal error");
    }

    snprintf(name, 256, "%s", base);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_gated_delta_net(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    char base[256];
    char name[256];

    // v is src[2], dimensions: S_v = ne[0], H = ne[1]
    const int ne20 = op->src[2]->ne[0]; // S_v
    const int ne21 = op->src[2]->ne[1]; // H
    const int ne30 = op->src[3]->ne[0]; // G
    // state is src[5], 4D [S_v, S_v, H_v, n_seqs] (s0 only); K is op param 0.
    const int K = quant_tensor_get_op_params_i32(op, 0);
    // replay of pending tokens, see quant_tensor_gated_delta_net_ext
    const bool replay = op->src[6] != nullptr;

    const int nsg = op->src[2]->ne[0]/32;

    QUANT_TENSOR_ASSERT(op->src[5]->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(op->ne[0] == ne20 * ne21);
    QUANT_TENSOR_ASSERT(ne20 % 32 == 0);

    snprintf(base, 256, "kernel_gated_delta_net_%s_%d", quant_tensor_type_name(op->src[0]->type), nsg);
    snprintf(name, 256, "%s_ne20=%d_ne30=%d_K=%d_rep=%d", base, ne20, ne30, K, replay ? 1 : 0);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        quant_tensor_metal_cv_t cv = quant_tensor_metal_cv_init();

        quant_tensor_metal_cv_set_int16(cv, ne20,   FC_GATED_DELTA_NET + 0);
        quant_tensor_metal_cv_set_int16(cv, ne30,   FC_GATED_DELTA_NET + 1);
        quant_tensor_metal_cv_set_int16(cv, K,      FC_GATED_DELTA_NET + 2);
        quant_tensor_metal_cv_set_bool (cv, replay, FC_GATED_DELTA_NET + 3);

        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, cv);

        quant_tensor_metal_cv_free(cv);
    }

    res.nsg = nsg;

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_solve_tri(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    char base[256];
    char name[256];

    const int nsg = 8;
    const int n   = op->src[1]->ne[1];
    const int k   = op->src[1]->ne[0];

    snprintf(base, 256, "kernel_solve_tri_%s", quant_tensor_type_name(op->src[0]->type));
    snprintf(name, 256, "%s_nsg=%d_n=%d_k=%d", base, nsg, n, k);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        quant_tensor_metal_cv_t cv = quant_tensor_metal_cv_init();

        quant_tensor_metal_cv_set_int16(cv, nsg, FC_SOLVE_TRI + 0);
        quant_tensor_metal_cv_set_int16(cv, n,   FC_SOLVE_TRI + 1);
        quant_tensor_metal_cv_set_int16(cv, k,   FC_SOLVE_TRI + 2);

        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, cv);

        quant_tensor_metal_cv_free(cv);
    }

    res.nsg  = nsg;
    res.smem = QUANT_TENSOR_PAD(QUANT_TENSOR_PAD(n, 32)*nsg*sizeof(float), 16);

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_mul_mv_ext(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op, int nsg, int nxpsg, int r1ptg) {
    char base[256];
    char name[256];

    const quant_tensor_type tsrc0 = op->src[0]->type;
    const quant_tensor_type tsrc1 = op->src[1]->type;
    const int       ne12  = op->src[1]->ne[2];
    const int       r2    = ne12 / op->src[0]->ne[2];
    const int       r3    = op->src[1]->ne[3] / op->src[0]->ne[3];

    QUANT_TENSOR_ASSERT(ne12 <= INT16_MAX && r2 <= INT16_MAX && r3 <= INT16_MAX);

    snprintf(base, 256, "kernel_mul_mv_ext_%s_%s_r1_%d", quant_tensor_type_name(tsrc0), quant_tensor_type_name(tsrc1), r1ptg);
    snprintf(name, 256, "%s_nsg=%d_nxpsg=%d_ne12=%d_r2=%d_r3=%d", base, nsg, nxpsg, ne12, r2, r3);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        quant_tensor_metal_cv_t cv = quant_tensor_metal_cv_init();

        quant_tensor_metal_cv_set_int16(cv, nsg,            FC_MUL_MV + 0);
        quant_tensor_metal_cv_set_int16(cv, nxpsg,          FC_MUL_MV + 1);
        quant_tensor_metal_cv_set_int16(cv, (int16_t) ne12, FC_MUL_MV + 2);
        quant_tensor_metal_cv_set_int16(cv, (int16_t) r2,   FC_MUL_MV + 3);
        quant_tensor_metal_cv_set_int16(cv, (int16_t) r3,   FC_MUL_MV + 4);

        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, cv);

        quant_tensor_metal_cv_free(cv);
    }

    return res;
}

// threadgroups needed to fill the GPU
// QT-UNVERIFIED-GPU: dedup
static constexpr int64_t QUANT_TENSOR_METAL_MIN_THREADGROUPS = 128;

// few-row MMA mat-mul: 8x8 simdgroup matrices for the src1 rows of quant_tensor_metal_mul_mat_use_mma
static constexpr int     QUANT_TENSOR_METAL_MMA_TILE          = 8;
static constexpr int     QUANT_TENSOR_METAL_MMA_NT_MAX        = 4;
static constexpr int     QUANT_TENSOR_METAL_MMA_SMEM_MAX      = 16384;

// simdgroups per threadgroup for at most FEW_ROWS, at most MANY_ROWS, and more src0 rows
static constexpr int64_t QUANT_TENSOR_METAL_MMA_FEW_ROWS      = 64;
static constexpr int64_t QUANT_TENSOR_METAL_MMA_MANY_ROWS     = 6144;
static constexpr int     QUANT_TENSOR_METAL_MMA_NSG_FEW_ROWS  = 32;
static constexpr int     QUANT_TENSOR_METAL_MMA_NSG_MID_ROWS  = 16;
static constexpr int     QUANT_TENSOR_METAL_MMA_NSG_MANY_ROWS = 8;

struct quant_tensor_metal_mma_tiling {
    int nsg; // simdgroups per threadgroup, each over a slice of K
    int nt;  // 8-row src0 tiles per threadgroup
    int rt;  // 8-row src1 tiles per threadgroup
};

// halves n while it is above limit
static int quant_tensor_metal_halve_to_limit(int n, int64_t limit) {
    while (n > 1 && n > limit) {
        n /= 2;
    }
    return n;
}

static size_t quant_tensor_metal_mul_mv_mma_smem(int nsg, int nt, int rt) {
    // one 8x8 float simdgroup matrix per output tile
    constexpr size_t tile_bytes = 8*8*sizeof(float);
    return (size_t) nsg*nt*rt*tile_bytes;
}

// fewer src0 rows need more simdgroups per threadgroup (a finer K split) to fill the GPU.
// the tiles become narrower when the K-slice reduction buffer is too large or when too few threadgroups fill the GPU.
static quant_tensor_metal_mma_tiling quant_tensor_metal_op_mul_mat_mma_tiling(const quant_tensor_tensor * op) {
    const quant_tensor_type type = op->src[0]->type;
    const int64_t   ne00 = op->src[0]->ne[0];
    const int64_t   ne01 = op->src[0]->ne[1];

    quant_tensor_metal_mma_tiling res;
    res.rt = quant_tensor_metal_mul_mv_mma_rt(op);

    const int64_t n_steps = ne00/quant_tensor_metal_mul_mv_mma_k_step(type, res.rt);

    int nsg = QUANT_TENSOR_METAL_MMA_NSG_MANY_ROWS;
    if (ne01 <= QUANT_TENSOR_METAL_MMA_FEW_ROWS) {
        nsg = QUANT_TENSOR_METAL_MMA_NSG_FEW_ROWS;
    } else if (ne01 <= QUANT_TENSOR_METAL_MMA_MANY_ROWS) {
        nsg = QUANT_TENSOR_METAL_MMA_NSG_MID_ROWS;
    }
    res.nsg = quant_tensor_metal_halve_to_limit(nsg, n_steps);

    const int64_t nt_smem   = QUANT_TENSOR_METAL_MMA_SMEM_MAX/(int64_t) quant_tensor_metal_mul_mv_mma_smem(res.nsg, 1, res.rt);
    const int64_t nt_rows   = ne01/(QUANT_TENSOR_METAL_MIN_THREADGROUPS*QUANT_TENSOR_METAL_MMA_TILE);
    res.nt = quant_tensor_metal_halve_to_limit(QUANT_TENSOR_METAL_MMA_NT_MAX, std::min(nt_smem, nt_rows));

    return res;
}

// the pipeline for the tiling, with fewer simdgroups when the device cannot run that many threads
quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_mul_mv_mma_auto(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op, bool add) {
    quant_tensor_metal_mma_tiling tiling = quant_tensor_metal_op_mul_mat_mma_tiling(op);

    auto pipeline = quant_tensor_metal_library_get_pipeline_mul_mv_mma(lib, op, tiling.nsg, tiling.nt, tiling.rt, add);
    while (tiling.nsg > 1 && quant_tensor_metal_pipeline_max_theads_per_threadgroup(pipeline) < tiling.nsg*32) {
        tiling.nsg /= 2;
        pipeline = quant_tensor_metal_library_get_pipeline_mul_mv_mma(lib, op, tiling.nsg, tiling.nt, tiling.rt, add);
    }

    return pipeline;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_mul_mv_mma(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op, int nsg, int nt, int rt, bool add) {
    char base[256];
    char name[256];

    const quant_tensor_type tsrc0 = op->src[0]->type;
    const quant_tensor_type tsrc1 = op->src[1]->type;
    const int       ne12  = op->src[1]->ne[2];
    const int       r2    = ne12 / op->src[0]->ne[2];
    const int       r3    = op->src[1]->ne[3] / op->src[0]->ne[3];

    QUANT_TENSOR_ASSERT(ne12 <= INT16_MAX && r2 <= INT16_MAX && r3 <= INT16_MAX);

    // the specialized kernels unroll over a compile-time row length
    const int ne00 = quant_tensor_metal_mul_mv_mma_kind(tsrc0, rt) != QUANT_TENSOR_METAL_MMA_KIND_GEN ? op->src[0]->ne[0] : 0;

    snprintf(base, 256, "kernel_mul_mv_mma_%s_%s_nt%d_rt%d", quant_tensor_type_name(tsrc0), quant_tensor_type_name(tsrc1), nt, rt);
    snprintf(name, 256, "%s_nsg=%d_ne12=%d_r2=%d_r3=%d_ne00=%d_add=%d", base, nsg, ne12, r2, r3, ne00, add);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        quant_tensor_metal_cv_t cv = quant_tensor_metal_cv_init();

        quant_tensor_metal_cv_set_int32(cv, ne00,           FC_MUL_MV_MMA + 4);
        quant_tensor_metal_cv_set_int16(cv, nsg,            FC_MUL_MV_MMA + 0);
        quant_tensor_metal_cv_set_int16(cv, (int16_t) ne12, FC_MUL_MV_MMA + 1);
        quant_tensor_metal_cv_set_int16(cv, (int16_t) r2,   FC_MUL_MV_MMA + 2);
        quant_tensor_metal_cv_set_int16(cv, (int16_t) r3,   FC_MUL_MV_MMA + 3);
        quant_tensor_metal_cv_set_bool (cv, add,            FC_MUL_MV_MMA + 5);

        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, cv);

        quant_tensor_metal_cv_free(cv);
    }

    res.nsg  = nsg;
    res.smem = quant_tensor_metal_mul_mv_mma_smem(nsg, nt, rt);

    res.nr0 = QUANT_TENSOR_METAL_MMA_TILE*nt;
    res.nr1 = QUANT_TENSOR_METAL_MMA_TILE*rt;

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_mul_mm(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    char base[256];
    char name[256];

    const quant_tensor_type tsrc0 = op->src[0]->type;
    const quant_tensor_type tsrc1 = op->src[1]->type;

    const bool bc_inp = op->src[0]->ne[0] % 32 != 0;

    constexpr int NRA = SZ_SIMDGROUP * N_MM_BLOCK_Y * N_MM_SIMD_GROUP_Y;
    constexpr int NRB = SZ_SIMDGROUP * N_MM_BLOCK_X * N_MM_SIMD_GROUP_X;

    const quant_tensor_metal_device_props * props_dev = quant_tensor_metal_device_get_props(quant_tensor_metal_library_get_device(lib));

    const bool has_tensor = props_dev->has_tensor;

    const bool prec_bf16 = props_dev->has_bfloat &&
        quant_tensor_prec_get_src(op, 1) == QUANT_TENSOR_PREC_BF16 && tsrc1 == QUANT_TENSOR_TYPE_F32 &&
        (has_tensor ? tsrc0 == QUANT_TENSOR_TYPE_F32 : tsrc0 != QUANT_TENSOR_TYPE_BF16);

    const bool prec_f32 = quant_tensor_prec_get_src(op, 1) == QUANT_TENSOR_PREC_F32 && tsrc1 == QUANT_TENSOR_TYPE_F32;

    const bool bc_out = has_tensor
        ? (op->ne[0] % NRA != 0 || op->ne[1] % NRB != 0)
        : (op->ne[0] % 64  != 0 || op->ne[1] % 32  != 0);

    QUANT_TENSOR_ASSERT(op->src[1]->ne[2] <= INT16_MAX && op->src[1]->ne[3] <= INT16_MAX);
    const int16_t ne12 = (int16_t) op->src[1]->ne[2];
    const int16_t ne13 = (int16_t) op->src[1]->ne[3];
    const int16_t r2   = (int16_t) (ne12 / op->src[0]->ne[2]);
    const int16_t r3   = (int16_t) (ne13 / op->src[0]->ne[3]);

    const bool use_tensor = has_tensor && !prec_f32;

    const char * infix = use_tensor ? "_tensor" : "";
    const char * suffix = prec_f32 ? "_prec_f32" : (prec_bf16 ? "_prec_bf16" : "");
    snprintf(base, 256, "kernel_mul_mm%s_%s_%s%s", infix, quant_tensor_type_name(tsrc0), quant_tensor_type_name(tsrc1), suffix);
    snprintf(name, 256, "%s_bci=%d_bco=%d_ne12=%d_ne13=%d_r2=%d_r3=%d",
             base, bc_inp, bc_out, ne12, ne13, r2, r3);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        quant_tensor_metal_cv_t cv = quant_tensor_metal_cv_init();

        quant_tensor_metal_cv_set_bool(cv, bc_inp, FC_MUL_MM + 0);
        quant_tensor_metal_cv_set_bool(cv, bc_out, FC_MUL_MM + 1);
        quant_tensor_metal_cv_set_int16(cv, ne12,  FC_MUL_MM + 2);
        quant_tensor_metal_cv_set_int16(cv, ne13,  FC_MUL_MM + 3);
        quant_tensor_metal_cv_set_int16(cv, r2,    FC_MUL_MM + 4);
        quant_tensor_metal_cv_set_int16(cv, r3,    FC_MUL_MM + 5);

        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, cv);

        quant_tensor_metal_cv_free(cv);
    }

    if (use_tensor) {
        res.nr0 = NRA;
        res.nr1 = NRB;

        const size_t smem_a = NRA * N_MM_NK_TOTAL * sizeof(quant_tensor_fp16_t);
        res.smem = smem_a;
    } else {
        res.nr0 = 64;
        res.nr1 = 32;

        res.smem = prec_f32 ? 12288 : (bc_out ? 8192 : (4096 + 2048));
    }

    res.nsg = N_MM_SIMD_GROUP_X * N_MM_SIMD_GROUP_Y;

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_mul_mv(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    QUANT_TENSOR_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    QUANT_TENSOR_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);

    char base[256];
    char name[256];

    int nsg = 0; // number of simdgroups
    int nr0 = 0; // number of src0 rows per simdgroup
    int nr1 = 1; // number of src1 rows per threadgroup

    size_t smem = 0; // shared memory

    const quant_tensor_type tsrc0 = op->src[0]->type;
    const quant_tensor_type tsrc1 = op->src[1]->type;

    const char * suffix = "";

    bool split = false;

    // use custom matrix x vector kernel
    switch (tsrc0) {
        case QUANT_TENSOR_TYPE_F32:
        case QUANT_TENSOR_TYPE_F16:
        case QUANT_TENSOR_TYPE_BF16:
            {
                if (ne00 < 32) {
                    nsg = 1;
                    nr0 = std::min(ne01, 32);
                    nr1 = 32/nr0;
                    suffix = "_short";
                } else {
                    nsg = std::min(4, (ne00 + 127) / 128);
                    nr0 = 2;
                    nr1 = 1;
                    smem = 32*sizeof(float)*nr0;
                    suffix = ne00 % 4 == 0 ? "_4" : "";
                }
            } break;
        case QUANT_TENSOR_TYPE_Q1_0:
            {
                nsg = N_SG_Q1_0;
                nr0 = N_R0_Q1_0;
            } break;
        case QUANT_TENSOR_TYPE_Q2_0:
            {
                nsg = N_SG_Q2_0;
                nr0 = N_R0_Q2_0;
            } break;
        case QUANT_TENSOR_TYPE_Q4_0:
            {
                nsg = N_SG_Q4_0;
                nr0 = N_R0_Q4_0;
            } break;
        case QUANT_TENSOR_TYPE_Q4_1:
            {
                nsg = N_SG_Q4_1;
                nr0 = N_R0_Q4_1;
            } break;
        case QUANT_TENSOR_TYPE_Q5_0:
            {
                nsg = N_SG_Q5_0;
                nr0 = N_R0_Q5_0;
            } break;
        case QUANT_TENSOR_TYPE_Q5_1:
            {
                nsg = N_SG_Q5_1;
                nr0 = N_R0_Q5_1;
            } break;
        case QUANT_TENSOR_TYPE_Q8_0:
            {
                nsg = N_SG_Q8_0;
                nr0 = N_R0_Q8_0;
                smem = 32*sizeof(float)*N_R0_Q8_0;
            } break;
        case QUANT_TENSOR_TYPE_MXFP4:
            {
                nsg = N_SG_MXFP4;
                nr0 = N_R0_MXFP4;
            } break;
        case QUANT_TENSOR_TYPE_NVFP4:
            {
                nsg = N_SG_NVFP4;
                nr0 = N_R0_NVFP4;
            } break;
        case QUANT_TENSOR_TYPE_Q2_K:
            {
                nsg = N_SG_Q2_K;
                nr0 = N_R0_Q2_K;
            } break;
        case QUANT_TENSOR_TYPE_Q3_K:
            {
                nsg = N_SG_Q3_K;
                nr0 = N_R0_Q3_K;
            } break;
        case QUANT_TENSOR_TYPE_Q4_K:
            {
                nsg = N_SG_Q4_K;
                nr0 = N_R0_Q4_K;
            } break;
        case QUANT_TENSOR_TYPE_Q5_K:
            {
                nsg = N_SG_Q5_K;
                nr0 = N_R0_Q5_K;
            } break;
        case QUANT_TENSOR_TYPE_Q6_K:
            {
                nsg = N_SG_Q6_K;
                nr0 = N_R0_Q6_K;
            } break;
        case QUANT_TENSOR_TYPE_IQ2_XXS:
            {
                nsg = N_SG_IQ2_XXS;
                nr0 = N_R0_IQ2_XXS;
                smem = 256*8+128;

                const int nb32 = ne00/32;
                if (nb32 < 32 && (32 % nb32) == 0) {
                    nr0 = N_R0_IQ2_XXS_SPLIT;
                    split = true;
                }
            } break;
        case QUANT_TENSOR_TYPE_IQ2_XS:
            {
                nsg = N_SG_IQ2_XS;
                nr0 = N_R0_IQ2_XS;
                smem = 512*8+128;

                const int nb32 = ne00/32;
                if (nb32 < 32 && (32 % nb32) == 0) {
                    nr0 = N_R0_IQ2_XS_SPLIT;
                    split = true;
                }
            } break;
        case QUANT_TENSOR_TYPE_IQ3_XXS:
            {
                nsg = N_SG_IQ3_XXS;
                nr0 = N_R0_IQ3_XXS;
                smem = 256*4+128;

                // split the rows across threads when there are fewer than 32 chunks per row
                const int nb32 = ne00/32;
                if (nb32 < 32 && (32 % nb32) == 0) {
                    nr0 = N_R0_IQ3_XXS_SPLIT;
                    split = true;
                }
            } break;
        case QUANT_TENSOR_TYPE_IQ3_S:
            {
                nsg = N_SG_IQ3_S;
                nr0 = N_R0_IQ3_S;
                smem = 512*4;

                const int nb32 = ne00/32;
                if (nb32 < 32 && (32 % nb32) == 0) {
                    nr0 = N_R0_IQ3_S_SPLIT;
                    split = true;
                }
            } break;
        case QUANT_TENSOR_TYPE_IQ2_S:
            {
                nsg = N_SG_IQ2_S;
                nr0 = N_R0_IQ2_S;

                const int nb32 = ne00/32;
                if (nb32 < 32 && (32 % nb32) == 0) {
                    nr0 = N_R0_IQ2_S_SPLIT;
                    split = true;
                }
            } break;
        case QUANT_TENSOR_TYPE_IQ1_S:
            {
                nsg = N_SG_IQ1_S;
                nr0 = N_R0_IQ1_S;

                const int nb32 = ne00/32;
                if (nb32 < 32 && (32 % nb32) == 0) {
                    nr0 = N_R0_IQ1_S_SPLIT;
                    split = true;
                }
            } break;
        case QUANT_TENSOR_TYPE_IQ1_M:
            {
                nsg = N_SG_IQ1_M;
                nr0 = N_R0_IQ1_M;

                const int nb32 = ne00/32;
                if (nb32 < 32 && (32 % nb32) == 0) {
                    nr0 = N_R0_IQ1_M_SPLIT;
                    split = true;
                }
            } break;
        case QUANT_TENSOR_TYPE_IQ4_NL:
            {
                nsg = N_SG_IQ4_NL;
                nr0 = N_R0_IQ4_NL;
                smem = 32*sizeof(float);
            } break;
        case QUANT_TENSOR_TYPE_IQ4_XS:
            {
                nsg = N_SG_IQ4_XS;
                nr0 = N_R0_IQ4_XS;
                smem = 32*sizeof(float);
            } break;
        case QUANT_TENSOR_TYPE_TQ2_0:
            {
                nsg = N_SG_TQ2_0;
                nr0 = N_R0_TQ2_0;
            } break;
        default:
            {
                QUANT_TENSOR_LOG_ERROR("Asserting on type %d\n", (int) tsrc0);
                QUANT_TENSOR_ABORT("not implemented");
            }
    };

    QUANT_TENSOR_ASSERT(ne12 <= INT16_MAX && ne13 <= INT16_MAX);
    const int16_t r2 = (int16_t) (ne12 / ne02);
    const int16_t r3 = (int16_t) (ne13 / ne03);

    snprintf(base, 256, "kernel_mul_mv_%s_%s%s", quant_tensor_type_name(tsrc0), quant_tensor_type_name(tsrc1), suffix);
    snprintf(name, 256, "%s_nsg=%d_ne12=%d_r2=%d_r3=%d_split=%d", base, nsg, ne12, r2, r3, split);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        quant_tensor_metal_cv_t cv = quant_tensor_metal_cv_init();

        quant_tensor_metal_cv_set_int16(cv, nsg,            FC_MUL_MV + 0);
        quant_tensor_metal_cv_set_int16(cv, (int16_t) ne12, FC_MUL_MV + 2);
        quant_tensor_metal_cv_set_int16(cv, r2,             FC_MUL_MV + 3);
        quant_tensor_metal_cv_set_int16(cv, r3,             FC_MUL_MV + 4);
        quant_tensor_metal_cv_set_bool (cv, split,          FC_MUL_MV + 5);

        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, cv);

        quant_tensor_metal_cv_free(cv);
    }

    res.nr0  = nr0;
    res.nr1  = nr1;
    res.nsg  = nsg;
    res.smem = smem;

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_mul_mm_id_map0(quant_tensor_metal_library_t lib, int ne02, int ne20) {
    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_mul_mm_id_map0_ne20_%d", ne20);
    snprintf(name, 256, "%s_ne02=%d", base, ne02);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        quant_tensor_metal_cv_t cv = quant_tensor_metal_cv_init();
        quant_tensor_metal_cv_set_int32(cv, ne02, FC_MUL_MM + 7);

        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, cv);

        quant_tensor_metal_cv_free(cv);
    }

    // per expert: entry count + base offset, followed by the staging of the ids of ntg tokens
    res.smem = 2*(size_t) ne02*sizeof(uint32_t) + (size_t) ne02*ne20*sizeof(uint16_t);
    res.smem = QUANT_TENSOR_PAD(res.smem, 16);

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_mul_mm_id_zero(quant_tensor_metal_library_t lib) {
    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, "kernel_mul_mm_id_zero");
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, "kernel_mul_mm_id_zero", "kernel_mul_mm_id_zero", nullptr);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_mul_mm_id(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    char base[256];
    char name[256];

    const quant_tensor_type tsrc0 = op->src[0]->type;
    const quant_tensor_type tsrc1 = op->src[1]->type;

    const quant_tensor_metal_device_props * props_dev = quant_tensor_metal_device_get_props(quant_tensor_metal_library_get_device(lib));

    const bool prec_bf16 = props_dev->has_bfloat &&
        quant_tensor_prec_get_src(op, 1) == QUANT_TENSOR_PREC_BF16 && tsrc1 == QUANT_TENSOR_TYPE_F32 &&
        tsrc0 != QUANT_TENSOR_TYPE_BF16 && tsrc0 != QUANT_TENSOR_TYPE_MXFP4 && tsrc0 != QUANT_TENSOR_TYPE_NVFP4;

    const bool prec_f32 = quant_tensor_prec_get_src(op, 1) == QUANT_TENSOR_PREC_F32 && tsrc1 == QUANT_TENSOR_TYPE_F32;

    const bool bc_inp = op->src[0]->ne[0] % 32 != 0;

    const bool use_tensor = props_dev->has_tensor && !prec_f32;

    const char * infix = use_tensor ? "_tensor" : "";
    const char * suffix = prec_f32 ? "_prec_f32" : (prec_bf16 ? "_prec_bf16" : "");
    snprintf(base, 256, "kernel_mul_mm_id%s_%s_%s%s", infix, quant_tensor_type_name(tsrc0), quant_tensor_type_name(tsrc1), suffix);
    snprintf(name, 256, "%s_bci=%d", base, bc_inp);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        quant_tensor_metal_cv_t cv = quant_tensor_metal_cv_init();

        quant_tensor_metal_cv_set_bool(cv, bc_inp, FC_MUL_MM + 0);

        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, cv);

        quant_tensor_metal_cv_free(cv);
    }

    res.smem = prec_f32 ? 12288 : 8192;

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_mul_mv_id(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    QUANT_TENSOR_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    QUANT_TENSOR_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);

    char base[256];
    char name[256];

    int nsg = 0; // number of simdgroups
    int nr0 = 0; // number of src0 rows per simdgroup
    int nr1 = 1; // number of src1 rows per threadgroup

    size_t smem = 0; // shared memory

    const quant_tensor_type tsrc0 = op->src[0]->type;
    const quant_tensor_type tsrc1 = op->src[1]->type;

    const char * suffix = "";

    bool split = false;

        // use custom matrix x vector kernel
    switch (tsrc0) {
        case QUANT_TENSOR_TYPE_F32:
        case QUANT_TENSOR_TYPE_F16:
        case QUANT_TENSOR_TYPE_BF16:
            {
                nsg = std::min(4, (ne00 + 127) / 128);
                nr0 = 2;
                nr1 = 1;
                smem = 32*sizeof(float)*nr0;
                suffix = ne00 % 4 == 0 ? "_4" : "";
            } break;
        case QUANT_TENSOR_TYPE_Q1_0:
            {
                nsg = N_SG_Q1_0;
                nr0 = N_R0_Q1_0;
            } break;
        case QUANT_TENSOR_TYPE_Q2_0:
            {
                nsg = N_SG_Q2_0;
                nr0 = N_R0_Q2_0;
            } break;
        case QUANT_TENSOR_TYPE_Q4_0:
            {
                nsg = N_SG_Q4_0;
                nr0 = N_R0_Q4_0;
            } break;
        case QUANT_TENSOR_TYPE_Q4_1:
            {
                nsg = N_SG_Q4_1;
                nr0 = N_R0_Q4_1;
            } break;
        case QUANT_TENSOR_TYPE_Q5_0:
            {
                nsg = N_SG_Q5_0;
                nr0 = N_R0_Q5_0;
            } break;
        case QUANT_TENSOR_TYPE_Q5_1:
            {
                nsg = N_SG_Q5_1;
                nr0 = N_R0_Q5_1;
            } break;
        case QUANT_TENSOR_TYPE_Q8_0:
            {
                nsg = N_SG_Q8_0;
                nr0 = N_R0_Q8_0;
                smem = 32*sizeof(float)*N_R0_Q8_0;
            } break;
        case QUANT_TENSOR_TYPE_MXFP4:
            {
                nsg = N_SG_MXFP4;
                nr0 = N_R0_MXFP4;
            } break;
        case QUANT_TENSOR_TYPE_NVFP4:
            {
                nsg = N_SG_NVFP4;
                nr0 = N_R0_NVFP4;
            } break;
        case QUANT_TENSOR_TYPE_Q2_K:
            {
                nsg = N_SG_Q2_K;
                nr0 = N_R0_Q2_K;
            } break;
        case QUANT_TENSOR_TYPE_Q3_K:
            {
                nsg = N_SG_Q3_K;
                nr0 = N_R0_Q3_K;
            } break;
        case QUANT_TENSOR_TYPE_Q4_K:
            {
                nsg = N_SG_Q4_K;
                nr0 = N_R0_Q4_K;
            } break;
        case QUANT_TENSOR_TYPE_Q5_K:
            {
                nsg = N_SG_Q5_K;
                nr0 = N_R0_Q5_K;
            } break;
        case QUANT_TENSOR_TYPE_Q6_K:
            {
                nsg = N_SG_Q6_K;
                nr0 = N_R0_Q6_K;
            } break;
        case QUANT_TENSOR_TYPE_IQ2_XXS:
            {
                nsg = N_SG_IQ2_XXS;
                nr0 = N_R0_IQ2_XXS;
                smem = 256*8+128;

                const int nb32 = ne00/32;
                if (nb32 < 32 && (32 % nb32) == 0) {
                    nr0 = N_R0_IQ2_XXS_SPLIT;
                    split = true;
                }
            } break;
        case QUANT_TENSOR_TYPE_IQ2_XS:
            {
                nsg = N_SG_IQ2_XS;
                nr0 = N_R0_IQ2_XS;
                smem = 512*8+128;

                const int nb32 = ne00/32;
                if (nb32 < 32 && (32 % nb32) == 0) {
                    nr0 = N_R0_IQ2_XS_SPLIT;
                    split = true;
                }
            } break;
        case QUANT_TENSOR_TYPE_IQ3_XXS:
            {
                nsg = N_SG_IQ3_XXS;
                nr0 = N_R0_IQ3_XXS;
                smem = 256*4+128;

                // split the rows across threads when there are fewer than 32 chunks per row
                const int nb32 = ne00/32;
                if (nb32 < 32 && (32 % nb32) == 0) {
                    nr0 = N_R0_IQ3_XXS_SPLIT;
                    split = true;
                }
            } break;
        case QUANT_TENSOR_TYPE_IQ3_S:
            {
                nsg = N_SG_IQ3_S;
                nr0 = N_R0_IQ3_S;
                smem = 512*4;

                const int nb32 = ne00/32;
                if (nb32 < 32 && (32 % nb32) == 0) {
                    nr0 = N_R0_IQ3_S_SPLIT;
                    split = true;
                }
            } break;
        case QUANT_TENSOR_TYPE_IQ2_S:
            {
                nsg = N_SG_IQ2_S;
                nr0 = N_R0_IQ2_S;

                const int nb32 = ne00/32;
                if (nb32 < 32 && (32 % nb32) == 0) {
                    nr0 = N_R0_IQ2_S_SPLIT;
                    split = true;
                }
            } break;
        case QUANT_TENSOR_TYPE_IQ1_S:
            {
                nsg = N_SG_IQ1_S;
                nr0 = N_R0_IQ1_S;

                const int nb32 = ne00/32;
                if (nb32 < 32 && (32 % nb32) == 0) {
                    nr0 = N_R0_IQ1_S_SPLIT;
                    split = true;
                }
            } break;
        case QUANT_TENSOR_TYPE_IQ1_M:
            {
                nsg = N_SG_IQ1_M;
                nr0 = N_R0_IQ1_M;

                const int nb32 = ne00/32;
                if (nb32 < 32 && (32 % nb32) == 0) {
                    nr0 = N_R0_IQ1_M_SPLIT;
                    split = true;
                }
            } break;
        case QUANT_TENSOR_TYPE_IQ4_NL:
            {
                nsg = N_SG_IQ4_NL;
                nr0 = N_R0_IQ4_NL;
                smem = 32*sizeof(float);
            } break;
        case QUANT_TENSOR_TYPE_IQ4_XS:
            {
                nsg = N_SG_IQ4_XS;
                nr0 = N_R0_IQ4_XS;
                smem = 32*sizeof(float);
            } break;
        case QUANT_TENSOR_TYPE_TQ2_0:
            {
                nsg = N_SG_TQ2_0;
                nr0 = N_R0_TQ2_0;
            } break;
        default:
            {
                QUANT_TENSOR_LOG_ERROR("Asserting on type %d\n", (int)op->src[2]->type);
                QUANT_TENSOR_ABORT("not implemented");
            }
    };

    snprintf(base, 256, "kernel_mul_mv_id_%s_%s%s", quant_tensor_type_name(tsrc0), quant_tensor_type_name(tsrc1), suffix);
    snprintf(name, 256, "%s_nsg=%d_split=%d", base, nsg, split);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        quant_tensor_metal_cv_t cv = quant_tensor_metal_cv_init();

        quant_tensor_metal_cv_set_int16(cv, nsg, FC_MUL_MV + 0);
        quant_tensor_metal_cv_set_int16(cv, 1,   FC_MUL_MV + 2);
        quant_tensor_metal_cv_set_int16(cv, 1,   FC_MUL_MV + 3);
        quant_tensor_metal_cv_set_int16(cv, 1,   FC_MUL_MV + 4);
        quant_tensor_metal_cv_set_bool (cv, split, FC_MUL_MV + 5);

        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, cv);

        quant_tensor_metal_cv_free(cv);
    }

    res.nr0  = nr0;
    res.nr1  = nr1;
    res.nsg  = nsg;
    res.smem = smem;

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_argmax(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    QUANT_TENSOR_ASSERT(op->src[0]->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous_1(op->src[0]));
    QUANT_TENSOR_ASSERT(op->src[0]->nb[0] == quant_tensor_type_size(op->src[0]->type));

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_argmax_%s", quant_tensor_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    res.smem = 32*(sizeof(float) + sizeof(int32_t));

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_argmax_part(quant_tensor_metal_library_t lib) {
    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, "kernel_argmax_part_f32");
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, "kernel_argmax_part_f32", "kernel_argmax_part_f32", nullptr);
    }

    res.smem = 32*(sizeof(float) + sizeof(int32_t));

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_argmax_final(quant_tensor_metal_library_t lib) {
    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, "kernel_argmax_final_f32");
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, "kernel_argmax_final_f32", "kernel_argmax_final_f32", nullptr);
    }

    res.smem = 32*(sizeof(float) + sizeof(int32_t));

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_argsort(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    assert(op->op == QUANT_TENSOR_OP_ARGSORT);

    char base[256];
    char name[256];

    quant_tensor_sort_order order = (quant_tensor_sort_order) op->op_params[0];

    const char * order_str = "undefined";
    switch (order) {
        case QUANT_TENSOR_SORT_ORDER_ASC:  order_str = "asc";  break;
        case QUANT_TENSOR_SORT_ORDER_DESC: order_str = "desc"; break;
        default: QUANT_TENSOR_ABORT("fatal error");
    };

    snprintf(base, 256, "kernel_argsort_%s_%s_%s", quant_tensor_type_name(op->src[0]->type), quant_tensor_type_name(op->type), order_str);
    snprintf(name, 256, "%s", base);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_argsort_merge(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    assert(op->op == QUANT_TENSOR_OP_ARGSORT);

    char base[256];
    char name[256];

    quant_tensor_sort_order order = (quant_tensor_sort_order) op->op_params[0];

    const char * order_str = "undefined";
    switch (order) {
        case QUANT_TENSOR_SORT_ORDER_ASC:  order_str = "asc";  break;
        case QUANT_TENSOR_SORT_ORDER_DESC: order_str = "desc"; break;
        default: QUANT_TENSOR_ABORT("fatal error");
    };

    snprintf(base, 256, "kernel_argsort_merge_%s_%s_%s", quant_tensor_type_name(op->src[0]->type), quant_tensor_type_name(op->type), order_str);
    snprintf(name, 256, "%s", base);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_fwht(quant_tensor_metal_library_t lib, int n, quant_tensor_type tsrc) {
    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_fwht_%s_%d", quant_tensor_type_name(tsrc), n);
    snprintf(name, 256, "%s", base);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

// note: reuse the argsort kernel for the bitonic top_k fallback
quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_top_k(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    assert(op->op == QUANT_TENSOR_OP_TOP_K);

    char base[256];
    char name[256];

    // note: the top_k kernel is always descending order
    quant_tensor_sort_order order = QUANT_TENSOR_SORT_ORDER_DESC;

    const char * order_str = "undefined";
    switch (order) {
        case QUANT_TENSOR_SORT_ORDER_ASC:  order_str = "asc";  break;
        case QUANT_TENSOR_SORT_ORDER_DESC: order_str = "desc"; break;
        default: QUANT_TENSOR_ABORT("fatal error");
    };

    snprintf(base, 256, "kernel_argsort_%s_%s_%s", quant_tensor_type_name(op->src[0]->type), quant_tensor_type_name(op->type), order_str);
    snprintf(name, 256, "%s", base);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_top_k_radix(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    assert(op->op == QUANT_TENSOR_OP_TOP_K);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_top_k_%s_%s", quant_tensor_type_name(op->src[0]->type), quant_tensor_type_name(op->type));
    snprintf(name, 256, "%s", base);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_top_k_merge(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    assert(op->op == QUANT_TENSOR_OP_TOP_K);

    char base[256];
    char name[256];

    quant_tensor_sort_order order = QUANT_TENSOR_SORT_ORDER_DESC;

    const char * order_str = "undefined";
    switch (order) {
        case QUANT_TENSOR_SORT_ORDER_ASC:  order_str = "asc";  break;
        case QUANT_TENSOR_SORT_ORDER_DESC: order_str = "desc"; break;
        default: QUANT_TENSOR_ABORT("fatal error");
    };

    snprintf(base, 256, "kernel_argsort_merge_%s_%s_%s", quant_tensor_type_name(op->src[0]->type), quant_tensor_type_name(op->type), order_str);
    snprintf(name, 256, "%s", base);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_topk_moe(
        quant_tensor_metal_library_t lib, int32_t n_expert, int32_t top_k, bool with_norm, int32_t gating, bool pbias) {
    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_topk_moe_f32");
    snprintf(name, 256, "%s_n_expert=%d_top_k=%d_with_norm=%d_gating=%d_pbias=%d",
            base, n_expert, top_k, with_norm ? 1 : 0, gating, pbias ? 1 : 0);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        quant_tensor_metal_cv_t cv = quant_tensor_metal_cv_init();
        quant_tensor_metal_cv_set_bool (cv, with_norm, FC_TOPK_MOE + 0);
        quant_tensor_metal_cv_set_int32(cv, n_expert,  FC_TOPK_MOE + 1);
        quant_tensor_metal_cv_set_int32(cv, top_k,     FC_TOPK_MOE + 2);
        quant_tensor_metal_cv_set_int32(cv, gating,    FC_TOPK_MOE + 3);
        quant_tensor_metal_cv_set_bool (cv, pbias,     FC_TOPK_MOE + 4);

        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, cv);

        quant_tensor_metal_cv_free(cv);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_moe_reduce(quant_tensor_metal_library_t lib, int32_t n_expert_used) {
    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_moe_reduce_f32");
    snprintf(name, 256, "%s_n_expert_used=%d", base, n_expert_used);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        quant_tensor_metal_cv_t cv = quant_tensor_metal_cv_init();
        quant_tensor_metal_cv_set_int32(cv, n_expert_used, FC_MOE_REDUCE + 0);

        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, cv);

        quant_tensor_metal_cv_free(cv);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_flash_attn_ext_pad(
        quant_tensor_metal_library_t lib,
        const struct quant_tensor_tensor * op,
        bool    has_mask,
        int32_t ncpsg) {
    assert(op->op == QUANT_TENSOR_OP_FLASH_ATTN_EXT);
    QUANT_TENSOR_UNUSED(op);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_%s",
            "flash_attn_ext_pad");

    snprintf(name, 256, "%s_mask=%d_ncpsg=%d",
            base,
            has_mask,
            ncpsg);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        quant_tensor_metal_cv_t cv = quant_tensor_metal_cv_init();

        quant_tensor_metal_cv_set_bool(cv, has_mask,  FC_FLASH_ATTN_EXT_PAD + 0);
        //quant_tensor_metal_cv_set_bool(cv, has_sinks, FC_FLASH_ATTN_EXT_PAD + 1);
        //quant_tensor_metal_cv_set_bool(cv, has_bias,  FC_FLASH_ATTN_EXT_PAD + 2);
        //quant_tensor_metal_cv_set_bool(cv, has_scap,  FC_FLASH_ATTN_EXT_PAD + 3);

        //quant_tensor_metal_cv_set_int32(cv, ns10, FC_FLASH_ATTN_EXT_PAD + 20);
        //quant_tensor_metal_cv_set_int32(cv, ns20, FC_FLASH_ATTN_EXT_PAD + 21);
        //quant_tensor_metal_cv_set_int32(cv, nsg,  FC_FLASH_ATTN_EXT_PAD + 22);
        //quant_tensor_metal_cv_set_int32(cv, nwg,  FC_FLASH_ATTN_EXT_PAD + 23);
        //quant_tensor_metal_cv_set_int32(cv, nqptg, FC_FLASH_ATTN_EXT_PAD + 24);
        quant_tensor_metal_cv_set_int32(cv, ncpsg, FC_FLASH_ATTN_EXT_PAD + 25);

        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, cv);

        quant_tensor_metal_cv_free(cv);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_flash_attn_ext_kv_f16(
        quant_tensor_metal_library_t lib,
        const quant_tensor_tensor * op) {
    assert(op->op == QUANT_TENSOR_OP_FLASH_ATTN_EXT);

    char base[256];

    snprintf(base, 256, "kernel_flash_attn_ext_kv_%s_f16", quant_tensor_type_name(op->src[1]->type));

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, base);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, base, nullptr);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_flash_attn_ext_blk(
        quant_tensor_metal_library_t lib,
        const struct quant_tensor_tensor * op,
        int32_t nqptg,
        int32_t ncpsg) {
    assert(op->op == QUANT_TENSOR_OP_FLASH_ATTN_EXT);
    QUANT_TENSOR_UNUSED(op);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_%s",
            "flash_attn_ext_blk");

    snprintf(name, 256, "%s_nqptg=%d_ncpsg=%d",
            base,
            nqptg,
            ncpsg);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        quant_tensor_metal_cv_t cv = quant_tensor_metal_cv_init();

        //quant_tensor_metal_cv_set_bool(cv, has_mask,  FC_FLASH_ATTN_EXT_BLK + 0);
        //quant_tensor_metal_cv_set_bool(cv, has_sinks, FC_FLASH_ATTN_EXT_BLK + 1);
        //quant_tensor_metal_cv_set_bool(cv, has_bias,  FC_FLASH_ATTN_EXT_BLK + 2);
        //quant_tensor_metal_cv_set_bool(cv, has_scap,  FC_FLASH_ATTN_EXT_BLK + 3);

        //quant_tensor_metal_cv_set_int32(cv, ns10, FC_FLASH_ATTN_EXT_BLK + 20);
        //quant_tensor_metal_cv_set_int32(cv, ns20, FC_FLASH_ATTN_EXT_BLK + 21);
        //quant_tensor_metal_cv_set_int32(cv, nsg,  FC_FLASH_ATTN_EXT_BLK + 22);
        //quant_tensor_metal_cv_set_int32(cv, nwg,  FC_FLASH_ATTN_EXT_BLK + 23);
        quant_tensor_metal_cv_set_int32(cv, nqptg, FC_FLASH_ATTN_EXT_BLK + 24);
        quant_tensor_metal_cv_set_int32(cv, ncpsg, FC_FLASH_ATTN_EXT_BLK + 25);

        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, cv);

        quant_tensor_metal_cv_free(cv);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_flash_attn_ext_tensor(
        quant_tensor_metal_library_t lib,
        const quant_tensor_tensor * op,
        bool has_mask,
        bool has_sinks,
        bool has_bias,
        bool has_scap) {
    assert(op->op == QUANT_TENSOR_OP_FLASH_ATTN_EXT);

    char base[256];
    char name[256];

    const int32_t dk = (int32_t) op->src[1]->ne[0];
    const int32_t dv = (int32_t) op->src[2]->ne[0];

    const char * type = op->src[1]->type == QUANT_TENSOR_TYPE_BF16 ? "bf16" : "f16";

    snprintf(base, 256, "kernel_flash_attn_ext_tensor_%s_dk%d_dv%d", type, dk, dv);
    snprintf(name, 256, "%s_mask=%d_sinks=%d_bias=%d_scap=%d", base, has_mask, has_sinks, has_bias, has_scap);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        quant_tensor_metal_cv_t cv = quant_tensor_metal_cv_init();

        quant_tensor_metal_cv_set_bool(cv, has_mask,  FC_FLASH_ATTN_EXT_TENSOR + 0);
        quant_tensor_metal_cv_set_bool(cv, has_sinks, FC_FLASH_ATTN_EXT_TENSOR + 1);
        quant_tensor_metal_cv_set_bool(cv, has_bias,  FC_FLASH_ATTN_EXT_TENSOR + 2);
        quant_tensor_metal_cv_set_bool(cv, has_scap,  FC_FLASH_ATTN_EXT_TENSOR + 3);

        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, cv);

        quant_tensor_metal_cv_free(cv);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_flash_attn_ext(
        quant_tensor_metal_library_t lib,
        const quant_tensor_tensor * op,
        bool    has_mask,
        bool    has_sinks,
        bool    has_bias,
        bool    has_scap,
        bool    has_kvpad,
        int32_t nsg,
        bool    use_kv_f16,
        int32_t ns10,
        int32_t ns20) {
    assert(op->op == QUANT_TENSOR_OP_FLASH_ATTN_EXT);

    char base[256];
    char name[256];

    const int32_t dk = (int32_t) op->src[1]->ne[0];
    const int32_t dv = (int32_t) op->src[2]->ne[0];

    const char * type = use_kv_f16 ? "f16" : quant_tensor_type_name(op->src[1]->type);

    // do bounds checks for the mask?
    const bool bc_mask = op->src[3] && (op->src[3]->ne[1] % 8 != 0);

    snprintf(base, 256, "kernel_%s_%s_dk%d_dv%d",
            "flash_attn_ext",
            type,
            dk,
            dv);

    snprintf(name, 256, "%s_mask=%d_sinks=%d_bias=%d_scap=%d_kvpad=%d_bcm=%d_ns10=%d_ns20=%d_nsg=%d",
            base,
            has_mask,
            has_sinks,
            has_bias,
            has_scap,
            has_kvpad,
            bc_mask,
            ns10,
            ns20,
            nsg);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        quant_tensor_metal_cv_t cv = quant_tensor_metal_cv_init();

        quant_tensor_metal_cv_set_bool(cv, has_mask,  FC_FLASH_ATTN_EXT + 0);
        quant_tensor_metal_cv_set_bool(cv, has_sinks, FC_FLASH_ATTN_EXT + 1);
        quant_tensor_metal_cv_set_bool(cv, has_bias,  FC_FLASH_ATTN_EXT + 2);
        quant_tensor_metal_cv_set_bool(cv, has_scap,  FC_FLASH_ATTN_EXT + 3);
        quant_tensor_metal_cv_set_bool(cv, has_kvpad, FC_FLASH_ATTN_EXT + 4);

        quant_tensor_metal_cv_set_bool(cv, bc_mask, FC_FLASH_ATTN_EXT + 10);

        quant_tensor_metal_cv_set_int32(cv, ns10, FC_FLASH_ATTN_EXT + 20);
        quant_tensor_metal_cv_set_int32(cv, ns20, FC_FLASH_ATTN_EXT + 21);
        quant_tensor_metal_cv_set_int32(cv, nsg,  FC_FLASH_ATTN_EXT + 22);

        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, cv);

        quant_tensor_metal_cv_free(cv);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_flash_attn_ext_rows(
        quant_tensor_metal_library_t lib,
        const quant_tensor_tensor * op) {
    assert(op->op == QUANT_TENSOR_OP_FLASH_ATTN_EXT);

    const char * base = "kernel_flash_attn_ext_rows";

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, base);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, base, nullptr);
    }

    QUANT_TENSOR_UNUSED(op);

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_flash_attn_ext_vec_idx(
        quant_tensor_metal_library_t lib,
        const quant_tensor_tensor * op) {
    assert(op->op == QUANT_TENSOR_OP_FLASH_ATTN_EXT);
    assert(op->src[3]);

    char name[256];

    snprintf(name, 256, "kernel_flash_attn_ext_vec_idx");

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, name, name, nullptr);
    }

    QUANT_TENSOR_UNUSED(op);

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_flash_attn_ext_vec(
        quant_tensor_metal_library_t lib,
        const quant_tensor_tensor * op,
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
        int32_t ns20) {
    assert(op->op == QUANT_TENSOR_OP_FLASH_ATTN_EXT);

    char base[256];
    char name[256];

    const int32_t dk = (int32_t) op->src[1]->ne[0];
    const int32_t dv = (int32_t) op->src[2]->ne[0];

    const char * type = use_kv_f16 ? "f16" : quant_tensor_type_name(op->src[1]->type);

    char qne_suffix[16] = {0};
    if (!(nqpsg == 1 && ne == quant_tensor_metal_tuning::fa_vec_baseline_ne(dk, dv))) {
        snprintf(qne_suffix, sizeof(qne_suffix), "_q%d_ne%d", nqpsg, ne);
    }

    snprintf(base, 256, "kernel_%s_%s_dk%d_dv%d%s",
            "flash_attn_ext_vec",
            type,
            dk,
            dv,
            qne_suffix);

    snprintf(name, 256, "%s_mask=%d_sink=%d_bias=%d_scap=%d_kvpad=%d_sparse=%d_rows=%d_ns10=%d_ns20=%d_nsg=%d_nwg=%d",
            base,
            has_mask,
            has_sinks,
            has_bias,
            has_scap,
            has_kvpad,
            has_sparse,
            has_rows,
            ns10,
            ns20,
            nsg, nwg);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        quant_tensor_metal_cv_t cv = quant_tensor_metal_cv_init();

        quant_tensor_metal_cv_set_bool(cv, has_mask,  FC_FLASH_ATTN_EXT_VEC + 0);
        quant_tensor_metal_cv_set_bool(cv, has_sinks, FC_FLASH_ATTN_EXT_VEC + 1);
        quant_tensor_metal_cv_set_bool(cv, has_bias,  FC_FLASH_ATTN_EXT_VEC + 2);
        quant_tensor_metal_cv_set_bool(cv, has_scap,  FC_FLASH_ATTN_EXT_VEC + 3);
        quant_tensor_metal_cv_set_bool(cv, has_kvpad,  FC_FLASH_ATTN_EXT_VEC + 4);
        quant_tensor_metal_cv_set_bool(cv, has_sparse, FC_FLASH_ATTN_EXT_VEC + 5);
        quant_tensor_metal_cv_set_bool(cv, has_rows,   FC_FLASH_ATTN_EXT_VEC + 6);

        quant_tensor_metal_cv_set_int32(cv, ns10, FC_FLASH_ATTN_EXT_VEC + 20);
        quant_tensor_metal_cv_set_int32(cv, ns20, FC_FLASH_ATTN_EXT_VEC + 21);
        quant_tensor_metal_cv_set_int32(cv, nsg,  FC_FLASH_ATTN_EXT_VEC + 22);
        quant_tensor_metal_cv_set_int32(cv, nwg,  FC_FLASH_ATTN_EXT_VEC + 23);

        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, cv);

        quant_tensor_metal_cv_free(cv);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_flash_attn_ext_vec_reduce(
        quant_tensor_metal_library_t lib,
        const quant_tensor_tensor * op,
        int32_t dv,
        int32_t nwg) {
    assert(op->op == QUANT_TENSOR_OP_FLASH_ATTN_EXT);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_flash_attn_ext_vec_reduce");
    snprintf(name, 256, "%s_dv=%d_nwg=%d", base, dv, nwg);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        quant_tensor_metal_cv_t cv = quant_tensor_metal_cv_init();

        quant_tensor_metal_cv_set_int32(cv, dv,  FC_FLASH_ATTN_EXT_VEC_REDUCE + 0);
        quant_tensor_metal_cv_set_int32(cv, nwg, FC_FLASH_ATTN_EXT_VEC_REDUCE + 1);

        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, cv);

        quant_tensor_metal_cv_free(cv);
    }

    return res;

    QUANT_TENSOR_UNUSED(op);
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_bin(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op, int32_t n_fuse) {
    char base[256];
    char name[256];

    int op_num = -1;

    switch (op->op) {
        case QUANT_TENSOR_OP_ADD: op_num = 0; break;
        case QUANT_TENSOR_OP_SUB: op_num = 1; break;
        case QUANT_TENSOR_OP_MUL: op_num = 2; break;
        case QUANT_TENSOR_OP_DIV: op_num = 3; break;
        default: QUANT_TENSOR_ABORT("fatal error");
    };

    const char * t0_str = quant_tensor_type_name(op->src[0]->type);
    const char * t1_str = quant_tensor_type_name(op->src[1]->type);
    const char * t_str  = quant_tensor_type_name(op->type);

    const bool is_c4 = (op->src[0]->ne[0] % 4 == 0) && (op->src[1]->ne[0] % 4 == 0);

    const bool is_cb = op->src[0]->ne[0] != op->src[1]->ne[0];
    const bool is_rb = quant_tensor_is_contiguous(op->src[0]) && quant_tensor_is_contiguous(op->src[1]) && (quant_tensor_nrows(op->src[1]) == 1) && quant_tensor_nelements(op) < 65536;

    snprintf(base, 256, "kernel_bin_fuse_%s_%s_%s%s", t0_str, t1_str, t_str, is_c4 ? "_4" : "");
    snprintf(name, 256, "%s_op=%d_nf=%d_rb=%d_cb=%d", base, op_num, n_fuse, is_rb, is_cb);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        quant_tensor_metal_cv_t cv = quant_tensor_metal_cv_init();

        quant_tensor_metal_cv_set_int16(cv, op_num, FC_BIN + 0);
        quant_tensor_metal_cv_set_int16(cv, n_fuse, FC_BIN + 1);
        quant_tensor_metal_cv_set_bool (cv, is_rb,  FC_BIN + 2);
        quant_tensor_metal_cv_set_bool (cv, is_cb,  FC_BIN + 3);

        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, cv);

        quant_tensor_metal_cv_free(cv);
    }

    res.c4  = is_c4;
    res.cnt = is_rb;

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_bin_one(quant_tensor_metal_library_t lib, quant_tensor_op op) {
    char base[256];
    char name[256];

    int op_num = -1;

    switch (op) {
        case QUANT_TENSOR_OP_ADD: op_num = 0; break;
        case QUANT_TENSOR_OP_SUB: op_num = 1; break;
        case QUANT_TENSOR_OP_MUL: op_num = 2; break;
        case QUANT_TENSOR_OP_DIV: op_num = 3; break;
        default: QUANT_TENSOR_ABORT("fatal error");
    };

    snprintf(base, 256, "kernel_bin_fuse_%s_%s_%s", "f32", "f32", "f32");
    snprintf(name, 256, "%s_op=%d_nf=%d", base, op_num, 1);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        quant_tensor_metal_cv_t cv = quant_tensor_metal_cv_init();

        quant_tensor_metal_cv_set_int16(cv, op_num, FC_BIN + 0);
        quant_tensor_metal_cv_set_int16(cv, 1,      FC_BIN + 1);
        quant_tensor_metal_cv_set_bool (cv, false,  FC_BIN + 2);

        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, cv);

        quant_tensor_metal_cv_free(cv);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_l2_norm(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    assert(op->op == QUANT_TENSOR_OP_L2_NORM);

    char base[256];
    char name[256];

    const bool is_c4 = op->src[0]->ne[0] % 4 == 0;

    const char * t0_str = quant_tensor_type_name(op->src[0]->type);
    const char * t_str  = quant_tensor_type_name(op->type);

    snprintf(base, 256, "kernel_l2_norm_%s_%s%s", t0_str, t_str, is_c4 ? "_4" : "");
    snprintf(name, 256, "%s", base);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    res.c4   = is_c4;
    res.smem = 32*sizeof(float);

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_group_norm(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    assert(op->op == QUANT_TENSOR_OP_GROUP_NORM);

    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous_rows(op->src[0]));

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_group_norm_f32");

    const quant_tensor_tensor * src0 = op->src[0];

    const bool flat = src0->nb[1] == src0->ne[0]*src0->nb[0] &&
                      src0->nb[2] == src0->nb[1]*src0->ne[1] &&
                      op->nb[1]   == op->ne[0] *op->nb[0]    &&
                      op->nb[2]   == op->nb[1] *op->ne[1];

    if (flat) {
        snprintf(name, 256, "%s", base);
    } else {
        snprintf(name, 256, "%s_strided", base);
    }

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        quant_tensor_metal_cv_t cv = quant_tensor_metal_cv_init();
        quant_tensor_metal_cv_set_bool(cv, flat, FC_GROUP_NORM + 0);

        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, cv);

        quant_tensor_metal_cv_free(cv);
    }

    res.smem = 32*sizeof(float);

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_norm(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op, int n_fuse) {
    assert(op->op == QUANT_TENSOR_OP_NORM || op->op == QUANT_TENSOR_OP_RMS_NORM);

    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous_rows(op->src[0]));

    char base[256];
    char name[256];

    const char * suffix = "";
    if (op->ne[0] % 4 == 0) {
        suffix = "_4";
    }

    switch (op->op) {
        case QUANT_TENSOR_OP_NORM:
            switch (n_fuse) {
                case 1: snprintf(base, 256, "kernel_norm_f32%s", suffix);         break;
                case 2: snprintf(base, 256, "kernel_norm_mul_f32%s", suffix);     break;
                case 3: snprintf(base, 256, "kernel_norm_mul_add_f32%s", suffix); break;
                default: QUANT_TENSOR_ABORT("fatal error");
            } break;
        case QUANT_TENSOR_OP_RMS_NORM:
            switch (n_fuse) {
                case 1: snprintf(base, 256, "kernel_rms_norm_f32%s", suffix);         break;
                case 2: snprintf(base, 256, "kernel_rms_norm_mul_f32%s", suffix);     break;
                case 3: snprintf(base, 256, "kernel_rms_norm_mul_add_f32%s", suffix); break;
                default: QUANT_TENSOR_ABORT("fatal error");
            } break;
        default: QUANT_TENSOR_ABORT("fatal error");
    }

    snprintf(name, 256, "%s", base);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        quant_tensor_metal_cv_t cv = quant_tensor_metal_cv_init();
        quant_tensor_metal_cv_set_bool(cv, false, FC_NORM + 0);

        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, cv);

        quant_tensor_metal_cv_free(cv);
    }

    res.smem = 32*sizeof(float);

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_norm_scale(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    assert(op->op == QUANT_TENSOR_OP_NORM || op->op == QUANT_TENSOR_OP_RMS_NORM);

    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous_rows(op->src[0]));

    char base[256];
    char name[256];

    const char * suffix = "";
    if (op->ne[0] % 4 == 0) {
        suffix = "_4";
    }

    switch (op->op) {
        case QUANT_TENSOR_OP_NORM:     snprintf(base, 256, "kernel_norm_mul_f32%s", suffix);     break;
        case QUANT_TENSOR_OP_RMS_NORM: snprintf(base, 256, "kernel_rms_norm_mul_f32%s", suffix); break;
        default: QUANT_TENSOR_ABORT("fatal error");
    }

    snprintf(name, 256, "%s_use_scale", base);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        quant_tensor_metal_cv_t cv = quant_tensor_metal_cv_init();
        quant_tensor_metal_cv_set_bool(cv, true, FC_NORM + 0);

        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, cv);

        quant_tensor_metal_cv_free(cv);
    }

    res.smem = 32*sizeof(float);

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_rope(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    assert(op->op == QUANT_TENSOR_OP_ROPE || op->op == QUANT_TENSOR_OP_ROPE_BACK);

    const bool is_back = op->op == QUANT_TENSOR_OP_ROPE_BACK;

    char base[256];
    char name[256];

    const int mode = ((const int32_t *) op->op_params)[2];

    const bool is_neox   = mode & QUANT_TENSOR_ROPE_TYPE_NEOX;
    const bool is_mrope  = mode & QUANT_TENSOR_ROPE_TYPE_MROPE;
    const bool is_imrope = mode == QUANT_TENSOR_ROPE_TYPE_IMROPE;
    const bool is_vision = mode == QUANT_TENSOR_ROPE_TYPE_VISION;

    if (is_neox) {
        snprintf(base, 256, "kernel_rope_neox_%s", quant_tensor_type_name(op->src[0]->type));
    } else if ((is_mrope || is_imrope) && !is_vision) {
        QUANT_TENSOR_ASSERT(op->src[1]->ne[0]*4 >= op->src[0]->ne[2]); // need at least 4 pos per token
        snprintf(base, 256, "kernel_rope_multi_%s", quant_tensor_type_name(op->src[0]->type));
    } else if (is_vision) {
        QUANT_TENSOR_ASSERT(op->src[1]->ne[0]*4 >= op->src[0]->ne[2]); // need at least 4 pos per token
        snprintf(base, 256, "kernel_rope_vision_%s", quant_tensor_type_name(op->src[0]->type));
    } else {
        snprintf(base, 256, "kernel_rope_norm_%s", quant_tensor_type_name(op->src[0]->type));
    }

    snprintf(name, 256, "%s_imrope=%d_is_back=%d", base, is_imrope ? 1 : 0, is_back ? 1 : 0);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        quant_tensor_metal_cv_t cv = quant_tensor_metal_cv_init();

        quant_tensor_metal_cv_set_bool(cv, is_imrope, FC_ROPE + 0);
        quant_tensor_metal_cv_set_bool(cv, is_back,   FC_ROPE + 1);

        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, cv);

        quant_tensor_metal_cv_free(cv);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_im2col(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    assert(op->op == QUANT_TENSOR_OP_IM2COL);

    QUANT_TENSOR_TENSOR_LOCALS(int64_t, ne0, op->src[0], ne);

    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(op->src[1]));
    QUANT_TENSOR_ASSERT(op->src[1]->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(op->type         == QUANT_TENSOR_TYPE_F16 || op->type == QUANT_TENSOR_TYPE_F32);

    const bool is_2D = ((const int32_t *)(op->op_params))[6] == 1;
    const int64_t KH = is_2D ? ne01 : 1;
    const int64_t KW = ne00;

    char base[256];
    char name[256];

    if (KH*KW <= 1024) {
        snprintf(base, 256, "kernel_im2col_%s", quant_tensor_type_name(op->type));
    } else {
        snprintf(base, 256, "kernel_im2col_ext_%s", quant_tensor_type_name(op->type));
    }
    snprintf(name, 256, "%s", base);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_conv_transpose_1d(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    assert(op->op == QUANT_TENSOR_OP_CONV_TRANSPOSE_1D);

    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(op->src[0]));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(op->src[1]));
    QUANT_TENSOR_ASSERT(op->src[0]->type == QUANT_TENSOR_TYPE_F16 || op->src[0]->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(op->src[1]->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(op->type         == QUANT_TENSOR_TYPE_F32);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_conv_transpose_1d_%s_%s", quant_tensor_type_name(op->src[0]->type), quant_tensor_type_name(op->src[1]->type));
    snprintf(name, 256, "%s", base);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_col2im_1d(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    assert(op->op == QUANT_TENSOR_OP_COL2IM_1D);

    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(op->src[0]));
    QUANT_TENSOR_ASSERT(op->src[0]->type == QUANT_TENSOR_TYPE_F32 || op->src[0]->type == QUANT_TENSOR_TYPE_F16 || op->src[0]->type == QUANT_TENSOR_TYPE_BF16);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_col2im_1d_%s", quant_tensor_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_snake(quant_tensor_metal_library_t lib, enum quant_tensor_type type) {
    QUANT_TENSOR_ASSERT(type == QUANT_TENSOR_TYPE_F32 || type == QUANT_TENSOR_TYPE_F16 || type == QUANT_TENSOR_TYPE_BF16);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_snake_%s", quant_tensor_type_name(type));
    snprintf(name, 256, "%s", base);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_conv_transpose_2d(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    assert(op->op == QUANT_TENSOR_OP_CONV_TRANSPOSE_2D);

    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(op->src[0]));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(op->src[1]));
    QUANT_TENSOR_ASSERT(op->src[0]->type == QUANT_TENSOR_TYPE_F16 || op->src[0]->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(op->src[1]->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(op->type         == QUANT_TENSOR_TYPE_F32);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_conv_transpose_2d_%s_%s", quant_tensor_type_name(op->src[0]->type), quant_tensor_type_name(op->src[1]->type));
    snprintf(name, 256, "%s", base);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_conv_2d(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    assert(op->op == QUANT_TENSOR_OP_CONV_2D);

    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(op->src[0]));
    QUANT_TENSOR_ASSERT(op->src[0]->type == QUANT_TENSOR_TYPE_F16 || op->src[0]->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(op->src[1]->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(op->type         == QUANT_TENSOR_TYPE_F32);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_conv_2d_%s_%s", quant_tensor_type_name(op->src[0]->type), quant_tensor_type_name(op->src[1]->type));
    snprintf(name, 256, "%s", base);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_conv_2d_mm(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    assert(op->op == QUANT_TENSOR_OP_CONV_2D);

    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(op->src[0]));
    QUANT_TENSOR_ASSERT(op->src[0]->type == QUANT_TENSOR_TYPE_F16 || op->src[0]->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(op->src[1]->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(op->type         == QUANT_TENSOR_TYPE_F32);

    char base[256];
    char name[256];

    const bool has_tensor = quant_tensor_metal_device_get_props(quant_tensor_metal_library_get_device(lib))->has_tensor;

    if (has_tensor) {
        // nr0 output positions per threadgroup, nr1 output channels, same tiles as kernel_mul_mm
        snprintf(base, 256, "kernel_conv_2d_mm_tensor_%s_%s", quant_tensor_type_name(op->src[0]->type), quant_tensor_type_name(op->src[1]->type));
        snprintf(name, 256, "%s", base);

        quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
        if (!res.pipeline) {
            res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
        }

        res.nr0  = SZ_SIMDGROUP * N_MM_BLOCK_Y * N_MM_SIMD_GROUP_Y;
        res.nr1  = SZ_SIMDGROUP * N_MM_BLOCK_X * N_MM_SIMD_GROUP_X;
        res.nsg  = N_MM_SIMD_GROUP_X * N_MM_SIMD_GROUP_Y;
        res.smem = res.nr0 * N_MM_NK_TOTAL * sizeof(quant_tensor_fp16_t);

        return res;
    }

    const int nr0 = op->src[0]->ne[3] <= 32 ? 32 : 64;
    const int nr1 = 2048/nr0;

    snprintf(base, 256, "kernel_conv_2d_mm_%s_%s_%dx%d", quant_tensor_type_name(op->src[0]->type), quant_tensor_type_name(op->src[1]->type), nr0, nr1);
    snprintf(name, 256, "%s", base);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    res.nr0 = nr0;
    res.nr1 = nr1;
    res.nsg = N_SG_CONV_2D;

    res.smem = nr0*nr1*sizeof(float);

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_conv_2d_mm_reduce(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    assert(op->op == QUANT_TENSOR_OP_CONV_2D);
    QUANT_TENSOR_UNUSED(op);

    const char * name = "kernel_conv_2d_mm_reduce";

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, name, name, nullptr);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_conv_2d_dw(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op, bool tiled) {
    assert(op->op == QUANT_TENSOR_OP_CONV_2D_DW);

    QUANT_TENSOR_ASSERT(op->src[0]->type == QUANT_TENSOR_TYPE_F16 || op->src[0]->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(op->src[1]->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(op->type         == QUANT_TENSOR_TYPE_F32);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_conv_2d_dw%s_%s_%s",
             tiled ? "_tiled" : "",
             quant_tensor_type_name(op->src[0]->type), quant_tensor_type_name(op->src[1]->type));
    snprintf(name, 256, "%s", base);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_conv_3d(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    assert(op->op == QUANT_TENSOR_OP_CONV_3D);

    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(op->src[0]));
    QUANT_TENSOR_ASSERT(op->src[0]->type == QUANT_TENSOR_TYPE_F16 || op->src[0]->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(op->src[1]->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(op->type         == QUANT_TENSOR_TYPE_F32);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_conv_3d_%s_%s", quant_tensor_type_name(op->src[0]->type), quant_tensor_type_name(op->src[1]->type));
    snprintf(name, 256, "%s", base);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_upscale(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    assert(op->op == QUANT_TENSOR_OP_UPSCALE);

    char base[256];
    char name[256];

    const int32_t mode_flags = quant_tensor_get_op_params_i32(op, 0);
    const quant_tensor_scale_mode mode = (quant_tensor_scale_mode) (mode_flags & 0xFF);

    const bool antialias = (mode_flags & QUANT_TENSOR_SCALE_FLAG_ANTIALIAS);

    if (mode == QUANT_TENSOR_SCALE_MODE_BILINEAR) {
        snprintf(base, 256, "kernel_upscale_bilinear_%s", quant_tensor_type_name(op->src[0]->type));
    } else if (mode == QUANT_TENSOR_SCALE_MODE_BICUBIC) {
        snprintf(base, 256, "kernel_upscale_bicubic_%s", quant_tensor_type_name(op->src[0]->type));
    } else {
        snprintf(base, 256, "kernel_upscale_nearest_%s", quant_tensor_type_name(op->src[0]->type));
    }
    snprintf(name, 256, "%s_aa=%d", base, antialias);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        quant_tensor_metal_cv_t cv = quant_tensor_metal_cv_init();

        quant_tensor_metal_cv_set_bool(cv, antialias, FC_UPSCALE + 0);

        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, cv);

        quant_tensor_metal_cv_free(cv);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_roll(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    assert(op->op == QUANT_TENSOR_OP_ROLL);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_roll_%s", quant_tensor_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_pad(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    assert(op->op == QUANT_TENSOR_OP_PAD);

    char base[256];
    char name[256];

    const bool circular = quant_tensor_get_op_params_i32(op, 8) != 0;

    snprintf(base, 256, "kernel_pad_%s", quant_tensor_type_name(op->src[0]->type));
    snprintf(name, 256, "%s_circular=%d", base, circular);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        quant_tensor_metal_cv_t cv = quant_tensor_metal_cv_init();

        quant_tensor_metal_cv_set_bool(cv, circular, FC_PAD + 0);

        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, cv);

        quant_tensor_metal_cv_free(cv);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_pad_reflect_1d(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    assert(op->op == QUANT_TENSOR_OP_PAD_REFLECT_1D);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_pad_reflect_1d_%s", quant_tensor_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_arange(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    assert(op->op == QUANT_TENSOR_OP_ARANGE);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_arange_%s", quant_tensor_type_name(op->type));
    snprintf(name, 256, "%s", base);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_timestep_embedding(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    assert(op->op == QUANT_TENSOR_OP_TIMESTEP_EMBEDDING);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_timestep_embedding_%s", quant_tensor_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_opt_step_adamw(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    assert(op->op == QUANT_TENSOR_OP_OPT_STEP_ADAMW);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_opt_step_adamw_%s", quant_tensor_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_opt_step_sgd(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    assert(op->op == QUANT_TENSOR_OP_OPT_STEP_SGD);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_opt_step_sgd_%s", quant_tensor_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_silu_back(quant_tensor_metal_library_t lib, const quant_tensor_tensor * op) {
    assert(op->op == QUANT_TENSOR_OP_SILU_BACK);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_silu_back_%s", quant_tensor_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_memset(quant_tensor_metal_library_t lib, const quant_tensor_tensor *  op) {
    QUANT_TENSOR_ASSERT(op->type == QUANT_TENSOR_TYPE_I64);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_memset_%s", quant_tensor_type_name(op->type));
    snprintf(name, 256, "%s", base);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

quant_tensor_metal_pipeline_with_params quant_tensor_metal_library_get_pipeline_count_equal(quant_tensor_metal_library_t lib, const quant_tensor_tensor *  op) {
    assert(op->op == QUANT_TENSOR_OP_COUNT_EQUAL);

    QUANT_TENSOR_TENSOR_LOCALS(int64_t, ne0, op->src[0], ne);

    QUANT_TENSOR_ASSERT(op->src[0]->type == op->src[1]->type);
    QUANT_TENSOR_ASSERT(op->src[0]->type == QUANT_TENSOR_TYPE_I32);
    QUANT_TENSOR_ASSERT(op->type == QUANT_TENSOR_TYPE_I64);

    // note: the kernel only supports i32 output due to metal atomic add only supporting atomic_int
    QUANT_TENSOR_ASSERT(quant_tensor_nelements(op->src[0]) < (1LL << 31));

    char base[256];
    char name[256];

    int nsg = 1;
    while (32*nsg < ne00 && nsg < 32) {
        nsg *= 2;
    }

    snprintf(base, 256, "kernel_count_equal_%s", quant_tensor_type_name(op->src[0]->type));
    snprintf(name, 256, "%s_nsg=%d", base, nsg);

    quant_tensor_metal_pipeline_with_params res = quant_tensor_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        quant_tensor_metal_cv_t cv = quant_tensor_metal_cv_init();

        quant_tensor_metal_cv_set_int16(cv, nsg, FC_COUNT_EQUAL + 0);

        res = quant_tensor_metal_library_compile_pipeline(lib, base, name, cv);

        quant_tensor_metal_cv_free(cv);
    }

    res.smem = 32 * sizeof(int32_t);
    res.nsg  = nsg;

    return res;
}
