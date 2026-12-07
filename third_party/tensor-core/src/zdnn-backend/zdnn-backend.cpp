#include "quant_tensor_zdnn.h"
#include "quant_tensor_impl.h"
#include "quant_tensor_backend_impl.h"

#include "zdnn-backend/common.hpp"
#include "zdnn-backend/fattn.hpp"
#include "zdnn-backend/mmf.hpp"
#include "zdnn-backend/mmq.hpp"
#include "zdnn-backend/utils.hpp"
#include "quant_tensor.h"

#include <vector>
#include <memory>
#include <csignal>  // raise(SIGTRAP)
#include <thread>
#include <unistd.h>

static void quant_tensor_zdnn_compute_forward_mul_mat(
    quant_tensor_backend_zdnn_context * ctx,
          quant_tensor_tensor * dst) {

    const quant_tensor_tensor * src0 = dst->src[0];  // weights
    const quant_tensor_tensor * src1 = dst->src[1];  // inputs

    if (quant_tensor_is_quantized(src0->type)) {
        quant_tensor_zdnn_mul_mat_q(ctx, src0, src1, dst);
    } else {
        quant_tensor_zdnn_mul_mat_f(ctx, src0, src1, dst);
    }
}

static bool quant_tensor_zdnn_compute_forward(
    quant_tensor_backend_zdnn_context * ctx,
    quant_tensor_tensor * dst) {

    switch (dst->op) {
        case QUANT_TENSOR_OP_MUL_MAT:
            {
                quant_tensor_zdnn_compute_forward_mul_mat(ctx, dst);
            } break;

        case QUANT_TENSOR_OP_FLASH_ATTN_EXT:
            {
                quant_tensor_zdnn_flash_attn_ext(ctx, dst);
            } break;

        default:
            return false;
    }

    return true;
}

static enum quant_tensor_status quant_tensor_zdnn_graph_compute(quant_tensor_backend_t backend, quant_tensor_cgraph * gf) {
    quant_tensor_backend_zdnn_context        * ctx     = (       quant_tensor_backend_zdnn_context *)backend->context;
    quant_tensor_backend_zdnn_device_context * ctx_dev = (quant_tensor_backend_zdnn_device_context *)backend->device->context;

    ctx->gf = gf;
    for (int i = 0; i < gf->n_nodes; i++) {
        quant_tensor_tensor * node = gf->nodes[i];

        if (quant_tensor_is_empty(node)
            || node->op == QUANT_TENSOR_OP_NONE
            || node->op == QUANT_TENSOR_OP_RESHAPE
            || node->op == QUANT_TENSOR_OP_VIEW
            || node->op == QUANT_TENSOR_OP_PERMUTE
            || node->op == QUANT_TENSOR_OP_TRANSPOSE) {
            continue;
        }

        if ((node->flags & QUANT_TENSOR_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }

        bool ok = quant_tensor_zdnn_compute_forward(ctx, node);
        if (!ok) {
            QUANT_TENSOR_LOG_ERROR("%s: unsupported op %s (%s)\n",
                           __func__, node->name, quant_tensor_op_name(node->op));
        }

        QUANT_TENSOR_ASSERT(ok);
    }

    return QUANT_TENSOR_STATUS_SUCCESS;

    QUANT_TENSOR_UNUSED(ctx_dev);
}

static int64_t quant_tensor_zdnn_mul_mat_min_batch(quant_tensor_type type, int32_t n_threads) {
    switch (type) {
        case QUANT_TENSOR_TYPE_Q8_0:
            return std::max<int64_t>(1, n_threads - 2);
        default:
            return 1;
    }
}

static bool quant_tensor_zdnn_is_tensor_own(const quant_tensor_tensor * tensor) {
    return tensor->buffer != nullptr && tensor->buffer->buft == quant_tensor_backend_zdnn_buffer_type();
}

static bool quant_tensor_zdnn_supports_op(const quant_tensor_backend_zdnn_device_context * ctx_dev, const quant_tensor_tensor * op) {
    if (quant_tensor_get_src_scale(op, 0)) {
        return false;
    }

    switch (op->op) {
        case QUANT_TENSOR_OP_NONE:
        case QUANT_TENSOR_OP_RESHAPE:
        case QUANT_TENSOR_OP_VIEW:
        case QUANT_TENSOR_OP_TRANSPOSE:
        case QUANT_TENSOR_OP_PERMUTE:
            return true;

        case QUANT_TENSOR_OP_MUL_MAT:
            {
                const quant_tensor_tensor * weights = op->src[0];
                const quant_tensor_tensor * inputs  = op->src[1];

                const int64_t ne10 = inputs->ne[0];
                const int64_t ne0  = op->ne[0];
                const int64_t ne1  = op->ne[1];

                const int64_t max_batch = ctx_dev->max_size;

                if (quant_tensor_prec_get_src(op, 1) == QUANT_TENSOR_PREC_BF16 || quant_tensor_prec_get_src(op, 1) == QUANT_TENSOR_PREC_F32) {
                    return false;
                }

                if (!quant_tensor_is_matrix(weights) || !quant_tensor_is_matrix(inputs) ||
                    !quant_tensor_is_contiguous(weights) || !quant_tensor_is_contiguous(inputs) ||
                    weights->view_src != nullptr ||
                    ne0 > max_batch || ne1 > max_batch || ne10 > max_batch) {
                        return false;
                }

                // offload smaller batches to the CPU
                if (ne1 < quant_tensor_zdnn_mul_mat_min_batch(weights->type, ctx_dev->n_threads)) {
                    return false;
                }

                // tensors with no buffer yet get a zDNN buffer, computed or graph input weights and tensors in other buffers have no ztensor
                if (weights->op != QUANT_TENSOR_OP_NONE || (weights->flags & QUANT_TENSOR_TENSOR_FLAG_INPUT) ||
                    (weights->buffer != nullptr && !quant_tensor_zdnn_is_tensor_own(weights)) ||
                    (op->buffer      != nullptr && !quant_tensor_zdnn_is_tensor_own(op))) {
                    return false;
                }

                // training writes allocated weights through ->data, test-backend-ops sets PARAM before it allocates and uses set_tensor
                if ((weights->flags & QUANT_TENSOR_TENSOR_FLAG_PARAM) && weights->buffer != nullptr) {
                    return false;
                }

                switch (weights->type) {
                    case QUANT_TENSOR_TYPE_F32:
                    case QUANT_TENSOR_TYPE_F16:
                    case QUANT_TENSOR_TYPE_BF16:
                        return true;
                    case QUANT_TENSOR_TYPE_Q8_0:
                        return ctx_dev->has_parmblkformat_1 && inputs->type == QUANT_TENSOR_TYPE_F32;
                    default:
                        return false;
                }
            } break;

        case QUANT_TENSOR_OP_FLASH_ATTN_EXT:
            return quant_tensor_zdnn_supports_flash_attn_ext(ctx_dev, op);

        default:
            return false;
    }
}

////////////////////////////////////////////////////////////////////////////////

//
// globals
//

// initialised in quant_tensor_backend_zdnn_reg
static quant_tensor_backend_reg    g_quant_tensor_backend_zdnn_reg;
static quant_tensor_backend_device g_quant_tensor_backend_zdnn_device;

static quant_tensor_backend_zdnn_device_context g_quant_tensor_ctx_dev_main = {
    /* .zdnn_device           = */ 0,
    /* .zdnn_device_ref_count = */ 0,
    /* .has_parmblkformat_0   = */ false,
    /* .has_parmblkformat_1   = */ false,
    /* .max_size              = */ 0,
    /* .n_threads             = */ 1,
    /* .name                  = */ "",
};

static int quant_tensor_backend_zdnn_device_acq(quant_tensor_backend_zdnn_device_context * ctx) {
    assert(ctx != NULL);

    if (ctx->zdnn_device == 0) {
        ctx->zdnn_device = 1;
    }

    if (ctx->zdnn_device >= 1) {
        ctx->has_parmblkformat_0 = zdnn_is_nnpa_parmblk_fmt_installed(1, NNPA_PARMBLKFORMAT_0);
        ctx->has_parmblkformat_1 = zdnn_is_nnpa_parmblk_fmt_installed(1, NNPA_PARMBLKFORMAT_1);
        ctx->max_size = zdnn_get_nnpa_max_dim_idx_size();
        // llama.cpp uses every core by default, and splits the first graph before it sets the threads
        ctx->n_threads = std::max<int32_t>(1, (int32_t)std::thread::hardware_concurrency());
        strncpy(ctx->name, QUANT_TENSOR_ZDNN_NAME, sizeof(ctx->name) - 1);
    }

    ctx->zdnn_device_ref_count++;
    return ctx->zdnn_device;
}

static void quant_tensor_backend_zdnn_device_rel(quant_tensor_backend_zdnn_device_context * ctx) {
    assert(ctx != NULL);
    assert(ctx->zdnn_device_ref_count > 0);

    ctx->zdnn_device_ref_count--;
    if (ctx->zdnn_device_ref_count == 0) {
        if (ctx->zdnn_device >= 0) {
            ctx->zdnn_device = 0;
        }
    }
}

static quant_tensor_backend_zdnn_context * quant_tensor_zdnn_init(quant_tensor_backend_dev_t dev) {
    QUANT_TENSOR_LOG_INFO("%s: allocating\n", __func__);
    QUANT_TENSOR_LOG_INFO("%s: found 1 device\n", __func__);

    #ifdef STATIC_LIB
    zdnn_init();
    #endif

    quant_tensor_backend_zdnn_context * ctx = new quant_tensor_backend_zdnn_context();
    quant_tensor_backend_zdnn_device_context * ctx_dev = (quant_tensor_backend_zdnn_device_context *)dev->context;

    int device = 1;
    QUANT_TENSOR_LOG_INFO("%s: picking default device: %s\n", __func__, ctx_dev->name);

    ctx->device = device;
    QUANT_TENSOR_LOG_INFO("%s: NNPA name: %s\n", __func__, ctx_dev->name);
    QUANT_TENSOR_LOG_INFO("%s: NNPA_PARMBLKFORMAT_0 = %s\n", __func__, ctx_dev->has_parmblkformat_0 ? "true" : "false");
    QUANT_TENSOR_LOG_INFO("%s: NNPA_PARMBLKFORMAT_1 = %s\n", __func__, ctx_dev->has_parmblkformat_1 ? "true" : "false");

    ctx->n_threads = QUANT_TENSOR_DEFAULT_N_THREADS;
    ctx->gf = nullptr;

    return ctx;
}

static void quant_tensor_zdnn_free(quant_tensor_backend_zdnn_context * ctx) {
    QUANT_TENSOR_LOG_INFO("%s: deallocating\n", __func__);

    for (const auto & it : ctx->zero_bias) {
        ZDNN_CHECK(zdnn_free_ztensor_buffer(&it.second->ztensor));
    }

    delete ctx;
}

//
// backend interface
//

static void quant_tensor_backend_zdnn_buffer_free_buffer(quant_tensor_backend_buffer_t buffer) {
    quant_tensor_backend_zdnn_buffer_context * ctx = (quant_tensor_backend_zdnn_buffer_context *)buffer->context;

    for (const auto & buf_ptr : ctx->buffers) {
        quant_tensor_backend_zdnn_buffer * buf = buf_ptr.get();

        // Free any extra buffer allocated for the tensor. E.g., bias for QUANT_TENSOR_OP_MUL_MAT
        if (buf->extra != nullptr) free(buf->extra->data);
        if (buf->ztensor.buffer_size > 0 && !buf->ztensor_in_buffer) {
            ZDNN_CHECK(zdnn_free_ztensor_buffer(&buf->ztensor));
        }
    }

    if (ctx->owned) {
        quant_tensor_aligned_free(ctx->all_data, ctx->all_size);
    }

    delete ctx;
}

static void * quant_tensor_backend_zdnn_buffer_get_base(quant_tensor_backend_buffer_t buffer) {
    quant_tensor_backend_zdnn_buffer_context * ctx = (quant_tensor_backend_zdnn_buffer_context *)buffer->context;
    return ctx->all_data;
}

static enum quant_tensor_status quant_tensor_backend_zdnn_buffer_init_tensor(quant_tensor_backend_buffer_t buffer, quant_tensor_tensor * tensor) {
    if (tensor->view_src != NULL) {
        assert(tensor->view_src->buffer->buft == buffer->buft);
        return QUANT_TENSOR_STATUS_SUCCESS;
    }

    // reject empty tensors to avoid zDNN crash
    if (quant_tensor_is_empty(tensor)) {
        return QUANT_TENSOR_STATUS_SUCCESS;
    }

    // ops read other compute tensors through ->data
    if (tensor->op != QUANT_TENSOR_OP_NONE && tensor->op != QUANT_TENSOR_OP_MUL_MAT) {
        return QUANT_TENSOR_STATUS_SUCCESS;
    }

    quant_tensor_backend_zdnn_buffer_context * ctx = (quant_tensor_backend_zdnn_buffer_context *)buffer->context;

    const int64_t tsize = quant_tensor_nbytes(tensor);
    int buffer_idx = ctx->n_buffers;

    std::unique_ptr<quant_tensor_backend_zdnn_buffer> zdnn_buffer = std::make_unique<quant_tensor_backend_zdnn_buffer>();
    zdnn_buffer->data = tensor->data;
    zdnn_buffer->size = tsize;
    zdnn_buffer->extra = nullptr;
    snprintf(zdnn_buffer->name, QUANT_TENSOR_MAX_NAME, "%s", tensor->name);

    quant_tensor_zdnn_init_tensor(zdnn_buffer.get(), tensor);
    tensor->extra = zdnn_buffer.get();

    switch (tensor->op) {
        case QUANT_TENSOR_OP_MUL_MAT:
            {
                std::unique_ptr<quant_tensor_backend_zdnn_buffer> zdnn_bias_buffer = std::make_unique<quant_tensor_backend_zdnn_buffer>();
                zdnn_bias_buffer->data = (void *)calloc(tensor->ne[0], quant_tensor_element_size(tensor));
                zdnn_bias_buffer->size = quant_tensor_element_size(tensor) * tensor->ne[0];
                snprintf(zdnn_bias_buffer->name, QUANT_TENSOR_MAX_NAME, "%.*s (bias)",
                         QUANT_TENSOR_MAX_NAME - (int)sizeof(" (bias)"), tensor->name);

                const int64_t bias_dim[QUANT_TENSOR_MAX_DIMS] = { 1, 1, 1, tensor->ne[0] };
                quant_tensor_zdnn_create_tensor(zdnn_bias_buffer->pre_tfm_desc,
                                        zdnn_bias_buffer->tfm_desc,
                                        zdnn_bias_buffer->ztensor,
                                        tensor, bias_dim, ZDNN_1D);

                quant_tensor_zdnn_load_tensor(zdnn_bias_buffer->ztensor, zdnn_bias_buffer->data);
                zdnn_buffer->extra = zdnn_bias_buffer.get();

                ctx->buffers.push_back(std::move(zdnn_bias_buffer));
                ctx->n_buffers++;
            } break;
        default:
            break;
    }

    ctx->buffers.push_back(std::move(zdnn_buffer));
    ctx->n_buffers++;

    // QUANT_TENSOR_LOG_INFO("%s: initialised tensor '%s' in buffer %d, size = %8.2f MiB\n",
    //               __func__, tensor->name, buffer_idx, tsize);

    return QUANT_TENSOR_STATUS_SUCCESS;

    QUANT_TENSOR_UNUSED(buffer_idx);
}

static void quant_tensor_zdnn_reset_tensor(const quant_tensor_tensor * tensor) {
    const quant_tensor_tensor * src = tensor->view_src != nullptr ? tensor->view_src : tensor;

    quant_tensor_backend_zdnn_buffer * extra = (quant_tensor_backend_zdnn_buffer *)src->extra;
    if (extra != nullptr) {
        zdnn_reset_ztensor(&extra->ztensor);
    }
}

static void quant_tensor_backend_zdnn_buffer_memset_tensor(quant_tensor_backend_buffer_t buffer, quant_tensor_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    memset((char *)tensor->data + offset, value, size);

    quant_tensor_zdnn_reset_tensor(tensor);

    QUANT_TENSOR_UNUSED(buffer);
}

static void quant_tensor_backend_zdnn_buffer_set_tensor(quant_tensor_backend_buffer_t buffer, quant_tensor_tensor * tensor, const void * data, size_t offset, size_t size) {
    memcpy((char *)tensor->data + offset, data, size);

    quant_tensor_zdnn_reset_tensor(tensor);

    quant_tensor_backend_zdnn_buffer * extra = (quant_tensor_backend_zdnn_buffer *)tensor->extra;
    if (extra == nullptr) {
        return;
    }

    if (quant_tensor_is_quantized(tensor->type)) {
        QUANT_TENSOR_ASSERT(offset == 0 && size == quant_tensor_nbytes(tensor));
        quant_tensor_zdnn_load_tensor_q(extra, tensor);
        return;
    }

    // Fixes the LLAMA_SET_ROWS bug
    // see: https://github.com/quant-tensor-org/llama.cpp/issues/15414
    // only complete writes to weights are transformed here, others on first use, as not every op reads the ztensor and some data (masks) is not finite
    if (tensor->buffer->usage == QUANT_TENSOR_BACKEND_BUFFER_USAGE_WEIGHTS && size == quant_tensor_nbytes(tensor)) {
        quant_tensor_zdnn_load_tensor(extra->ztensor, tensor->data);
    }

    QUANT_TENSOR_UNUSED(buffer);
}

static void quant_tensor_backend_zdnn_buffer_get_tensor(quant_tensor_backend_buffer_t buffer, const quant_tensor_tensor * tensor, void * data, size_t offset, size_t size) {
    memcpy(data, (const char *)tensor->data + offset, size);

    QUANT_TENSOR_UNUSED(buffer);
}

static void quant_tensor_backend_zdnn_buffer_clear(quant_tensor_backend_buffer_t buffer, uint8_t value) {
    quant_tensor_backend_zdnn_buffer_context * ctx = (quant_tensor_backend_zdnn_buffer_context *)buffer->context;

    memset(ctx->all_data, value, ctx->all_size);

    for (const auto & buf_ptr : ctx->buffers) {
        zdnn_reset_ztensor(&buf_ptr->ztensor);
    }

    // the bias has its own data, and no op transforms it on first use
    for (const auto & buf_ptr : ctx->buffers) {
        if (buf_ptr->extra != nullptr) {
            quant_tensor_zdnn_load_tensor(buf_ptr->extra->ztensor, buf_ptr->extra->data);
        }
    }
}

static void quant_tensor_backend_zdnn_buffer_reset(quant_tensor_backend_buffer_t buffer) {
    quant_tensor_backend_zdnn_buffer_context * ctx = (quant_tensor_backend_zdnn_buffer_context *)buffer->context;

    for (const auto & buf_ptr : ctx->buffers) {
        quant_tensor_backend_zdnn_buffer * buf = buf_ptr.get();

        if (buf->extra != nullptr) {
            free(buf->extra->data);
        }

        if (buf->ztensor.buffer_size > 0 && !buf->ztensor_in_buffer) {
            ZDNN_CHECK(zdnn_free_ztensor_buffer(&buf->ztensor));
        }
    }

    if (ctx->buffers.size() > 1) {
        ctx->buffers.resize(1);
    }

    ctx->n_buffers = 1;
}

static quant_tensor_backend_buffer_i quant_tensor_backend_zdnn_buffer_i = {
    /* .free_buffer   = */ quant_tensor_backend_zdnn_buffer_free_buffer,
    /* .get_base      = */ quant_tensor_backend_zdnn_buffer_get_base,
    /* .init_tensor   = */ quant_tensor_backend_zdnn_buffer_init_tensor,
    /* .memset_tensor = */ quant_tensor_backend_zdnn_buffer_memset_tensor,
    /* .set_tensor    = */ quant_tensor_backend_zdnn_buffer_set_tensor,
    /* .get_tensor    = */ quant_tensor_backend_zdnn_buffer_get_tensor,
    /* .set_tensor_2d = */ NULL,
    /* .get_tensor_2d = */ NULL,
    /* .cpy_tensor    = */ NULL,
    /* .clear         = */ quant_tensor_backend_zdnn_buffer_clear,
    /* .reset         = */ quant_tensor_backend_zdnn_buffer_reset,
    /* .set_tensor_n  = */ NULL,
    /* .get_tensor_n  = */ NULL,
    /* .cpy_tensor_n  = */ NULL,
};

//
// default buffer type
//

static const char * quant_tensor_backend_zdnn_buffer_type_get_name(quant_tensor_backend_buffer_type_t buft) {
    return QUANT_TENSOR_ZDNN_NAME;

    QUANT_TENSOR_UNUSED(buft);
}

static quant_tensor_backend_buffer_t quant_tensor_backend_zdnn_buffer_type_alloc_buffer(quant_tensor_backend_buffer_type_t buft, size_t size) {
    quant_tensor_backend_zdnn_buffer_context * ctx = new quant_tensor_backend_zdnn_buffer_context();

    const size_t size_page = sysconf(_SC_PAGESIZE);

    size_t size_aligned = size;
    if ((size_aligned % size_page) != 0) {
        size_aligned += size_page - (size_aligned % size_page);
    }

    quant_tensor_backend_zdnn_device_context * ctx_dev = (quant_tensor_backend_zdnn_device_context *)buft->device->context;

    QUANT_TENSOR_ASSERT(ctx_dev->zdnn_device >= 0);
    int device = ctx_dev->zdnn_device; QUANT_TENSOR_UNUSED(device);

    ctx->all_data  = quant_tensor_aligned_malloc(size_aligned);
    ctx->all_size  = size_aligned;
    ctx->owned     = true;
    ctx->n_buffers = 1;

    if (ctx->all_data != NULL) {
        std::unique_ptr<quant_tensor_backend_zdnn_buffer> zdnn_buffer = std::make_unique<quant_tensor_backend_zdnn_buffer>();
        zdnn_buffer->data = ctx->all_data;
        zdnn_buffer->size = size_aligned;
        ctx->buffers.push_back(std::move(zdnn_buffer));
    }

    if (size_aligned > 0 && (ctx->all_data == NULL)) {
        QUANT_TENSOR_LOG_ERROR("%s: error: failed to allocate buffer, size = %8.2f\n",
                       __func__, size_aligned / 1024.0 / 1024.0);
        delete ctx;
        return NULL;
    }

    return quant_tensor_backend_buffer_init(buft, quant_tensor_backend_zdnn_buffer_i, ctx, size);
}

static size_t quant_tensor_backend_zdnn_buffer_type_get_alignment(quant_tensor_backend_buffer_type_t buft) {
    return 256;

    QUANT_TENSOR_UNUSED(buft);
}

static size_t quant_tensor_backend_zdnn_buffer_type_get_alloc_size(quant_tensor_backend_buffer_type_t buft, const quant_tensor_tensor * tensor) {
    // views share the ztensor of their source, empty tensors have none, and the rest cannot grow
    if (tensor->view_src != nullptr || quant_tensor_is_empty(tensor) || !quant_tensor_zdnn_ztensor_in_alloc(tensor)) {
        return quant_tensor_nbytes(tensor);
    }

    zdnn_tensor_desc pre_tfm_desc;
    zdnn_tensor_desc tfm_desc;
    quant_tensor_zdnn_init_tensor_desc(pre_tfm_desc, tfm_desc, tensor);

    // room for the ztensor after the tensor data, at the next 4K boundary
    return quant_tensor_nbytes(tensor) + QUANT_TENSOR_ZDNN_ZTENSOR_ALIGN - 1 + zdnn_getsize_ztensor(&tfm_desc);

    QUANT_TENSOR_UNUSED(buft);
}

static bool quant_tensor_backend_zdnn_buffer_type_is_host(quant_tensor_backend_buffer_type_t buft) {
    return true;

    QUANT_TENSOR_UNUSED(buft);
}

quant_tensor_backend_buffer_type_t quant_tensor_backend_zdnn_buffer_type(void) {
    static quant_tensor_backend_buffer_type quant_tensor_backend_buffer_type_zdnn = {
        /* .iface   = */ {
            /* .get_name            = */ quant_tensor_backend_zdnn_buffer_type_get_name,
            /* .alloc_buffer        = */ quant_tensor_backend_zdnn_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ quant_tensor_backend_zdnn_buffer_type_get_alignment,
            /* .get_max_size        = */ NULL,
            /* .get_alloc_size      = */ quant_tensor_backend_zdnn_buffer_type_get_alloc_size,  // used with autofitting
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ quant_tensor_backend_zdnn_buffer_type_is_host,
        },
        /* .device  = */ &g_quant_tensor_backend_zdnn_device,
        /* .context = */ NULL,
    };

    return &quant_tensor_backend_buffer_type_zdnn;
}

//
// backend
//

static const char * quant_tensor_backend_zdnn_name(quant_tensor_backend_t backend) {
    return QUANT_TENSOR_ZDNN_NAME;

    QUANT_TENSOR_UNUSED(backend);
}

static void quant_tensor_backend_zdnn_free(quant_tensor_backend_t backend) {
    quant_tensor_backend_zdnn_context * ctx = (quant_tensor_backend_zdnn_context *)backend->context;

    quant_tensor_zdnn_free(ctx);
    free(backend);
}

static enum quant_tensor_status quant_tensor_backend_zdnn_graph_compute(quant_tensor_backend_t backend, quant_tensor_cgraph * cgraph) {
    return quant_tensor_zdnn_graph_compute(backend, cgraph);
}

static quant_tensor_backend_i quant_tensor_backend_zdnn_i = {
    /* .get_name               = */ quant_tensor_backend_zdnn_name,
    /* .free                   = */ quant_tensor_backend_zdnn_free,
    /* .set_tensor_async       = */ NULL,
    /* .get_tensor_async       = */ NULL,
    /* .set_tensor_2d_async    = */ NULL,
    /* .get_tensor_2d_async    = */ NULL,
    /* .cpy_tensor_async       = */ NULL,
    /* .synchronize            = */ NULL,
    /* .graph_plan_create      = */ NULL,
    /* .graph_plan_free        = */ NULL,
    /* .graph_plan_update      = */ NULL,
    /* .graph_plan_compute     = */ NULL,
    /* .graph_compute          = */ quant_tensor_backend_zdnn_graph_compute,
    /* .event_record           = */ NULL,
    /* .event_wait             = */ NULL,
    /* .graph_optimize         = */ NULL,
};

static quant_tensor_guid_t quant_tensor_backend_zdnn_guid(void) {
    static char guid_str[] = "IBM-ZDNN-ACCELER";
    return reinterpret_cast<quant_tensor_guid_t>(guid_str);
}

bool quant_tensor_backend_is_zdnn(quant_tensor_backend_t backend) {
    return backend != NULL &&
           quant_tensor_guid_matches(backend->guid, quant_tensor_backend_zdnn_guid());
}

//
// backend device
//

static const char * quant_tensor_backend_zdnn_device_get_name(quant_tensor_backend_dev_t dev) {
    return QUANT_TENSOR_ZDNN_NAME;

    QUANT_TENSOR_UNUSED(dev);
}

static const char * quant_tensor_backend_zdnn_device_get_description(quant_tensor_backend_dev_t dev) {
    return "IBM Z Neural Network Processing Assist (NNPA)";

    QUANT_TENSOR_UNUSED(dev);
}

static void quant_tensor_backend_zdnn_device_get_memory(quant_tensor_backend_dev_t dev, size_t * free, size_t * total) {
    *free  = 0;
    *total = 0;

    QUANT_TENSOR_UNUSED(dev);
}

static enum quant_tensor_backend_dev_type quant_tensor_backend_zdnn_device_get_type(quant_tensor_backend_dev_t dev) {
    return QUANT_TENSOR_BACKEND_DEVICE_TYPE_ACCEL;

    QUANT_TENSOR_UNUSED(dev);
}

static void quant_tensor_backend_zdnn_device_get_props(quant_tensor_backend_dev_t dev, quant_tensor_backend_dev_props * props) {
    props->name        = quant_tensor_backend_zdnn_device_get_name(dev);
    props->description = quant_tensor_backend_zdnn_device_get_description(dev);
    props->type        = quant_tensor_backend_zdnn_device_get_type(dev);
    quant_tensor_backend_zdnn_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ false,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ false,
        /* .mmap_support          = */ true,
        /* .fast_async_host_input = */ false,
    };
}

static quant_tensor_backend_t quant_tensor_backend_zdnn_device_init(quant_tensor_backend_dev_t dev, const char * params) {
    quant_tensor_backend_zdnn_context * ctx = quant_tensor_zdnn_init(dev);
    if (ctx == NULL) {
        QUANT_TENSOR_LOG_ERROR("%s: error: failed to allocate context\n", __func__);
        return NULL;
    }

    quant_tensor_backend_t backend = (quant_tensor_backend *)malloc(sizeof(quant_tensor_backend));
    *backend = {
        /* .guid       = */ quant_tensor_backend_zdnn_guid(),
        /* .iface      = */ quant_tensor_backend_zdnn_i,
        /* .device     = */ dev,
        /* .context    = */ ctx
    };

    return backend;

    QUANT_TENSOR_UNUSED(params);
}

static quant_tensor_backend_buffer_type_t quant_tensor_backend_zdnn_device_get_buffer_type(quant_tensor_backend_dev_t dev) {
    return quant_tensor_backend_zdnn_buffer_type();

    QUANT_TENSOR_UNUSED(dev);
}

static bool quant_tensor_backend_zdnn_device_supports_op(quant_tensor_backend_dev_t dev, const quant_tensor_tensor * op) {
    quant_tensor_backend_zdnn_device_context * ctx_dev = (quant_tensor_backend_zdnn_device_context *) dev->context;

    return quant_tensor_zdnn_supports_op(ctx_dev, op);
}

static bool quant_tensor_backend_zdnn_device_supports_buft(quant_tensor_backend_dev_t dev, quant_tensor_backend_buffer_type_t buft) {
    return quant_tensor_backend_buft_is_host(buft);

    QUANT_TENSOR_UNUSED(dev);
}

static quant_tensor_backend_device_i quant_tensor_backend_zdnn_device_i = {
    /* .get_name             = */ quant_tensor_backend_zdnn_device_get_name,
    /* .get_description      = */ quant_tensor_backend_zdnn_device_get_description,
    /* .get_memory           = */ quant_tensor_backend_zdnn_device_get_memory,
    /* .get_type             = */ quant_tensor_backend_zdnn_device_get_type,
    /* .get_props            = */ quant_tensor_backend_zdnn_device_get_props,
    /* .init_backend         = */ quant_tensor_backend_zdnn_device_init,
    /* .get_buffer_type      = */ quant_tensor_backend_zdnn_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ NULL,
    /* .supports_op          = */ quant_tensor_backend_zdnn_device_supports_op,
    /* .supports_buft        = */ quant_tensor_backend_zdnn_device_supports_buft,
    /* .offload_op           = */ NULL,
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL,
};

//
// backend registry
//

static const char * quant_tensor_backend_zdnn_reg_get_name(quant_tensor_backend_reg_t reg) {
    return QUANT_TENSOR_ZDNN_NAME;

    QUANT_TENSOR_UNUSED(reg);
}

static size_t quant_tensor_backend_zdnn_reg_device_count(quant_tensor_backend_reg_t reg) {
    if (!zdnn_is_nnpa_installed()) {
        return 0;
    }
    return 1;

    QUANT_TENSOR_UNUSED(reg);
}

static quant_tensor_backend_dev_t quant_tensor_backend_zdnn_reg_device_get(quant_tensor_backend_reg_t reg, size_t index) {
    QUANT_TENSOR_ASSERT(index == 0);

    return &g_quant_tensor_backend_zdnn_device;

    QUANT_TENSOR_UNUSED(reg);
    QUANT_TENSOR_UNUSED(index);
}

static quant_tensor_backend_feature g_quant_tensor_backend_zdnn_features[] = {
    { "NNPA", zdnn_is_nnpa_installed() ? "1" : "0" },
    { "NNPA_PARMBLKFORMAT_0", zdnn_is_nnpa_parmblk_fmt_installed(1, NNPA_PARMBLKFORMAT_0) ? "1" : "0" },
    { "NNPA_PARMBLKFORMAT_1", zdnn_is_nnpa_parmblk_fmt_installed(1, NNPA_PARMBLKFORMAT_1) ? "1" : "0" },
    { NULL, NULL },
};

static quant_tensor_backend_feature * quant_tensor_backend_zdnn_get_features(quant_tensor_backend_reg_t reg) {
    return g_quant_tensor_backend_zdnn_features;

    QUANT_TENSOR_UNUSED(reg);
}

static void quant_tensor_backend_zdnn_set_n_threads(quant_tensor_backend_t backend, int n_threads) {
    QUANT_TENSOR_ASSERT(quant_tensor_backend_is_zdnn(backend));

    quant_tensor_backend_zdnn_context * ctx = (quant_tensor_backend_zdnn_context *)backend->context;
    ctx->n_threads = n_threads;

    quant_tensor_backend_zdnn_device_context * ctx_dev = (quant_tensor_backend_zdnn_device_context *)backend->device->context;
    ctx_dev->n_threads = n_threads;
}

static void * quant_tensor_backend_zdnn_get_proc_address(quant_tensor_backend_reg_t reg, const char * name) {
    if (strcmp(name, "quant_tensor_backend_get_features") == 0) {
        return (void *) quant_tensor_backend_zdnn_get_features;
    }
    if (strcmp(name, "quant_tensor_backend_set_n_threads") == 0) {
        return (void *) quant_tensor_backend_zdnn_set_n_threads;
    }

    return NULL;

    QUANT_TENSOR_UNUSED(reg);
}

static quant_tensor_backend_reg_i quant_tensor_backend_zdnn_reg_i = {
    /* .get_name         = */ quant_tensor_backend_zdnn_reg_get_name,
    /* .get_device_count = */ quant_tensor_backend_zdnn_reg_device_count,
    /* .get_device       = */ quant_tensor_backend_zdnn_reg_device_get,
    /* .get_proc_address = */ quant_tensor_backend_zdnn_get_proc_address
};

static void quant_tensor_zdnn_cleanup(void) {
    quant_tensor_backend_zdnn_device_rel(&g_quant_tensor_ctx_dev_main);
}

// QT-UNVERIFIED-GPU: make thread-safe
quant_tensor_backend_reg_t quant_tensor_backend_zdnn_reg(void) {
    quant_tensor_backend_zdnn_device_acq(&g_quant_tensor_ctx_dev_main);

    // register cleanup callback
    atexit(quant_tensor_zdnn_cleanup);

    {
        g_quant_tensor_backend_zdnn_reg = {
            /* .api_version = */ QUANT_TENSOR_BACKEND_API_VERSION,
            /* .iface       = */ quant_tensor_backend_zdnn_reg_i,
            /* .context     = */ NULL
        };

        g_quant_tensor_backend_zdnn_device = {
            /* .iface       = */ quant_tensor_backend_zdnn_device_i,
            /* .reg         = */ &g_quant_tensor_backend_zdnn_reg,
            /* .context     = */ &g_quant_tensor_ctx_dev_main
        };

        return &g_quant_tensor_backend_zdnn_reg;
    }
}

QUANT_TENSOR_BACKEND_DL_IMPL(quant_tensor_backend_zdnn_reg)
