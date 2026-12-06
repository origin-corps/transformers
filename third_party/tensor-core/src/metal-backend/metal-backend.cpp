#include "quant_tensor_metal.h"

#include "quant_tensor_impl.h"
#include "quant_tensor_backend_impl.h"

#include "metal-backend-device.h"
#include "metal-backend-fusion.h"
#include "metal-backend-context.h"
#include "metal-backend-ops.h"
#include "metal-backend-tuning.h"

#include <mutex>
#include <string>

#define QUANT_TENSOR_METAL_NAME "MTL"
#define QUANT_TENSOR_METAL_MAX_DEVICES 16

// number of Metal devices
// note: can be overridden with QUANT_TENSOR_METAL_DEVICES env to simulate virtual devices
static int g_devices = 1;

// forward declaration
static bool quant_tensor_backend_buffer_is_metal(quant_tensor_backend_buffer_t buffer);

////////////////////////////////////////////////////////////////////////////////
// backend interface
////////////////////////////////////////////////////////////////////////////////

// shared buffer

static void quant_tensor_backend_metal_buffer_shared_free_buffer(quant_tensor_backend_buffer_t buffer) {
    quant_tensor_metal_buffer_t ctx = (quant_tensor_metal_buffer_t)buffer->context;

    QUANT_TENSOR_ASSERT(quant_tensor_metal_buffer_is_shared(ctx));

    quant_tensor_metal_buffer_free(ctx);
}

static void * quant_tensor_backend_metal_buffer_shared_get_base(quant_tensor_backend_buffer_t buffer) {
    quant_tensor_metal_buffer_t ctx = (quant_tensor_metal_buffer_t)buffer->context;

    QUANT_TENSOR_ASSERT(quant_tensor_metal_buffer_is_shared(ctx));

    return quant_tensor_metal_buffer_get_base(ctx);
}

static void quant_tensor_backend_metal_buffer_shared_memset_tensor(quant_tensor_backend_buffer_t buffer, quant_tensor_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    quant_tensor_metal_buffer_t ctx = (quant_tensor_metal_buffer_t)buffer->context;

    QUANT_TENSOR_ASSERT(quant_tensor_metal_buffer_is_shared(ctx));

    quant_tensor_metal_buffer_memset_tensor(ctx, tensor, value, offset, size);
}

static void quant_tensor_backend_metal_buffer_shared_set_tensor(quant_tensor_backend_buffer_t buffer, quant_tensor_tensor * tensor, const void * data, size_t offset, size_t size) {
    quant_tensor_metal_buffer_t ctx = (quant_tensor_metal_buffer_t)buffer->context;

    QUANT_TENSOR_ASSERT(quant_tensor_metal_buffer_is_shared(ctx));

    quant_tensor_metal_buffer_set_tensor(ctx, tensor, data, offset, size);
}

static void quant_tensor_backend_metal_buffer_shared_get_tensor(quant_tensor_backend_buffer_t buffer, const quant_tensor_tensor * tensor, void * data, size_t offset, size_t size) {
    quant_tensor_metal_buffer_t ctx = (quant_tensor_metal_buffer_t)buffer->context;

    QUANT_TENSOR_ASSERT(quant_tensor_metal_buffer_is_shared(ctx));

    quant_tensor_metal_buffer_get_tensor(ctx, tensor, data, offset, size);
}

static void quant_tensor_backend_metal_buffer_shared_set_tensor_n(quant_tensor_backend_buffer_t buffer, struct quant_tensor_tensor * const * tensors, const void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    quant_tensor_metal_buffer_t ctx = (quant_tensor_metal_buffer_t)buffer->context;

    QUANT_TENSOR_ASSERT(quant_tensor_metal_buffer_is_shared(ctx));

    quant_tensor_metal_buffer_set_tensor_n(ctx, tensors, data, offsets, sizes, n_tensors);
}

static void quant_tensor_backend_metal_buffer_shared_get_tensor_n(quant_tensor_backend_buffer_t buffer, const struct quant_tensor_tensor * const * tensors, void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    quant_tensor_metal_buffer_t ctx = (quant_tensor_metal_buffer_t)buffer->context;

    QUANT_TENSOR_ASSERT(quant_tensor_metal_buffer_is_shared(ctx));

    quant_tensor_metal_buffer_get_tensor_n(ctx, tensors, data, offsets, sizes, n_tensors);
}

static bool quant_tensor_backend_metal_buffer_shared_cpy_tensor(quant_tensor_backend_buffer_t buffer, const quant_tensor_tensor * src, quant_tensor_tensor * dst) {
    quant_tensor_metal_buffer_t ctx = (quant_tensor_metal_buffer_t)buffer->context;

    QUANT_TENSOR_ASSERT(quant_tensor_metal_buffer_is_shared(ctx));

    if (!quant_tensor_backend_buffer_is_metal(src->buffer)) {
        return false;
    }

    return quant_tensor_metal_buffer_cpy_tensor(ctx, src, dst);
}

static bool quant_tensor_backend_metal_buffer_shared_cpy_tensor_n(quant_tensor_backend_buffer_t buffer, const struct quant_tensor_tensor * const * srcs, struct quant_tensor_tensor * const * dsts, size_t n_tensors) {
    quant_tensor_metal_buffer_t ctx = (quant_tensor_metal_buffer_t)buffer->context;

    QUANT_TENSOR_ASSERT(quant_tensor_metal_buffer_is_shared(ctx));

    for (size_t i = 0; i < n_tensors; ++i) {
        if (!quant_tensor_backend_buffer_is_metal(srcs[i]->buffer)) {
            return false;
        }
    }

    return quant_tensor_metal_buffer_cpy_tensor_n(ctx, srcs, dsts, n_tensors);
}

static void quant_tensor_backend_metal_buffer_shared_clear(quant_tensor_backend_buffer_t buffer, uint8_t value) {
    quant_tensor_metal_buffer_t ctx = (quant_tensor_metal_buffer_t)buffer->context;

    QUANT_TENSOR_ASSERT(quant_tensor_metal_buffer_is_shared(ctx));

    quant_tensor_metal_buffer_clear(ctx, value);
}

static quant_tensor_backend_buffer_i quant_tensor_backend_metal_buffer_shared_i = {
    /* .free_buffer   = */ quant_tensor_backend_metal_buffer_shared_free_buffer,
    /* .get_base      = */ quant_tensor_backend_metal_buffer_shared_get_base,
    /* .init_tensor   = */ NULL,
    /* .memset_tensor = */ quant_tensor_backend_metal_buffer_shared_memset_tensor,
    /* .set_tensor    = */ quant_tensor_backend_metal_buffer_shared_set_tensor,
    /* .get_tensor    = */ quant_tensor_backend_metal_buffer_shared_get_tensor,
    /* .set_tensor_2d = */ NULL,
    /* .get_tensor_2d = */ NULL,
    /* .cpy_tensor    = */ quant_tensor_backend_metal_buffer_shared_cpy_tensor,
    /* .clear         = */ quant_tensor_backend_metal_buffer_shared_clear,
    /* .reset         = */ NULL,
    /* .set_tensor_n  = */ quant_tensor_backend_metal_buffer_shared_set_tensor_n,
    /* .get_tensor_n  = */ quant_tensor_backend_metal_buffer_shared_get_tensor_n,
    /* .cpy_tensor_n  = */ quant_tensor_backend_metal_buffer_shared_cpy_tensor_n,
};

// private buffer

static void quant_tensor_backend_metal_buffer_private_free_buffer(quant_tensor_backend_buffer_t buffer) {
    quant_tensor_metal_buffer_t ctx = (quant_tensor_metal_buffer_t)buffer->context;

    QUANT_TENSOR_ASSERT(!quant_tensor_metal_buffer_is_shared(ctx));

    quant_tensor_metal_buffer_free(ctx);
}

static void * quant_tensor_backend_metal_buffer_private_get_base(quant_tensor_backend_buffer_t buffer) {
    quant_tensor_metal_buffer_t ctx = (quant_tensor_metal_buffer_t)buffer->context;

    QUANT_TENSOR_ASSERT(!quant_tensor_metal_buffer_is_shared(ctx));

    return quant_tensor_metal_buffer_get_base(ctx);
}

static void quant_tensor_backend_metal_buffer_private_memset_tensor(quant_tensor_backend_buffer_t buffer, quant_tensor_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    quant_tensor_metal_buffer_t ctx = (quant_tensor_metal_buffer_t)buffer->context;

    QUANT_TENSOR_ASSERT(!quant_tensor_metal_buffer_is_shared(ctx));

    quant_tensor_metal_buffer_memset_tensor(ctx, tensor, value, offset, size);
}

static void quant_tensor_backend_metal_buffer_private_set_tensor(quant_tensor_backend_buffer_t buffer, quant_tensor_tensor * tensor, const void * data, size_t offset, size_t size) {
    quant_tensor_metal_buffer_t ctx = (quant_tensor_metal_buffer_t)buffer->context;

    QUANT_TENSOR_ASSERT(!quant_tensor_metal_buffer_is_shared(ctx));

    quant_tensor_metal_buffer_set_tensor(ctx, tensor, data, offset, size);
}

static void quant_tensor_backend_metal_buffer_private_get_tensor(quant_tensor_backend_buffer_t buffer, const quant_tensor_tensor * tensor, void * data, size_t offset, size_t size) {
    quant_tensor_metal_buffer_t ctx = (quant_tensor_metal_buffer_t)buffer->context;

    QUANT_TENSOR_ASSERT(!quant_tensor_metal_buffer_is_shared(ctx));

    quant_tensor_metal_buffer_get_tensor(ctx, tensor, data, offset, size);
}

static void quant_tensor_backend_metal_buffer_private_set_tensor_n(quant_tensor_backend_buffer_t buffer, struct quant_tensor_tensor * const * tensors, const void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    quant_tensor_metal_buffer_t ctx = (quant_tensor_metal_buffer_t)buffer->context;

    QUANT_TENSOR_ASSERT(!quant_tensor_metal_buffer_is_shared(ctx));

    quant_tensor_metal_buffer_set_tensor_n(ctx, tensors, data, offsets, sizes, n_tensors);
}

static void quant_tensor_backend_metal_buffer_private_get_tensor_n(quant_tensor_backend_buffer_t buffer, const struct quant_tensor_tensor * const * tensors, void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    quant_tensor_metal_buffer_t ctx = (quant_tensor_metal_buffer_t)buffer->context;

    QUANT_TENSOR_ASSERT(!quant_tensor_metal_buffer_is_shared(ctx));

    quant_tensor_metal_buffer_get_tensor_n(ctx, tensors, data, offsets, sizes, n_tensors);
}

static bool quant_tensor_backend_metal_buffer_private_cpy_tensor(quant_tensor_backend_buffer_t buffer, const quant_tensor_tensor * src, quant_tensor_tensor * dst) {
    quant_tensor_metal_buffer_t ctx = (quant_tensor_metal_buffer_t)buffer->context;

    QUANT_TENSOR_ASSERT(!quant_tensor_metal_buffer_is_shared(ctx));

    if (!quant_tensor_backend_buffer_is_metal(src->buffer)) {
        return false;
    }

    return quant_tensor_metal_buffer_cpy_tensor(ctx, src, dst);
}

static bool quant_tensor_backend_metal_buffer_private_cpy_tensor_n(quant_tensor_backend_buffer_t buffer, const struct quant_tensor_tensor * const * srcs, struct quant_tensor_tensor * const * dsts, size_t n_tensors) {
    quant_tensor_metal_buffer_t ctx = (quant_tensor_metal_buffer_t)buffer->context;

    QUANT_TENSOR_ASSERT(!quant_tensor_metal_buffer_is_shared(ctx));

    for (size_t i = 0; i < n_tensors; ++i) {
        if (!quant_tensor_backend_buffer_is_metal(srcs[i]->buffer)) {
            return false;
        }
    }

    return quant_tensor_metal_buffer_cpy_tensor_n(ctx, srcs, dsts, n_tensors);
}

static void quant_tensor_backend_metal_buffer_private_clear(quant_tensor_backend_buffer_t buffer, uint8_t value) {
    quant_tensor_metal_buffer_t ctx = (quant_tensor_metal_buffer_t)buffer->context;

    QUANT_TENSOR_ASSERT(!quant_tensor_metal_buffer_is_shared(ctx));

    quant_tensor_metal_buffer_clear(ctx, value);
}

static quant_tensor_backend_buffer_i quant_tensor_backend_metal_buffer_private_i = {
    /* .free_buffer   = */ quant_tensor_backend_metal_buffer_private_free_buffer,
    /* .get_base      = */ quant_tensor_backend_metal_buffer_private_get_base,
    /* .init_tensor   = */ NULL,
    /* .memset_tensor = */ quant_tensor_backend_metal_buffer_private_memset_tensor,
    /* .set_tensor    = */ quant_tensor_backend_metal_buffer_private_set_tensor,
    /* .get_tensor    = */ quant_tensor_backend_metal_buffer_private_get_tensor,
    /* .set_tensor_2d = */ NULL,
    /* .get_tensor_2d = */ NULL,
    /* .cpy_tensor    = */ quant_tensor_backend_metal_buffer_private_cpy_tensor,
    /* .clear         = */ quant_tensor_backend_metal_buffer_private_clear,
    /* .reset         = */ NULL,
    /* .set_tensor_n  = */ quant_tensor_backend_metal_buffer_private_set_tensor_n,
    /* .get_tensor_n  = */ quant_tensor_backend_metal_buffer_private_get_tensor_n,
    /* .cpy_tensor_n  = */ quant_tensor_backend_metal_buffer_private_cpy_tensor_n,
};

static bool quant_tensor_backend_buffer_is_metal(quant_tensor_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == quant_tensor_backend_metal_buffer_shared_free_buffer ||
           buffer->iface.free_buffer == quant_tensor_backend_metal_buffer_private_free_buffer;
}

//
// buffer types
//

struct quant_tensor_backend_metal_buffer_type {
    int device;
    std::string name;
};

struct quant_tensor_backend_metal_buffer_type_deleter {
    void operator()(quant_tensor_backend_metal_buffer_type * ctx) const {
        delete ctx;
    }
};

typedef std::unique_ptr<quant_tensor_backend_metal_buffer_type, quant_tensor_backend_metal_buffer_type_deleter> quant_tensor_backend_metal_buffer_type_ptr;

// common method for allocating shread or private Metal buffers
static quant_tensor_backend_buffer_t quant_tensor_backend_metal_buffer_type_alloc_buffer(quant_tensor_backend_buffer_type_t buft, size_t size, bool shared) {
    quant_tensor_metal_device_t ctx_dev = (quant_tensor_metal_device_t)buft->device->context;
    quant_tensor_metal_buffer_t res = quant_tensor_metal_buffer_init(ctx_dev, size, shared);

    if (res == NULL) {
        QUANT_TENSOR_LOG_ERROR("%s: failed to allocate Metal buffer of %zu bytes (out of memory)\n", __func__, size);
        return NULL;
    }

    quant_tensor_backend_buffer_i buf_i = quant_tensor_metal_buffer_is_shared(res)
        ? quant_tensor_backend_metal_buffer_shared_i
        : quant_tensor_backend_metal_buffer_private_i;

    return quant_tensor_backend_buffer_init(buft, buf_i, res, size);
}

static size_t quant_tensor_backend_metal_buffer_type_get_alloc_size(quant_tensor_backend_buffer_type_t buft, const quant_tensor_tensor * tensor) {
    size_t res = quant_tensor_nbytes(tensor);

    // some operations require additional memory for fleeting data:
    switch (tensor->op) {
        case QUANT_TENSOR_OP_MUL_MAT_ID:
            {
                res += quant_tensor_metal_op_mul_mat_id_extra_tpe(tensor);
                res += quant_tensor_metal_op_mul_mat_id_extra_ids(tensor);
            } break;
        case QUANT_TENSOR_OP_FLASH_ATTN_EXT:
            {
                res += quant_tensor_metal_op_flash_attn_ext_extra_pad(tensor);
                res += quant_tensor_metal_op_flash_attn_ext_extra_blk(tensor);
                res += quant_tensor_metal_op_flash_attn_ext_extra_tmp(tensor);
                res += quant_tensor_metal_op_flash_attn_ext_extra_kv_f16(tensor);
                res += quant_tensor_metal_op_flash_attn_ext_extra_idx(tensor);
                res += quant_tensor_metal_op_flash_attn_ext_extra_rows(tensor);
            } break;
        case QUANT_TENSOR_OP_CUMSUM:
        case QUANT_TENSOR_OP_ARGSORT:
            {
                res *= 2;
            } break;
        case QUANT_TENSOR_OP_TOP_K:
            {
                res += quant_tensor_metal_op_top_k_extra(tensor);
            } break;
        case QUANT_TENSOR_OP_CONV_2D:
            {
                res += quant_tensor_metal_op_conv_2d_extra_tmp(tensor);
            } break;
        case QUANT_TENSOR_OP_ARGMAX:
            {
                res += quant_tensor_metal_op_argmax_extra(tensor);
            } break;
        default:
            break;
    }

    return res;

    QUANT_TENSOR_UNUSED(buft);
}

// default (shared) buffer type

static const char * quant_tensor_backend_metal_buffer_type_shared_get_name(quant_tensor_backend_buffer_type_t buft) {
    quant_tensor_backend_metal_buffer_type * ctx = (quant_tensor_backend_metal_buffer_type *)buft->context;

    return ctx->name.c_str();
}

static quant_tensor_backend_buffer_t quant_tensor_backend_metal_buffer_type_shared_alloc_buffer(quant_tensor_backend_buffer_type_t buft, size_t size) {
    return quant_tensor_backend_metal_buffer_type_alloc_buffer(buft, size, true);
}

static size_t quant_tensor_backend_metal_buffer_type_shared_get_alignment(quant_tensor_backend_buffer_type_t buft) {
    return 32;

    QUANT_TENSOR_UNUSED(buft);
}

static size_t quant_tensor_backend_metal_buffer_type_shared_get_max_size(quant_tensor_backend_buffer_type_t buft) {
    quant_tensor_metal_device_t ctx_dev = (quant_tensor_metal_device_t)buft->device->context;

    return quant_tensor_metal_device_get_props(ctx_dev)->max_buffer_size;
}

static size_t quant_tensor_backend_metal_buffer_type_shared_get_alloc_size(quant_tensor_backend_buffer_type_t buft, const quant_tensor_tensor * tensor) {
    return quant_tensor_backend_metal_buffer_type_get_alloc_size(buft, tensor);
}

static bool quant_tensor_backend_metal_buffer_type_shared_is_host(quant_tensor_backend_buffer_type_t buft) {
    return false;

    QUANT_TENSOR_UNUSED(buft);
}

static quant_tensor_backend_buffer_type_t quant_tensor_backend_metal_buffer_type_shared(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    static std::vector<quant_tensor_backend_buffer_type> bufts;
    static std::vector<quant_tensor_backend_metal_buffer_type_ptr> ctxs;

    static bool initialized = false;
    if (!initialized) {
        bufts.reserve(g_devices);
        ctxs.reserve(g_devices);

        for (int i = 0; i < g_devices; ++i) {
            quant_tensor_backend_metal_buffer_type * raw_ctx =
                new quant_tensor_backend_metal_buffer_type {
                    /* .device = */ i,
                    /* .name   = */ QUANT_TENSOR_METAL_NAME + std::to_string(i),
                };
            ctxs.emplace_back(raw_ctx);

            quant_tensor_backend_buffer_type buft = {
                /* .iface = */ {
                    /* .get_name            = */ quant_tensor_backend_metal_buffer_type_shared_get_name,
                    /* .alloc_buffer        = */ quant_tensor_backend_metal_buffer_type_shared_alloc_buffer,
                    /* .alloc_buffer_n      = */ NULL,
                    /* .get_alignment       = */ quant_tensor_backend_metal_buffer_type_shared_get_alignment,
                    /* .get_max_size        = */ quant_tensor_backend_metal_buffer_type_shared_get_max_size,
                    /* .get_alloc_size      = */ quant_tensor_backend_metal_buffer_type_shared_get_alloc_size,
                    /* .get_alloc_size_n    = */ NULL,
                    /* .is_host             = */ quant_tensor_backend_metal_buffer_type_shared_is_host,
                },
                /* .device  = */ quant_tensor_backend_reg_dev_get(quant_tensor_backend_metal_reg(), i),
                /* .context = */ raw_ctx,
            };

            bufts.emplace_back(buft);
        }

        initialized = true;
    }

    return &bufts[device];
}

// default (private) buffer type

static const char * quant_tensor_backend_metal_buffer_type_private_get_name(quant_tensor_backend_buffer_type_t buft) {
    quant_tensor_backend_metal_buffer_type * ctx = (quant_tensor_backend_metal_buffer_type *)buft->context;

    return ctx->name.c_str();
}

static quant_tensor_backend_buffer_t quant_tensor_backend_metal_buffer_type_private_alloc_buffer(quant_tensor_backend_buffer_type_t buft, size_t size) {
    return quant_tensor_backend_metal_buffer_type_alloc_buffer(buft, size, false);
}

static size_t quant_tensor_backend_metal_buffer_type_private_get_alignment(quant_tensor_backend_buffer_type_t buft) {
    return 32;

    QUANT_TENSOR_UNUSED(buft);
}

static size_t quant_tensor_backend_metal_buffer_type_private_get_max_size(quant_tensor_backend_buffer_type_t buft) {
    quant_tensor_metal_device_t ctx_dev = (quant_tensor_metal_device_t)buft->device->context;

    return quant_tensor_metal_device_get_props(ctx_dev)->max_buffer_size;
}

static size_t quant_tensor_backend_metal_buffer_type_private_get_alloc_size(quant_tensor_backend_buffer_type_t buft, const quant_tensor_tensor * tensor) {
    return quant_tensor_backend_metal_buffer_type_get_alloc_size(buft, tensor);
}

static bool quant_tensor_backend_metal_buffer_type_private_is_host(quant_tensor_backend_buffer_type_t buft) {
    return false;

    QUANT_TENSOR_UNUSED(buft);
}

static quant_tensor_backend_buffer_type_t quant_tensor_backend_metal_buffer_type_private(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    static std::vector<quant_tensor_backend_buffer_type> bufts;
    static std::vector<quant_tensor_backend_metal_buffer_type_ptr> ctxs;

    static bool initialized = false;
    if (!initialized) {
        bufts.reserve(g_devices);
        ctxs.reserve(g_devices);

        for (int i = 0; i < g_devices; ++i) {
            quant_tensor_backend_metal_buffer_type * raw_ctx = new quant_tensor_backend_metal_buffer_type{
                /* .device = */ i,
                /* .name   = */ QUANT_TENSOR_METAL_NAME + std::to_string(i) + "_Private"
            };
            ctxs.emplace_back(raw_ctx);

            quant_tensor_backend_buffer_type buft = {
                /* .iface = */ {
                    /* .get_name            = */ quant_tensor_backend_metal_buffer_type_private_get_name,
                    /* .alloc_buffer        = */ quant_tensor_backend_metal_buffer_type_private_alloc_buffer,
                    /* .alloc_buffer_n      = */ NULL,
                    /* .get_alignment       = */ quant_tensor_backend_metal_buffer_type_private_get_alignment,
                    /* .get_max_size        = */ quant_tensor_backend_metal_buffer_type_private_get_max_size,
                    /* .get_alloc_size      = */ quant_tensor_backend_metal_buffer_type_private_get_alloc_size,
                    /* .get_alloc_size_n    = */ NULL,
                    /* .is_host             = */ quant_tensor_backend_metal_buffer_type_private_is_host,
                },
                /* .device  = */ quant_tensor_backend_reg_dev_get(quant_tensor_backend_metal_reg(), i),
                /* .context = */ raw_ctx,
            };

            bufts.emplace_back(buft);
        }

        initialized = true;
    }

    return &bufts[device];
}

// mapped buffer type

static const char * quant_tensor_backend_metal_buffer_type_mapped_get_name(quant_tensor_backend_buffer_type_t buft) {
    quant_tensor_backend_metal_buffer_type * ctx = (quant_tensor_backend_metal_buffer_type *)buft->context;

    return ctx->name.c_str();
}

static quant_tensor_backend_buffer_t quant_tensor_backend_metal_buffer_type_mapped_alloc_buffer(quant_tensor_backend_buffer_type_t buft, size_t size) {
    // for mapped buffers, prefer shared memory
    return quant_tensor_backend_metal_buffer_type_alloc_buffer(buft, size, true);
}

static size_t quant_tensor_backend_metal_buffer_type_mapped_get_alignment(quant_tensor_backend_buffer_type_t buft) {
    return 32;

    QUANT_TENSOR_UNUSED(buft);
}

static size_t quant_tensor_backend_metal_buffer_type_mapped_get_max_size(quant_tensor_backend_buffer_type_t buft) {
    quant_tensor_metal_device_t ctx_dev = (quant_tensor_metal_device_t)buft->device->context;

    return quant_tensor_metal_device_get_props(ctx_dev)->max_buffer_size;
}

static size_t quant_tensor_backend_metal_buffer_type_mapped_get_alloc_size(quant_tensor_backend_buffer_type_t buft, const quant_tensor_tensor * tensor) {
    return quant_tensor_backend_metal_buffer_type_get_alloc_size(buft, tensor);
}

static bool quant_tensor_backend_metal_buffer_type_mapped_is_host(quant_tensor_backend_buffer_type_t buft) {
    return false;

    QUANT_TENSOR_UNUSED(buft);
}

static quant_tensor_backend_buffer_type_t quant_tensor_backend_metal_buffer_type_mapped(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    static std::vector<quant_tensor_backend_buffer_type> bufts;
    static std::vector<quant_tensor_backend_metal_buffer_type_ptr> ctxs;

    static bool initialized = false;
    if (!initialized) {
        bufts.reserve(g_devices);
        ctxs.reserve(g_devices);

        for (int i = 0; i < g_devices; ++i) {
            quant_tensor_backend_metal_buffer_type * raw_ctx = new quant_tensor_backend_metal_buffer_type{
                /* .device = */ i,
                /* .name   = */ QUANT_TENSOR_METAL_NAME + std::to_string(i) + "_Mapped"
            };
            ctxs.emplace_back(raw_ctx);

            // note: not obvious, but this buffer type still needs to implement .alloc_buffer:
            //       https://github.com/quant-tensor-org/llama.cpp/pull/15832#discussion_r2333177099
            quant_tensor_backend_buffer_type buft = {
                /* .iface = */ {
                    /* .get_name            = */ quant_tensor_backend_metal_buffer_type_mapped_get_name,
                    /* .alloc_buffer        = */ quant_tensor_backend_metal_buffer_type_mapped_alloc_buffer,
                    /* .alloc_buffer_n      = */ NULL,
                    /* .get_alignment       = */ quant_tensor_backend_metal_buffer_type_mapped_get_alignment,
                    /* .get_max_size        = */ quant_tensor_backend_metal_buffer_type_mapped_get_max_size,
                    /* .get_alloc_size      = */ quant_tensor_backend_metal_buffer_type_mapped_get_alloc_size,
                    /* .get_alloc_size_n    = */ NULL,
                    /* .is_host             = */ quant_tensor_backend_metal_buffer_type_mapped_is_host,
                },
                /* .device  = */ quant_tensor_backend_reg_dev_get(quant_tensor_backend_metal_reg(), i),
                /* .context = */ raw_ctx,
            };

            bufts.emplace_back(buft);
        }

        initialized = true;
    }

    return &bufts[device];
}

// backend

static const char * quant_tensor_backend_metal_name(quant_tensor_backend_t backend) {
    quant_tensor_metal_t ctx = (quant_tensor_metal_t)backend->context;

    return quant_tensor_metal_get_name(ctx);
}

static void quant_tensor_backend_metal_free(quant_tensor_backend_t backend) {
    quant_tensor_metal_t ctx = (quant_tensor_metal_t)backend->context;

    // wait for any ongoing async operations to finish
    quant_tensor_metal_synchronize(ctx);

    quant_tensor_metal_free(ctx);

    free(backend);
}

static void quant_tensor_backend_metal_synchronize(quant_tensor_backend_t backend) {
    quant_tensor_metal_t ctx = (quant_tensor_metal_t)backend->context;

    quant_tensor_metal_synchronize(ctx);
}

static void quant_tensor_backend_metal_set_tensor_async(quant_tensor_backend_t backend, quant_tensor_tensor * tensor, const void * data, size_t offset, size_t size) {
    quant_tensor_metal_t ctx = (quant_tensor_metal_t)backend->context;

    quant_tensor_metal_set_tensor_async(ctx, tensor, data, offset, size);
}

static void quant_tensor_backend_metal_get_tensor_async(quant_tensor_backend_t backend, const quant_tensor_tensor * tensor, void * data, size_t offset, size_t size) {
    quant_tensor_metal_t ctx = (quant_tensor_metal_t)backend->context;

    quant_tensor_metal_get_tensor_async(ctx, tensor, data, offset, size);
}

static bool quant_tensor_backend_metal_cpy_tensor_async(quant_tensor_backend_t backend_src, quant_tensor_backend_t backend_dst, const quant_tensor_tensor * src, quant_tensor_tensor * dst) {
    if (!quant_tensor_backend_is_metal(backend_src) || !quant_tensor_backend_is_metal(backend_dst)) {
        return false;
    }

    if (!quant_tensor_backend_buffer_is_metal(src->buffer) || !quant_tensor_backend_buffer_is_metal(dst->buffer)) {
        return false;
    }

    quant_tensor_metal_t ctx_src = (quant_tensor_metal_t)backend_src->context;
    quant_tensor_metal_t ctx_dst = (quant_tensor_metal_t)backend_dst->context;

    //quant_tensor_backend_buffer_t buf_src = src->view_src ? src->view_src->buffer : src->buffer;
    //quant_tensor_backend_buffer_t buf_dst = dst->view_src ? dst->view_src->buffer : dst->buffer;

    //quant_tensor_metal_buffer_t buf_ctx_src = (quant_tensor_metal_buffer_t)buf_src->context;
    //quant_tensor_metal_buffer_t buf_ctx_dst = (quant_tensor_metal_buffer_t)buf_dst->context;

    return quant_tensor_metal_cpy_tensor_async(ctx_src, ctx_dst, src, dst);
}

static enum quant_tensor_status quant_tensor_backend_metal_graph_compute(quant_tensor_backend_t backend, quant_tensor_cgraph * cgraph) {
    quant_tensor_metal_t ctx = (quant_tensor_metal_t)backend->context;

    return quant_tensor_metal_graph_compute(ctx, cgraph);
}

static void quant_tensor_backend_metal_event_record(quant_tensor_backend_t backend, quant_tensor_backend_event_t event) {
    quant_tensor_metal_t ctx = (quant_tensor_metal_t)backend->context;
    quant_tensor_metal_event_t ev = (quant_tensor_metal_event_t)event->context;

    quant_tensor_metal_event_record(ctx, ev);
}

static void quant_tensor_backend_metal_event_wait(quant_tensor_backend_t backend, quant_tensor_backend_event_t event) {
    quant_tensor_metal_t ctx = (quant_tensor_metal_t)backend->context;
    quant_tensor_metal_event_t ev = (quant_tensor_metal_event_t)event->context;

    quant_tensor_metal_event_wait(ctx, ev);
}

static void quant_tensor_backend_metal_graph_optimize(quant_tensor_backend_t backend, quant_tensor_cgraph * cgraph, quant_tensor_backend_graph_optimize_params * params) {
    QUANT_TENSOR_ASSERT(params && params->add_alloc_dep);

    // keep the MoE weighted-reduction inputs alive until the fused output so the
    // allocator cannot reuse them while the fused kernel is still reading them
    quant_tensor_metal_fusion_add_alloc_deps(params->user_data, params->add_alloc_dep, cgraph);

    quant_tensor_metal_t ctx = (quant_tensor_metal_t)backend->context;

    quant_tensor_metal_graph_optimize(ctx, cgraph);
}

static void quant_tensor_backend_metal_set_n_cb(quant_tensor_backend_t backend, int n_cb) {
    QUANT_TENSOR_ASSERT(quant_tensor_backend_is_metal(backend));

    quant_tensor_metal_t ctx = (quant_tensor_metal_t)backend->context;

    quant_tensor_metal_set_n_cb(ctx, n_cb);
}

static quant_tensor_backend_i quant_tensor_backend_metal_i = {
    /* .get_name                = */ quant_tensor_backend_metal_name,
    /* .free                    = */ quant_tensor_backend_metal_free,
    /* .set_tensor_async        = */ quant_tensor_backend_metal_set_tensor_async,
    /* .get_tensor_async        = */ quant_tensor_backend_metal_get_tensor_async,
    /* .set_tensor_2d_async     = */ NULL,
    /* .get_tensor_2d_async     = */ NULL,
    /* .cpy_tensor_async        = */ quant_tensor_backend_metal_cpy_tensor_async, // only needed for multi-GPU setups
    /* .synchronize             = */ quant_tensor_backend_metal_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ quant_tensor_backend_metal_graph_compute,
    /* .event_record            = */ quant_tensor_backend_metal_event_record,
    /* .event_wait              = */ quant_tensor_backend_metal_event_wait,
    /* .graph_optimize          = */ quant_tensor_backend_metal_graph_optimize,
};

static quant_tensor_guid_t quant_tensor_backend_metal_guid(void) {
    static quant_tensor_guid guid = { 0x81, 0xa1, 0x8b, 0x1e, 0x71, 0xec, 0x79, 0xed, 0x2b, 0x85, 0xdc, 0x8a, 0x61, 0x98, 0x30, 0xe6 };
    return &guid;
}

quant_tensor_backend_t quant_tensor_backend_metal_init(void) {
    quant_tensor_backend_dev_t dev = quant_tensor_backend_reg_dev_get(quant_tensor_backend_metal_reg(), 0);
    quant_tensor_metal_device_t ctx_dev = (quant_tensor_metal_device_t)dev->context;

    quant_tensor_metal_t ctx = quant_tensor_metal_init(ctx_dev);
    if (ctx == NULL) {
        QUANT_TENSOR_LOG_ERROR("%s: error: failed to allocate context\n", __func__);
        return NULL;
    }

    quant_tensor_backend_t backend = (quant_tensor_backend_t) malloc(sizeof(quant_tensor_backend));

    *backend = {
        /* .guid      = */ quant_tensor_backend_metal_guid(),
        /* .interface = */ quant_tensor_backend_metal_i,
        /* .device    = */ dev,
        /* .context   = */ ctx,
    };

    quant_tensor_backend_metal_set_n_cb(backend, 1);

    return backend;
}

bool quant_tensor_backend_is_metal(quant_tensor_backend_t backend) {
    return backend != NULL && quant_tensor_guid_matches(backend->guid, quant_tensor_backend_metal_guid());
}

void quant_tensor_backend_metal_set_abort_callback(quant_tensor_backend_t backend, quant_tensor_abort_callback abort_callback, void * user_data) {
    QUANT_TENSOR_ASSERT(quant_tensor_backend_is_metal(backend));

    quant_tensor_metal_t ctx = (quant_tensor_metal_t)backend->context;

    quant_tensor_metal_set_abort_callback(ctx, abort_callback, user_data);
}

bool quant_tensor_backend_metal_supports_family(quant_tensor_backend_t backend, int family) {
    QUANT_TENSOR_ASSERT(quant_tensor_backend_is_metal(backend));

    quant_tensor_metal_t ctx = (quant_tensor_metal_t)backend->context;

    return quant_tensor_metal_supports_family(ctx, family);
}

void quant_tensor_backend_metal_capture_next_compute(quant_tensor_backend_t backend) {
    QUANT_TENSOR_ASSERT(quant_tensor_backend_is_metal(backend));

    quant_tensor_metal_t ctx = (quant_tensor_metal_t)backend->context;

    quant_tensor_metal_capture_next_compute(ctx);
}

// backend device

static const char * quant_tensor_backend_metal_device_get_name(quant_tensor_backend_dev_t dev) {
    quant_tensor_metal_device_t ctx_dev = (quant_tensor_metal_device_t)dev->context;

    const quant_tensor_metal_device_props * props_dev = quant_tensor_metal_device_get_props(ctx_dev);

    return props_dev->name;
}

static const char * quant_tensor_backend_metal_device_get_description(quant_tensor_backend_dev_t dev) {
    quant_tensor_metal_device_t ctx_dev = (quant_tensor_metal_device_t)dev->context;

    return quant_tensor_metal_device_get_props(ctx_dev)->desc;
}

static void quant_tensor_backend_metal_device_get_memory(quant_tensor_backend_dev_t dev, size_t * free, size_t * total) {
    quant_tensor_metal_device_t ctx_dev = (quant_tensor_metal_device_t)dev->context;

    quant_tensor_metal_device_get_memory(ctx_dev, free, total);
}

static enum quant_tensor_backend_dev_type quant_tensor_backend_metal_device_get_type(quant_tensor_backend_dev_t dev) {
    return QUANT_TENSOR_BACKEND_DEVICE_TYPE_GPU;

    QUANT_TENSOR_UNUSED(dev);
}

static void quant_tensor_backend_metal_device_get_props(quant_tensor_backend_dev_t dev, quant_tensor_backend_dev_props * props) {
    props->name        = quant_tensor_backend_metal_device_get_name(dev);
    props->description = quant_tensor_backend_metal_device_get_description(dev);
    props->type        = quant_tensor_backend_metal_device_get_type(dev);

    quant_tensor_backend_metal_device_get_memory(dev, &props->memory_free, &props->memory_total);

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ true,
        /* .events                = */ true,
        /* .mmap_support          = */ true,
        /* .fast_async_host_input = */ false,
    };
}

static quant_tensor_backend_t quant_tensor_backend_metal_device_init_backend(quant_tensor_backend_dev_t dev, const char * params) {
    quant_tensor_metal_device_t ctx_dev = (quant_tensor_metal_device_t)dev->context;

    quant_tensor_metal_t ctx = quant_tensor_metal_init(ctx_dev);
    if (ctx == NULL) {
        QUANT_TENSOR_LOG_ERROR("%s: error: failed to allocate context\n", __func__);
        return NULL;
    }

    quant_tensor_backend_t backend = (quant_tensor_backend_t) malloc(sizeof(quant_tensor_backend));

    *backend = {
        /* .guid      = */ quant_tensor_backend_metal_guid(),
        /* .interface = */ quant_tensor_backend_metal_i,
        /* .device    = */ dev,
        /* .context   = */ ctx,
    };

    quant_tensor_backend_metal_set_n_cb(backend, 1);

    return backend;

    QUANT_TENSOR_UNUSED(params);
}

static quant_tensor_backend_buffer_type_t quant_tensor_backend_metal_device_get_buffer_type(quant_tensor_backend_dev_t dev) {
    quant_tensor_metal_device_t ctx_dev = (quant_tensor_metal_device_t)dev->context;

    const quant_tensor_metal_device_props * props_dev = quant_tensor_metal_device_get_props(ctx_dev);

    return props_dev->use_shared_buffers ? quant_tensor_backend_metal_buffer_type_shared(props_dev->device) : quant_tensor_backend_metal_buffer_type_private(props_dev->device);
}

static quant_tensor_backend_buffer_t quant_tensor_backend_metal_device_buffer_mapped(quant_tensor_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size) {
    quant_tensor_metal_device_t ctx_dev = (quant_tensor_metal_device_t)dev->context;

    quant_tensor_metal_buffer_t res = quant_tensor_metal_buffer_map(ctx_dev, ptr, size, max_tensor_size);

    const quant_tensor_metal_device_props * props_dev = quant_tensor_metal_device_get_props(ctx_dev);

    return quant_tensor_backend_buffer_init(quant_tensor_backend_metal_buffer_type_mapped(props_dev->device), quant_tensor_backend_metal_buffer_shared_i, res, size);
}

static bool quant_tensor_backend_metal_device_supports_op(quant_tensor_backend_dev_t dev, const quant_tensor_tensor * op) {
    quant_tensor_metal_device_t ctx_dev = (quant_tensor_metal_device_t)dev->context;

    return quant_tensor_metal_device_supports_op(ctx_dev, op);
}

static bool quant_tensor_backend_metal_device_supports_buft(quant_tensor_backend_dev_t dev, quant_tensor_backend_buffer_type_t buft) {
    return
        buft->device == dev && (
        buft->iface.get_name == quant_tensor_backend_metal_buffer_type_shared_get_name ||
        buft->iface.get_name == quant_tensor_backend_metal_buffer_type_private_get_name ||
        buft->iface.get_name == quant_tensor_backend_metal_buffer_type_mapped_get_name);

    QUANT_TENSOR_UNUSED(dev);
}

static int64_t get_op_batch_size(const quant_tensor_tensor * op) {
    switch (op->op) {
        case QUANT_TENSOR_OP_MUL_MAT:
            return op->ne[1];
        case QUANT_TENSOR_OP_MUL_MAT_ID:
            return op->ne[2];
        default:
            return quant_tensor_nrows(op);
    }
}

static bool quant_tensor_backend_metal_device_offload_op(quant_tensor_backend_dev_t dev, const quant_tensor_tensor * op) {
    quant_tensor_metal_device_t ctx_dev = (quant_tensor_metal_device_t)dev->context;

    return (op->op == QUANT_TENSOR_OP_MUL_MAT ||
            op->op == QUANT_TENSOR_OP_MUL_MAT_ID) &&
            get_op_batch_size(op) >= quant_tensor_metal_device_get_props(ctx_dev)->op_offload_min_batch_size;
}

static quant_tensor_backend_event_t quant_tensor_backend_metal_device_event_new(quant_tensor_backend_dev_t dev) {
    quant_tensor_metal_device_t ctx_dev = (quant_tensor_metal_device_t)dev->context;

    quant_tensor_metal_event_t event = quant_tensor_metal_device_event_init(ctx_dev);
    QUANT_TENSOR_ASSERT(event);

    quant_tensor_backend_event_t ev = new quant_tensor_backend_event {
        /* .device  = */ dev,
        /* .context = */ event,
    };

    return ev;
}

static void quant_tensor_backend_metal_device_event_free(quant_tensor_backend_dev_t dev, quant_tensor_backend_event_t event) {
    quant_tensor_metal_device_t ctx_dev = (quant_tensor_metal_device_t)dev->context;

    quant_tensor_metal_event_t ev = (quant_tensor_metal_event_t)event->context;

    quant_tensor_metal_device_event_free(ctx_dev, ev);

    delete event;
}

static void quant_tensor_backend_metal_device_event_synchronize(quant_tensor_backend_dev_t dev, quant_tensor_backend_event_t event) {
    quant_tensor_metal_device_t ctx_dev = (quant_tensor_metal_device_t)dev->context;

    quant_tensor_metal_event_t evt = (quant_tensor_metal_event_t)event->context;

    quant_tensor_metal_device_event_synchronize(ctx_dev, evt);
}

static quant_tensor_backend_device_i quant_tensor_backend_metal_device_i = {
    /* .get_name             = */ quant_tensor_backend_metal_device_get_name,
    /* .get_description      = */ quant_tensor_backend_metal_device_get_description,
    /* .get_memory           = */ quant_tensor_backend_metal_device_get_memory,
    /* .get_type             = */ quant_tensor_backend_metal_device_get_type,
    /* .get_props            = */ quant_tensor_backend_metal_device_get_props,
    /* .init_backend         = */ quant_tensor_backend_metal_device_init_backend,
    /* .get_buffer_type      = */ quant_tensor_backend_metal_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ quant_tensor_backend_metal_device_buffer_mapped,
    /* .supports_op          = */ quant_tensor_backend_metal_device_supports_op,
    /* .supports_buft        = */ quant_tensor_backend_metal_device_supports_buft,
    /* .offload_op           = */ quant_tensor_backend_metal_device_offload_op,
    /* .event_new            = */ quant_tensor_backend_metal_device_event_new,
    /* .event_free           = */ quant_tensor_backend_metal_device_event_free,
    /* .event_synchronize    = */ quant_tensor_backend_metal_device_event_synchronize,
};

// backend registry

struct quant_tensor_backend_metal_reg {
    std::vector<quant_tensor_backend_dev_t> devices;
};

typedef struct quant_tensor_backend_metal_reg * quant_tensor_backend_metal_reg_t;

static quant_tensor_backend_metal_reg_t quant_tensor_backend_metal_reg_init(void) {
    quant_tensor_backend_metal_reg_t ctx = new struct quant_tensor_backend_metal_reg;

    return ctx;
}

static void quant_tensor_backend_metal_reg_free(quant_tensor_backend_metal_reg_t ctx) {
    delete ctx;
}

struct quant_tensor_backend_metal_reg_deleter {
    void operator()(quant_tensor_backend_metal_reg_t ctx) {
        quant_tensor_backend_metal_reg_free(ctx);
    }
};

typedef std::unique_ptr<struct quant_tensor_backend_metal_reg, quant_tensor_backend_metal_reg_deleter> quant_tensor_backend_metal_reg_ptr;

static const char * quant_tensor_backend_metal_reg_get_name(quant_tensor_backend_reg_t reg) {
    return QUANT_TENSOR_METAL_NAME;

    QUANT_TENSOR_UNUSED(reg);
}

static size_t quant_tensor_backend_metal_reg_device_count(quant_tensor_backend_reg_t reg) {
    quant_tensor_backend_metal_reg_t ctx = (quant_tensor_backend_metal_reg_t)reg->context;
    return ctx->devices.size();
}

static quant_tensor_backend_dev_t quant_tensor_backend_metal_reg_device_get(quant_tensor_backend_reg_t reg, size_t index) {
    quant_tensor_backend_metal_reg_t ctx = (quant_tensor_backend_metal_reg_t)reg->context;
    QUANT_TENSOR_ASSERT(index < ctx->devices.size());
    return ctx->devices[index];
}

static quant_tensor_backend_feature g_quant_tensor_backend_metal_features[] = {
#if defined(QUANT_TENSOR_METAL_EMBED_LIBRARY)
    { "EMBED_LIBRARY", "1" },
#endif
    { NULL, NULL },
};

static quant_tensor_backend_feature * quant_tensor_backend_metal_get_features(quant_tensor_backend_reg_t reg) {
    return g_quant_tensor_backend_metal_features;

    QUANT_TENSOR_UNUSED(reg);
}

// test/tune-only override for the FA vec (Q, NE) selection, reached via proc_address.
static void quant_tensor_backend_metal_tuning_set_fa_vec_override(int Q, int NE) {
    quant_tensor_metal_tuning::fa_vec_set_override({ (int8_t) Q, (int8_t) NE });
}

static void quant_tensor_backend_metal_tuning_clear_fa_vec_override(void) {
    quant_tensor_metal_tuning::fa_vec_clear_override();
}

static int quant_tensor_backend_metal_tuning_fa_vec_ne11_bucket(int64_t ne11) {
    return quant_tensor_metal_tuning::fa_vec_ne11_bucket(ne11);
}

static int quant_tensor_backend_metal_tuning_fa_vec_ne01_bucket(int64_t ne01) {
    return quant_tensor_metal_tuning::fa_vec_ne01_bucket(ne01);
}

static int quant_tensor_backend_metal_tuning_fa_vec_baseline_ne(int dk, int dv) {
    return quant_tensor_metal_tuning::fa_vec_baseline_ne(dk, dv);
}

static const char * quant_tensor_backend_metal_tuning_device_token(quant_tensor_backend_dev_t dev) {
    quant_tensor_metal_device_t ctx_dev = (quant_tensor_metal_device_t)dev->context;

    return quant_tensor_metal_device_id_token(quant_tensor_metal_device_get_props(ctx_dev)->device_id);
}

// generic fusion debugging API (ad-hoc proc-address mechanism): the test resolves the device
// fusion context once and passes that opaque handle to the rest of the functions
typedef void * quant_tensor_backend_fusion_t;

static quant_tensor_backend_fusion_t quant_tensor_backend_metal_fusion_get(quant_tensor_backend_dev_t dev) {
    return quant_tensor_metal_device_get_fusion_info((quant_tensor_metal_device_t)dev->context);
}

static void quant_tensor_backend_metal_fusion_stats_init(quant_tensor_backend_fusion_t finfo) {
    quant_tensor_metal_fusion_info_stats_init((struct quant_tensor_metal_fusion_info *) finfo);
}

static void quant_tensor_backend_metal_fusion_stats_reset(quant_tensor_backend_fusion_t finfo) {
    quant_tensor_metal_fusion_info_stats_reset((struct quant_tensor_metal_fusion_info *) finfo);
}

static int quant_tensor_backend_metal_fusion_stats_get(quant_tensor_backend_fusion_t finfo, const char ** labels, uint64_t * counts, int n) {
    return quant_tensor_metal_fusion_info_stats_get((struct quant_tensor_metal_fusion_info *) finfo, labels, counts, n);
}

static void quant_tensor_backend_metal_fusion_set_enabled(quant_tensor_backend_fusion_t finfo, bool enabled) {
    quant_tensor_metal_fusion_info_set_enabled((struct quant_tensor_metal_fusion_info *) finfo, enabled);
}

static void * quant_tensor_backend_metal_get_proc_address(quant_tensor_backend_reg_t reg, const char * name) {
    if (strcmp(name, "quant_tensor_backend_get_features") == 0) {
        return (void *)quant_tensor_backend_metal_get_features;
    }
    if (strcmp(name, "quant_tensor_backend_metal_tuning_set_fa_vec_override") == 0) {
        return (void *)quant_tensor_backend_metal_tuning_set_fa_vec_override;
    }
    if (strcmp(name, "quant_tensor_backend_metal_tuning_clear_fa_vec_override") == 0) {
        return (void *)quant_tensor_backend_metal_tuning_clear_fa_vec_override;
    }
    if (strcmp(name, "quant_tensor_backend_metal_tuning_fa_vec_ne11_bucket") == 0) {
        return (void *)quant_tensor_backend_metal_tuning_fa_vec_ne11_bucket;
    }
    if (strcmp(name, "quant_tensor_backend_metal_tuning_fa_vec_ne01_bucket") == 0) {
        return (void *)quant_tensor_backend_metal_tuning_fa_vec_ne01_bucket;
    }
    if (strcmp(name, "quant_tensor_backend_metal_tuning_fa_vec_baseline_ne") == 0) {
        return (void *)quant_tensor_backend_metal_tuning_fa_vec_baseline_ne;
    }
    if (strcmp(name, "quant_tensor_backend_metal_tuning_device_token") == 0) {
        return (void *)quant_tensor_backend_metal_tuning_device_token;
    }
    // generic fusion debugging API (ad-hoc proc-address mechanism, not part of the official
    // quant_tensor backend interface yet; a backend that adopts it exports these exact names)
    if (strcmp(name, "quant_tensor_backend_fusion_get") == 0) {
        return (void *)quant_tensor_backend_metal_fusion_get;
    }
    if (strcmp(name, "quant_tensor_backend_fusion_stats_init") == 0) {
        return (void *)quant_tensor_backend_metal_fusion_stats_init;
    }
    if (strcmp(name, "quant_tensor_backend_fusion_stats_reset") == 0) {
        return (void *)quant_tensor_backend_metal_fusion_stats_reset;
    }
    if (strcmp(name, "quant_tensor_backend_fusion_stats_get") == 0) {
        return (void *)quant_tensor_backend_metal_fusion_stats_get;
    }
    if (strcmp(name, "quant_tensor_backend_fusion_set_enabled") == 0) {
        return (void *)quant_tensor_backend_metal_fusion_set_enabled;
    }

    return NULL;

    QUANT_TENSOR_UNUSED(reg);
}

static quant_tensor_backend_reg_i quant_tensor_backend_metal_reg_i = {
    /* .get_name         = */ quant_tensor_backend_metal_reg_get_name,
    /* .get_device_count = */ quant_tensor_backend_metal_reg_device_count,
    /* .get_device       = */ quant_tensor_backend_metal_reg_device_get,
    /* .get_proc_address = */ quant_tensor_backend_metal_get_proc_address,
};

static quant_tensor_backend_dev_t quant_tensor_backend_metal_device_init(quant_tensor_backend_reg_t reg, int device) {
    return new quant_tensor_backend_device {
        /* .iface   = */ quant_tensor_backend_metal_device_i,
        /* .reg     = */ reg,
        /* .context = */ quant_tensor_metal_device_get(device, g_devices),
    };
}

static void quant_tensor_backend_metal_device_free(quant_tensor_backend_dev_t dev) {
    delete dev;
}

struct quant_tensor_backend_device_deleter {
    void operator()(quant_tensor_backend_dev_t ctx) {
        quant_tensor_backend_metal_device_free(ctx);
    }
};

typedef std::unique_ptr<quant_tensor_backend_device, quant_tensor_backend_device_deleter> quant_tensor_backend_device_ptr;

quant_tensor_backend_reg_t quant_tensor_backend_metal_reg(void) {
    static quant_tensor_backend_reg reg;
    static bool initialized = false;

    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);

        const char * env = getenv("QUANT_TENSOR_METAL_DEVICES");
        if (env) {
            g_devices = atoi(env);
        }

        static std::vector<quant_tensor_backend_device_ptr> devs;

        if (!initialized) {
            // workaround macOS limitation (kIOGPUCommandBufferCallbackErrorImpactingInteractivity) until proper fix becomes possible
            // ref: https://github.com/quant-tensor-org/llama.cpp/issues/20141#issuecomment-4272947703
            setenv("AGX_RELAX_CDM_CTXSTORE_TIMEOUT", "1", true);

            static quant_tensor_backend_metal_reg_ptr reg_ctx(quant_tensor_backend_metal_reg_init());

            for (int i = 0; i < g_devices; ++i) {
                auto * dev = quant_tensor_backend_metal_device_init(&reg, i);
                devs.emplace_back(dev);

                reg_ctx->devices.push_back(dev);
            }

            reg = {
                /* .api_version = */ QUANT_TENSOR_BACKEND_API_VERSION,
                /* .iface       = */ quant_tensor_backend_metal_reg_i,
                /* .context     = */ reg_ctx.get(),
            };
        }

        initialized = true;
    }

    return &reg;
}

QUANT_TENSOR_BACKEND_DL_IMPL(quant_tensor_backend_metal_reg)
