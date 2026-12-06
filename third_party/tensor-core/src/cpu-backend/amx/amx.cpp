#include "amx.h"
#include "common.h"
#include "mmq.h"
#include "quant_tensor_backend_impl.h"
#include "quant_tensor_backend.h"
#include "quant_tensor_impl.h"
#include "quant_tensor_cpu.h"
#include "traits.h"

#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include <cstdlib>
#include <cstring>
#include <memory>

#if defined(__AMX_INT8__) && defined(__AVX512VNNI__)

// AMX type_trais
namespace quant_tensor::cpu::amx {
class tensor_traits : public quant_tensor::cpu::tensor_traits {
    bool work_size(int /* n_threads */, const struct quant_tensor_tensor * op, size_t & size) override {
        size = quant_tensor_backend_amx_desired_wsize(op);
        return true;
    }

    bool compute_forward(struct quant_tensor_compute_params * params, struct quant_tensor_tensor * op) override {
        if (op->op == QUANT_TENSOR_OP_MUL_MAT) {
            quant_tensor_backend_amx_mul_mat(params, op);
            return true;
        }
        return false;
    }
};

static quant_tensor::cpu::tensor_traits * get_tensor_traits(quant_tensor_backend_buffer_t, struct quant_tensor_tensor *) {
    static tensor_traits traits;
    return &traits;
}
}  // namespace quant_tensor::cpu::amx

// AMX buffer interface
static void quant_tensor_backend_amx_buffer_free_buffer(quant_tensor_backend_buffer_t buffer) {
    free(buffer->context);
}

static void * quant_tensor_backend_amx_buffer_get_base(quant_tensor_backend_buffer_t buffer) {
    return (void *) (buffer->context);
}

static enum quant_tensor_status quant_tensor_backend_amx_buffer_init_tensor(quant_tensor_backend_buffer_t buffer, struct quant_tensor_tensor * tensor) {
    tensor->extra = (void *) quant_tensor::cpu::amx::get_tensor_traits(buffer, tensor);

    QUANT_TENSOR_UNUSED(buffer);
    return QUANT_TENSOR_STATUS_SUCCESS;
}

static void quant_tensor_backend_amx_buffer_memset_tensor(quant_tensor_backend_buffer_t buffer, struct quant_tensor_tensor * tensor,
                                                  uint8_t value, size_t offset, size_t size) {
    memset((char *) tensor->data + offset, value, size);

    QUANT_TENSOR_UNUSED(buffer);
}

static void quant_tensor_backend_amx_buffer_set_tensor(quant_tensor_backend_buffer_t buffer, struct quant_tensor_tensor * tensor,
                                               const void * data, size_t offset, size_t size) {
    if (qtype_has_amx_kernels(tensor->type)) {
        QUANT_TENSOR_LOG_DEBUG("%s: amx repack tensor %s of type %s\n", __func__, tensor->name, quant_tensor_type_name(tensor->type));
        quant_tensor_backend_amx_convert_weight(tensor, data, offset, size);
    } else {
        memcpy((char *) tensor->data + offset, data, size);
    }

    QUANT_TENSOR_UNUSED(buffer);
}

/*
// need to figure what we need to do with buffer->extra.
static void quant_tensor_backend_amx_buffer_get_tensor(quant_tensor_backend_buffer_t buffer, const struct quant_tensor_tensor * tensor, void * data, size_t offset, size_t size) {
    QUANT_TENSOR_ASSERT(!qtype_has_amx_kernels(tensor->type));
    memcpy(data, (const char *)tensor->data + offset, size);

    QUANT_TENSOR_UNUSED(buffer);
}

static bool quant_tensor_backend_amx_buffer_cpy_tensor(quant_tensor_backend_buffer_t buffer, const struct quant_tensor_tensor * src, struct quant_tensor_tensor * dst) {
    if (quant_tensor_backend_buffer_is_host(src->buffer)) {
        if (qtype_has_amx_kernels(src->type)) {
            quant_tensor_backend_amx_convert_weight(dst, src->data, 0, quant_tensor_nbytes(dst));
        } else {
            memcpy(dst->data, src->data, quant_tensor_nbytes(src));
        }
        return true;
    }
    return false;

    QUANT_TENSOR_UNUSED(buffer);
}
*/

static void quant_tensor_backend_amx_buffer_clear(quant_tensor_backend_buffer_t buffer, uint8_t value) {
    memset(buffer->context, value, buffer->size);
}

static quant_tensor_backend_buffer_i quant_tensor_backend_amx_buffer_interface = {
    /* .free_buffer     = */ quant_tensor_backend_amx_buffer_free_buffer,
    /* .get_base        = */ quant_tensor_backend_amx_buffer_get_base,
    /* .init_tensor     = */ quant_tensor_backend_amx_buffer_init_tensor,
    /* .memset_tensor   = */ quant_tensor_backend_amx_buffer_memset_tensor,
    /* .set_tensor      = */ quant_tensor_backend_amx_buffer_set_tensor,
    /* .get_tensor      = */ nullptr,
    /* .set_tensor_2d   = */ nullptr,
    /* .get_tensor_2d   = */ nullptr,
    /* .cpy_tensor      = */ nullptr,
    /* .clear           = */ quant_tensor_backend_amx_buffer_clear,
    /* .reset           = */ nullptr,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

static const char * quant_tensor_backend_amx_buffer_type_get_name(quant_tensor_backend_buffer_type_t buft) {
    return "AMX";

    QUANT_TENSOR_UNUSED(buft);
}

static quant_tensor_backend_buffer_t quant_tensor_backend_amx_buffer_type_alloc_buffer(quant_tensor_backend_buffer_type_t buft, size_t size) {
    void * data = quant_tensor_aligned_malloc(size);
    if (data == NULL) {
        fprintf(stderr, "%s: failed to allocate buffer of size %zu\n", __func__, size);
        return NULL;
    }

    return quant_tensor_backend_buffer_init(buft, quant_tensor_backend_amx_buffer_interface, data, size);
}

static size_t quant_tensor_backend_amx_buffer_type_get_alignment(quant_tensor_backend_buffer_type_t buft) {
    return TENSOR_ALIGNMENT;

    QUANT_TENSOR_UNUSED(buft);
}

namespace quant_tensor::cpu::amx {
class extra_buffer_type : quant_tensor::cpu::extra_buffer_type {
    bool supports_op(quant_tensor_backend_dev_t, const struct quant_tensor_tensor * op) override {
        if (op->op != QUANT_TENSOR_OP_MUL_MAT) {
            return false;
        }
        auto * src0 = op->src[0];
        auto * src1 = op->src[1];

        if (!quant_tensor_is_contiguous(src0) || !quant_tensor_is_contiguous(src1)) {
            return false;
        }
        if (!src0->buffer || src0->buffer->buft != quant_tensor_backend_amx_buffer_type()) {
            return false;
        }
        if (src1->buffer && !quant_tensor_backend_buft_is_host(src1->buffer->buft)) {
            return false;
        }
        if (op->ne[0] % (TILE_N * 2)) {
            return false;
        }
        int alignment;
        switch (src0->type) {
            case QUANT_TENSOR_TYPE_Q4_0:
            case QUANT_TENSOR_TYPE_Q4_1:
            case QUANT_TENSOR_TYPE_Q8_0:
                alignment = TILE_K;
                break;
            case QUANT_TENSOR_TYPE_Q4_K:
            case QUANT_TENSOR_TYPE_Q5_K:
            case QUANT_TENSOR_TYPE_Q6_K:
            case QUANT_TENSOR_TYPE_IQ4_XS:
                alignment = 256; // QK_K
                break;
            case QUANT_TENSOR_TYPE_F16:
                alignment = 16;
                break;
            default:
                return false;
        }
        if (src0->ne[0] % alignment) {
            return false;
        }
        if (src1->type != QUANT_TENSOR_TYPE_F32) {
            return false;
        }
        return true;
    }

    quant_tensor::cpu::tensor_traits * get_tensor_traits(const struct quant_tensor_tensor * op) override {
        if (op->op == QUANT_TENSOR_OP_MUL_MAT && op->src[0]->buffer &&
            op->src[0]->buffer->buft == quant_tensor_backend_amx_buffer_type()) {
            return (quant_tensor::cpu::tensor_traits *) op->src[0]->extra;
        }

        return nullptr;
    }
};
}  // namespace quant_tensor::cpu::amx

static size_t quant_tensor_backend_amx_buffer_type_get_alloc_size(quant_tensor_backend_buffer_type_t buft, const quant_tensor_tensor * tensor) {
    return quant_tensor_backend_amx_get_alloc_size(tensor);

    QUANT_TENSOR_UNUSED(buft);
}

#define ARCH_GET_XCOMP_PERM     0x1022
#define ARCH_REQ_XCOMP_PERM     0x1023
#define XFEATURE_XTILECFG       17
#define XFEATURE_XTILEDATA      18

static bool quant_tensor_amx_init() {
#if defined(__linux__)
    if (syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA)) {
        fprintf(stderr, "AMX is not ready to be used!\n");
        return false;
    }
    return true;
#elif defined(_WIN32)
    return true;
#else
    return false;
#endif
}

quant_tensor_backend_buffer_type_t quant_tensor_backend_amx_buffer_type() {
    static struct quant_tensor_backend_buffer_type quant_tensor_backend_buffer_type_amx = {
        /* .iface = */ {
                        /* .get_name            = */ quant_tensor_backend_amx_buffer_type_get_name,
                        /* .alloc_buffer        = */ quant_tensor_backend_amx_buffer_type_alloc_buffer,
                        /* .alloc_buffer_n      = */ nullptr,
                        /* .get_alignment       = */ quant_tensor_backend_amx_buffer_type_get_alignment,
                        /* .get_max_size        = */ nullptr,  // defaults to SIZE_MAX
                        /* .get_alloc_size      = */ quant_tensor_backend_amx_buffer_type_get_alloc_size,
                        /* .get_alloc_size_n    = */ NULL,
                        /* .is_host             = */ nullptr,
                        },
        /* .device  = */ quant_tensor_backend_reg_dev_get(quant_tensor_backend_cpu_reg(), 0),
        /* .context = */ new quant_tensor::cpu::amx::extra_buffer_type(),
    };

    if (!quant_tensor_amx_init()) {
        return nullptr;
    }

    return &quant_tensor_backend_buffer_type_amx;
}

#endif  // defined(__AMX_INT8__) && defined(__AVX512VNNI__)
