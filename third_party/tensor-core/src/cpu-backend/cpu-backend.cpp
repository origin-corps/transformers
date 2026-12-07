// Fusion change (upstream src/cpu-backend/cpu-backend.cpp @ 4b326040f9303c302abf1ab9703261be2286b167): SGEMM feature probe/name follow Fusion rename (quant_tensor_cpu_has_sgemm).
#include "quant_tensor_backend.h"
#include "quant_tensor_backend_impl.h"
#include "quant_tensor_cpu.h"
#include "repack.h"
#include "traits.h"
#include "quant_tensor_impl.h"
#include "amx/amx.h"

#include <cctype>
#include <string>
#include <vector>

#ifdef QUANT_TENSOR_USE_CPU_HBM
#    include "hbm.h"
#endif

#ifdef QUANT_TENSOR_USE_CPU_KLEIDIAI
#    include "kleidiai/kleidiai.h"
#endif

#ifdef QUANT_TENSOR_USE_CPU_RISCV64_SPACEMIT
#    include "spacemit/ime.h"
#endif

#if defined(_WIN32)
#    define WIN32_LEAN_AND_MEAN
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <unistd.h>
#endif

#if defined(__APPLE__)
#    include <sys/sysctl.h>
#    include <sys/types.h>
#endif

// quant-tensor-backend interface

std::vector<quant_tensor_backend_buffer_type_t> & quant_tensor_backend_cpu_get_extra_buffer_types() {
    static std::vector<quant_tensor_backend_buffer_type_t> bufts = []() {
        std::vector<quant_tensor_backend_buffer_type_t> bufts;

#if defined(__AMX_INT8__) && defined(__AVX512VNNI__)
        if (quant_tensor_backend_amx_buffer_type()) {
            bufts.push_back(quant_tensor_backend_amx_buffer_type());
        }
#endif

#ifdef QUANT_TENSOR_USE_CPU_RISCV64_SPACEMIT
        if (quant_tensor_backend_cpu_riscv64_spacemit_buffer_type()) {
            bufts.push_back(quant_tensor_backend_cpu_riscv64_spacemit_buffer_type());
        }
#endif

#ifdef QUANT_TENSOR_USE_CPU_KLEIDIAI
        if (quant_tensor_backend_cpu_kleidiai_buffer_type()) {
            bufts.push_back(quant_tensor_backend_cpu_kleidiai_buffer_type());
        }
#endif

#ifdef QUANT_TENSOR_USE_CPU_REPACK
        if (quant_tensor_backend_cpu_repack_buffer_type()) {
            bufts.push_back(quant_tensor_backend_cpu_repack_buffer_type());
        }
#endif

        return bufts;
    }();

    return bufts;
}

static quant_tensor_backend_buffer_type_t * quant_tensor_backend_cpu_device_get_extra_buffers_type(quant_tensor_backend_dev_t device) {
    static std::vector<quant_tensor_backend_buffer_type_t> extra_bufts = [] {
        std::vector<quant_tensor_backend_buffer_type_t> bufts = quant_tensor_backend_cpu_get_extra_buffer_types();
        bufts.push_back(nullptr);
        return bufts;
    }();

    return extra_bufts.data();

    QUANT_TENSOR_UNUSED(device);
}

static bool quant_tensor_backend_cpu_is_extra_buffer_type(quant_tensor_backend_buffer_type_t buft) {
    for (auto * extra : quant_tensor_backend_cpu_get_extra_buffer_types()) {
        if (extra == buft) {
            return true;
        }
    }
    return false;
}

// CPU backend - backend (stream)

struct quant_tensor_backend_cpu_context {
    int                 n_threads;
    quant_tensor_threadpool_t   threadpool;

    uint8_t *           work_data;
    size_t              work_size;

    quant_tensor_abort_callback abort_callback;
    void *              abort_callback_data;

    bool                use_ref;  // use reference implementation
};

static const char * quant_tensor_backend_cpu_get_name(quant_tensor_backend_t backend) {
    return "CPU";

    QUANT_TENSOR_UNUSED(backend);
}

static void quant_tensor_backend_cpu_free(quant_tensor_backend_t backend) {
    struct quant_tensor_backend_cpu_context * cpu_ctx = (struct quant_tensor_backend_cpu_context *)backend->context;
    delete[] cpu_ctx->work_data;
    delete cpu_ctx;
    delete backend;
}

struct quant_tensor_backend_plan_cpu {
    struct quant_tensor_cplan cplan;
    struct quant_tensor_cgraph cgraph;
};

static quant_tensor_backend_graph_plan_t quant_tensor_backend_cpu_graph_plan_create(quant_tensor_backend_t backend, const struct quant_tensor_cgraph * cgraph) {
    struct quant_tensor_backend_cpu_context * cpu_ctx = (struct quant_tensor_backend_cpu_context *)backend->context;

    struct quant_tensor_backend_plan_cpu * cpu_plan = new quant_tensor_backend_plan_cpu;

    cpu_plan->cplan = quant_tensor_graph_plan(cgraph, cpu_ctx->n_threads, cpu_ctx->threadpool);
    cpu_plan->cgraph = *cgraph; // QT-TRACKED: deep copy

    if (cpu_plan->cplan.work_size > 0) {
        cpu_plan->cplan.work_data = new uint8_t[cpu_plan->cplan.work_size];
        if (cpu_plan->cplan.work_data == NULL) {
            delete cpu_plan;
            return NULL;
        }
    }

    cpu_plan->cplan.abort_callback      = cpu_ctx->abort_callback;
    cpu_plan->cplan.abort_callback_data = cpu_ctx->abort_callback_data;
    cpu_plan->cplan.use_ref             = cpu_ctx->use_ref;

    return cpu_plan;
}

static void quant_tensor_backend_cpu_graph_plan_free(quant_tensor_backend_t backend, quant_tensor_backend_graph_plan_t plan) {
    struct quant_tensor_backend_plan_cpu * cpu_plan = (struct quant_tensor_backend_plan_cpu *)plan;

    delete[] cpu_plan->cplan.work_data;
    delete cpu_plan;

    QUANT_TENSOR_UNUSED(backend);
}

static enum quant_tensor_status quant_tensor_backend_cpu_graph_plan_compute(quant_tensor_backend_t backend, quant_tensor_backend_graph_plan_t plan) {
    struct quant_tensor_backend_plan_cpu * cpu_plan = (struct quant_tensor_backend_plan_cpu *)plan;

    return quant_tensor_graph_compute(&cpu_plan->cgraph, &cpu_plan->cplan);

    QUANT_TENSOR_UNUSED(backend);
}

static enum quant_tensor_status quant_tensor_backend_cpu_graph_compute(quant_tensor_backend_t backend, struct quant_tensor_cgraph * cgraph) {
    struct quant_tensor_backend_cpu_context * cpu_ctx = (struct quant_tensor_backend_cpu_context *)backend->context;

    struct quant_tensor_cplan cplan = quant_tensor_graph_plan(cgraph, cpu_ctx->n_threads, cpu_ctx->threadpool);

    if (cpu_ctx->work_size < cplan.work_size) {
        delete[] cpu_ctx->work_data;
        cpu_ctx->work_data = new uint8_t[cplan.work_size];
        if (cpu_ctx->work_data == NULL) {
            cpu_ctx->work_size = 0;
            return QUANT_TENSOR_STATUS_ALLOC_FAILED;
        }
        cpu_ctx->work_size = cplan.work_size;
    }
    cplan.work_data = (uint8_t *)cpu_ctx->work_data;

    cplan.abort_callback      = cpu_ctx->abort_callback;
    cplan.abort_callback_data = cpu_ctx->abort_callback_data;
    cplan.use_ref             = cpu_ctx->use_ref;

    return quant_tensor_graph_compute(cgraph, &cplan);
}

static const struct quant_tensor_backend_i quant_tensor_backend_cpu_i = {
    /* .get_name                = */ quant_tensor_backend_cpu_get_name,
    /* .free                    = */ quant_tensor_backend_cpu_free,
    /* .set_tensor_async        = */ NULL,
    /* .get_tensor_async        = */ NULL,
    /* .set_tensor_2d_async     = */ NULL,
    /* .get_tensor_2d_async     = */ NULL,
    /* .cpy_tensor_async        = */ NULL,
    /* .synchronize             = */ NULL,
    /* .graph_plan_create       = */ quant_tensor_backend_cpu_graph_plan_create,
    /* .graph_plan_free         = */ quant_tensor_backend_cpu_graph_plan_free,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ quant_tensor_backend_cpu_graph_plan_compute,
    /* .graph_compute           = */ quant_tensor_backend_cpu_graph_compute,
    /* .event_record            = */ NULL,
    /* .event_wait              = */ NULL,
    /* .graph_optimize          = */ NULL,
};

static quant_tensor_guid_t quant_tensor_backend_cpu_guid(void) {
    static quant_tensor_guid guid = { 0xaa, 0x67, 0xc7, 0x43, 0x96, 0xe6, 0xa3, 0x8a, 0xe3, 0xaf, 0xea, 0x92, 0x36, 0xbc, 0xfc, 0x89 };
    return &guid;
}

quant_tensor_backend_t quant_tensor_backend_cpu_init(void) {
    // initialize CPU backend now to avoid slowing the first graph computation
    quant_tensor_cpu_init();

    struct quant_tensor_backend_cpu_context * ctx = new quant_tensor_backend_cpu_context;
    if (ctx == NULL) {
        return NULL;
    }

    ctx->n_threads           = QUANT_TENSOR_DEFAULT_N_THREADS;
    ctx->threadpool          = NULL;
    ctx->work_data           = NULL;
    ctx->work_size           = 0;
    ctx->abort_callback      = NULL;
    ctx->abort_callback_data = NULL;
    ctx->use_ref             = false;

    quant_tensor_backend_t cpu_backend = new quant_tensor_backend {
        /* .guid    = */ quant_tensor_backend_cpu_guid(),
        /* .iface   = */ quant_tensor_backend_cpu_i,
        /* .device  = */ quant_tensor_backend_reg_dev_get(quant_tensor_backend_cpu_reg(), 0),
        /* .context = */ ctx,
    };

    if (cpu_backend == NULL) {
        delete ctx;
        return NULL;
    }

    return cpu_backend;
}

bool quant_tensor_backend_is_cpu(quant_tensor_backend_t backend) {
    return backend != NULL && quant_tensor_guid_matches(backend->guid, quant_tensor_backend_cpu_guid());
}

void quant_tensor_backend_cpu_set_n_threads(quant_tensor_backend_t backend_cpu, int n_threads) {
    QUANT_TENSOR_ASSERT(quant_tensor_backend_is_cpu(backend_cpu));

    struct quant_tensor_backend_cpu_context * ctx = (struct quant_tensor_backend_cpu_context *)backend_cpu->context;
    ctx->n_threads = n_threads;
}

void quant_tensor_backend_cpu_set_threadpool(quant_tensor_backend_t backend_cpu, quant_tensor_threadpool_t threadpool) {
    QUANT_TENSOR_ASSERT(quant_tensor_backend_is_cpu(backend_cpu));

    struct quant_tensor_backend_cpu_context * ctx = (struct quant_tensor_backend_cpu_context *)backend_cpu->context;

    if (ctx->threadpool && ctx->threadpool != threadpool) {
        // already had a different threadpool, pause/suspend it before switching
        quant_tensor_threadpool_pause(ctx->threadpool);
    }
    ctx->threadpool = threadpool;
}

void quant_tensor_backend_cpu_set_abort_callback(quant_tensor_backend_t backend_cpu, quant_tensor_abort_callback abort_callback, void * abort_callback_data) {
    QUANT_TENSOR_ASSERT(quant_tensor_backend_is_cpu(backend_cpu));

    struct quant_tensor_backend_cpu_context * ctx = (struct quant_tensor_backend_cpu_context *)backend_cpu->context;
    ctx->abort_callback = abort_callback;
    ctx->abort_callback_data = abort_callback_data;
}

void quant_tensor_backend_cpu_set_use_ref(quant_tensor_backend_t backend_cpu, bool use_ref) {
    QUANT_TENSOR_ASSERT(quant_tensor_backend_is_cpu(backend_cpu));

    struct quant_tensor_backend_cpu_context * ctx = (struct quant_tensor_backend_cpu_context *)backend_cpu->context;
    ctx->use_ref = use_ref;
}

// CPU backend - device

struct quant_tensor_backend_cpu_device_context {
    std::string description = "CPU";

    quant_tensor_backend_cpu_device_context() {
#ifdef __APPLE__
        size_t len = 0;
        if (!sysctlbyname("machdep.cpu.brand_string", NULL, &len, NULL, 0)) {
            description.resize(len);
            sysctlbyname("machdep.cpu.brand_string", &description[0], &len, NULL, 0); // NOLINT
        }
#elif defined(__linux__)
        FILE * f = fopen("/proc/cpuinfo", "r");
        if (f) {
            char buf[1024];
            while (fgets(buf, sizeof(buf), f)) {
                if (strncmp(buf, "model name", 10) == 0) {
                    char * p = strchr(buf, ':');
                    if (p) {
                        p++;
                        while (std::isspace(*p)) {
                            p++;
                        }
                        while (std::isspace(p[strlen(p) - 1])) {
                            p[strlen(p) - 1] = '\0';
                        }
                        description = p;
                        break;
                    }
                }
            }
            fclose(f);
        }
#elif defined(_WIN32)
        HKEY hKey;
        if (RegOpenKeyEx(HKEY_LOCAL_MACHINE,
                        TEXT("HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0"),
                        0,
                        KEY_READ,
                        &hKey) == ERROR_SUCCESS) {
            DWORD cpu_brand_size = 0;
            if (RegQueryValueExA(hKey,
                                "ProcessorNameString",
                                NULL,
                                NULL,
                                NULL,
                                &cpu_brand_size) == ERROR_SUCCESS) {
                description.resize(cpu_brand_size);
                if (RegQueryValueExA(hKey,
                                    "ProcessorNameString",
                                    NULL,
                                    NULL,
                                    (LPBYTE)&description[0], // NOLINT
                                    &cpu_brand_size) == ERROR_SUCCESS) {
                    if (description.find('\0') != std::string::npos) {
                        description.resize(description.find('\0'));
                    }
                }
            }
            RegCloseKey(hKey);
        }
#endif
    }
};

static const char * quant_tensor_backend_cpu_device_get_name(quant_tensor_backend_dev_t dev) {
    return "CPU";

    QUANT_TENSOR_UNUSED(dev);
}

static const char * quant_tensor_backend_cpu_device_get_description(quant_tensor_backend_dev_t dev) {
    struct quant_tensor_backend_cpu_device_context * ctx = (struct quant_tensor_backend_cpu_device_context *)dev->context;

    return ctx->description.c_str();
}

static void quant_tensor_backend_cpu_device_get_memory(quant_tensor_backend_dev_t dev, size_t * free, size_t * total) {
#ifdef _WIN32
    MEMORYSTATUSEX status;
    status.dwLength = sizeof(status);
    GlobalMemoryStatusEx(&status);
    *total = status.ullTotalPhys;
    *free = status.ullAvailPhys;
#else
    long pages = sysconf(_SC_PHYS_PAGES);
    long page_size = sysconf(_SC_PAGE_SIZE);
    *total = pages * page_size;

    // "free" system memory is ill-defined, for practical purposes assume that all of it is free:
    *free = *total;
#endif // _WIN32

    QUANT_TENSOR_UNUSED(dev);
}

static enum quant_tensor_backend_dev_type quant_tensor_backend_cpu_device_get_type(quant_tensor_backend_dev_t dev) {
    return QUANT_TENSOR_BACKEND_DEVICE_TYPE_CPU;

    QUANT_TENSOR_UNUSED(dev);
}

static void quant_tensor_backend_cpu_device_get_props(quant_tensor_backend_dev_t dev, struct quant_tensor_backend_dev_props * props) {
    props->name        = quant_tensor_backend_cpu_device_get_name(dev);
    props->description = quant_tensor_backend_cpu_device_get_description(dev);
    props->type        = quant_tensor_backend_cpu_device_get_type(dev);
    quant_tensor_backend_cpu_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ false,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ true,
        /* .events                = */ false,
        /* .mmap_support          = */ true,
        /* .fast_async_host_input = */ false,
    };
}

static quant_tensor_backend_t quant_tensor_backend_cpu_device_init_backend(quant_tensor_backend_dev_t dev, const char * params) {
    return quant_tensor_backend_cpu_init();

    QUANT_TENSOR_UNUSED(dev);
    QUANT_TENSOR_UNUSED(params);
}

static quant_tensor_backend_buffer_type_t quant_tensor_backend_cpu_device_get_buffer_type(quant_tensor_backend_dev_t dev) {
    return quant_tensor_backend_cpu_buffer_type();

    QUANT_TENSOR_UNUSED(dev);
}

static quant_tensor_backend_buffer_t quant_tensor_backend_cpu_device_buffer_from_host_ptr(quant_tensor_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size) {
    return quant_tensor_backend_cpu_buffer_from_ptr(ptr, size);

    QUANT_TENSOR_UNUSED(dev);
    QUANT_TENSOR_UNUSED(max_tensor_size);
}

static bool quant_tensor_backend_cpu_device_supports_op(quant_tensor_backend_dev_t dev, const struct quant_tensor_tensor * op) {
    const struct quant_tensor_tensor * src0 = op->src[0];
    const struct quant_tensor_tensor * src1 = op->src[1];

    if (op->op == QUANT_TENSOR_OP_NONE || op->op == QUANT_TENSOR_OP_RESHAPE || op->op == QUANT_TENSOR_OP_VIEW || op->op == QUANT_TENSOR_OP_PERMUTE || op->op == QUANT_TENSOR_OP_TRANSPOSE) {
        return true;
    }

    // check extra buffer types
    // note: only the first sources are checked for extra buffer types to reduce overhead, increase if necessary
    for (int i = 0; i < 4; i++) {
        if (op->src[i] && op->src[i]->buffer &&
            quant_tensor_backend_cpu_is_extra_buffer_type(op->src[i]->buffer->buft)) {
            auto * buf_extra = (quant_tensor::cpu::extra_buffer_type *) op->src[i]->buffer->buft->context;
            return buf_extra->supports_op(dev, op);
        }
    }

    switch (op->op) {
        case QUANT_TENSOR_OP_FLASH_ATTN_EXT:
            // Q is read as F32 (a BF16 Q is not supported yet)
            return op->src[0]->type == QUANT_TENSOR_TYPE_F32 && (!quant_tensor_flash_attn_ext_has_bias(op) || quant_tensor_flash_attn_ext_bias_is_indexed(op));
        case QUANT_TENSOR_OP_CUSTOM: {
            const char * id = quant_tensor_internal_op_id(op);
            return id == NULL || quant_tensor_cpu_internal_op_supported(id);
        }
        case QUANT_TENSOR_OP_CPY:
        case QUANT_TENSOR_OP_SET_ROWS:
            return
                op->type != QUANT_TENSOR_TYPE_IQ3_XXS &&
                op->type != QUANT_TENSOR_TYPE_IQ3_S   &&
                op->type != QUANT_TENSOR_TYPE_IQ2_XXS &&
                op->type != QUANT_TENSOR_TYPE_IQ2_XS  &&
                op->type != QUANT_TENSOR_TYPE_IQ2_S   &&
                op->type != QUANT_TENSOR_TYPE_IQ1_S   &&
                op->type != QUANT_TENSOR_TYPE_IQ1_M; // missing type_traits.from_float
        case QUANT_TENSOR_OP_MUL_MAT:
            if (quant_tensor_get_op_params_i32(op, 1) == QUANT_TENSOR_HINT_SRC0_IS_HADAMARD &&
                src1->type != QUANT_TENSOR_TYPE_F32 && src1->type != QUANT_TENSOR_TYPE_F16) {
                // the hinted matmul is an FWHT of src1 for every src0 type, which reads F32 or F16 only;
                // with use_ref it takes the general path instead, so src1 has to pass the check below too
                return false;
            }
            // F16 in src1 is widened into the F32 work buffer, BF16 is widened or converted to vec_dot_type
            return src1->type == QUANT_TENSOR_TYPE_F32 || src1->type == QUANT_TENSOR_TYPE_BF16 ||
                   src1->type == quant_tensor_get_type_traits_cpu(src0->type)->vec_dot_type ||
                   (src1->type == QUANT_TENSOR_TYPE_F16 && quant_tensor_get_type_traits_cpu(src0->type)->vec_dot_type == QUANT_TENSOR_TYPE_F32);
        case QUANT_TENSOR_OP_MUL_MAT_ID:
            // src1 is converted to vec_dot_type from F32 or BF16 only
            return src1->type == QUANT_TENSOR_TYPE_F32 || src1->type == QUANT_TENSOR_TYPE_BF16 ||
                   src1->type == quant_tensor_get_type_traits_cpu(src0->type)->vec_dot_type;
        case QUANT_TENSOR_OP_SOFT_MAX_BACK: {
            if (op->src[0]->type != QUANT_TENSOR_TYPE_F32 || op->src[1]->type != QUANT_TENSOR_TYPE_F32) {
                return false;
            }
            float max_bias = 0.0f;

            memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));

            return max_bias == 0.0f;
        }
        case QUANT_TENSOR_OP_IM2COL_BACK:
            return src0->type == QUANT_TENSOR_TYPE_F32 && (src1->type == QUANT_TENSOR_TYPE_F32 || src1->type == QUANT_TENSOR_TYPE_F16);
        case QUANT_TENSOR_OP_GET_ROWS_BACK:
            return src0->type == QUANT_TENSOR_TYPE_F32 || src0->type == QUANT_TENSOR_TYPE_F16;
        case QUANT_TENSOR_OP_OUT_PROD:
            return (src0->type == QUANT_TENSOR_TYPE_F32 ||
                    ((src0->type == QUANT_TENSOR_TYPE_F16 || quant_tensor_is_quantized(src0->type)) && src0->ne[2] == src1->ne[2] && src0->ne[3] == src1->ne[3])) &&
                src1->type == QUANT_TENSOR_TYPE_F32 && op->type == QUANT_TENSOR_TYPE_F32;
        case QUANT_TENSOR_OP_CONV_2D:
            return quant_tensor_is_contiguous(op->src[0]) &&
                   (src0->type == QUANT_TENSOR_TYPE_F32 || src0->type == QUANT_TENSOR_TYPE_F16) && src1->type == QUANT_TENSOR_TYPE_F32;
        case QUANT_TENSOR_OP_CONV_TRANSPOSE_1D:
        case QUANT_TENSOR_OP_CONV_TRANSPOSE_2D:
        case QUANT_TENSOR_OP_CONV_2D_DW:
        case QUANT_TENSOR_OP_CONV_3D:
            // the kernel is F32 or F16, the input is read as F32
            return (src0->type == QUANT_TENSOR_TYPE_F32 || src0->type == QUANT_TENSOR_TYPE_F16) && src1->type == QUANT_TENSOR_TYPE_F32;
        case QUANT_TENSOR_OP_IM2COL:
            // the result type picks the kernel, and only the F16 one reads an F16 input
            return (op->type == QUANT_TENSOR_TYPE_F32 && src1->type == QUANT_TENSOR_TYPE_F32) ||
                   (op->type == QUANT_TENSOR_TYPE_F16 && (src1->type == QUANT_TENSOR_TYPE_F32 || src1->type == QUANT_TENSOR_TYPE_F16));
        case QUANT_TENSOR_OP_IM2COL_3D:
            return (op->type == QUANT_TENSOR_TYPE_F32 || op->type == QUANT_TENSOR_TYPE_F16) && src1->type == QUANT_TENSOR_TYPE_F32;
        case QUANT_TENSOR_OP_SSM_SCAN:
            // every input except ids is read as F32
            for (int i = 0; i < 6; ++i) {
                if (op->src[i]->type != QUANT_TENSOR_TYPE_F32) {
                    return false;
                }
            }
            return quant_tensor_get_op_params_i32(op, 0) == 1 || op->src[3]->ne[0] == 1;
        case QUANT_TENSOR_OP_ADD:
        case QUANT_TENSOR_OP_SUB:
        case QUANT_TENSOR_OP_MUL:
        case QUANT_TENSOR_OP_DIV:
            // a BF16 src1 only with a BF16 src0 and result (no F32 + BF16 kernel yet, e.g. for a residual add)
            return src1->type != QUANT_TENSOR_TYPE_BF16 || (src0->type == QUANT_TENSOR_TYPE_BF16 && op->type == QUANT_TENSOR_TYPE_BF16);
        case QUANT_TENSOR_OP_RMS_NORM:
            return (src0->type == QUANT_TENSOR_TYPE_F32 || src0->type == QUANT_TENSOR_TYPE_BF16) && op->type == src0->type;
        case QUANT_TENSOR_OP_SOFT_MAX:
        case QUANT_TENSOR_OP_ARGSORT:
        case QUANT_TENSOR_OP_TOP_K:
        case QUANT_TENSOR_OP_SUM_ROWS:
        case QUANT_TENSOR_OP_MEAN:
        case QUANT_TENSOR_OP_ARGMAX:
        case QUANT_TENSOR_OP_REPEAT_BACK:
        case QUANT_TENSOR_OP_NORM:
        case QUANT_TENSOR_OP_GROUP_NORM:
        case QUANT_TENSOR_OP_L2_NORM:
        case QUANT_TENSOR_OP_PAD:
        case QUANT_TENSOR_OP_ROLL:
        case QUANT_TENSOR_OP_TIMESTEP_EMBEDDING:
        case QUANT_TENSOR_OP_ADD_REL_POS:
            // the kernels take an F32 src0 only
            return src0->type == QUANT_TENSOR_TYPE_F32;
        case QUANT_TENSOR_OP_ADD_ID:
            return src0->type == QUANT_TENSOR_TYPE_F32 && src1->type == QUANT_TENSOR_TYPE_F32;
        case QUANT_TENSOR_OP_SET:
            return (src0->type == QUANT_TENSOR_TYPE_F32 || src0->type == QUANT_TENSOR_TYPE_I32) && src1->type == src0->type;
        case QUANT_TENSOR_OP_COUNT_EQUAL:
            return src0->type == QUANT_TENSOR_TYPE_I32 && src1->type == QUANT_TENSOR_TYPE_I32;
        case QUANT_TENSOR_OP_SILU_BACK:
        case QUANT_TENSOR_OP_SIGMOID_BACK:
            return (src0->type == QUANT_TENSOR_TYPE_F32 || src0->type == QUANT_TENSOR_TYPE_F16) && src1->type == src0->type;
        case QUANT_TENSOR_OP_POOL_1D:
        case QUANT_TENSOR_OP_POOL_2D:
            return src0->type == QUANT_TENSOR_TYPE_F32 || src0->type == QUANT_TENSOR_TYPE_F16;
        case QUANT_TENSOR_OP_POOL_2D_BACK:
            // the gradient is read as F32, the forward input only by MAX (as F32)
            return src0->type == QUANT_TENSOR_TYPE_F32 && (src1->type == QUANT_TENSOR_TYPE_F32 || quant_tensor_get_op_params_i32(op, 0) == QUANT_TENSOR_OP_POOL_AVG);
        case QUANT_TENSOR_OP_GET_REL_POS:
            // the result is F16, the values are copied without conversion
            return src0->type == QUANT_TENSOR_TYPE_F16;
        case QUANT_TENSOR_OP_RWKV_WKV6:
        case QUANT_TENSOR_OP_GATED_LINEAR_ATTN:
        case QUANT_TENSOR_OP_RWKV_WKV7:
        case QUANT_TENSOR_OP_RMS_NORM_BACK:
        case QUANT_TENSOR_OP_SSM_CONV:
        case QUANT_TENSOR_OP_CROSS_ENTROPY_LOSS:
        case QUANT_TENSOR_OP_CROSS_ENTROPY_LOSS_BACK:
        case QUANT_TENSOR_OP_OPT_STEP_ADAMW:
        case QUANT_TENSOR_OP_OPT_STEP_SGD:
            // the kernels read every input as F32
            for (int i = 0; i < QUANT_TENSOR_MAX_SRC && op->src[i]; ++i) {
                if (op->src[i]->type != QUANT_TENSOR_TYPE_F32) {
                    return false;
                }
            }
            return true;
        default:
            return true;
    }
}

static bool quant_tensor_backend_cpu_device_supports_buft(quant_tensor_backend_dev_t dev, quant_tensor_backend_buffer_type_t buft) {
    return quant_tensor_backend_buft_is_host(buft) || quant_tensor_backend_cpu_is_extra_buffer_type(buft);
    QUANT_TENSOR_UNUSED(dev);
}

static const struct quant_tensor_backend_device_i quant_tensor_backend_cpu_device_i = {
    /* .get_name             = */ quant_tensor_backend_cpu_device_get_name,
    /* .get_description      = */ quant_tensor_backend_cpu_device_get_description,
    /* .get_memory           = */ quant_tensor_backend_cpu_device_get_memory,
    /* .get_type             = */ quant_tensor_backend_cpu_device_get_type,
    /* .get_props            = */ quant_tensor_backend_cpu_device_get_props,
    /* .init_backend         = */ quant_tensor_backend_cpu_device_init_backend,
    /* .get_buffer_type      = */ quant_tensor_backend_cpu_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ quant_tensor_backend_cpu_device_buffer_from_host_ptr,
    /* .supports_op          = */ quant_tensor_backend_cpu_device_supports_op,
    /* .supports_buft        = */ quant_tensor_backend_cpu_device_supports_buft,
    /* .offload_op           = */ NULL,
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL,
};

// CPU backend - backend (reg)

static const char * quant_tensor_backend_cpu_reg_get_name(quant_tensor_backend_reg_t reg) {
    return "CPU";

    QUANT_TENSOR_UNUSED(reg);
}

static size_t quant_tensor_backend_cpu_reg_get_device_count(quant_tensor_backend_reg_t reg) {
    return 1;

    QUANT_TENSOR_UNUSED(reg);
}

static quant_tensor_backend_dev_t quant_tensor_backend_cpu_reg_get_device(quant_tensor_backend_reg_t reg, size_t index) {
    QUANT_TENSOR_ASSERT(index == 0);

    static quant_tensor_backend_cpu_device_context ctx;
    static quant_tensor_backend_device quant_tensor_backend_cpu_device = {
        /* .iface   = */ quant_tensor_backend_cpu_device_i,
        /* .reg     = */ reg,
        /* .context = */ &ctx,
    };

    return &quant_tensor_backend_cpu_device;
}

// This is intended to replace the the quant_tensor_cpu_has_* functions when loading the CPU backend dynamically,
// and additionally to allow other backends to expose their own list of features that applications can query using the same API
static quant_tensor_backend_feature * quant_tensor_backend_cpu_get_features(quant_tensor_backend_reg_t reg) {
    static std::vector<quant_tensor_backend_feature> features = []() {
        quant_tensor_cpu_init();

        std::vector<quant_tensor_backend_feature> features;
        if (quant_tensor_cpu_has_sse3()) {
            features.push_back({ "SSE3", "1" });
        }
        if (quant_tensor_cpu_has_ssse3()) {
            features.push_back({ "SSSE3", "1" });
        }
        if (quant_tensor_cpu_has_avx()) {
            features.push_back({ "AVX", "1" });
        }
        if (quant_tensor_cpu_has_avx_vnni()) {
            features.push_back({ "AVX_VNNI", "1" });
        }
        if (quant_tensor_cpu_has_avx2()) {
            features.push_back({ "AVX2", "1" });
        }
        if (quant_tensor_cpu_has_f16c()) {
            features.push_back({ "F16C", "1" });
        }
        if (quant_tensor_cpu_has_fma()) {
            features.push_back({ "FMA", "1" });
        }
        if (quant_tensor_cpu_has_bmi2()) {
            features.push_back({ "BMI2", "1" });
        }
        if (quant_tensor_cpu_has_avx512()) {
            features.push_back({ "AVX512", "1" });
        }
        if (quant_tensor_cpu_has_avx512_vbmi()) {
            features.push_back({ "AVX512_VBMI", "1" });
        }
        if (quant_tensor_cpu_has_avx512_vnni()) {
            features.push_back({ "AVX512_VNNI", "1" });
        }
        if (quant_tensor_cpu_has_avx512_bf16()) {
            features.push_back({ "AVX512_BF16", "1" });
        }
        if (quant_tensor_cpu_has_amx_int8()) {
            features.push_back({ "AMX_INT8", "1" });
        }
        if (quant_tensor_cpu_has_neon()) {
            features.push_back({ "NEON", "1" });
        }
        if (quant_tensor_cpu_has_arm_fma()) {
            features.push_back({ "ARM_FMA", "1" });
        }
        if (quant_tensor_cpu_has_fp16_va()) {
            features.push_back({ "FP16_VA", "1" });
        }
        if (quant_tensor_cpu_has_matmul_int8()) {
            features.push_back({ "MATMUL_INT8", "1" });
        }
        if (quant_tensor_cpu_has_sve()) {
            features.push_back({ "SVE", "1" });
        }
        if (quant_tensor_cpu_has_dotprod()) {
            features.push_back({ "DOTPROD", "1" });
        }
        if (quant_tensor_cpu_get_sve_cnt() > 0) {
            static std::string sve_cnt = std::to_string(quant_tensor_cpu_get_sve_cnt());
            features.push_back({ "SVE_CNT", sve_cnt.c_str() });
        }
        if (quant_tensor_cpu_has_sme()) {
            features.push_back({ "SME", "1" });
        }
        if (quant_tensor_cpu_has_sme2()) {
            features.push_back({ "SME2", "1" });
        }
        if (quant_tensor_cpu_has_riscv_v()) {
            features.push_back({ "RISCV_V", "1" });
        }
        if (quant_tensor_cpu_get_rvv_vlen() > 0) {
            static std::string rvv_vlen = std::to_string(quant_tensor_cpu_get_rvv_vlen());
            features.push_back({ "RVV_VLEN", rvv_vlen.c_str() });
        }
        if (quant_tensor_cpu_has_vsx()) {
            features.push_back({ "VSX", "1" });
        }
        if (quant_tensor_cpu_has_vxe()) {
            features.push_back({ "VXE", "1" });
        }
        if (quant_tensor_cpu_has_wasm_simd()) {
            features.push_back({ "WASM_SIMD", "1" });
        }
        if (quant_tensor_cpu_has_sgemm()) {
            features.push_back({ "SGEMM", "1" });
        }
    #ifdef QUANT_TENSOR_USE_ACCELERATE
        features.push_back({ "ACCELERATE", "1" });
    #endif
    #ifdef QUANT_TENSOR_USE_CPU_HBM
        features.push_back({ "CPU_HBM", "1" });
    #endif
    #ifdef QUANT_TENSOR_USE_OPENMP
        features.push_back({ "OPENMP", "1" });
    #endif
    #ifdef QUANT_TENSOR_USE_CPU_KLEIDIAI
        features.push_back({ "KLEIDIAI", "1" });
    #endif
    #ifdef QUANT_TENSOR_USE_CPU_REPACK
        features.push_back({ "REPACK", "1" });
    #endif

        features.push_back({ nullptr, nullptr });

        return features;
    }();

    return features.data();

    QUANT_TENSOR_UNUSED(reg);
}

static void * quant_tensor_backend_cpu_get_proc_address(quant_tensor_backend_reg_t reg, const char * name) {
    if (strcmp(name, "quant_tensor_backend_set_n_threads") == 0) {
        quant_tensor_backend_set_n_threads_t fct = quant_tensor_backend_cpu_set_n_threads;
        return (void *)fct;
    }
    if (strcmp(name, "quant_tensor_backend_dev_get_extra_bufts") == 0) {
        quant_tensor_backend_dev_get_extra_bufts_t fct = quant_tensor_backend_cpu_device_get_extra_buffers_type;
        return (void *)fct;
    }
    if (strcmp(name, "quant_tensor_backend_get_features") == 0) {
        return (void *)quant_tensor_backend_cpu_get_features;
    }
    if (strcmp(name, "quant_tensor_backend_set_abort_callback") == 0) {
        return (void *)quant_tensor_backend_cpu_set_abort_callback;
    }
    if (strcmp(name, "quant_tensor_backend_cpu_numa_init") == 0) {
        return (void *)quant_tensor_numa_init;
    }
    if (strcmp(name, "quant_tensor_backend_cpu_is_numa") == 0) {
        return (void *)quant_tensor_is_numa;
    }
    if (strcmp(name, "quant_tensor_backend_cpu_set_use_ref") == 0) {
        return (void *)quant_tensor_backend_cpu_set_use_ref;
    }

    // threadpool - QT-TRACKED-REFACTOR:  move to quant-tensor-base
    if (strcmp(name, "quant_tensor_threadpool_new") == 0) {
        return (void *)quant_tensor_threadpool_new;
    }
    if (strcmp(name, "quant_tensor_threadpool_free") == 0) {
        return (void *)quant_tensor_threadpool_free;
    }
    if (strcmp(name, "quant_tensor_threadpool_pause") == 0) {
        return (void *)quant_tensor_threadpool_pause;
    }
    if (strcmp(name, "quant_tensor_backend_cpu_set_threadpool") == 0) {
        return (void *)quant_tensor_backend_cpu_set_threadpool;
    }

    return NULL;

    QUANT_TENSOR_UNUSED(reg);
}

static const struct quant_tensor_backend_reg_i quant_tensor_backend_cpu_reg_i = {
    /* .get_name         = */ quant_tensor_backend_cpu_reg_get_name,
    /* .get_device_count = */ quant_tensor_backend_cpu_reg_get_device_count,
    /* .get_device       = */ quant_tensor_backend_cpu_reg_get_device,
    /* .get_proc_address = */ quant_tensor_backend_cpu_get_proc_address,
};

quant_tensor_backend_reg_t quant_tensor_backend_cpu_reg(void) {
    // init CPU feature detection
    quant_tensor_cpu_init();

    static struct quant_tensor_backend_reg quant_tensor_backend_cpu_reg = {
        /* .api_version = */ QUANT_TENSOR_BACKEND_API_VERSION,
        /* .iface       = */ quant_tensor_backend_cpu_reg_i,
        /* .context     = */ NULL,
    };

    return &quant_tensor_backend_cpu_reg;
}

QUANT_TENSOR_BACKEND_DL_IMPL(quant_tensor_backend_cpu_reg)
