// Fusion-native backend (new this wave): IGPU_SHARED thin registration.
//
// HONESTY / STATUS: THIN REGISTRATION + STUB IN TENSOR-CORE. The real
// implementation of this name lives in the quant engine, not in this
// directory; this translation unit deliberately does NOT duplicate that
// implementation inside tensor-core. What is real vs stub, exactly:
// - REAL (quant engine): the quant-engine shared-memory iGPU path: src/backend/igpu_zero_copy.cpp (Vulkan host-shared/zero-copy buffers) behind IGPUSharedBackend in src/backend/backend.cpp.
// - STUB (this tensor-core directory): only the backend registration /
//   device interface surface. supports_op() returns false for every
//   compute operation (only no-op view operations return true), so the
//   tensor-core scheduler must never assign work here; graph_compute()
//   aborts loudly, naming the unsupported operation; backend features
//   report training=false and inference=false for this tensor-core
//   registration. Interop between the engine implementation and the
//   tensor-core scheduler is NOT wired in this wave.
// Specifics: this directory intentionally contains no Vulkan code and
// includes no engine headers. A future interop step (a tensor-core-shared
// buffer type backed by the engine zero-copy allocation) is the only
// honest way to grow this registration into an execution path.

#include "quant_tensor.h"
#include "quant_tensor_impl.h"
#include "quant_tensor_igpu_shared.h"
#include "quant_tensor_backend_impl.h"

#include <cstring>

struct quant_tensor_backend_igpu_shared_context {
    // No device state exists in this registration. Kept so the backend
    // lifecycle (init/free) matches other backends exactly.
    int stub_marker = 0;
};

QUANT_TENSOR_NORETURN static void quant_tensor_backend_igpu_shared_loud_fail(struct quant_tensor_tensor * node) {
    QUANT_TENSOR_ABORT("%s: IGPU_SHARED backend thin registration (stub in tensor-core): unsupported op %s (%s). %s\n",
                       __func__, quant_tensor_op_desc(node), quant_tensor_op_name(node->op), "zero-copy host-shared iGPU interop is not wired in tensor-core; the real Vulkan shared-memory implementation lives in the quant engine (src/backend/igpu_zero_copy.cpp) and is not duplicated here");
}

// backend interface

static const char * quant_tensor_backend_igpu_shared_get_name(quant_tensor_backend_t backend) {
    return "IGPU_SHARED";

    QUANT_TENSOR_UNUSED(backend);
}

static void quant_tensor_backend_igpu_shared_free(quant_tensor_backend_t backend) {
    quant_tensor_backend_igpu_shared_context * ctx = (quant_tensor_backend_igpu_shared_context *) backend->context;
    delete ctx;
    delete backend;
}

static enum quant_tensor_status quant_tensor_backend_igpu_shared_graph_compute(quant_tensor_backend_t backend, struct quant_tensor_cgraph * cgraph) {
    for (int i = 0; i < cgraph->n_nodes; i++) {
        struct quant_tensor_tensor * node = cgraph->nodes[i];

        if ((node->flags & QUANT_TENSOR_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }

        switch (node->op) {
            case QUANT_TENSOR_OP_NONE:
            case QUANT_TENSOR_OP_RESHAPE:
            case QUANT_TENSOR_OP_VIEW:
            case QUANT_TENSOR_OP_PERMUTE:
            case QUANT_TENSOR_OP_TRANSPOSE:
                break;

            default:
                quant_tensor_backend_igpu_shared_loud_fail(node);
        }
    }

    return QUANT_TENSOR_STATUS_SUCCESS;

    QUANT_TENSOR_UNUSED(backend);
}

static struct quant_tensor_backend_i igpu_shared_backend_i = {
    /* .get_name                = */ quant_tensor_backend_igpu_shared_get_name,
    /* .free                    = */ quant_tensor_backend_igpu_shared_free,
    /* .set_tensor_async        = */ NULL,
    /* .get_tensor_async        = */ NULL,
    /* .set_tensor_2d_async     = */ NULL,
    /* .get_tensor_2d_async     = */ NULL,
    /* .cpy_tensor_async        = */ NULL,
    /* .synchronize             = */ NULL,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ quant_tensor_backend_igpu_shared_graph_compute,
    /* .event_record            = */ NULL,
    /* .event_wait              = */ NULL,
    /* .graph_optimize          = */ NULL,
};

static quant_tensor_guid_t quant_tensor_backend_igpu_shared_guid(void) {
    static quant_tensor_guid guid = { 0x56, 0x08, 0xb2, 0x3f, 0x38, 0x8e, 0xf3, 0x08, 0xf2, 0xd7, 0x1e, 0x65, 0x1a, 0xb6, 0xa5, 0x57 };
    return &guid;
}

quant_tensor_backend_t quant_tensor_backend_igpu_shared_init(void) {
    quant_tensor_backend_igpu_shared_context * ctx = new quant_tensor_backend_igpu_shared_context;

    quant_tensor_backend_t backend = new quant_tensor_backend {
        /* .guid    = */ quant_tensor_backend_igpu_shared_guid(),
        /* .iface   = */ igpu_shared_backend_i,
        /* .device  = */ quant_tensor_backend_reg_dev_get(quant_tensor_backend_igpu_shared_reg(), 0),
        /* .context = */ ctx,
    };

    return backend;
}

bool quant_tensor_backend_is_igpu_shared(quant_tensor_backend_t backend) {
    return backend != NULL && quant_tensor_guid_matches(backend->guid, quant_tensor_backend_igpu_shared_guid());
}

// device interface

static const char * quant_tensor_backend_igpu_shared_device_get_name(quant_tensor_backend_dev_t dev) {
    return "IGPU_SHARED";

    QUANT_TENSOR_UNUSED(dev);
}

static const char * quant_tensor_backend_igpu_shared_device_get_description(quant_tensor_backend_dev_t dev) {
    return "Shared-memory iGPU (thin registration; real impl in quant engine Vulkan zero-copy path)";

    QUANT_TENSOR_UNUSED(dev);
}

static void quant_tensor_backend_igpu_shared_device_get_memory(quant_tensor_backend_dev_t dev, size_t * free, size_t * total) {
    *free  = 0;
    *total = 0;

    QUANT_TENSOR_UNUSED(dev);
}

static enum quant_tensor_backend_dev_type quant_tensor_backend_igpu_shared_device_get_type(quant_tensor_backend_dev_t dev) {
    // ACCEL on purpose (same reasoning as the other new stubs this wave):
    // quant_tensor_backend_init_best() probes GPU, then IGPU, then CPU by
    // first match, and a registration stub must never be selected through
    // any of those paths.
    return QUANT_TENSOR_BACKEND_DEVICE_TYPE_ACCEL;

    QUANT_TENSOR_UNUSED(dev);
}

static void quant_tensor_backend_igpu_shared_device_get_props(quant_tensor_backend_dev_t dev, struct quant_tensor_backend_dev_props * props) {
    props->name        = quant_tensor_backend_igpu_shared_device_get_name(dev);
    props->description = quant_tensor_backend_igpu_shared_device_get_description(dev);
    props->type        = quant_tensor_backend_igpu_shared_device_get_type(dev);
    quant_tensor_backend_igpu_shared_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ false,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ false,
        /* .mmap_support          = */ false,
        /* .fast_async_host_input = */ false,
    };
}

static quant_tensor_backend_t quant_tensor_backend_igpu_shared_device_init_backend(quant_tensor_backend_dev_t dev, const char * params) {
    return quant_tensor_backend_igpu_shared_init();

    QUANT_TENSOR_UNUSED(dev);
    QUANT_TENSOR_UNUSED(params);
}

static quant_tensor_backend_buffer_type_t quant_tensor_backend_igpu_shared_device_get_buffer_type(quant_tensor_backend_dev_t dev) {
    // Host buffer type only as a placeholder so device queries do not
    // dereference NULL. supports_op() rejects all compute work below.
    return quant_tensor_backend_cpu_buffer_type();

    QUANT_TENSOR_UNUSED(dev);
}

static quant_tensor_backend_buffer_t quant_tensor_backend_igpu_shared_device_buffer_from_host_ptr(quant_tensor_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size) {
    return quant_tensor_backend_cpu_buffer_from_ptr(ptr, size);

    QUANT_TENSOR_UNUSED(dev);
    QUANT_TENSOR_UNUSED(max_tensor_size);
}

static bool quant_tensor_backend_igpu_shared_device_supports_op(quant_tensor_backend_dev_t dev, const struct quant_tensor_tensor * op) {
    switch (op->op) {
        case QUANT_TENSOR_OP_NONE:
        case QUANT_TENSOR_OP_RESHAPE:
        case QUANT_TENSOR_OP_VIEW:
        case QUANT_TENSOR_OP_PERMUTE:
        case QUANT_TENSOR_OP_TRANSPOSE:
            return true;

        default:
            return false;
    }

    QUANT_TENSOR_UNUSED(dev);
}

static bool quant_tensor_backend_igpu_shared_device_supports_buft(quant_tensor_backend_dev_t dev, quant_tensor_backend_buffer_type_t buft) {
    return quant_tensor_backend_buft_is_host(buft);

    QUANT_TENSOR_UNUSED(dev);
}

static const struct quant_tensor_backend_device_i quant_tensor_backend_igpu_shared_device_i = {
    /* .get_name             = */ quant_tensor_backend_igpu_shared_device_get_name,
    /* .get_description      = */ quant_tensor_backend_igpu_shared_device_get_description,
    /* .get_memory           = */ quant_tensor_backend_igpu_shared_device_get_memory,
    /* .get_type             = */ quant_tensor_backend_igpu_shared_device_get_type,
    /* .get_props            = */ quant_tensor_backend_igpu_shared_device_get_props,
    /* .init_backend         = */ quant_tensor_backend_igpu_shared_device_init_backend,
    /* .get_buffer_type      = */ quant_tensor_backend_igpu_shared_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ quant_tensor_backend_igpu_shared_device_buffer_from_host_ptr,
    /* .supports_op          = */ quant_tensor_backend_igpu_shared_device_supports_op,
    /* .supports_buft        = */ quant_tensor_backend_igpu_shared_device_supports_buft,
    /* .offload_op           = */ NULL,
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL,
};

static quant_tensor_backend_feature g_quant_tensor_backend_igpu_shared_features[] = {
    { "training", "false" },
    { "inference", "false" },
    { "stub", "true" },
    { "verified", "false" },
    { "engine_impl", "quant-engine-vulkan-zero-copy" },
    { NULL, NULL },
};

static quant_tensor_backend_feature * quant_tensor_backend_igpu_shared_get_features(quant_tensor_backend_reg_t reg) {
    return g_quant_tensor_backend_igpu_shared_features;

    QUANT_TENSOR_UNUSED(reg);
}

// backend reg interface

static const char * quant_tensor_backend_igpu_shared_reg_get_name(quant_tensor_backend_reg_t reg) {
    return "IGPU_SHARED";

    QUANT_TENSOR_UNUSED(reg);
}

static size_t quant_tensor_backend_igpu_shared_reg_get_device_count(quant_tensor_backend_reg_t reg) {
    return 1;

    QUANT_TENSOR_UNUSED(reg);
}

static quant_tensor_backend_dev_t quant_tensor_backend_igpu_shared_reg_get_device(quant_tensor_backend_reg_t reg, size_t index) {
    QUANT_TENSOR_ASSERT(index == 0);

    static quant_tensor_backend_device quant_tensor_backend_igpu_shared_device = {
        /* .iface   = */ quant_tensor_backend_igpu_shared_device_i,
        /* .reg     = */ reg,
        /* .context = */ nullptr,
    };

    return &quant_tensor_backend_igpu_shared_device;

    QUANT_TENSOR_UNUSED(reg);
    QUANT_TENSOR_UNUSED(index);
}

static void * quant_tensor_backend_igpu_shared_get_proc_address(quant_tensor_backend_reg_t reg, const char * name) {
    if (std::strcmp(name, "quant_tensor_backend_get_features") == 0) {
        return (void *) quant_tensor_backend_igpu_shared_get_features;
    }
    return NULL;

    QUANT_TENSOR_UNUSED(reg);
}

static const struct quant_tensor_backend_reg_i quant_tensor_backend_igpu_shared_reg_i = {
    /* .get_name         = */ quant_tensor_backend_igpu_shared_reg_get_name,
    /* .get_device_count = */ quant_tensor_backend_igpu_shared_reg_get_device_count,
    /* .get_device       = */ quant_tensor_backend_igpu_shared_reg_get_device,
    /* .get_proc_address = */ quant_tensor_backend_igpu_shared_get_proc_address,
};

quant_tensor_backend_reg_t quant_tensor_backend_igpu_shared_reg(void) {
    static struct quant_tensor_backend_reg quant_tensor_backend_igpu_shared_reg = {
        /* .api_version = */ QUANT_TENSOR_BACKEND_API_VERSION,
        /* .iface       = */ quant_tensor_backend_igpu_shared_reg_i,
        /* .context     = */ NULL,
    };

    return &quant_tensor_backend_igpu_shared_reg;
}

QUANT_TENSOR_BACKEND_DL_IMPL(quant_tensor_backend_igpu_shared_reg)
