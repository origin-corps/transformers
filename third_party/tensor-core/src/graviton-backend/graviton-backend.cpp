// Fusion-native backend (new this wave): Graviton registration backend.
//
// HONESTY / STATUS: HOST-BLOCKED + UNVERIFIED, REAL-PATH BY DELEGATION.
// AWS Graviton processors are ARM64 (aarch64) CPUs, not a separate tensor
// device with its own SDK. This backend therefore implements no kernels of
// its own: on an aarch64 host its graph_compute() delegates to a cpu-backend
// instance (quant_tensor_backend_cpu_init()), reusing the existing
// cpu-backend ARM kernels through the public backend interface, and its
// device queries (supports_op / supports_buft / buffer type) delegate to
// the cpu device. That is the whole implementation; there is no hidden
// fallback and no duplicated kernel code here.
//
// Host gate: the CMakeLists for this directory refuses to configure on any
// non-aarch64 processor, so no x86 binary is ever produced or shipped as a
// "Graviton" binary. On this wave's x86-64 Windows host the backend is
// therefore host-blocked at configure time (clean CMake failure), and the
// aarch64 delegation path is UNVERIFIED (never built or run here). Backend
// features report training/inference as unverified-cpu-delegated, not as
// verified support.
//
// Training honesty: no training kernels live in this directory. Whatever
// the cpu backend supports on aarch64 would be reached only through the
// same delegation, and is unverified until run on aarch64 hardware.

#include "quant_tensor.h"
#include "quant_tensor_impl.h"
#include "quant_tensor_graviton.h"
#include "quant_tensor_cpu.h"
#include "quant_tensor_backend_impl.h"

#include <cstring>

struct quant_tensor_backend_graviton_context {
    // Delegated cpu-backend instance that does the real work on aarch64.
    quant_tensor_backend_t cpu_backend = nullptr;
};

// backend interface

static const char * quant_tensor_backend_graviton_get_name(quant_tensor_backend_t backend) {
    return "GRAVITON";

    QUANT_TENSOR_UNUSED(backend);
}

static void quant_tensor_backend_graviton_free(quant_tensor_backend_t backend) {
    quant_tensor_backend_graviton_context * ctx = (quant_tensor_backend_graviton_context *) backend->context;
    if (ctx && ctx->cpu_backend) {
        quant_tensor_backend_free(ctx->cpu_backend);
    }
    delete ctx;
    delete backend;
}

static enum quant_tensor_status quant_tensor_backend_graviton_graph_compute(quant_tensor_backend_t backend, struct quant_tensor_cgraph * cgraph) {
    quant_tensor_backend_graviton_context * ctx = (quant_tensor_backend_graviton_context *) backend->context;

    if (!ctx || !ctx->cpu_backend) {
        QUANT_TENSOR_ABORT("%s: GRAVITON backend has no delegated cpu backend instance; "
                           "refusing to compute silently (expected aarch64 host with cpu backend)\n", __func__);
    }

    // Real path: the cpu backend's own graph_compute runs the ARM kernels.
    return quant_tensor_backend_graph_compute(ctx->cpu_backend, cgraph);

    QUANT_TENSOR_UNUSED(backend);
}

static struct quant_tensor_backend_i graviton_backend_i = {
    /* .get_name                = */ quant_tensor_backend_graviton_get_name,
    /* .free                    = */ quant_tensor_backend_graviton_free,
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
    /* .graph_compute           = */ quant_tensor_backend_graviton_graph_compute,
    /* .event_record            = */ NULL,
    /* .event_wait              = */ NULL,
    /* .graph_optimize          = */ NULL,
};

static quant_tensor_guid_t quant_tensor_backend_graviton_guid(void) {
    static quant_tensor_guid guid = { 0x36, 0x6d, 0xaf, 0x48, 0x9a, 0x19, 0xd3, 0x92, 0x26, 0x0f, 0xa8, 0x94, 0x8f, 0x2d, 0x16, 0x9f };
    return &guid;
}

quant_tensor_backend_t quant_tensor_backend_graviton_init(void) {
    quant_tensor_backend_graviton_context * ctx = new quant_tensor_backend_graviton_context;

    // The delegated instance is created eagerly so a missing cpu backend
    // fails loudly at init instead of being discovered mid-graph.
    ctx->cpu_backend = quant_tensor_backend_cpu_init();
    if (!ctx->cpu_backend) {
        QUANT_TENSOR_ABORT("%s: GRAVITON backend could not create its delegated cpu backend instance\n", __func__);
    }

    quant_tensor_backend_t backend = new quant_tensor_backend {
        /* .guid    = */ quant_tensor_backend_graviton_guid(),
        /* .iface   = */ graviton_backend_i,
        /* .device  = */ quant_tensor_backend_reg_dev_get(quant_tensor_backend_graviton_reg(), 0),
        /* .context = */ ctx,
    };

    return backend;
}

bool quant_tensor_backend_is_graviton(quant_tensor_backend_t backend) {
    return backend != NULL && quant_tensor_guid_matches(backend->guid, quant_tensor_backend_graviton_guid());
}

static void quant_tensor_backend_graviton_set_n_threads(quant_tensor_backend_t backend_graviton, int n_threads) {
    QUANT_TENSOR_ASSERT(quant_tensor_backend_is_graviton(backend_graviton));

    quant_tensor_backend_graviton_context * ctx = (quant_tensor_backend_graviton_context *) backend_graviton->context;
    if (ctx && ctx->cpu_backend) {
        quant_tensor_backend_cpu_set_n_threads(ctx->cpu_backend, n_threads);
    }
}

// device interface

static const char * quant_tensor_backend_graviton_device_get_name(quant_tensor_backend_dev_t dev) {
    return "GRAVITON";

    QUANT_TENSOR_UNUSED(dev);
}

static const char * quant_tensor_backend_graviton_device_get_description(quant_tensor_backend_dev_t dev) {
    return "AWS Graviton aarch64 CPU (delegates to cpu-backend kernels; unverified)";

    QUANT_TENSOR_UNUSED(dev);
}

static void quant_tensor_backend_graviton_device_get_memory(quant_tensor_backend_dev_t dev, size_t * free, size_t * total) {
    *free  = 0;
    *total = 0;

    QUANT_TENSOR_UNUSED(dev);
}

static enum quant_tensor_backend_dev_type quant_tensor_backend_graviton_device_get_type(quant_tensor_backend_dev_t dev) {
    // Graviton is a CPU family: reporting CPU (not ACCEL/GPU) is the honest
    // device class and matches the cpu-backend delegation above.
    return QUANT_TENSOR_BACKEND_DEVICE_TYPE_CPU;

    QUANT_TENSOR_UNUSED(dev);
}

static void quant_tensor_backend_graviton_device_get_props(quant_tensor_backend_dev_t dev, struct quant_tensor_backend_dev_props * props) {
    props->name        = quant_tensor_backend_graviton_device_get_name(dev);
    props->description = quant_tensor_backend_graviton_device_get_description(dev);
    props->type        = quant_tensor_backend_graviton_device_get_type(dev);
    quant_tensor_backend_graviton_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ false,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ true,
        /* .events                = */ false,
        /* .mmap_support          = */ true,
        /* .fast_async_host_input = */ false,
    };
}

static quant_tensor_backend_t quant_tensor_backend_graviton_device_init_backend(quant_tensor_backend_dev_t dev, const char * params) {
    return quant_tensor_backend_graviton_init();

    QUANT_TENSOR_UNUSED(dev);
    QUANT_TENSOR_UNUSED(params);
}

static quant_tensor_backend_buffer_type_t quant_tensor_backend_graviton_device_get_buffer_type(quant_tensor_backend_dev_t dev) {
    // Delegated cpu buffer type: tensors are host tensors computed by the
    // cpu backend on aarch64.
    return quant_tensor_backend_cpu_buffer_type();

    QUANT_TENSOR_UNUSED(dev);
}

static quant_tensor_backend_buffer_t quant_tensor_backend_graviton_device_buffer_from_host_ptr(quant_tensor_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size) {
    return quant_tensor_backend_cpu_buffer_from_ptr(ptr, size);

    QUANT_TENSOR_UNUSED(dev);
    QUANT_TENSOR_UNUSED(max_tensor_size);
}

static bool quant_tensor_backend_graviton_device_supports_op(quant_tensor_backend_dev_t dev, const struct quant_tensor_tensor * op) {
    // Delegate the decision to the cpu device: this backend claims exactly
    // the operations the cpu backend claims, no more.
    quant_tensor_backend_reg_t cpu_reg = quant_tensor_backend_cpu_reg();
    quant_tensor_backend_dev_t cpu_dev = quant_tensor_backend_reg_dev_get(cpu_reg, 0);
    return quant_tensor_backend_dev_supports_op(cpu_dev, op);

    QUANT_TENSOR_UNUSED(dev);
}

static bool quant_tensor_backend_graviton_device_supports_buft(quant_tensor_backend_dev_t dev, quant_tensor_backend_buffer_type_t buft) {
    quant_tensor_backend_reg_t cpu_reg = quant_tensor_backend_cpu_reg();
    quant_tensor_backend_dev_t cpu_dev = quant_tensor_backend_reg_dev_get(cpu_reg, 0);
    return quant_tensor_backend_dev_supports_buft(cpu_dev, buft);

    QUANT_TENSOR_UNUSED(dev);
}

static const struct quant_tensor_backend_device_i quant_tensor_backend_graviton_device_i = {
    /* .get_name             = */ quant_tensor_backend_graviton_device_get_name,
    /* .get_description      = */ quant_tensor_backend_graviton_device_get_description,
    /* .get_memory           = */ quant_tensor_backend_graviton_device_get_memory,
    /* .get_type             = */ quant_tensor_backend_graviton_device_get_type,
    /* .get_props            = */ quant_tensor_backend_graviton_device_get_props,
    /* .init_backend         = */ quant_tensor_backend_graviton_device_init_backend,
    /* .get_buffer_type      = */ quant_tensor_backend_graviton_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ quant_tensor_backend_graviton_device_buffer_from_host_ptr,
    /* .supports_op          = */ quant_tensor_backend_graviton_device_supports_op,
    /* .supports_buft        = */ quant_tensor_backend_graviton_device_supports_buft,
    /* .offload_op           = */ NULL,
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL,
};

// backend features: delegation is real-path capable on aarch64 but has
// never been built or run there, so support is reported as unverified.
static quant_tensor_backend_feature g_quant_tensor_backend_graviton_features[] = {
    { "training",  "unverified-cpu-delegated" },
    { "inference", "unverified-cpu-delegated" },
    { "verified",  "false" },
    { NULL, NULL },
};

static quant_tensor_backend_feature * quant_tensor_backend_graviton_get_features(quant_tensor_backend_reg_t reg) {
    return g_quant_tensor_backend_graviton_features;

    QUANT_TENSOR_UNUSED(reg);
}

// backend reg interface

static const char * quant_tensor_backend_graviton_reg_get_name(quant_tensor_backend_reg_t reg) {
    return "GRAVITON";

    QUANT_TENSOR_UNUSED(reg);
}

static size_t quant_tensor_backend_graviton_reg_get_device_count(quant_tensor_backend_reg_t reg) {
    return 1;

    QUANT_TENSOR_UNUSED(reg);
}

static quant_tensor_backend_dev_t quant_tensor_backend_graviton_reg_get_device(quant_tensor_backend_reg_t reg, size_t index) {
    QUANT_TENSOR_ASSERT(index == 0);

    static quant_tensor_backend_device quant_tensor_backend_graviton_device = {
        /* .iface   = */ quant_tensor_backend_graviton_device_i,
        /* .reg     = */ reg,
        /* .context = */ nullptr,
    };

    return &quant_tensor_backend_graviton_device;

    QUANT_TENSOR_UNUSED(reg);
    QUANT_TENSOR_UNUSED(index);
}

static void * quant_tensor_backend_graviton_get_proc_address(quant_tensor_backend_reg_t reg, const char * name) {
    if (std::strcmp(name, "quant_tensor_backend_get_features") == 0) {
        return (void *) quant_tensor_backend_graviton_get_features;
    }
    if (std::strcmp(name, "quant_tensor_backend_set_n_threads") == 0) {
        return (void *) quant_tensor_backend_graviton_set_n_threads;
    }
    return NULL;

    QUANT_TENSOR_UNUSED(reg);
}

static const struct quant_tensor_backend_reg_i quant_tensor_backend_graviton_reg_i = {
    /* .get_name         = */ quant_tensor_backend_graviton_reg_get_name,
    /* .get_device_count = */ quant_tensor_backend_graviton_reg_get_device_count,
    /* .get_device       = */ quant_tensor_backend_graviton_reg_get_device,
    /* .get_proc_address = */ quant_tensor_backend_graviton_get_proc_address,
};

quant_tensor_backend_reg_t quant_tensor_backend_graviton_reg(void) {
    static struct quant_tensor_backend_reg quant_tensor_backend_graviton_reg = {
        /* .api_version = */ QUANT_TENSOR_BACKEND_API_VERSION,
        /* .iface       = */ quant_tensor_backend_graviton_reg_i,
        /* .context     = */ NULL,
    };

    return &quant_tensor_backend_graviton_reg;
}

QUANT_TENSOR_BACKEND_DL_IMPL(quant_tensor_backend_graviton_reg)
