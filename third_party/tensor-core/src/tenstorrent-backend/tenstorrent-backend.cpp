// Fusion-native backend (new this wave): TENSTORRENT registration stub.
//
// HONESTY / STATUS: STUB-UNVERIFIED. This translation unit implements only
// the backend registration/interface surface. It implements NO device
// execution path for TENSTORRENT and claims no tensor compute capability.
// - supports_op() returns false for every compute operation (only the
//   no-op view operations shared with other backends return true), so the
//   scheduler must never assign work here.
// - graph_compute() aborts loudly, naming the unsupported operation,
//   instead of silently returning success.
// - Backend features report training=false and inference=false (see
//   get_features below): neither a training nor an inference path exists
//   in this stub.
// Specifics: Tenstorrent execution would go through the TT-Metal device-kernel stack, a kernel-porting project rather than tensor-op dispatch; it is not implemented here. Detection points exist only in this directory's CMakeLists; absent SDK the configure fails cleanly before this file is ever built.

#include "quant_tensor.h"
#include "quant_tensor_impl.h"
#include "quant_tensor_tenstorrent.h"
#include "quant_tensor_backend_impl.h"

#include <cstring>

struct quant_tensor_backend_tenstorrent_context {
    // No device state exists in this stub. The context is kept so the
    // backend lifecycle (init/free) matches other backends exactly.
    int stub_marker = 0;
};

QUANT_TENSOR_NORETURN static void quant_tensor_backend_tenstorrent_loud_fail(struct quant_tensor_tensor * node) {
    QUANT_TENSOR_ABORT("%s: TENSTORRENT backend stub (unverified): unsupported op %s (%s). %s\n",
                       __func__, quant_tensor_op_desc(node), quant_tensor_op_name(node->op), "TT-Metal execution path is not implemented in this stub backend; no Tenstorrent compute is available here");
}

// backend interface

static const char * quant_tensor_backend_tenstorrent_get_name(quant_tensor_backend_t backend) {
    return "TENSTORRENT";

    QUANT_TENSOR_UNUSED(backend);
}

static void quant_tensor_backend_tenstorrent_free(quant_tensor_backend_t backend) {
    quant_tensor_backend_tenstorrent_context * ctx = (quant_tensor_backend_tenstorrent_context *) backend->context;
    delete ctx;
    delete backend;
}

static enum quant_tensor_status quant_tensor_backend_tenstorrent_graph_compute(quant_tensor_backend_t backend, struct quant_tensor_cgraph * cgraph) {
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
                quant_tensor_backend_tenstorrent_loud_fail(node);
        }
    }

    return QUANT_TENSOR_STATUS_SUCCESS;

    QUANT_TENSOR_UNUSED(backend);
}

static struct quant_tensor_backend_i tenstorrent_backend_i = {
    /* .get_name                = */ quant_tensor_backend_tenstorrent_get_name,
    /* .free                    = */ quant_tensor_backend_tenstorrent_free,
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
    /* .graph_compute           = */ quant_tensor_backend_tenstorrent_graph_compute,
    /* .event_record            = */ NULL,
    /* .event_wait              = */ NULL,
    /* .graph_optimize          = */ NULL,
};

static quant_tensor_guid_t quant_tensor_backend_tenstorrent_guid(void) {
    static quant_tensor_guid guid = { 0xa7, 0x19, 0x17, 0x40, 0x64, 0x65, 0xfc, 0x36, 0x10, 0x4f, 0x84, 0x65, 0x95, 0x2b, 0x49, 0x90 };
    return &guid;
}

quant_tensor_backend_t quant_tensor_backend_tenstorrent_init(void) {
    quant_tensor_backend_tenstorrent_context * ctx = new quant_tensor_backend_tenstorrent_context;

    quant_tensor_backend_t backend = new quant_tensor_backend {
        /* .guid    = */ quant_tensor_backend_tenstorrent_guid(),
        /* .iface   = */ tenstorrent_backend_i,
        /* .device  = */ quant_tensor_backend_reg_dev_get(quant_tensor_backend_tenstorrent_reg(), 0),
        /* .context = */ ctx,
    };

    return backend;
}

bool quant_tensor_backend_is_tenstorrent(quant_tensor_backend_t backend) {
    return backend != NULL && quant_tensor_guid_matches(backend->guid, quant_tensor_backend_tenstorrent_guid());
}

// device interface

static const char * quant_tensor_backend_tenstorrent_device_get_name(quant_tensor_backend_dev_t dev) {
    return "TENSTORRENT";

    QUANT_TENSOR_UNUSED(dev);
}

static const char * quant_tensor_backend_tenstorrent_device_get_description(quant_tensor_backend_dev_t dev) {
    return "Tenstorrent via TT-Metal (registration stub; unverified, no compute)";

    QUANT_TENSOR_UNUSED(dev);
}

static void quant_tensor_backend_tenstorrent_device_get_memory(quant_tensor_backend_dev_t dev, size_t * free, size_t * total) {
    // No device memory is reported: this stub owns no device memory.
    *free  = 0;
    *total = 0;

    QUANT_TENSOR_UNUSED(dev);
}

static enum quant_tensor_backend_dev_type quant_tensor_backend_tenstorrent_device_get_type(quant_tensor_backend_dev_t dev) {
    // ACCEL (not GPU) on purpose: a stub device must never be selected by
    // quant_tensor_backend_init_best(), which probes GPU/IGPU/CPU only.
    return QUANT_TENSOR_BACKEND_DEVICE_TYPE_ACCEL;

    QUANT_TENSOR_UNUSED(dev);
}

static void quant_tensor_backend_tenstorrent_device_get_props(quant_tensor_backend_dev_t dev, struct quant_tensor_backend_dev_props * props) {
    props->name        = quant_tensor_backend_tenstorrent_device_get_name(dev);
    props->description = quant_tensor_backend_tenstorrent_device_get_description(dev);
    props->type        = quant_tensor_backend_tenstorrent_device_get_type(dev);
    quant_tensor_backend_tenstorrent_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ false,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ false,
        /* .mmap_support          = */ false,
        /* .fast_async_host_input = */ false,
    };
}

static quant_tensor_backend_t quant_tensor_backend_tenstorrent_device_init_backend(quant_tensor_backend_dev_t dev, const char * params) {
    return quant_tensor_backend_tenstorrent_init();

    QUANT_TENSOR_UNUSED(dev);
    QUANT_TENSOR_UNUSED(params);
}

static quant_tensor_backend_buffer_type_t quant_tensor_backend_tenstorrent_device_get_buffer_type(quant_tensor_backend_dev_t dev) {
    // Host buffer type only as a placeholder so device queries do not
    // dereference NULL. supports_op() below rejects all compute work, so
    // no tensor is ever assigned to this stub device by the scheduler.
    return quant_tensor_backend_cpu_buffer_type();

    QUANT_TENSOR_UNUSED(dev);
}

static quant_tensor_backend_buffer_t quant_tensor_backend_tenstorrent_device_buffer_from_host_ptr(quant_tensor_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size) {
    return quant_tensor_backend_cpu_buffer_from_ptr(ptr, size);

    QUANT_TENSOR_UNUSED(dev);
    QUANT_TENSOR_UNUSED(max_tensor_size);
}

static bool quant_tensor_backend_tenstorrent_device_supports_op(quant_tensor_backend_dev_t dev, const struct quant_tensor_tensor * op) {
    // Training and inference are both unsupported in this stub: every
    // compute operation is rejected here, and graph_compute() aborts
    // loudly by operation name if it is ever called directly.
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

static bool quant_tensor_backend_tenstorrent_device_supports_buft(quant_tensor_backend_dev_t dev, quant_tensor_backend_buffer_type_t buft) {
    return quant_tensor_backend_buft_is_host(buft);

    QUANT_TENSOR_UNUSED(dev);
}

static const struct quant_tensor_backend_device_i quant_tensor_backend_tenstorrent_device_i = {
    /* .get_name             = */ quant_tensor_backend_tenstorrent_device_get_name,
    /* .get_description      = */ quant_tensor_backend_tenstorrent_device_get_description,
    /* .get_memory           = */ quant_tensor_backend_tenstorrent_device_get_memory,
    /* .get_type             = */ quant_tensor_backend_tenstorrent_device_get_type,
    /* .get_props            = */ quant_tensor_backend_tenstorrent_device_get_props,
    /* .init_backend         = */ quant_tensor_backend_tenstorrent_device_init_backend,
    /* .get_buffer_type      = */ quant_tensor_backend_tenstorrent_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ quant_tensor_backend_tenstorrent_device_buffer_from_host_ptr,
    /* .supports_op          = */ quant_tensor_backend_tenstorrent_device_supports_op,
    /* .supports_buft        = */ quant_tensor_backend_tenstorrent_device_supports_buft,
    /* .offload_op           = */ NULL,
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL,
};

// backend features: the trait surface other code can query. Reported false
// means "not supported by this stub", never a silent no-op.
static quant_tensor_backend_feature g_quant_tensor_backend_tenstorrent_features[] = {
    { "training", "false" },
    { "inference", "false" },
    { "stub", "true" },
    { "verified", "false" },
    { NULL, NULL },
};

static quant_tensor_backend_feature * quant_tensor_backend_tenstorrent_get_features(quant_tensor_backend_reg_t reg) {
    return g_quant_tensor_backend_tenstorrent_features;

    QUANT_TENSOR_UNUSED(reg);
}

// backend reg interface

static const char * quant_tensor_backend_tenstorrent_reg_get_name(quant_tensor_backend_reg_t reg) {
    return "TENSTORRENT";

    QUANT_TENSOR_UNUSED(reg);
}

static size_t quant_tensor_backend_tenstorrent_reg_get_device_count(quant_tensor_backend_reg_t reg) {
    return 1;

    QUANT_TENSOR_UNUSED(reg);
}

static quant_tensor_backend_dev_t quant_tensor_backend_tenstorrent_reg_get_device(quant_tensor_backend_reg_t reg, size_t index) {
    QUANT_TENSOR_ASSERT(index == 0);

    static quant_tensor_backend_device quant_tensor_backend_tenstorrent_device = {
        /* .iface   = */ quant_tensor_backend_tenstorrent_device_i,
        /* .reg     = */ reg,
        /* .context = */ nullptr,
    };

    return &quant_tensor_backend_tenstorrent_device;

    QUANT_TENSOR_UNUSED(reg);
    QUANT_TENSOR_UNUSED(index);
}

static void * quant_tensor_backend_tenstorrent_get_proc_address(quant_tensor_backend_reg_t reg, const char * name) {
    if (std::strcmp(name, "quant_tensor_backend_get_features") == 0) {
        return (void *) quant_tensor_backend_tenstorrent_get_features;
    }
    return NULL;

    QUANT_TENSOR_UNUSED(reg);
}

static const struct quant_tensor_backend_reg_i quant_tensor_backend_tenstorrent_reg_i = {
    /* .get_name         = */ quant_tensor_backend_tenstorrent_reg_get_name,
    /* .get_device_count = */ quant_tensor_backend_tenstorrent_reg_get_device_count,
    /* .get_device       = */ quant_tensor_backend_tenstorrent_reg_get_device,
    /* .get_proc_address = */ quant_tensor_backend_tenstorrent_get_proc_address,
};

quant_tensor_backend_reg_t quant_tensor_backend_tenstorrent_reg(void) {
    static struct quant_tensor_backend_reg quant_tensor_backend_tenstorrent_reg = {
        /* .api_version = */ QUANT_TENSOR_BACKEND_API_VERSION,
        /* .iface       = */ quant_tensor_backend_tenstorrent_reg_i,
        /* .context     = */ NULL,
    };

    return &quant_tensor_backend_tenstorrent_reg;
}

QUANT_TENSOR_BACKEND_DL_IMPL(quant_tensor_backend_tenstorrent_reg)
