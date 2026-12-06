#include "quant_tensor_remoting.h"
#include "quant_tensor_virtgpu.h"

#include <iostream>
#include <mutex>

void quant_tensor_virtgpu_cleanup(virtgpu * gpu);

static virtgpu * apir_initialize() {
    static virtgpu *         gpu         = NULL;
    static std::atomic<bool> initialized = false;

    if (initialized) {
        // fast track
        return gpu;
    }

    {
        static std::mutex           mutex;
        std::lock_guard<std::mutex> lock(mutex);

        if (initialized) {
            // thread safe
            return gpu;
        }

        gpu = create_virtgpu();
        if (!gpu) {
            initialized = true;
            return NULL;
        }

        // Pre-fetch and cache all device information, it will not change
        gpu->cached_device_info.description = apir_device_get_description(gpu);
        if (!gpu->cached_device_info.description) {
            QUANT_TENSOR_ABORT(QUANT_TENSOR_VIRTGPU "%s: failed to initialize the virtgpu device description", __func__);
        }
        gpu->cached_device_info.device_count = apir_device_get_count(gpu);
        gpu->cached_device_info.type         = apir_device_get_type(gpu);

        {
            // Get the remote name and create prefixed version
            char * rmt_device_name = apir_device_get_name(gpu);
            if (!rmt_device_name) {
                QUANT_TENSOR_ABORT(QUANT_TENSOR_VIRTGPU "%s: failed to get the virtgpu device name", __func__);
            }

            size_t device_name_len       = strlen(rmt_device_name) + 11;  // "[virtgpu] " + null terminator
            gpu->cached_device_info.name = (char *) malloc(device_name_len);
            if (!gpu->cached_device_info.name) {
                free(rmt_device_name);
                QUANT_TENSOR_ABORT(QUANT_TENSOR_VIRTGPU "%s: failed to allocate memory for prefixed device name", __func__);
            }
            snprintf(gpu->cached_device_info.name, device_name_len, "[virtgpu] %s", rmt_device_name);
            free(rmt_device_name);
        }

        apir_device_get_memory(gpu, &gpu->cached_device_info.memory_free, &gpu->cached_device_info.memory_total);

        apir_buffer_type_host_handle_t buft_host_handle = apir_device_get_buffer_type(gpu);
        gpu->cached_buffer_type.host_handle             = buft_host_handle;
        {
            // Get the remote name and create prefixed version
            char * rmt_name = apir_buffer_type_get_name(gpu, buft_host_handle);
            if (!rmt_name) {
                QUANT_TENSOR_ABORT(QUANT_TENSOR_VIRTGPU "%s: failed to get the virtgpu buffer type name", __func__);
            }

            size_t prefixed_len          = strlen(rmt_name) + 11;  // "[virtgpu] " + null terminator
            gpu->cached_buffer_type.name = (char *) malloc(prefixed_len);
            if (!gpu->cached_buffer_type.name) {
                free(rmt_name);
                QUANT_TENSOR_ABORT(QUANT_TENSOR_VIRTGPU "%s: failed to allocate memory for prefixed buffer type name", __func__);
            }
            snprintf(gpu->cached_buffer_type.name, prefixed_len, "[virtgpu] %s", rmt_name);
            free(rmt_name);
        }

        gpu->cached_buffer_type.alignment = apir_buffer_type_get_alignment(gpu, buft_host_handle);
        gpu->cached_buffer_type.max_size  = apir_buffer_type_get_max_size(gpu, buft_host_handle);

        initialized = true;
    }

    return gpu;
}

static int quant_tensor_backend_remoting_get_device_count() {
    virtgpu * gpu = apir_initialize();
    if (!gpu) {
        return 0;
    }

    return gpu->cached_device_info.device_count;
}

static size_t quant_tensor_backend_remoting_reg_get_device_count(quant_tensor_backend_reg_t reg) {
    UNUSED(reg);

    return quant_tensor_backend_remoting_get_device_count();
}

static std::vector<quant_tensor_backend_dev_t> devices;

quant_tensor_backend_dev_t quant_tensor_backend_remoting_get_device(size_t device) {
    QUANT_TENSOR_ASSERT(device < devices.size());
    return devices[device];
}

static void quant_tensor_backend_remoting_reg_init_devices(quant_tensor_backend_reg_t reg) {
    if (devices.size() > 0) {
        QUANT_TENSOR_LOG_INFO(QUANT_TENSOR_VIRTGPU "%s: already initialized\n", __func__);
        return;
    }

    virtgpu * gpu = apir_initialize();
    if (!gpu) {
        QUANT_TENSOR_LOG_ERROR(QUANT_TENSOR_VIRTGPU "%s: apir_initialize failed\n", __func__);
        return;
    }

    static std::atomic<bool> initialized = false;

    if (initialized) {
        return;  // fast track
    }

    {
        static std::mutex           mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialized) {
            for (int i = 0; i < quant_tensor_backend_remoting_get_device_count(); i++) {
                quant_tensor_backend_remoting_device_context * ctx       = new quant_tensor_backend_remoting_device_context;
                char                                   desc[256] = "quant-tensor-virtgpu API Remoting device";

                ctx->device      = i;
                ctx->name        = QUANT_TENSOR_VIRTGPU_NAME + std::to_string(i);
                ctx->description = desc;
                ctx->gpu         = gpu;

                quant_tensor_backend_dev_t dev = new quant_tensor_backend_device{
                    /* .iface   = */ quant_tensor_backend_remoting_device_interface,
                    /* .reg     = */ reg,
                    /* .context = */ ctx,
                };
                devices.push_back(dev);
            }
            initialized = true;
        }
    }
}

static quant_tensor_backend_dev_t quant_tensor_backend_remoting_reg_get_device(quant_tensor_backend_reg_t reg, size_t device) {
    UNUSED(reg);

    return quant_tensor_backend_remoting_get_device(device);
}

static const char * quant_tensor_backend_remoting_reg_get_name(quant_tensor_backend_reg_t reg) {
    UNUSED(reg);

    return QUANT_TENSOR_VIRTGPU_NAME;
}

static const quant_tensor_backend_reg_i quant_tensor_backend_remoting_reg_i = {
    /* .get_name         = */ quant_tensor_backend_remoting_reg_get_name,
    /* .get_device_count = */ quant_tensor_backend_remoting_reg_get_device_count,
    /* .get_device       = */ quant_tensor_backend_remoting_reg_get_device,
    /* .get_proc_address = */ NULL,
};

quant_tensor_backend_reg_t quant_tensor_backend_virtgpu_reg() {
    virtgpu * gpu = apir_initialize();
    if (!gpu) {
        QUANT_TENSOR_LOG_ERROR(QUANT_TENSOR_VIRTGPU "%s: virtgpu_apir_initialize failed\n", __func__);
    }

    static quant_tensor_backend_reg reg = {
        /* .api_version = */ QUANT_TENSOR_BACKEND_API_VERSION,
        /* .iface       = */ quant_tensor_backend_remoting_reg_i,
        /* .context     = */ gpu,
    };

    static bool initialized = false;
    if (initialized) {
        return &reg;
    }
    initialized = true;

    quant_tensor_backend_remoting_reg_init_devices(&reg);

    return &reg;
}

// public function, not exposed in the QUANT_TENSOR interface at the moment
void quant_tensor_virtgpu_cleanup(virtgpu * gpu) {
    if (gpu->cached_device_info.name) {
        free(gpu->cached_device_info.name);
        gpu->cached_device_info.name = NULL;
    }
    if (gpu->cached_device_info.description) {
        free(gpu->cached_device_info.description);
        gpu->cached_device_info.description = NULL;
    }
    if (gpu->cached_buffer_type.name) {
        free(gpu->cached_buffer_type.name);
        gpu->cached_buffer_type.name = NULL;
    }

    mtx_destroy(&gpu->data_shmem_mutex);
}

QUANT_TENSOR_BACKEND_DL_IMPL(quant_tensor_backend_virtgpu_reg)
