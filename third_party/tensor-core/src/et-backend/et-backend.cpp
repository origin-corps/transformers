#include "quant_tensor_et.h"

#include "quant_tensor_backend_impl.h"
#include "quant_tensor_backend.h"
#include "et-backend-common.h"
#include "et-backend-kernels.h"
#include "et-backend-memops.h"
#include "et-backend-ops.h"
#include "quant_tensor_impl.h"
#include "quant_tensor.h"

#include <stdarg.h>

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if __has_include(<filesystem>)
#    include <filesystem>
namespace fs = std::filesystem;
#elif __has_include(<experimental/filesystem>)
#    include <experimental/filesystem>
namespace fs = std::experimental::filesystem;
#else
#    error "cannot include the filesystem library"
#endif

/*
 * quant_tensor_et_dump_tensor_metadata
 * @brief prints the metadata of a single tensorf
 */
static void quant_tensor_et_dump_tensor_metadata(const quant_tensor_tensor * ggtensor, size_t indent_level, const char * title) {
    std::string spaces(indent_level, ' ');
    fprintf(stderr,
            "%s%s: %s\n"
            "%s  type: %s\n"
            "%s  ne: %lld %lld %lld %lld\n"
            "%s  nb: %zu %zu %zu %zu\n"
            "%s  op: %s\n"
            "%s  data: %p\n"
            "%s  src0: %p\n",
            spaces.c_str(), title, ggtensor->name, spaces.c_str(), quant_tensor_type_name(ggtensor->type), spaces.c_str(), (long long) ggtensor->ne[0],
            (long long) ggtensor->ne[1], (long long) ggtensor->ne[2], (long long) ggtensor->ne[3], spaces.c_str(),
            ggtensor->nb[0], ggtensor->nb[1], ggtensor->nb[2], ggtensor->nb[3], spaces.c_str(), quant_tensor_op_name(ggtensor->op),
            spaces.c_str(), ggtensor->data, spaces.c_str(), (void *) ggtensor->src[0]);
}

/*
 * quant_tensor_et_dump_operator_metadata
 * @brief prints the metadata of a single tensor (or operator) including it's input and views
 */
static void quant_tensor_et_dump_operator_metadata(const quant_tensor_tensor * ggtensor) {
    QUANT_TENSOR_ASSERT(ggtensor != NULL);
    quant_tensor_et_dump_tensor_metadata(ggtensor, 0, "QUANT_TENSOR tensor");
    for (int i = 0; i < QUANT_TENSOR_MAX_SRC && ggtensor->src[i]; i++) {
        char arr[16];
        int  n = snprintf(arr, sizeof(arr), "src[%i]->name", i);
        QUANT_TENSOR_ASSERT((unsigned) n < sizeof(arr) && "printed too much data to stack buffer");
        quant_tensor_et_dump_tensor_metadata(ggtensor->src[i], 2, arr);
    }
    if (ggtensor->view_src) {
        quant_tensor_et_dump_tensor_metadata(ggtensor, 2, "view_src");
    }
}

static struct quant_tensor_et_driver {
    std::shared_ptr<dev::IDeviceLayer>                device_layer;
    std::shared_ptr<rt::IRuntime>                     runtime;
    std::unique_ptr<std::ofstream>                    profile_stream;
    std::unique_ptr<std::ofstream>                    kernel_id_stream;
    std::vector<std::pair<std::string, rt::KernelId>> kernel_map;
    bool                                              profiling_enabled = false;
} _drv;

// Check at runtime environment variables for paths likely holding ET toolchain with sysemu elf files
static std::string quant_tensor_et_get_default_et_path() {
    // List of environment variables to check in order of preference
    const char * const env_vars[] = { "ET_TOOLCHAIN", "TOOLCHAIN_ROOT" };

    for (const char * var : env_vars) {
        if (const char * et_path = std::getenv(var)) {
            if (et_path && *et_path != '\0') {
                return fs::path(et_path).string();
            }
        }
    }

    // Otherwise assume default
    return fs::path("/opt/et").string();
}

// config when using sysemu instead of PCIe hardware device
// adapted from `ainekko/et-platform/esperanto-tools-libs/tools/src/bench.cpp`
static inline auto quant_tensor_et_get_default_sysemu_options() {
    constexpr uint64_t kSysEmuMaxCycles        = std::numeric_limits<uint64_t>::max();
    constexpr uint64_t kSysEmuMinionShiresMask = 0x1FFFFFFFFu;
    const std::string  et_path                 = quant_tensor_et_get_default_et_path() + "/";

    emu::SysEmuOptions sysEmuOptions;

    // Construct all paths
    sysEmuOptions.bootromTrampolineToBL2ElfPath =
        et_path + "lib/esperanto-fw/BootromTrampolineToBL2/BootromTrampolineToBL2.elf";
    sysEmuOptions.spBL2ElfPath =
        et_path + "lib/esperanto-fw/ServiceProcessorBL2/fast-boot/ServiceProcessorBL2_fast-boot.elf";
    sysEmuOptions.machineMinionElfPath = et_path + "lib/esperanto-fw/MachineMinion/MachineMinion.elf";
    sysEmuOptions.masterMinionElfPath  = et_path + "lib/esperanto-fw/MasterMinion/MasterMinion.elf";
    sysEmuOptions.workerMinionElfPath  = et_path + "lib/esperanto-fw/WorkerMinion/WorkerMinion.elf";
    sysEmuOptions.executablePath       = et_path + "bin/sys_emu";

    // Check that each path has a valid existing non-zero file otherwise emulator just silently hangs
    const std::vector<std::string> required_files = {
        sysEmuOptions.bootromTrampolineToBL2ElfPath, sysEmuOptions.spBL2ElfPath,
        sysEmuOptions.machineMinionElfPath,          sysEmuOptions.masterMinionElfPath,
        sysEmuOptions.workerMinionElfPath,           sysEmuOptions.executablePath,
    };

    for (const auto & file : required_files) {
        if (!fs::exists(file) || fs::file_size(file) == 0) {
            // Check that each path has a valid existing non-zero file otherwise emulator just silently hangs
            QUANT_TENSOR_LOG_ERROR("ET: Unable to find required sysemu file: %s", file.c_str());
            QUANT_TENSOR_LOG_ERROR("ET: Confirm et-platform is correctly installed at configured path.");
            abort();
        }
    }

    sysEmuOptions.runDir           = (fs::current_path().string() + "/");
    sysEmuOptions.maxCycles        = kSysEmuMaxCycles;
    sysEmuOptions.minionShiresMask = kSysEmuMinionShiresMask;
    sysEmuOptions.puUart0Path      = sysEmuOptions.runDir + "pu_uart0_tx.log";
    sysEmuOptions.puUart1Path      = sysEmuOptions.runDir + "pu_uart1_tx.log";
    sysEmuOptions.spUart0Path      = sysEmuOptions.runDir + "spio_uart0_tx.log";
    sysEmuOptions.spUart1Path      = sysEmuOptions.runDir + "spio_uart1_tx.log";
    sysEmuOptions.startGdb         = false;
    sysEmuOptions.memcheck         = false;

    return sysEmuOptions;
}

// Forward declaration
static void quant_tensor_et_driver_cleanup();

static bool quant_tensor_et_driver_init() {
    if (_drv.runtime != nullptr) {
        assert(_drv.device_layer != nullptr);
    } else {
        try {
#if defined QUANT_TENSOR_ET_SYSEMU && QUANT_TENSOR_ET_SYSEMU
            // For emulator device using sysEmuOptions provided by function above enabled compiling with `-DQUANT_TENSOR_ET_SYSEMU=ON`
            _drv.device_layer = dev::IDeviceLayer::createSysEmuDeviceLayer(quant_tensor_et_get_default_sysemu_options());
#else
            // For physical PCIe device
            _drv.device_layer = dev::IDeviceLayer::createPcieDeviceLayer();
#endif  // QUANT_TENSOR_ET_SYSEMU

            _drv.runtime = rt::IRuntime::create(_drv.device_layer);

            // Initialize profiler if requested via environment variable
            const char * profile_path = getenv("QUANT_TENSOR_ET_PROFILE");
            if (profile_path) {
                std::string output_path    = std::string(profile_path) + "/et_runtime_trace.json";
                std::string kernel_id_path = std::string(profile_path) + "/kernel_id.json";

                _drv.profile_stream   = std::make_unique<std::ofstream>(output_path);
                _drv.kernel_id_stream = std::make_unique<std::ofstream>(kernel_id_path);
                if (!_drv.profile_stream->is_open()) {
                    QUANT_TENSOR_LOG_ERROR("ET: Failed to open profiling output file: %s", output_path.c_str());
                    abort();
                }
                if (!_drv.kernel_id_stream->is_open()) {
                    QUANT_TENSOR_LOG_ERROR("ET: Failed to open profiling kernel map: %s", kernel_id_path.c_str());
                    abort();
                }

                auto * profiler = _drv.runtime->getProfiler();
                profiler->start(*_drv.profile_stream, rt::IProfiler::OutputType::Json);
                _drv.profiling_enabled = true;
                QUANT_TENSOR_LOG_INFO("ET: Runtime profiler started (JSON format)");

                // Register cleanup at program exit
                std::atexit(quant_tensor_et_driver_cleanup);
            }
        } catch (const std::exception & e) {
            QUANT_TENSOR_LOG_ERROR("quant_tensor_et: %s", e.what());
            if (_drv.device_layer != nullptr) {
                _drv.device_layer.reset();
            }
            if (_drv.runtime != nullptr) {
                _drv.runtime.reset();
            }
            return false;
        }
    }
    return true;
}

static std::shared_ptr<dev::IDeviceLayer> quant_tensor_et_devicelayer() {
    return _drv.device_layer;
}

std::shared_ptr<rt::IRuntime> quant_tensor_et_runtime() {
    return _drv.runtime;
}

static void quant_tensor_et_driver_cleanup() {
    if (_drv.profiling_enabled && _drv.runtime) {
        QUANT_TENSOR_LOG_INFO("ET: Stopping runtime profiler");
        auto * profiler = _drv.runtime->getProfiler();
        profiler->stop();
        _drv.profiling_enabled = false;

        if (_drv.profile_stream) {
            _drv.profile_stream->close();
            _drv.profile_stream.reset();
        }

        // Save kernel map
        if (_drv.kernel_id_stream && !_drv.kernel_map.empty()) {
            auto & os = *_drv.kernel_id_stream;
            // QT-UNVERIFIED-GPU: Manual JSON construction. Not pretty but removes dependency
            os << "{\n";
            for (size_t i = 0; i < _drv.kernel_map.size(); i++) {
                os << "  \"" << _drv.kernel_map[i].first << "\": " << (int) _drv.kernel_map[i].second;
                if (i + 1 < _drv.kernel_map.size()) {
                    os << ",";
                }
                os << "\n";
            }
            os << "}\n";
            _drv.kernel_id_stream->close();
            _drv.kernel_id_stream.reset();
        }
    }
}

static quant_tensor_backend_dev_t quant_tensor_backend_et_reg_get_device(quant_tensor_backend_reg_t reg, size_t devidx);

static void quant_tensor_backend_et_buffer_free_buffer(quant_tensor_backend_buffer_t buffer) {
    quant_tensor_backend_et_buffer_context * ctx = (quant_tensor_backend_et_buffer_context *) buffer->context;
    if (ctx->data != nullptr) {
        std::shared_ptr<rt::IRuntime> runtime = quant_tensor_et_runtime();
        if (runtime) {
            runtime->freeDevice(ctx->rtid, static_cast<std::byte *>(ctx->data));
        }
    }
    delete ctx;
}

static void * quant_tensor_backend_et_buffer_get_base(quant_tensor_backend_buffer_t buffer) {
    quant_tensor_backend_et_buffer_context * ctx = (quant_tensor_backend_et_buffer_context *) buffer->context;
    return ctx->data;
}

static quant_tensor_status quant_tensor_backend_et_buffer_init_tensor(quant_tensor_backend_buffer_t buffer, quant_tensor_tensor * tensor) {
    // View tensors share buffer with their view_src, no additional initialization needed
    if (tensor->view_src != NULL) {
        return QUANT_TENSOR_STATUS_SUCCESS;
    }

    const size_t original_size = quant_tensor_nbytes(tensor);
    const size_t padded_size   = quant_tensor_backend_buft_get_alloc_size(buffer->buft, tensor);

    // Clear padding bytes to avoid NaN values
    // QT-UNVERIFIED-GPU: Martin - do we need this?
    if (padded_size > original_size) {
        const size_t padding_size = padded_size - original_size;

        // Get device context to access memops kernel
        quant_tensor_backend_et_device_context * dev_ctx = (quant_tensor_backend_et_device_context *) buffer->buft->device->context;
        if (!dev_ctx) {
            QUANT_TENSOR_LOG_ERROR("ET: Failed to get device context for padding clear");
            return QUANT_TENSOR_STATUS_FAILED;
        }

        // Use device-side memset kernel for efficient padding clear
        std::byte * padding_ptr = static_cast<std::byte *>(tensor->data) + original_size;
        if (!quant_tensor_et_memset(dev_ctx, padding_ptr, 0, padding_size)) {
            QUANT_TENSOR_LOG_ERROR("ET: Failed to clear padding using memset kernel for tensor %s", tensor->name);
            return QUANT_TENSOR_STATUS_FAILED;
        }
    }

    return QUANT_TENSOR_STATUS_SUCCESS;
}

static void quant_tensor_backend_et_buffer_set_tensor(quant_tensor_backend_buffer_t buffer,
                                              quant_tensor_tensor *         tensor,
                                              const void *          data,
                                              size_t                offset,
                                              size_t                size) {
    std::shared_ptr<rt::IRuntime> runtime = quant_tensor_et_runtime();
    if (!runtime) {
        return;
    }

    // Create short-lived stream for this transfer
    quant_tensor_backend_et_device_context * dev_ctx = (quant_tensor_backend_et_device_context *) buffer->buft->device->context;
    rt::StreamId                     stream  = dev_ctx->default_stream;

    std::byte *       dst_ptr = static_cast<std::byte *>(tensor->data) + offset;
    const std::byte * src_ptr = static_cast<const std::byte *>(data);

    rt::EventId event = runtime->memcpyHostToDevice(stream, src_ptr, dst_ptr, size, true /*barrier*/);

    runtime->waitForEvent(event);
}

static void quant_tensor_backend_et_buffer_get_tensor(quant_tensor_backend_buffer_t buffer,
                                              const quant_tensor_tensor *   tensor,
                                              void *                data,
                                              size_t                offset,
                                              size_t                size) {
    std::shared_ptr<rt::IRuntime> runtime = quant_tensor_et_runtime();
    if (!runtime) {
        return;
    }

    quant_tensor_backend_et_device_context * dev_ctx = (quant_tensor_backend_et_device_context *) buffer->buft->device->context;
    rt::StreamId                     stream  = dev_ctx->default_stream;

    const std::byte * src_ptr = static_cast<const std::byte *>(tensor->data) + offset;
    std::byte *       dst_ptr = static_cast<std::byte *>(data);

    rt::EventId event = runtime->memcpyDeviceToHost(stream, src_ptr, dst_ptr, size, true /*barrier*/);

    runtime->waitForEvent(event);
}

static bool quant_tensor_backend_et_buffer_cpy_tensor(quant_tensor_backend_buffer_t buffer,
                                              const quant_tensor_tensor *   src,
                                              quant_tensor_tensor *         dst) {
    QUANT_TENSOR_UNUSED(buffer);
    QUANT_TENSOR_UNUSED(src);
    QUANT_TENSOR_UNUSED(dst);
    return false;
}

static void quant_tensor_backend_et_buffer_clear(quant_tensor_backend_buffer_t buffer, uint8_t value) {
    quant_tensor_backend_et_buffer_context * ctx = (quant_tensor_backend_et_buffer_context *) buffer->context;

    if (ctx->size == 0 || ctx->data == nullptr) {
        return;
    }

    // Get device context to access memops kernel
    quant_tensor_backend_et_device_context * dev_ctx = (quant_tensor_backend_et_device_context *) buffer->buft->device->context;
    if (!dev_ctx) {
        QUANT_TENSOR_LOG_ERROR("ET: Failed to get device context for buffer clear");
        return;
    }

    // Use device-side memset kernel for efficient clearing
    if (!quant_tensor_et_memset(dev_ctx, ctx->data, value, ctx->size)) {
        QUANT_TENSOR_LOG_ERROR("ET: buffer_clear failed using memset kernel");
        return;
    }

    QUANT_TENSOR_LOG_DEBUG("ET: Buffer cleared successfully using memops kernel");
}

static const struct quant_tensor_backend_buffer_i quant_tensor_backend_et_buffer_i = {
    /* .free_buffer     = */ quant_tensor_backend_et_buffer_free_buffer,
    /* .get_base        = */ quant_tensor_backend_et_buffer_get_base,
    /* .init_tensor     = */ quant_tensor_backend_et_buffer_init_tensor,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ quant_tensor_backend_et_buffer_set_tensor,
    /* .get_tensor      = */ quant_tensor_backend_et_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ quant_tensor_backend_et_buffer_cpy_tensor,
    /* .clear           = */ quant_tensor_backend_et_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

static const char * quant_tensor_backend_et_buffer_type_get_name(quant_tensor_backend_buffer_type_t buft) {
    QUANT_TENSOR_UNUSED(buft);
    return QUANT_TENSOR_ET_NAME;
}

static quant_tensor_backend_buffer_t quant_tensor_backend_et_buffer_type_alloc_buffer(quant_tensor_backend_buffer_type_t buft, size_t size) {
    quant_tensor_backend_et_buffer_type_context * btctx = (quant_tensor_backend_et_buffer_type_context *) buft->context;

    quant_tensor_backend_et_buffer_context * ctx = new quant_tensor_backend_et_buffer_context;
    ctx->devidx                          = btctx->devidx;
    ctx->size                            = size;

    std::shared_ptr<rt::IRuntime> runtime = quant_tensor_et_runtime();
    if (!runtime) {
        delete ctx;
        return nullptr;
    }

    std::vector<rt::DeviceId> rtids = runtime->getDevices();
    if (static_cast<size_t>(btctx->devidx) >= rtids.size()) {
        delete ctx;
        return nullptr;
    }
    ctx->rtid = rtids[btctx->devidx];

    ctx->data = runtime->mallocDevice(ctx->rtid, size);
    if (ctx->data == nullptr) {
        delete ctx;
        return nullptr;
    }

    return quant_tensor_backend_buffer_init(buft, quant_tensor_backend_et_buffer_i, ctx, size);
}

static size_t quant_tensor_backend_et_buffer_type_get_alignment(quant_tensor_backend_buffer_type_t buft) {
    std::shared_ptr<rt::IRuntime> runtime = quant_tensor_et_runtime();
    if (!runtime || !buft->device) {
        return QUANT_TENSOR_MEM_ALIGN;
    }

    quant_tensor_backend_et_device_context * dev_ctx = (quant_tensor_backend_et_device_context *) buft->device->context;
    rt::DeviceProperties             prop    = runtime->getDeviceProperties(dev_ctx->rtid);
    return prop.cacheLineSize_;
}

static size_t quant_tensor_backend_et_buffer_type_get_max_size(quant_tensor_backend_buffer_type_t buft) {
    if (buft->device) {
        quant_tensor_backend_et_device_context * dev_ctx = (quant_tensor_backend_et_device_context *) buft->device->context;
        return dev_ctx->total_mem;
    }
    return SIZE_MAX;
}

static size_t quant_tensor_backend_et_buffer_type_get_alloc_size(quant_tensor_backend_buffer_type_t buft, const quant_tensor_tensor * tensor) {
    QUANT_TENSOR_UNUSED(buft);
    return quant_tensor_nbytes_pad(tensor);
}

static bool quant_tensor_backend_et_buffer_type_is_host(quant_tensor_backend_buffer_type_t buft) {
    QUANT_TENSOR_UNUSED(buft);
    return false;
}

static const struct quant_tensor_backend_buffer_type_i quant_tensor_backend_et_buffer_type_i = {
    /* .get_name            = */ quant_tensor_backend_et_buffer_type_get_name,
    /* .alloc_buffer        = */ quant_tensor_backend_et_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ quant_tensor_backend_et_buffer_type_get_alignment,
    /* .get_max_size        = */ quant_tensor_backend_et_buffer_type_get_max_size,
    /* .get_alloc_size      = */ quant_tensor_backend_et_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ quant_tensor_backend_et_buffer_type_is_host,
};

static const char * quant_tensor_backend_et_get_name(quant_tensor_backend_t backend) {
    QUANT_TENSOR_UNUSED(backend);
    return QUANT_TENSOR_ET_NAME;
}

static void quant_tensor_backend_et_free(quant_tensor_backend_t backend) {
    quant_tensor_backend_et_context *     et_ctx  = (quant_tensor_backend_et_context *) backend->context;
    std::shared_ptr<rt::IRuntime> runtime = quant_tensor_et_runtime();

    // Clean up kernels on this device before freeing backend
    quant_tensor_backend_dev_t dev = quant_tensor_backend_et_reg_get_device(quant_tensor_backend_et_reg(), et_ctx->devidx);
    if (dev && dev->context) {
        quant_tensor_backend_et_device_context * dev_ctx = (quant_tensor_backend_et_device_context *) dev->context;

        if (_drv.profiling_enabled) {
            auto kernels = quant_tensor_et_get_loaded_kernels(dev_ctx);
            _drv.kernel_map.insert(_drv.kernel_map.end(), kernels.begin(), kernels.end());
        }

        quant_tensor_et_unload_all_kernels(dev_ctx);

        if (runtime) {
            if (dev_ctx->trace_buffer) {
                runtime->freeDevice(dev_ctx->rtid, dev_ctx->trace_buffer);
                dev_ctx->trace_buffer = nullptr;
            }
            // Drain any in-flight uberkernel launches before freeing the
            // device buffers they read from.
            runtime->waitForStream(dev_ctx->default_stream);
            for (auto & slot : dev_ctx->uberkernel.slots) {
                if (slot.device_insts) {
                    runtime->freeDevice(dev_ctx->rtid, slot.device_insts);
                    slot.device_insts = nullptr;
                }
                if (slot.device_params) {
                    runtime->freeDevice(dev_ctx->rtid, slot.device_params);
                    slot.device_params = nullptr;
                }
                slot.has_pending = false;
            }
        }
    }

    delete et_ctx;
    delete backend;
}

static quant_tensor_backend_buffer_type_t quant_tensor_backend_et_get_default_buffer_type(quant_tensor_backend_t backend) {
    quant_tensor_backend_et_context * et_ctx = (quant_tensor_backend_et_context *) backend->context;

    return quant_tensor_backend_et_buffer_type(et_ctx->devidx);
}

static void quant_tensor_backend_et_set_tensor_async(quant_tensor_backend_t backend,
                                             quant_tensor_tensor *  tensor,
                                             const void *   data,
                                             size_t         offset,
                                             size_t         size) {
    std::shared_ptr<rt::IRuntime> runtime = quant_tensor_et_runtime();
    if (!runtime) {
        return;
    }

    quant_tensor_backend_et_device_context * dev_ctx = (quant_tensor_backend_et_device_context *) backend->device->context;
    rt::StreamId                     stream  = dev_ctx->default_stream;

    std::byte *       dst_ptr = static_cast<std::byte *>(tensor->data) + offset;
    const std::byte * src_ptr = static_cast<const std::byte *>(data);

    runtime->memcpyHostToDevice(stream, src_ptr, dst_ptr, size, true /*barrier*/);
}

static void quant_tensor_backend_et_get_tensor_async(quant_tensor_backend_t      backend,
                                             const quant_tensor_tensor * tensor,
                                             void *              data,
                                             size_t              offset,
                                             size_t              size) {
    std::shared_ptr<rt::IRuntime> runtime = quant_tensor_et_runtime();
    if (!runtime) {
        return;
    }

    quant_tensor_backend_et_device_context * dev_ctx = (quant_tensor_backend_et_device_context *) backend->device->context;
    rt::StreamId                     stream  = dev_ctx->default_stream;

    const std::byte * src_ptr = static_cast<const std::byte *>(tensor->data) + offset;
    std::byte *       dst_ptr = static_cast<std::byte *>(data);

    runtime->memcpyDeviceToHost(stream, src_ptr, dst_ptr, size, true /*barrier*/);
}

static bool quant_tensor_backend_et_cpy_tensor_async(quant_tensor_backend_t      backend_src,
                                             quant_tensor_backend_t      backend_dst,
                                             const quant_tensor_tensor * src,
                                             quant_tensor_tensor *       dst) {
    QUANT_TENSOR_UNUSED(backend_src);
    QUANT_TENSOR_UNUSED(backend_dst);
    QUANT_TENSOR_UNUSED(src);
    QUANT_TENSOR_UNUSED(dst);
    return false;
}

static void quant_tensor_backend_et_synchronize(quant_tensor_backend_t backend) {
    std::shared_ptr<rt::IRuntime> runtime = quant_tensor_et_runtime();
    if (!runtime) {
        return;
    }

    quant_tensor_backend_et_device_context * dev_ctx = (quant_tensor_backend_et_device_context *) backend->device->context;
    runtime->waitForStream(dev_ctx->default_stream);

    auto errors = runtime->retrieveStreamErrors(dev_ctx->default_stream);
    if (errors.empty()) {
        return;
    }
    for (const auto & err : errors) {
        QUANT_TENSOR_LOG_ERROR("ET: stream error detected at synchronization point. Code: %d,Type: %d\n", (int) err.errorCode_,
                       (int) err.errorContext_.value()[0].type_);
    }
    abort();
}

static bool quant_tensor_et_can_fuse(const quant_tensor_cgraph * cgraph, int node_idx, std::initializer_list<quant_tensor_op> ops) {
    if (!quant_tensor_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if (ops.size() == 2 && ops.begin()[0] == QUANT_TENSOR_OP_MUL_MAT && ops.begin()[1] == QUANT_TENSOR_OP_ADD) {
        const quant_tensor_tensor * mm  = cgraph->nodes[node_idx];
        const quant_tensor_tensor * add = cgraph->nodes[node_idx + 1];

        // Only Q8_0 weights x F32 activations -> F32 (the kernel that has
        // the bias path).  Other MM variants must wait for their own kernel
        // bias support.
        if (mm->type != QUANT_TENSOR_TYPE_F32 || mm->src[0]->type != QUANT_TENSOR_TYPE_Q8_0 || mm->src[1]->type != QUANT_TENSOR_TYPE_F32) {
            return false;
        }

        // ADD must be F32 and one of its operands must be the MM output.
        if (add->type != QUANT_TENSOR_TYPE_F32) {
            return false;
        }
        if (add->src[0] != mm && add->src[1] != mm) {
            return false;
        }

        const quant_tensor_tensor * bias = (add->src[0] == mm) ? add->src[1] : add->src[0];

        if (bias->type != QUANT_TENSOR_TYPE_F32) {
            return false;
        }

        // No broadcasting: bias shape must equal MM output shape.
        for (int i = 0; i < QUANT_TENSOR_MAX_DIMS; ++i) {
            if (bias->ne[i] != mm->ne[i]) {
                return false;
            }
        }

        // Bias and dst must be contiguous and have identical strides - the
        // kernel uses dst-style offset arithmetic against bias's nb[].
        if (!quant_tensor_is_contiguous(bias) || !quant_tensor_is_contiguous(mm)) {
            return false;
        }
        for (int i = 0; i < QUANT_TENSOR_MAX_DIMS; ++i) {
            if ((int64_t) bias->nb[i] != (int64_t) add->nb[i]) {
                return false;
            }
        }
    }

    if (ops.size() == 2 && ops.begin()[0] == QUANT_TENSOR_OP_RMS_NORM && ops.begin()[1] == QUANT_TENSOR_OP_MUL) {
        const quant_tensor_tensor * rms_norm = cgraph->nodes[node_idx];
        const quant_tensor_tensor * mul      = cgraph->nodes[node_idx + 1];

        // ET only supports F32
        if (rms_norm->src[0]->type != QUANT_TENSOR_TYPE_F32 || mul->type != QUANT_TENSOR_TYPE_F32) {
            return false;
        }

        // Identify the weights tensor (the MUL operand that isn't rms_norm output)
        const quant_tensor_tensor * weights = (mul->src[0] == rms_norm) ? mul->src[1] : mul->src[0];

        if (weights->type != QUANT_TENSOR_TYPE_F32) {
            return false;
        }

        // Both inputs must be contiguous (ET hardware requirement)
        if (!quant_tensor_is_contiguous(rms_norm->src[0]) || !quant_tensor_is_contiguous_rows(weights)) {
            return false;
        }

        // ET requires cache-aligned rows (ne[0] % 16 == 0)
        if (rms_norm->src[0]->ne[0] % 16 != 0 || weights->ne[0] % 16 != 0) {
            return false;
        }

        // Fused kernel doesn't handle dim-0 broadcasting
        if (weights->ne[0] != rms_norm->src[0]->ne[0]) {
            return false;
        }
    }

    return true;
}

static quant_tensor_status quant_tensor_backend_et_graph_compute(quant_tensor_backend_t backend, quant_tensor_cgraph * cgraph) {
    quant_tensor_backend_et_device_context * dev_ctx = (quant_tensor_backend_et_device_context *) backend->device->context;
    quant_tensor_et_uberkernel_begin_graph(&dev_ctx->uberkernel);

    for (int i = 0; i < cgraph->n_nodes; i++) {
        quant_tensor_tensor * node = cgraph->nodes[i];

        if (node->op == QUANT_TENSOR_OP_NONE || node->op == QUANT_TENSOR_OP_VIEW || node->op == QUANT_TENSOR_OP_RESHAPE ||
            node->op == QUANT_TENSOR_OP_PERMUTE || node->op == QUANT_TENSOR_OP_TRANSPOSE) {
            continue;
        }

        // --- Fusion checks (before regular dispatch) ---
        if (quant_tensor_et_can_fuse(cgraph, i, { QUANT_TENSOR_OP_RMS_NORM, QUANT_TENSOR_OP_MUL })) {
            quant_tensor_et_op_rms_norm_mul(dev_ctx, node, cgraph->nodes[i + 1]);
            i++;  // skip the MUL node
            continue;
        }
        if (quant_tensor_et_can_fuse(cgraph, i, { QUANT_TENSOR_OP_MUL_MAT, QUANT_TENSOR_OP_ADD })) {
            quant_tensor_et_op_mul_mat(dev_ctx, node, cgraph->nodes[i + 1]);
            i++;  // skip the ADD node
            continue;
        }

        switch (node->op) {
            case QUANT_TENSOR_OP_SQR:
                quant_tensor_et_op_sqr(dev_ctx, node);
                break;

            case QUANT_TENSOR_OP_UNARY:
                quant_tensor_et_op_unary(dev_ctx, node);
                break;

            case QUANT_TENSOR_OP_SUM_ROWS:
                quant_tensor_et_op_sum_rows(dev_ctx, node);
                break;

            case QUANT_TENSOR_OP_MEAN:
                quant_tensor_et_op_mean(dev_ctx, node);
                break;

            case QUANT_TENSOR_OP_CLAMP:
                quant_tensor_et_op_clamp(dev_ctx, node);
                break;

            case QUANT_TENSOR_OP_MUL:
                quant_tensor_et_op_mul(dev_ctx, node);
                break;

            case QUANT_TENSOR_OP_ADD:
                quant_tensor_et_op_add(dev_ctx, node);
                break;

            case QUANT_TENSOR_OP_SUB:
                quant_tensor_et_op_sub(dev_ctx, node);
                break;

            case QUANT_TENSOR_OP_CUMSUM:
                quant_tensor_et_op_cumsum(dev_ctx, node);
                break;

            case QUANT_TENSOR_OP_MUL_MAT:
                quant_tensor_et_op_mul_mat(dev_ctx, node);
                break;

            case QUANT_TENSOR_OP_MUL_MAT_ID:
                quant_tensor_et_op_mul_mat_id(dev_ctx, node);
                break;

            case QUANT_TENSOR_OP_ROPE:
                quant_tensor_et_op_rope(dev_ctx, node);
                break;

            case QUANT_TENSOR_OP_RMS_NORM:
                quant_tensor_et_op_rms_norm(dev_ctx, node);
                break;

            case QUANT_TENSOR_OP_NORM:
                quant_tensor_et_op_norm(dev_ctx, node);
                break;

            case QUANT_TENSOR_OP_L2_NORM:
                quant_tensor_et_op_l2_norm(dev_ctx, node);
                break;

            case QUANT_TENSOR_OP_GROUP_NORM:
                quant_tensor_et_op_group_norm(dev_ctx, node);
                break;

            case QUANT_TENSOR_OP_SCALE:
                quant_tensor_et_op_scale(dev_ctx, node);
                break;

            case QUANT_TENSOR_OP_GLU:
                quant_tensor_et_op_glu(dev_ctx, node);
                break;

            case QUANT_TENSOR_OP_SOFT_MAX:
                quant_tensor_et_op_softmax(dev_ctx, node);
                break;

            case QUANT_TENSOR_OP_IM2COL:
                quant_tensor_et_op_im2col(dev_ctx, node);
                break;

            case QUANT_TENSOR_OP_CONV_2D:
                quant_tensor_et_op_conv_2d(dev_ctx, node);
                break;

            case QUANT_TENSOR_OP_FLASH_ATTN_EXT:
                quant_tensor_et_op_flash_attn_ext(dev_ctx, node);
                break;

            case QUANT_TENSOR_OP_GET_ROWS:
                quant_tensor_et_op_get_rows(dev_ctx, node);
                break;

            case QUANT_TENSOR_OP_CONT:
                quant_tensor_et_op_cont(dev_ctx, node);
                break;

            case QUANT_TENSOR_OP_CPY:
                quant_tensor_et_op_cpy(dev_ctx, node);
                break;

            case QUANT_TENSOR_OP_CONCAT:
                quant_tensor_et_op_concat(dev_ctx, node);
                break;

            case QUANT_TENSOR_OP_REPEAT:
                quant_tensor_et_op_repeat(dev_ctx, node);
                break;

            case QUANT_TENSOR_OP_SSM_CONV:
                quant_tensor_et_op_ssm_conv(dev_ctx, node);
                break;

            case QUANT_TENSOR_OP_SSM_SCAN:
                quant_tensor_et_op_ssm_scan(dev_ctx, node);
                break;

            case QUANT_TENSOR_OP_PAD:
                quant_tensor_et_op_pad(dev_ctx, node);
                break;

            case QUANT_TENSOR_OP_SET_ROWS:
                quant_tensor_et_op_set_rows(dev_ctx, node);
                break;

            case QUANT_TENSOR_OP_FILL:
                quant_tensor_et_op_fill(dev_ctx, node);
                break;

            case QUANT_TENSOR_OP_DIAG:
                quant_tensor_et_op_diag(dev_ctx, node);
                break;

            case QUANT_TENSOR_OP_TRI:
                quant_tensor_et_op_tri(dev_ctx, node);
                break;

            case QUANT_TENSOR_OP_SOLVE_TRI:
                quant_tensor_et_op_solve_tri(dev_ctx, node);
                break;

            case QUANT_TENSOR_OP_SET:
                quant_tensor_et_op_set(dev_ctx, node);
                break;

            case QUANT_TENSOR_OP_RWKV_WKV6:
                quant_tensor_et_op_rwkv_wkv6(dev_ctx, node);
                break;

            case QUANT_TENSOR_OP_RWKV_WKV7:
                quant_tensor_et_op_rwkv_wkv7(dev_ctx, node);
                break;

            case QUANT_TENSOR_OP_GATED_DELTA_NET:
                quant_tensor_et_op_gated_delta_net(dev_ctx, node);
                break;

            default:
                quant_tensor_et_uberkernel_abort_graph(&dev_ctx->uberkernel);
                QUANT_TENSOR_LOG_ERROR("ET: Unsupported operation in graph: %s", quant_tensor_op_name(node->op));
                return QUANT_TENSOR_STATUS_FAILED;
        }

        if (quant_tensor_et_uberkernel_failed(&dev_ctx->uberkernel)) {
            quant_tensor_et_uberkernel_abort_graph(&dev_ctx->uberkernel);
            return QUANT_TENSOR_STATUS_FAILED;
        }
    }

    if (!quant_tensor_et_uberkernel_end_graph(dev_ctx)) {
        quant_tensor_et_uberkernel_abort_graph(&dev_ctx->uberkernel);
        return QUANT_TENSOR_STATUS_FAILED;
    }

    return QUANT_TENSOR_STATUS_SUCCESS;
}

// Check that elements within each row are contiguous (nb[0] == type_size).
// Higher-dim strides can be arbitrary - kernels navigate them via byte offsets.
static bool et_quant_tensor_is_row_contiguous(const quant_tensor_tensor * t) {
    return t->nb[0] == quant_tensor_type_size(t->type);
}

static bool quant_tensor_backend_et_device_supports_op(quant_tensor_backend_dev_t dev, const quant_tensor_tensor * op) {
    QUANT_TENSOR_UNUSED(dev);

    if (quant_tensor_get_src_scale(op, 0)) {
        return false;
    }

    bool supported = false;
    switch (op->op) {
        case QUANT_TENSOR_OP_CUMSUM:
            supported = op->type == QUANT_TENSOR_TYPE_F32 && op->src[0] && op->src[0]->type == QUANT_TENSOR_TYPE_F32 &&
                        op->src[0]->nb[0] == sizeof(float) && quant_tensor_is_contiguous(op);
            break;
        case QUANT_TENSOR_OP_SQR:
            supported = op->type == QUANT_TENSOR_TYPE_F32 && op->src[0] && op->src[0]->type == QUANT_TENSOR_TYPE_F32 &&
                        op->ne[0] % 16 == 0 && quant_tensor_is_contiguous(op) && quant_tensor_is_contiguous(op->src[0]);
            break;
        case QUANT_TENSOR_OP_SUM_ROWS:
            // dst has ne[0]=1, src0 row length must be cache-aligned
            supported = op->type == QUANT_TENSOR_TYPE_F32 && op->src[0] && op->src[0]->type == QUANT_TENSOR_TYPE_F32 &&
                        op->src[0]->ne[0] % 16 == 0 && quant_tensor_is_contiguous(op->src[0]);
            break;
        case QUANT_TENSOR_OP_MEAN:
            // Kernel handles arbitrary ne00 (per-row alignment guard with
            // scalar tail), so no row-length divisibility constraint here.
            supported = op->type == QUANT_TENSOR_TYPE_F32 && op->src[0] && op->src[0]->type == QUANT_TENSOR_TYPE_F32 &&
                        quant_tensor_is_contiguous(op->src[0]);
            break;
        case QUANT_TENSOR_OP_CLAMP:
            // Element-wise; kernel distributes by cache lines and handles a
            // scalar tail, so any contiguous F32 size is fine - including the
            // 1x1x1x1 scalar case.
            supported = op->type == QUANT_TENSOR_TYPE_F32 && op->src[0] && op->src[0]->type == QUANT_TENSOR_TYPE_F32 &&
                        quant_tensor_is_contiguous(op) && quant_tensor_is_contiguous(op->src[0]);
            break;
        case QUANT_TENSOR_OP_UNARY:
            // Only require dim-0 contiguity (nb[0] == sizeof(float)). Higher
            // dims may be arbitrarily strided views; the kernel walks per-row
            // using all four nb[] values. See unary_f32.c entry_point.
            if (op->type == QUANT_TENSOR_TYPE_F32 && op->src[0] && op->src[0]->type == QUANT_TENSOR_TYPE_F32 &&
                quant_tensor_nelements(op) % 16 == 0 && op->nb[0] == sizeof(float) && op->src[0]->nb[0] == sizeof(float)) {
                switch (quant_tensor_get_unary_op(op)) {
                    case QUANT_TENSOR_UNARY_OP_ABS:
                    case QUANT_TENSOR_UNARY_OP_SGN:
                    case QUANT_TENSOR_UNARY_OP_NEG:
                    case QUANT_TENSOR_UNARY_OP_STEP:
                    case QUANT_TENSOR_UNARY_OP_TANH:
                    case QUANT_TENSOR_UNARY_OP_ELU:
                    case QUANT_TENSOR_UNARY_OP_RELU:
                    case QUANT_TENSOR_UNARY_OP_SIGMOID:
                    case QUANT_TENSOR_UNARY_OP_GELU:
                    case QUANT_TENSOR_UNARY_OP_GELU_QUICK:
                    case QUANT_TENSOR_UNARY_OP_SILU:
                    case QUANT_TENSOR_UNARY_OP_HARDSWISH:
                    case QUANT_TENSOR_UNARY_OP_HARDSIGMOID:
                    case QUANT_TENSOR_UNARY_OP_EXP:
                    case QUANT_TENSOR_UNARY_OP_EXPM1:
                    case QUANT_TENSOR_UNARY_OP_SOFTPLUS:
                    case QUANT_TENSOR_UNARY_OP_GELU_ERF:
                    case QUANT_TENSOR_UNARY_OP_FLOOR:
                    case QUANT_TENSOR_UNARY_OP_CEIL:
                    case QUANT_TENSOR_UNARY_OP_ROUND:
                    case QUANT_TENSOR_UNARY_OP_TRUNC:
                        supported = true;
                        break;
                    default:
                        break;
                }
            }
            break;
        case QUANT_TENSOR_OP_MUL:
        case QUANT_TENSOR_OP_ADD:
        case QUANT_TENSOR_OP_SUB:
            supported = op->type == QUANT_TENSOR_TYPE_F32 && op->src[0] && op->src[0]->type == QUANT_TENSOR_TYPE_F32 && op->src[1] &&
                        op->src[1]->type == QUANT_TENSOR_TYPE_F32 && op->nb[0] == sizeof(float) &&
                        op->src[0]->nb[0] == sizeof(float) &&
                        (op->src[1]->nb[0] == sizeof(float) || op->src[1]->ne[0] == 1) &&
                        op->nb[1] == op->ne[0] * sizeof(float);
            break;
        case QUANT_TENSOR_OP_MUL_MAT:
            if (quant_tensor_prec_get_src(op, 1) == QUANT_TENSOR_PREC_BF16 || quant_tensor_prec_get_src(op, 1) == QUANT_TENSOR_PREC_F32) {
                break;
            }
            // Support Q8_0 x F32 -> F32, F16 x F32 -> F32, F16 x F16 -> F32, and F32 x F32 -> F32 matrix multiplication
            // Stride requirements: first dimension must be contiguous for all tensors
            if (op->type == QUANT_TENSOR_TYPE_F32 &&
                ((op->src[0]->type == QUANT_TENSOR_TYPE_F32 && op->src[1]->type == QUANT_TENSOR_TYPE_F32) ||
                 (op->src[0]->type == QUANT_TENSOR_TYPE_F16 && op->src[1]->type == QUANT_TENSOR_TYPE_F16)) &&
                op->ne[0] % 16 == 0 &&          // dst row length for tensor-store path
                op->src[0]->ne[1] % 16 == 0 &&  // m
                op->src[0]->ne[0] % 16 == 0 &&  // k
                quant_tensor_is_contiguous(op->src[0]) && quant_tensor_is_contiguous(op->src[1])) {
                // Special path for the FP32 TensorFMA kernel
                // Limitation - generic kernels can tolerate non-cache-aligned dst rows
                // because they publish each output element atomically. The matrix
                // engine path still uses tiled tensor stores, so keep dst rows aligned.
                // The m edge is difficult to do because of the 4 conseqtive load hardware limitation
                // And the k edge is impossible because that is encoded as `stride & 0xFFFFFFFFFFC0ULL` which becomes 0 for stride 16 (4x FP32) :(
                // QT-UNVERIFIED-GPU: Right now this overwrites the mul_mat_f32 kernel - whatever. Fix later. Demo code
                supported = true;
            } else if (op->type == QUANT_TENSOR_TYPE_F32 && op->src[0] &&
                       (op->src[0]->type == QUANT_TENSOR_TYPE_F16 || op->src[0]->type == QUANT_TENSOR_TYPE_F32) && op->src[1] &&
                       (op->src[1]->type == QUANT_TENSOR_TYPE_F16 || op->src[1]->type == QUANT_TENSOR_TYPE_F32)) {
                // Check first dimension contiguity requirements
                bool src0_first_dim_contiguous = (op->src[0]->nb[0] == quant_tensor_type_size(op->src[0]->type));
                bool src1_first_dim_contiguous = (op->src[1]->nb[0] == quant_tensor_type_size(op->src[1]->type));
                bool dst_first_dim_contiguous  = (op->nb[0] == sizeof(float));

                // Check destination stride ordering (only for dimensions with ne > 1)
                bool dst_properly_ordered = true;
                for (int d = 0; d < 3; d++) {
                    if (op->ne[d] > 1 && op->ne[d + 1] > 1 && op->nb[d] > op->nb[d + 1]) {
                        dst_properly_ordered = false;
                    }
                }

                supported = src0_first_dim_contiguous && src1_first_dim_contiguous && dst_first_dim_contiguous &&
                            dst_properly_ordered;
            } else if (op->type == QUANT_TENSOR_TYPE_F32 && op->src[0] && op->src[0]->type == QUANT_TENSOR_TYPE_Q8_0 && op->src[1] &&
                       op->src[1]->type == QUANT_TENSOR_TYPE_F32) {
                // Keep the existing quantized path constraints separate from the
                // relaxed non-quant generic fallback.
                bool src0_first_dim_contiguous = (op->src[0]->nb[0] == quant_tensor_type_size(op->src[0]->type));
                bool src1_first_dim_contiguous = (op->src[1]->nb[0] == quant_tensor_type_size(op->src[1]->type));
                bool dst_first_dim_contiguous  = (op->nb[0] == sizeof(float));

                bool dst_properly_ordered = true;
                for (int d = 0; d < 3; d++) {
                    if (op->ne[d] > 1 && op->ne[d + 1] > 1 && op->nb[d] > op->nb[d + 1]) {
                        dst_properly_ordered = false;
                    }
                }

                supported = src0_first_dim_contiguous && src1_first_dim_contiguous && dst_first_dim_contiguous &&
                            dst_properly_ordered;

            } else if (op->type == QUANT_TENSOR_TYPE_F32 && op->src[0] && op->src[0]->type == QUANT_TENSOR_TYPE_Q4_0 && op->src[1] &&
                       op->src[1]->type == QUANT_TENSOR_TYPE_F32) {
                // Keep the existing quantized path constraints separate from the
                // relaxed non-quant generic fallback.
                bool src0_first_dim_contiguous = (op->src[0]->nb[0] == quant_tensor_type_size(op->src[0]->type));
                bool src1_first_dim_contiguous = (op->src[1]->nb[0] == quant_tensor_type_size(op->src[1]->type));
                bool dst_first_dim_contiguous  = (op->nb[0] == sizeof(float));

                bool dst_properly_ordered = true;
                for (int d = 0; d < 3; d++) {
                    if (op->ne[d] > 1 && op->ne[d + 1] > 1 && op->nb[d] > op->nb[d + 1]) {
                        dst_properly_ordered = false;
                    }
                }

                supported = src0_first_dim_contiguous && src1_first_dim_contiguous && dst_first_dim_contiguous &&
                            dst_properly_ordered;
            } else {
                supported = false;
            }
            break;
        case QUANT_TENSOR_OP_MUL_MAT_ID:
            // Support MUL_MAT_ID for Mixture of Experts: (Q8_0/Q4_0/F16/F32) x F32 -> F32 with I32 expert indices
            // src0 (as): [K, M, n_expert] - expert weight matrices (can be quantized)
            // src1 (b):  [K, n_expert_used, batch] - activations (F32)
            // src2 (ids): [n_expert_used, batch] - expert selection indices (I32)
            // dst: [M, n_expert_used, batch, 1] - output (F32)
            if (op->type == QUANT_TENSOR_TYPE_F32 && op->src[0] &&
                (op->src[0]->type == QUANT_TENSOR_TYPE_Q8_0 || op->src[0]->type == QUANT_TENSOR_TYPE_Q4_0 ||
                 op->src[0]->type == QUANT_TENSOR_TYPE_F16 || op->src[0]->type == QUANT_TENSOR_TYPE_F32) &&
                op->src[1] && op->src[1]->type == QUANT_TENSOR_TYPE_F32 && op->src[2] && op->src[2]->type == QUANT_TENSOR_TYPE_I32) {
                // Check first dimension contiguity requirements (matching CPU backend)
                bool src0_first_dim_contiguous = (op->src[0]->nb[0] == quant_tensor_type_size(op->src[0]->type));
                bool src1_first_dim_contiguous = (op->src[1]->nb[0] == quant_tensor_type_size(op->src[1]->type));
                bool src2_first_dim_contiguous = (op->src[2]->nb[0] == quant_tensor_type_size(op->src[2]->type));
                bool dst_first_dim_contiguous  = (op->nb[0] == sizeof(float));

                // Check destination stride ordering (only for dimensions with ne > 1)
                bool dst_properly_ordered = true;
                for (int d = 0; d < 3; d++) {
                    if (op->ne[d] > 1 && op->ne[d + 1] > 1 && op->nb[d] > op->nb[d + 1]) {
                        dst_properly_ordered = false;
                    }
                }

                // Validate tensor dimension constraints from QUANT_TENSOR definition
                bool dims_valid = (op->src[0]->ne[3] == 1) &&  // as is 3d (one matrix per expert)
                                  (op->src[1]->ne[3] == 1) &&  // b is 3d
                                  (op->src[2]->ne[2] == 1 && op->src[2]->ne[3] == 1) &&  // ids is 2d
                                  (op->src[2]->ne[1] == op->src[1]->ne[2]) &&    // must have expert list per b row
                                  (op->src[0]->ne[0] == op->src[1]->ne[0]) &&    // K dimension must match
                                  (op->src[2]->ne[0] % op->src[1]->ne[1] == 0);  // can broadcast

                supported = src0_first_dim_contiguous && src1_first_dim_contiguous && src2_first_dim_contiguous &&
                            dst_first_dim_contiguous && dst_properly_ordered && dims_valid;
            } else {
                supported = false;
            }
            break;
        case QUANT_TENSOR_OP_ROPE:
            // Support F32 x I32 -> F32 RoPE for the modes implemented by rope_f32.
            if (op->type == QUANT_TENSOR_TYPE_F32 && op->src[0] && op->src[0]->type == QUANT_TENSOR_TYPE_F32 && op->src[1] &&
                op->src[1]->type == QUANT_TENSOR_TYPE_I32 && quant_tensor_is_contiguous(op) && et_quant_tensor_is_row_contiguous(op->src[0])) {
                const int  mode             = quant_tensor_get_op_params_i32(op, 2);
                const int  ndims            = quant_tensor_get_op_params_i32(op, 1);
                const bool is_normal        = mode == QUANT_TENSOR_ROPE_TYPE_NORMAL;
                const bool is_neox          = mode == QUANT_TENSOR_ROPE_TYPE_NEOX;
                const bool is_imrope        = mode == QUANT_TENSOR_ROPE_TYPE_IMROPE;
                const bool zero_view_offset = op->src[0]->view_src == nullptr || op->src[0]->view_offs == 0;
                const bool has_sections = quant_tensor_get_op_params_i32(op, 11) > 0 || quant_tensor_get_op_params_i32(op, 12) > 0 ||
                                          quant_tensor_get_op_params_i32(op, 13) > 0;
                // QT-UNVERIFIED-GPU: support quant_tensor_rope_set_offset
                const bool zero_rot_offset  = quant_tensor_get_op_params_i32(op, 15) == 0;

                supported =
                    quant_tensor_rope_get_truncate(op) && zero_view_offset && zero_rot_offset && ndims <= 512 &&
                    (is_normal || (is_neox && ndims % 16 == 0) || (is_imrope && ndims % 16 == 0 && has_sections));
            } else {
                supported = false;
            }
            break;
        case QUANT_TENSOR_OP_RMS_NORM:
            supported = op->type == QUANT_TENSOR_TYPE_F32 && op->src[0] && op->src[0]->type == QUANT_TENSOR_TYPE_F32 &&
                        op->ne[0] % 16 == 0 && quant_tensor_is_contiguous(op) && et_quant_tensor_is_row_contiguous(op->src[0]);
            break;
        case QUANT_TENSOR_OP_NORM:
            supported = op->type == QUANT_TENSOR_TYPE_F32 && op->src[0] && op->src[0]->type == QUANT_TENSOR_TYPE_F32 &&
                        op->ne[0] % 16 == 0 && quant_tensor_is_contiguous(op) && et_quant_tensor_is_row_contiguous(op->src[0]);
            break;
        case QUANT_TENSOR_OP_L2_NORM:
            supported = op->type == QUANT_TENSOR_TYPE_F32 && op->src[0] && op->src[0]->type == QUANT_TENSOR_TYPE_F32 &&
                        op->ne[0] % 16 == 0 && quant_tensor_is_contiguous(op) && et_quant_tensor_is_row_contiguous(op->src[0]);
            break;
        case QUANT_TENSOR_OP_GROUP_NORM:
            supported = op->type == QUANT_TENSOR_TYPE_F32 && op->src[0] && op->src[0]->type == QUANT_TENSOR_TYPE_F32 &&
                        quant_tensor_is_contiguous(op) && et_quant_tensor_is_row_contiguous(op->src[0]) &&
                        quant_tensor_get_op_params_i32(op, 0) > 0;
            break;
        case QUANT_TENSOR_OP_IM2COL:
            supported = op->src[0] && op->src[1] &&
                        ((op->type == QUANT_TENSOR_TYPE_F32 && op->src[1]->type == QUANT_TENSOR_TYPE_F32) ||
                         (op->type == QUANT_TENSOR_TYPE_F16 &&
                          (op->src[1]->type == QUANT_TENSOR_TYPE_F16 || op->src[1]->type == QUANT_TENSOR_TYPE_F32))) &&
                        quant_tensor_is_contiguous(op) && quant_tensor_is_contiguous(op->src[1]) &&
                        op->nb[0] == quant_tensor_type_size(op->type) && op->src[1]->nb[0] == quant_tensor_type_size(op->src[1]->type);
            break;
        case QUANT_TENSOR_OP_CONV_2D:
            {
                // First-cut conv_2d_f32_me kernel constraints. Anything outside
                // this falls back to CPU (it's a strict subset on purpose).
                if (!op->src[0] || !op->src[1]) {
                    supported = false;
                    break;
                }
                if (op->type != QUANT_TENSOR_TYPE_F32 || op->src[0]->type != QUANT_TENSOR_TYPE_F32 ||
                    op->src[1]->type != QUANT_TENSOR_TYPE_F32) {
                    supported = false;
                    break;
                }
                if (!quant_tensor_is_contiguous(op) || !quant_tensor_is_contiguous(op->src[0]) || !quant_tensor_is_contiguous(op->src[1])) {
                    supported = false;
                    break;
                }

                const quant_tensor_tensor * flt = op->src[0];  // [Kw, Kh, Cin, Cout]
                const quant_tensor_tensor * in  = op->src[1];  // [W,  H,  Cin, N]
                const int32_t       s0  = quant_tensor_get_op_params_i32(op, 0);
                const int32_t       s1  = quant_tensor_get_op_params_i32(op, 1);
                const int32_t       p0  = quant_tensor_get_op_params_i32(op, 2);
                const int32_t       p1  = quant_tensor_get_op_params_i32(op, 3);
                const int32_t       d0  = quant_tensor_get_op_params_i32(op, 4);
                const int32_t       d1  = quant_tensor_get_op_params_i32(op, 5);

                const int64_t Kw   = flt->ne[0];
                const int64_t Kh   = flt->ne[1];
                const int64_t Cin  = flt->ne[2];
                const int64_t Cout = flt->ne[3];
                const int64_t H    = in->ne[1];
                (void) in->ne[0];

                if (s0 < 1 || s1 < 1 || !(d0 == 1 && d1 == 1) || Cin % 16 != 0 || Cout % 16 != 0 || in->ne[3] != 1) {
                    supported = false;
                    break;
                }
                const int64_t OW = op->ne[0];
                const int64_t OH = op->ne[1];
                if (OW <= 0 || OH <= 0) {
                    supported = false;
                    break;
                }
                (void) p0;
                (void) p1;

                // Mirror the kernel's sizing:
                //   if K_TILES * per_KT_bytes <= budget: 1 buffer, n_chunks=1
                //   else: 2 buffers (double-buffer), shrink chunk_KT until
                //         2*chunk_KT*per_KT_bytes <= budget.
                const int64_t Hp            = H + 2 * p1;
                const int64_t OW_pad        = (OW + 15) & ~15;
                const int64_t Wp_a          = OW_pad;
                const bool    need_stage    = (OW % 16 != 0);
                const int64_t stage_bytes   = need_stage ? (Cout * OH * OW_pad * 4) : 0;
                const int64_t L2SCP_BUDGET  = 1500 * 1024;
                // Per-hart partial-TenC scratch (mirrors kernel MAX_TILES_PER_HART=2):
                // 32 minions x 2 tiles x 1024 bytes = 64 KB per shire.
                const int64_t scratch_bytes = 32 * 2 * 16 * 16 * 4;
                const int64_t budget        = L2SCP_BUDGET - stage_bytes - scratch_bytes;
                const int64_t per_KT_bytes  = Kh * Kw * Cout * 16 * 4 + Kw * 16 * Hp * Wp_a * 4;
                const int64_t K_TILES       = Cin / 16;

                int64_t chunk_KT_calc;
                int64_t n_chunks_calc;
                if (K_TILES * per_KT_bytes <= budget) {
                    chunk_KT_calc = K_TILES;
                    n_chunks_calc = 1;
                } else {
                    chunk_KT_calc = K_TILES;
                    while (chunk_KT_calc > 1 && 2 * chunk_KT_calc * per_KT_bytes > budget) {
                        chunk_KT_calc--;
                    }
                    while (chunk_KT_calc > 1 && K_TILES % chunk_KT_calc != 0) {
                        chunk_KT_calc--;
                    }
                    if (chunk_KT_calc < 1) {
                        supported = false;
                        break;
                    }
                    n_chunks_calc = K_TILES / chunk_KT_calc;
                }

                if (n_chunks_calc > 1) {
                    const int64_t M_TILES     = Cout / 16;
                    const int64_t w_tiles     = (OW + 15) / 16;
                    const int64_t total_tiles = OH * w_tiles * M_TILES;
                    // MAX_TILES_PER_HART = 2 (mirrors kernel constant).
                    const int64_t max_workers = (need_stage ? 32 : 1024) * 2;
                    if (total_tiles > max_workers) {
                        supported = false;
                        break;
                    }
                }

                supported = true;
                break;
            }
        case QUANT_TENSOR_OP_SCALE:
            // F32 contiguous, total elements must be cache line aligned (16 floats)
            supported = op->type == QUANT_TENSOR_TYPE_F32 && op->src[0] && op->src[0]->type == QUANT_TENSOR_TYPE_F32 &&
                        quant_tensor_is_contiguous(op) && quant_tensor_is_contiguous(op->src[0]) && (quant_tensor_nelements(op) % 16 == 0);
            break;
        case QUANT_TENSOR_OP_GLU:
            // Note: we only require row-wise contiguity (quant_tensor_is_contiguous_1) so that
            // strided views over a packed up_proj tensor (the common split-GLU layout)
            // are accepted. The kernel walks rows via nb[1] strides, so the inner
            // dimension just needs to be densely packed.
            if (op->type == QUANT_TENSOR_TYPE_F32 && op->src[0] && op->src[0]->type == QUANT_TENSOR_TYPE_F32 &&
                quant_tensor_nelements(op) % 16 == 0 && quant_tensor_is_contiguous_1(op) && quant_tensor_is_contiguous_1(op->src[0])) {
                // Check GLU variant - support SWIGLU, SWIGLU_OAI, GEGLU, GEGLU_ERF, GEGLU_QUICK, REGLU
                quant_tensor_glu_op glu_type          = quant_tensor_get_glu_op(op);
                const bool  supported_variant = glu_type == QUANT_TENSOR_GLU_OP_SWIGLU || glu_type == QUANT_TENSOR_GLU_OP_SWIGLU_OAI ||
                                                glu_type == QUANT_TENSOR_GLU_OP_SWIGLU_CLAMP || glu_type == QUANT_TENSOR_GLU_OP_GEGLU ||
                                                glu_type == QUANT_TENSOR_GLU_OP_GEGLU_ERF ||
                                                glu_type == QUANT_TENSOR_GLU_OP_GEGLU_QUICK || glu_type == QUANT_TENSOR_GLU_OP_REGLU;

                if (op->src[1]) {
                    supported = supported_variant && op->src[1]->type == QUANT_TENSOR_TYPE_F32 &&
                                quant_tensor_is_contiguous_1(op->src[1]) && op->src[0]->ne[0] == op->ne[0] &&
                                op->src[1]->ne[0] == op->ne[0];
                } else {
                    supported = supported_variant && op->src[0]->ne[0] == 2 * op->ne[0];
                }
            } else {
                supported = false;
            }
            break;
        case QUANT_TENSOR_OP_SOFT_MAX:
            if (op->type == QUANT_TENSOR_TYPE_F32 && op->src[0] && op->src[0]->type == QUANT_TENSOR_TYPE_F32 &&
                quant_tensor_is_contiguous(op) && quant_tensor_is_contiguous(op->src[0]) && op->src[0]->ne[0] > 1) {
                // Check optional mask tensor (F32 only)
                if (op->src[1]) {
                    supported = op->src[1]->type == QUANT_TENSOR_TYPE_F32 && quant_tensor_is_contiguous(op->src[1]);
                    if (!supported) {
                        break;
                    }
                }
                // Check optional sinks tensor (F32 only)
                if (op->src[2]) {
                    supported = op->src[2]->type == QUANT_TENSOR_TYPE_F32 && quant_tensor_is_contiguous(op->src[2]);
                } else {
                    supported = true;
                }
            } else {
                supported = false;
            }
            break;
        case QUANT_TENSOR_OP_SSM_SCAN:
            supported = op->type == QUANT_TENSOR_TYPE_F32 && quant_tensor_is_contiguous(op) && op->src[0] &&
                        op->src[0]->type == QUANT_TENSOR_TYPE_F32 && quant_tensor_is_contiguous(op->src[0]) && op->src[1] &&
                        op->src[1]->type == QUANT_TENSOR_TYPE_F32 && op->src[2] && op->src[2]->type == QUANT_TENSOR_TYPE_F32 &&
                        quant_tensor_is_contiguous(op->src[2]) && op->src[3] && op->src[3]->type == QUANT_TENSOR_TYPE_F32 &&
                        quant_tensor_is_contiguous(op->src[3]) && op->src[4] && op->src[4]->type == QUANT_TENSOR_TYPE_F32 &&
                        op->src[5] && op->src[5]->type == QUANT_TENSOR_TYPE_F32 && op->src[6] &&
                        op->src[6]->type == QUANT_TENSOR_TYPE_I32 && quant_tensor_is_contiguous(op->src[6]) &&
                        op->src[1]->nb[0] == sizeof(float) && op->src[4]->nb[0] == sizeof(float) &&
                        op->src[5]->nb[0] == sizeof(float) &&
                        op->src[1]->nb[1] == (size_t) op->src[1]->ne[0] * sizeof(float) &&
                        op->src[4]->nb[1] == (size_t) op->src[4]->ne[0] * sizeof(float) &&
                        op->src[5]->nb[1] == (size_t) op->src[5]->ne[0] * sizeof(float) &&
                        op->src[0]->ne[0] == op->src[4]->ne[0] && op->src[0]->ne[1] == op->src[1]->ne[0] &&
                        op->src[0]->ne[2] == op->src[1]->ne[1] && op->src[1]->ne[2] == op->src[2]->ne[1] &&
                        op->src[1]->ne[3] == op->src[2]->ne[2] && op->src[4]->ne[2] == op->src[1]->ne[2] &&
                        op->src[4]->ne[3] == op->src[1]->ne[3] && quant_tensor_are_same_shape(op->src[4], op->src[5]) &&
                        op->src[6]->ne[0] == op->src[1]->ne[3] && op->src[3]->ne[1] == op->src[1]->ne[1] &&
                        (op->src[3]->ne[0] == 1 || op->src[3]->ne[0] == op->src[0]->ne[0]) &&
                        (op->src[1]->ne[1] % op->src[4]->ne[1] == 0);
            break;
        case QUANT_TENSOR_OP_FLASH_ATTN_EXT:
            if (op->type == QUANT_TENSOR_TYPE_F32 && op->src[0] && op->src[0]->type == QUANT_TENSOR_TYPE_F32 && op->src[1] &&
                (op->src[1]->type == QUANT_TENSOR_TYPE_F32 || op->src[1]->type == QUANT_TENSOR_TYPE_F16) && op->src[2] &&
                (op->src[2]->type == QUANT_TENSOR_TYPE_F32 || op->src[2]->type == QUANT_TENSOR_TYPE_F16) && op->src[4] == nullptr && op->src[5] == nullptr &&
                !quant_tensor_flash_attn_ext_has_bias(op) &&
                quant_tensor_is_contiguous_rows(op) && quant_tensor_is_contiguous_rows(op->src[0])) {
                float max_bias      = 0.0f;
                float logit_softcap = 0.0f;
                memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(max_bias));
                memcpy(&logit_softcap, (const float *) op->op_params + 2, sizeof(logit_softcap));

                const quant_tensor_prec prec = quant_tensor_flash_attn_ext_get_prec(op);

                // Mask must be F16 or F32 if present
                bool mask_ok = (op->src[3] == nullptr) || (op->src[3]->type == QUANT_TENSOR_TYPE_F32) ||
                               (op->src[3]->type == QUANT_TENSOR_TYPE_F16);

                // GQA: n_head_q must be a multiple of n_head_kv
                const int64_t nhq = op->src[0]->ne[2];
                const int64_t nhk = op->src[1]->ne[2];

                // K/V row stride must match element size
                const size_t k_elem = op->src[1]->type == QUANT_TENSOR_TYPE_F16 ? 2 : 4;
                const size_t v_elem = op->src[2]->type == QUANT_TENSOR_TYPE_F16 ? 2 : 4;

                // Only support matrix engine path (F16 K/V, dk%32==0);
                // mask scalar F32 fallback to get baseline perf readings
                const bool me_eligible = op->src[1]->type == QUANT_TENSOR_TYPE_F16 && op->src[2]->type == QUANT_TENSOR_TYPE_F16 &&
                                         (op->src[0]->ne[0] % 32) == 0;

                supported = me_eligible && mask_ok && (prec == QUANT_TENSOR_PREC_F32 || prec == QUANT_TENSOR_PREC_BF16 || prec == QUANT_TENSOR_PREC_UNDEFINED) &&
                            max_bias == 0.0f && logit_softcap == 0.0f && op->src[0]->nb[0] == sizeof(float) &&
                            op->src[1]->nb[0] == k_elem && op->src[2]->nb[0] == v_elem && op->nb[0] == sizeof(float) &&
                            op->src[0]->ne[0] == op->src[1]->ne[0] &&  // dk matches
                            op->src[2]->ne[0] == op->ne[0] &&          // dv matches
                            op->src[2]->ne[0] <= 512 &&                // dv limit
                            op->src[0]->ne[0] <= 512 &&                // dk limit
                            nhq % nhk == 0 &&                          // GQA ratio is integer
                            op->src[0]->ne[1] == op->ne[2] && op->src[0]->ne[2] == op->ne[1] &&
                            op->src[0]->ne[3] == op->ne[3] && op->src[1]->ne[1] == op->src[2]->ne[1] &&
                            op->src[1]->ne[2] == op->src[2]->ne[2] && op->src[1]->ne[3] == op->src[2]->ne[3] &&
                            op->src[0]->ne[3] == op->src[1]->ne[3];
            } else {
                supported = false;
            }
            break;
        case QUANT_TENSOR_OP_GET_ROWS:
            // Support F32/F16/Q4_0/Q8_0/Q4_K data with I32 indices -> F32 output
            if (op->type == QUANT_TENSOR_TYPE_F32 && op->src[0] &&
                (op->src[0]->type == QUANT_TENSOR_TYPE_F32 || op->src[0]->type == QUANT_TENSOR_TYPE_F16 ||
                 op->src[0]->type == QUANT_TENSOR_TYPE_Q4_0 || op->src[0]->type == QUANT_TENSOR_TYPE_Q8_0 ||
                 op->src[0]->type == QUANT_TENSOR_TYPE_Q4_K) &&
                op->src[1] && op->src[1]->type == QUANT_TENSOR_TYPE_I32 && quant_tensor_is_contiguous(op) &&
                quant_tensor_is_contiguous(op->src[0]) && quant_tensor_is_contiguous(op->src[1])) {
                // Validate dimension constraints from quant_tensor implementation
                supported = (op->src[0]->ne[2] == op->src[1]->ne[1]) && (op->src[1]->ne[3] == 1);
            } else {
                supported = false;
            }
            break;
        case QUANT_TENSOR_OP_CONT:
            // Support F32->F32 and F16->F16 CONT operations (rearrange non-contiguous to contiguous)
            if ((op->type == QUANT_TENSOR_TYPE_F32 || op->type == QUANT_TENSOR_TYPE_F16) && op->src[0] &&
                op->src[0]->type == op->type && quant_tensor_is_contiguous(op)) {
                // Defensive check: ensure dst and src0 are not aliased (separate buffers)
                // While QUANT_TENSOR design currently guarantees this, check for future robustness
                if (op->data && op->src[0]->data && op->data == op->src[0]->data) {
                    QUANT_TENSOR_LOG_WARN("ET: CONT operation detected aliased tensors (dst == src0), unsupported");
                    supported = false;
                } else {
                    supported = true;
                }
            } else {
                supported = false;
            }
            break;
        case QUANT_TENSOR_OP_CPY:
            // CPY copies src[0] data into dst layout (same as CONT for same-type)
            // Special path: zero-element tensors (scalars) are accepted as no-ops
            if (op->src[0]) {
                const int64_t nelements = op->ne[0] * op->ne[1] * op->ne[2] * op->ne[3];
                if (nelements == 0) {
                    // Zero-element / scalar no-op case - always supported
                    supported = true;
                } else if ((op->type == QUANT_TENSOR_TYPE_F32 || op->type == QUANT_TENSOR_TYPE_F16) && op->src[0]->type == op->type &&
                           quant_tensor_is_contiguous(op)) {
                    // Same-type with contiguous dst - reuse CONT kernel
                    if (op->data && op->src[0]->data && op->data == op->src[0]->data) {
                        QUANT_TENSOR_LOG_WARN("ET: CPY operation detected aliased tensors, unsupported");
                        supported = false;
                    } else {
                        supported = true;
                    }
                } else if (op->type == QUANT_TENSOR_TYPE_F16 && op->src[0]->type == QUANT_TENSOR_TYPE_F32 && quant_tensor_is_contiguous(op)) {
                    // F32 -> F16 conversion copy
                    supported = true;
                } else {
                    supported = false;
                }
            } else {
                supported = false;
            }
            break;
        case QUANT_TENSOR_OP_CONCAT:
            if (op->type == QUANT_TENSOR_TYPE_F32 && op->src[0] && op->src[0]->type == QUANT_TENSOR_TYPE_F32 && op->src[1] &&
                op->src[1]->type == QUANT_TENSOR_TYPE_F32 && quant_tensor_is_contiguous(op)) {
                const int32_t dim = ((const int32_t *) op->op_params)[0];
                if (dim == 0 && op->src[0]->ne[0] % 16 == 0 && op->src[1]->ne[0] % 16 == 0 &&
                    quant_tensor_is_contiguous(op->src[0]) && quant_tensor_is_contiguous(op->src[1])) {
                    // Fast dim==0 path: both source row segments are cacheline-aligned
                    // and contiguous, so the kernel can use vector row copies.
                    supported = true;
                } else if (dim == 0 && ((op->src[0]->nb[0] % sizeof(float) == 0) || op->src[0]->ne[0] == 1) &&
                           ((op->src[1]->nb[0] % sizeof(float) == 0) || op->src[1]->ne[0] == 1)) {
                    // Slow dim==0 path: scalar, stride-aware copies for non-contiguous
                    // or non-aligned source row segments. Destination remains contiguous.
                    supported = true;
                } else if (op->ne[0] % 16 == 0 && op->src[0]->ne[0] % 16 == 0 && op->src[1]->ne[0] % 16 == 0 &&
                           quant_tensor_is_contiguous(op->src[0]) && quant_tensor_is_contiguous(op->src[1])) {
                    // Dim >= 1 path: full aligned row copies from one source or the other.
                    supported = true;
                }
            }
            break;
        case QUANT_TENSOR_OP_SSM_CONV:
            supported = op->type == QUANT_TENSOR_TYPE_F32 && op->src[0] && op->src[0]->type == QUANT_TENSOR_TYPE_F32 && op->src[1] &&
                        op->src[1]->type == QUANT_TENSOR_TYPE_F32 && op->src[0]->nb[0] == sizeof(float) &&
                        op->src[1]->nb[0] == sizeof(float) && op->src[0]->nb[1] == op->src[0]->ne[0] * sizeof(float) &&
                        op->src[1]->nb[1] == op->src[1]->ne[0] * sizeof(float) && quant_tensor_is_contiguous(op) &&
                        op->src[1]->ne[1] == op->src[0]->ne[1] && op->ne[0] == op->src[0]->ne[1] &&
                        op->ne[1] == op->src[0]->ne[0] - op->src[1]->ne[0] + 1 && op->ne[2] == op->src[0]->ne[2];
            break;
        case QUANT_TENSOR_OP_PAD:
            // F32 zero-pad only, no dim0 padding, dst contiguous
            // ne[0] must be CL-aligned (% 16 == 0) or evenly divide a CL (16 % ne[0] == 0)
            if (op->type == QUANT_TENSOR_TYPE_F32 && op->src[0] && op->src[0]->type == QUANT_TENSOR_TYPE_F32 &&
                quant_tensor_is_contiguous(op) && (op->ne[0] % 16 == 0 || 16 % op->ne[0] == 0) &&
                op->src[0]->nb[0] == sizeof(float)) {
                const int32_t lp0      = ((const int32_t *) op->op_params)[0];
                const int32_t rp0      = ((const int32_t *) op->op_params)[1];
                const bool    circular = (bool) ((const int32_t *) op->op_params)[8];
                if (lp0 == 0 && rp0 == 0 && !circular) {
                    supported = true;
                } else {
                    supported = false;
                }
            } else {
                supported = false;
            }
            break;
        case QUANT_TENSOR_OP_REPEAT:
            // Two acceptable shapes:
            //   1. No-op REPEAT (src and dst have identical shape): dispatched
            //      to cont_f32, which handles arbitrary contiguous sizes.
            //   2. Real REPEAT via repeat_f32 kernel: dst ne[0] cacheline-aligned,
            //      src0 ne[0] cacheline-aligned or 1, dst.ne[i] % src0.ne[i] == 0.
            if (op->type == QUANT_TENSOR_TYPE_F32 && op->src[0] && op->src[0]->type == QUANT_TENSOR_TYPE_F32 &&
                quant_tensor_is_contiguous(op) && quant_tensor_is_contiguous(op->src[0]) && quant_tensor_are_same_shape(op->src[0], op)) {
                supported = true;
            } else if (op->type == QUANT_TENSOR_TYPE_F32 && op->src[0] && op->src[0]->type == QUANT_TENSOR_TYPE_F32 &&
                       (op->src[0]->ne[0] == 1 || op->src[0]->ne[0] % 16 == 0) && op->ne[0] % 16 == 0 &&
                       quant_tensor_is_contiguous(op) && quant_tensor_is_contiguous(op->src[0]) && op->ne[0] % op->src[0]->ne[0] == 0 &&
                       op->ne[1] % op->src[0]->ne[1] == 0 && op->ne[2] % op->src[0]->ne[2] == 0 &&
                       op->ne[3] % op->src[0]->ne[3] == 0) {
                supported = true;
            } else {
                supported = false;
            }
            break;
        case QUANT_TENSOR_OP_FILL:
            // F32 contiguous, ne[0] cacheline-aligned for SIMD fill
            supported = op->type == QUANT_TENSOR_TYPE_F32 && quant_tensor_is_contiguous(op) && op->ne[0] % 16 == 0;
            break;
        case QUANT_TENSOR_OP_DIAG:
            // F32 contiguous dst, src0 is 1D vector [N,1,...], dst is [N,N,...]
            // ne[0] must be cacheline-aligned for SIMD zeroing
            supported = op->type == QUANT_TENSOR_TYPE_F32 && op->src[0] && op->src[0]->type == QUANT_TENSOR_TYPE_F32 &&
                        op->ne[0] % 16 == 0 && op->ne[0] == op->ne[1] && op->src[0]->ne[0] == op->ne[0] &&
                        op->src[0]->ne[1] == 1 && quant_tensor_is_contiguous(op) && quant_tensor_is_contiguous(op->src[0]);
            break;
        case QUANT_TENSOR_OP_TRI:
            // F32 contiguous, same shape in/out
            // Kernel handles arbitrary ne[0] with aligned fast path + scalar fallback
            supported = op->type == QUANT_TENSOR_TYPE_F32 && op->src[0] && op->src[0]->type == QUANT_TENSOR_TYPE_F32 &&
                        quant_tensor_is_contiguous(op) && quant_tensor_is_contiguous(op->src[0]);
            break;
        case QUANT_TENSOR_OP_SOLVE_TRI:
            // F32 contiguous, A square, shapes compatible
            // Only lower-triangular left-side non-unit variant
            // Require k % 16 == 0 for cache-line-safe column parallelism
            supported = op->type == QUANT_TENSOR_TYPE_F32 && op->src[0] && op->src[0]->type == QUANT_TENSOR_TYPE_F32 && op->src[1] &&
                        op->src[1]->type == QUANT_TENSOR_TYPE_F32 && op->src[0]->ne[0] == op->src[0]->ne[1] &&
                        op->src[0]->ne[1] == op->src[1]->ne[1] && op->src[1]->ne[0] % 16 == 0 &&
                        quant_tensor_is_contiguous(op) && quant_tensor_is_contiguous(op->src[0]) && quant_tensor_is_contiguous(op->src[1]);
            break;
        case QUANT_TENSOR_OP_SET:
            // Minimal useful support: inplace F32 SET of a contiguous src1 view into
            // a contiguous dst/base tensor using explicit destination view strides.
            if (op->type == QUANT_TENSOR_TYPE_F32 && op->src[0] && op->src[0]->type == QUANT_TENSOR_TYPE_F32 && op->src[1] &&
                op->src[1]->type == QUANT_TENSOR_TYPE_F32 && quant_tensor_is_contiguous(op) && quant_tensor_is_contiguous(op->src[0]) &&
                quant_tensor_is_contiguous(op->src[1]) && quant_tensor_are_same_shape(op, op->src[0]) && op->src[1]->ne[0] % 16 == 0) {
                const bool   inplace = (bool) ((const int32_t *) op->op_params)[4];
                const size_t nb1     = ((const int32_t *) op->op_params)[0];
                const size_t nb2     = ((const int32_t *) op->op_params)[1];
                const size_t nb3     = ((const int32_t *) op->op_params)[2];
                const size_t offset  = ((const int32_t *) op->op_params)[3];
                const size_t nb0     = quant_tensor_element_size(op);
                const size_t im0     = op->src[1]->ne[0] == 0 ? 0 : op->src[1]->ne[0] - 1;
                const size_t im1     = op->src[1]->ne[1] == 0 ? 0 : op->src[1]->ne[1] - 1;
                const size_t im2     = op->src[1]->ne[2] == 0 ? 0 : op->src[1]->ne[2] - 1;
                const size_t im3     = op->src[1]->ne[3] == 0 ? 0 : op->src[1]->ne[3] - 1;

                const bool view_bounds_ok = offset + im0 * nb0 + im1 * nb1 + im2 * nb2 + im3 * nb3 <= quant_tensor_nbytes(op);

                const bool cacheline_aligned =
                    (nb1 % 64 == 0) && (nb2 % 64 == 0) && (nb3 % 64 == 0) && (offset % 64 == 0);

                supported = inplace && view_bounds_ok && cacheline_aligned;
            }
            break;
        case QUANT_TENSOR_OP_RWKV_WKV6:
            // F32 contiguous, head_size must be multiple of 8 for vectorization
            // 6 sources: k, v, r, tf, td, state
            if (op->type == QUANT_TENSOR_TYPE_F32 && op->src[0] && op->src[0]->type == QUANT_TENSOR_TYPE_F32 && op->src[1] &&
                op->src[1]->type == QUANT_TENSOR_TYPE_F32 && op->src[2] && op->src[2]->type == QUANT_TENSOR_TYPE_F32 && op->src[3] &&
                op->src[3]->type == QUANT_TENSOR_TYPE_F32 && op->src[4] && op->src[4]->type == QUANT_TENSOR_TYPE_F32 && op->src[5] &&
                op->src[5]->type == QUANT_TENSOR_TYPE_F32 && op->src[0]->ne[0] % 8 == 0 &&  // head_size multiple of 8
                quant_tensor_is_contiguous(op->src[0]) && quant_tensor_is_contiguous(op->src[1]) && quant_tensor_is_contiguous(op->src[2]) &&
                quant_tensor_is_contiguous(op->src[3]) && quant_tensor_is_contiguous(op->src[4]) && quant_tensor_is_contiguous(op->src[5])) {
                supported = true;
            } else {
                supported = false;
            }
            break;
        case QUANT_TENSOR_OP_RWKV_WKV7:
            // F32 contiguous, head_size must be multiple of 8 for vectorization
            if (op->type == QUANT_TENSOR_TYPE_F32 && op->src[0] && op->src[0]->type == QUANT_TENSOR_TYPE_F32 && op->src[1] &&
                op->src[1]->type == QUANT_TENSOR_TYPE_F32 && op->src[2] && op->src[2]->type == QUANT_TENSOR_TYPE_F32 && op->src[3] &&
                op->src[3]->type == QUANT_TENSOR_TYPE_F32 && op->src[4] && op->src[4]->type == QUANT_TENSOR_TYPE_F32 && op->src[5] &&
                op->src[5]->type == QUANT_TENSOR_TYPE_F32 && op->src[6] && op->src[6]->type == QUANT_TENSOR_TYPE_F32 &&
                op->src[2]->ne[0] % 8 == 0 &&  // head_size multiple of 8
                quant_tensor_is_contiguous(op->src[0]) && quant_tensor_is_contiguous(op->src[1]) && quant_tensor_is_contiguous(op->src[2]) &&
                quant_tensor_is_contiguous(op->src[3]) && quant_tensor_is_contiguous(op->src[4]) && quant_tensor_is_contiguous(op->src[5]) &&
                quant_tensor_is_contiguous(op->src[6])) {
                supported = true;
            } else {
                supported = false;
            }
            break;
        case QUANT_TENSOR_OP_GATED_DELTA_NET:
            // F32, S_v must be multiple of 8 for vectorization
            // q, k, v may be row-contiguous with strided higher dimensions.
            // g, beta, state stay contiguous.
            if (op->type == QUANT_TENSOR_TYPE_F32 && op->src[0] && op->src[0]->type == QUANT_TENSOR_TYPE_F32 &&  // q
                op->src[1] && op->src[1]->type == QUANT_TENSOR_TYPE_F32 &&                               // k
                op->src[2] && op->src[2]->type == QUANT_TENSOR_TYPE_F32 &&                               // v
                op->src[3] && op->src[3]->type == QUANT_TENSOR_TYPE_F32 &&                               // g
                op->src[4] && op->src[4]->type == QUANT_TENSOR_TYPE_F32 &&                               // beta
                op->src[5] && op->src[5]->type == QUANT_TENSOR_TYPE_F32 &&                               // state
                op->src[2]->ne[0] % 8 == 0 &&                                                    // S_v multiple of 8
                (op->src[3]->ne[0] == 1 || op->src[3]->ne[0] == op->src[2]->ne[0]) &&  // g is scalar or per-element
                op->src[4]->ne[0] == 1 &&                                              // beta is scalar per position
                et_quant_tensor_is_row_contiguous(op->src[0]) && et_quant_tensor_is_row_contiguous(op->src[1]) &&
                et_quant_tensor_is_row_contiguous(op->src[2]) && quant_tensor_is_contiguous(op->src[3]) &&
                quant_tensor_is_contiguous(op->src[4]) && quant_tensor_is_contiguous(op->src[5]) &&
                quant_tensor_get_op_params_i32(op, 1) == 0) {                                  // no replay of pending tokens
                supported = true;
            } else {
                supported = false;
            }
            break;
        case QUANT_TENSOR_OP_VIEW:
        case QUANT_TENSOR_OP_PERMUTE:
        case QUANT_TENSOR_OP_TRANSPOSE:
        case QUANT_TENSOR_OP_RESHAPE:
            // Metadata-only no-ops, accept any type
            supported = true;
            break;
        case QUANT_TENSOR_OP_SET_ROWS:
            // Support F32 data with I64 indices -> F16/F32 output (scatter operation)
            if (op->src[0] && op->src[0]->type == QUANT_TENSOR_TYPE_F32 && op->src[1] && op->src[1]->type == QUANT_TENSOR_TYPE_I64 &&
                (op->type == QUANT_TENSOR_TYPE_F32 || op->type == QUANT_TENSOR_TYPE_F16) && quant_tensor_is_contiguous_rows(op) &&
                quant_tensor_is_contiguous_rows(op->src[0]) && quant_tensor_is_contiguous(op->src[1])) {
                // Validate dimension constraints from quant_tensor implementation
                supported = (op->ne[0] == op->src[0]->ne[0]) &&              // same number of columns
                            (op->ne[2] == op->src[0]->ne[2]) &&              // same batch size
                            (op->ne[3] == op->src[0]->ne[3]) &&              // same outer dimension
                            (op->src[0]->ne[1] == op->src[1]->ne[0]) &&      // src rows = index count
                            (op->src[0]->ne[2] % op->src[1]->ne[1] == 0) &&  // batch constraint
                            (op->src[0]->ne[3] % op->src[1]->ne[2] == 0) &&  // outer constraint
                            (op->src[1]->ne[3] == 1);                        // indices tensor constraint
            } else {
                supported = false;
            }
            break;
        case QUANT_TENSOR_OP_NONE:
            // Always support NONE operations - they represent leaf nodes (parameters, inputs, constants)
            // No computation needed, just memory management
            supported = true;
            break;
        default:
            supported = false;
            break;
    }
    // if(!supported) {
    //     quant_tensor_et_dump_operator_metadata(op);
    // }
    return supported;
}

static bool quant_tensor_backend_et_device_supports_buft(quant_tensor_backend_dev_t dev, quant_tensor_backend_buffer_type_t buft) {
    QUANT_TENSOR_UNUSED(dev);
    return buft->iface.get_name == quant_tensor_backend_et_buffer_type_get_name;
}

static bool quant_tensor_backend_et_device_offload_op(quant_tensor_backend_dev_t dev, const quant_tensor_tensor * op) {
    // GET_ROWS (embedding lookup) uses a large weight (tok_embd) that lives on CPU (dev_input).
    // The scheduler has no mechanism to cache cross-backend weight copies - it re-copies split
    // inputs every graph_compute call. For GET_ROWS this means copying the entire embedding table
    // (e.g. 266MB for Llama 3.1 1B) from host to device on every token, just to look up a few rows.
    // Keep GET_ROWS on CPU and let the scheduler copy only the small result to the device.
    // The other backends either only offload if the tensor lives on device or is large enough to
    // justify the copy cost.
    if (op->op == QUANT_TENSOR_OP_GET_ROWS) {
        return false;
    }
    return true;

    QUANT_TENSOR_UNUSED(dev);
}

static const struct quant_tensor_backend_i quant_tensor_backend_et_i = {
    /* .get_name                = */ quant_tensor_backend_et_get_name,
    /* .free                    = */ quant_tensor_backend_et_free,
    /* .set_tensor_async        = */ quant_tensor_backend_et_set_tensor_async,
    /* .get_tensor_async        = */ quant_tensor_backend_et_get_tensor_async,
    /* .set_tensor_2d_async     = */ NULL,
    /* .get_tensor_2d_async     = */ NULL,
    /* .cpy_tensor_async        = */ NULL,
    /* .synchronize             = */ quant_tensor_backend_et_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ quant_tensor_backend_et_graph_compute,
    /* .event_record            = */ NULL,
    /* .event_wait              = */ NULL,
    /* .graph_optimize          = */ NULL,
};

static const char * quant_tensor_backend_et_device_get_name(quant_tensor_backend_dev_t dev) {
    quant_tensor_backend_et_device_context * dev_ctx = (quant_tensor_backend_et_device_context *) dev->context;
    return dev_ctx->name.c_str();
}

static const char * quant_tensor_backend_et_device_get_description(quant_tensor_backend_dev_t dev) {
    quant_tensor_backend_et_device_context * dev_ctx = (quant_tensor_backend_et_device_context *) dev->context;
    return dev_ctx->desc.c_str();
}

static void quant_tensor_backend_et_device_get_memory(quant_tensor_backend_dev_t dev, size_t * free, size_t * total) {
    quant_tensor_backend_et_device_context * dev_ctx = (quant_tensor_backend_et_device_context *) dev->context;
    // Currently getFreeMemory is not available on a runtime without server.
    // For now, report total memory as free.
    *free                                    = dev_ctx->total_mem;
    *total                                   = dev_ctx->total_mem;
}

static enum quant_tensor_backend_dev_type quant_tensor_backend_et_device_get_type(quant_tensor_backend_dev_t dev) {
    QUANT_TENSOR_UNUSED(dev);
    return QUANT_TENSOR_BACKEND_DEVICE_TYPE_GPU;
}

static void quant_tensor_backend_et_device_get_props(quant_tensor_backend_dev_t dev, struct quant_tensor_backend_dev_props * props) {
    QUANT_TENSOR_UNUSED(dev);
    props->name        = quant_tensor_backend_et_device_get_name(dev);
    props->description = quant_tensor_backend_et_device_get_description(dev);
    props->type        = quant_tensor_backend_et_device_get_type(dev);
    quant_tensor_backend_et_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->device_id = NULL;  // No PCI device ID available
    props->caps      = {
        /* .async                 = */ true,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ false,
        /* .mmap_support          = */ true,
        /* .fast_async_host_input = */ false,
    };
}

static quant_tensor_backend_t quant_tensor_backend_et_device_init_backend(quant_tensor_backend_dev_t dev, const char * params) {
    QUANT_TENSOR_UNUSED(params);
    quant_tensor_backend_et_device_context * dev_ctx = (quant_tensor_backend_et_device_context *) dev->context;
    return quant_tensor_backend_et_init(dev_ctx->devidx);
}

static quant_tensor_backend_buffer_type_t quant_tensor_backend_et_device_get_buffer_type(quant_tensor_backend_dev_t dev) {
    quant_tensor_backend_et_device_context * dev_ctx = (quant_tensor_backend_et_device_context *) dev->context;
    return dev_ctx->buftype;
}

static quant_tensor_backend_buffer_type_t quant_tensor_backend_et_device_get_host_buffer_type(quant_tensor_backend_dev_t dev) {
    QUANT_TENSOR_UNUSED(dev);
    return quant_tensor_backend_cpu_buffer_type();
}

static const struct quant_tensor_backend_device_i quant_tensor_backend_et_device_i = {
    /* .get_name          = */ quant_tensor_backend_et_device_get_name,
    /* .get_description   = */ quant_tensor_backend_et_device_get_description,
    /* .get_memory        = */ quant_tensor_backend_et_device_get_memory,
    /* .get_type          = */ quant_tensor_backend_et_device_get_type,
    /* .get_props         = */ quant_tensor_backend_et_device_get_props,
    /* .init_backend      = */ quant_tensor_backend_et_device_init_backend,
    /* .get_buffer_type   = */ quant_tensor_backend_et_device_get_buffer_type,
    /* .get_host_buffer_type = */ quant_tensor_backend_et_device_get_host_buffer_type,
    /* .buffer_from_host_ptr = */ NULL,
    /* .supports_op       = */ quant_tensor_backend_et_device_supports_op,
    /* .supports_buft     = */ quant_tensor_backend_et_device_supports_buft,
    /* .offload_op        = */ quant_tensor_backend_et_device_offload_op,
    /* .event_new         = */ NULL,
    /* .event_free        = */ NULL,
    /* .event_synchronize = */ NULL,
};

/*
  Backend Registry.
*/

static const char * quant_tensor_backend_et_reg_get_name(quant_tensor_backend_reg_t reg) {
    QUANT_TENSOR_UNUSED(reg);
    return QUANT_TENSOR_ET_NAME;
}

static size_t quant_tensor_backend_et_reg_get_device_count(quant_tensor_backend_reg_t reg) {
    quant_tensor_backend_et_reg_ctx * ctx = (quant_tensor_backend_et_reg_ctx *) reg->context;
    return ctx->devices.size();
}

static quant_tensor_backend_dev_t quant_tensor_backend_et_reg_get_device(quant_tensor_backend_reg_t reg, size_t devidx) {
    quant_tensor_backend_et_reg_ctx * ctx = (quant_tensor_backend_et_reg_ctx *) reg->context;
    if (devidx >= ctx->devices.size()) {
        return nullptr;
    }
    return ctx->devices[devidx];
}

static void * quant_tensor_backend_et_get_proc_address(quant_tensor_backend_reg_t reg, const char * name) {
    QUANT_TENSOR_UNUSED(reg);
    QUANT_TENSOR_UNUSED(name);
    return nullptr;
}

static const struct quant_tensor_backend_reg_i quant_tensor_backend_et_reg_i = {
    /* .get_name         = */ quant_tensor_backend_et_reg_get_name,
    /* .get_device_count = */ quant_tensor_backend_et_reg_get_device_count,
    /* .get_device       = */ quant_tensor_backend_et_reg_get_device,
    /* .get_proc_address = */ quant_tensor_backend_et_get_proc_address,
};

quant_tensor_backend_reg_t quant_tensor_backend_et_reg(void) {
    static quant_tensor_backend_reg_t _reg = []() -> quant_tensor_backend_reg_t {
        quant_tensor_backend_et_reg_ctx * ctx = new quant_tensor_backend_et_reg_ctx;

        if (!quant_tensor_et_driver_init()) {
            return nullptr;
        }

        quant_tensor_backend_reg_t r = new quant_tensor_backend_reg{
            /* .api_version = */ QUANT_TENSOR_BACKEND_API_VERSION,
            /* .iface       = */ quant_tensor_backend_et_reg_i,
            /* .context     = */ nullptr,  // Set later
        };

        std::vector<rt::DeviceId> rtids = quant_tensor_et_runtime()->getDevices();

        for (int i = 0; i < quant_tensor_et_devicelayer()->getDevicesCount(); i++) {
            quant_tensor_backend_dev_t dev = new quant_tensor_backend_device{
                /* .iface   = */ quant_tensor_backend_et_device_i,
                /* .reg     = */ r,
                /* .context = */ nullptr  // Set later
            };

            rt::DeviceId         rtid = rtids[i];
            rt::DeviceProperties prop = quant_tensor_et_runtime()->getDeviceProperties(rtid);

            // Create device context.
            quant_tensor_backend_et_device_context * dev_ctx = new quant_tensor_backend_et_device_context;
            dev_ctx->devidx                          = i;
            dev_ctx->rtid                            = rtid;
            dev_ctx->name                            = QUANT_TENSOR_ET_NAME + std::to_string(i);
            dev_ctx->desc                            = "ET device " + std::to_string(i);
            dev_ctx->total_mem                       = static_cast<size_t>(prop.memorySize_);
            {
                const char * env            = getenv("QUANT_TENSOR_ET_UBERKERNEL");
                dev_ctx->uberkernel_enabled = env && env[0] != '\0' && strcmp(env, "0") != 0;
            }
            // Add buffer type for device to device context.
            quant_tensor_backend_et_buffer_type_context * bufty_ctx = new quant_tensor_backend_et_buffer_type_context;
            bufty_ctx->devidx                               = i;
            bufty_ctx->name                                 = QUANT_TENSOR_ET_NAME + std::to_string(i);
            dev_ctx->buftype = new quant_tensor_backend_buffer_type{ /* .iface   = */ quant_tensor_backend_et_buffer_type_i,
                                                             /* .device  = */ dev,
                                                             /* .context = */ bufty_ctx };

            // Create default stream for ordered execution on this device
            dev_ctx->default_stream = quant_tensor_et_runtime()->createStream(rtid);

            dev_ctx->trace_buffer = quant_tensor_et_runtime()->mallocDevice(rtid, ET_TRACE_BUFFER_SIZE);
            // Pre-size each slot's host buffers and device-side scratch so the
            // first few graph_compute calls don't pay a malloc/grow penalty.
            for (auto & slot : dev_ctx->uberkernel.slots) {
                slot.insts.reserve(256);
                slot.params_blob.reserve(1 << 20);
                slot.device_insts_capacity  = 256 * sizeof(quant_tensor_et_uberkernel_inst);
                slot.device_params_capacity = 1 << 20;
                slot.device_insts           = quant_tensor_et_runtime()->mallocDevice(rtid, slot.device_insts_capacity);
                slot.device_params          = quant_tensor_et_runtime()->mallocDevice(rtid, slot.device_params_capacity);
                if (slot.device_insts == nullptr) {
                    slot.device_insts_capacity = 0;
                }
                if (slot.device_params == nullptr) {
                    slot.device_params_capacity = 0;
                }
            }

            dev->context = dev_ctx;

            ctx->devices.push_back(dev);
        }

        r->context = ctx;
        return r;
    }();

    return _reg;
}

quant_tensor_guid_t quant_tensor_backend_et_guid(void) {
    static quant_tensor_guid guid = { 0x4b, 0xe0, 0x72, 0x88, 0xc0, 0xf6, 0x29, 0xb4,
                              0x79, 0x9f, 0x70, 0x68, 0x71, 0x0f, 0x6d, 0xc8 };
    return &guid;
}

quant_tensor_backend_t quant_tensor_backend_et_init(size_t devidx) {
    if (!quant_tensor_et_driver_init()) {
        return nullptr;
    }

    if (devidx >= (size_t) quant_tensor_backend_et_get_device_count()) {
        return nullptr;
    }

    quant_tensor_backend_et_context * ctx = new quant_tensor_backend_et_context;
    ctx->devidx                   = (int) devidx;

    quant_tensor_backend_t backend = new quant_tensor_backend{
        /* .guid    = */ quant_tensor_backend_et_guid(),
        /* .iface   = */ quant_tensor_backend_et_i,
        /* .device  = */ quant_tensor_backend_et_reg_get_device(quant_tensor_backend_et_reg(), devidx),
        /* .context = */ ctx,
    };

    return backend;
}

bool quant_tensor_backend_is_et(quant_tensor_backend_t backend) {
    return backend != NULL && quant_tensor_guid_matches(backend->guid, quant_tensor_backend_et_guid());
}

int quant_tensor_backend_et_get_device_count(void) {
    return quant_tensor_backend_et_reg_get_device_count(quant_tensor_backend_et_reg());
}

void quant_tensor_backend_et_get_device_description(int devidx, char * description, size_t description_size) {
    if (devidx < 0 || devidx >= quant_tensor_backend_et_get_device_count()) {
        snprintf(description, description_size, "ET Device %d (invalid)", devidx);
        return;
    }

    quant_tensor_backend_dev_t               dev     = quant_tensor_backend_et_reg_get_device(quant_tensor_backend_et_reg(), devidx);
    quant_tensor_backend_et_device_context * dev_ctx = (quant_tensor_backend_et_device_context *) dev->context;
    snprintf(description, description_size, "%s", dev_ctx->desc.c_str());
}

void quant_tensor_backend_et_get_device_memory(int devidx, size_t * free, size_t * total) {
    if (devidx < 0 || devidx >= quant_tensor_backend_et_get_device_count()) {
        *free  = 0;
        *total = 0;
        return;
    }

    quant_tensor_backend_dev_t dev = quant_tensor_backend_et_reg_get_device(quant_tensor_backend_et_reg(), devidx);
    quant_tensor_backend_et_device_get_memory(dev, free, total);
}

quant_tensor_backend_buffer_type_t quant_tensor_backend_et_buffer_type(size_t dev_num) {
    if (dev_num >= (size_t) quant_tensor_backend_et_get_device_count()) {
        return nullptr;
    }

    quant_tensor_backend_dev_t               dev     = quant_tensor_backend_et_reg_get_device(quant_tensor_backend_et_reg(), dev_num);
    quant_tensor_backend_et_device_context * dev_ctx = (quant_tensor_backend_et_device_context *) dev->context;
    return dev_ctx->buftype;
}

quant_tensor_backend_buffer_type_t quant_tensor_backend_et_host_buffer_type(void) {
    static quant_tensor_backend_buffer_type host_buffer_type = {
        /* .iface   = */ quant_tensor_backend_et_buffer_type_i,
        /* .device  = */ nullptr,
        /* .context = */ nullptr,
    };
    return &host_buffer_type;
}

QUANT_TENSOR_BACKEND_DL_IMPL(quant_tensor_backend_et_reg)
